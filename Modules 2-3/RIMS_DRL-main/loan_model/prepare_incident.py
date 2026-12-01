#!/usr/bin/env python3
"""
Incident management log (ServiceNow, UCI "Incident management process enriched event
log") preprocessing for the stage-model miner (Phase 2). Every row of the log is one
update of the ticket record: the ticket's state after the update, who made it
(sys_updated_by) and when (minutes). There are no start events, so the start of every
human update is estimated as for BPIC 2019 (loan_model/start_times.py, start-time repair
with calendar and simultaneous batches) and written as a start event.

Scope (decisions of 2026-12-01, New_Approach_Implementation_Plan.md):
- a case is a ticket; only tickets opened 1 Mar - 31 May 2016 (98% of the log);
- the case starts at opened_at (stage new) and ends at its first Resolved (or Closed
  without Resolved); later rows (the automatic Closed 5 days after Resolved, reopens) are
  dropped;
- stages = ticket states: new, active, awaiting_user (the D3 detour), awaiting_vendor,
  awaiting_problem; "Awaiting Evidence" (38 rows) and "-100" (5) keep the state before;
- an update is work in the state the ticket was in before it (the update that moves a
  ticket from New to Active is the triage work of New); its worker is sys_updated_by;
- "Updated by 908" is the system (98.7% of the automatic closings, 25% of all updates):
  its updates are no work; enablement for the estimate is the ticket's previous update
  (the process is sequential, so no concurrency oracle).

  python3 -m loan_model.prepare_incident
"""
import json
import os

import numpy as np
import pandas as pd

from loan_model.start_times import estimate_starts

LOG = '../../Event Logs/incident_event_log.csv'
MAP = '../../Module 1/artifacts/incident_activity_map.json'
OUT = 'tmp_loan_training/incident_events.parquet'
WINDOW = ('2016-03-01', '2016-06-01')
SYSTEM = 'Updated by 908'
STATE = {'New': 'new', 'Active': 'active', 'Awaiting User Info': 'awaiting_user',
         'Awaiting Vendor': 'awaiting_vendor', 'Awaiting Problem': 'awaiting_problem',
         'Resolved': 'END_resolved', 'Closed': 'END_resolved'}
FMT = '%d/%m/%Y %H:%M'


def load():
    d = pd.read_csv(LOG, na_values='?', low_memory=False,
                    usecols=['number', 'incident_state', 'sys_mod_count', 'opened_at', 'sys_updated_by', 'sys_updated_at'])
    for c in ('opened_at', 'sys_updated_at'):
        d[c] = pd.to_datetime(d[c], format=FMT).dt.tz_localize('UTC')
    d = d.sort_values(['number', 'sys_updated_at', 'sys_mod_count'], kind='stable').reset_index(drop=True)
    d['state'] = d['incident_state'].map(STATE)
    d['state'] = d.groupby('number')['state'].ffill().fillna('new')   # Awaiting Evidence, -100: state before
    return d


def main():
    m = json.load(open(MAP))
    d = load()
    opened = d.groupby('number')['opened_at'].first()
    lo, hi = (pd.Timestamp(x, tz='UTC') for x in WINDOW)
    keep = opened[(opened >= lo) & (opened < hi)].index
    d = d[d['number'].isin(keep)].reset_index(drop=True)
    # cut each ticket after its first end (Resolved / Closed)
    end = d['state'].eq('END_resolved')
    after = end.groupby(d['number']).cumsum() - end
    d = d[after.eq(0)].reset_index(drop=True)
    d['prev'] = d.groupby('number')['state'].shift().fillna('new')
    print(f'{d.number.nunique()} tickets opened in {WINDOW} ({len(d)} updates up to the first resolution)')

    rows = []
    for cid, t in opened[keep].items():
        rows.append((cid, 'state:new', 'complete', SYSTEM, t))
    # stage entries: the update that changes the state
    ch = d[d['state'] != d['prev']]
    rows += list(zip(ch['number'], 'state:' + ch['state'], ['complete'] * len(ch), ch['sys_updated_by'], ch['sys_updated_at']))
    # work: human updates, in the state before the update
    items = m['stage_work_items']
    hum = d[(d['sys_updated_by'] != SYSTEM) & d['sys_updated_by'].notna() & d['prev'].map(items).notna()].copy()
    # updates of one ticket by one person in the same minute are one piece of work: keep
    # the first (its state before decides the stage). Kept apart, they got one start
    # (simultaneous batch) and the miner paired only one of them, with half the time.
    hum = hum[~hum.duplicated(['number', 'sys_updated_by', 'sys_updated_at'], keep='first')]
    hum['activity'] = hum['prev'].map(items)

    # start estimate: enablement = the ticket's previous event (opening or update),
    # availability = the worker's previous update, no earlier than their working day
    ev = pd.concat([
        pd.DataFrame({'case': opened[keep].index, 'activity': 'update', 'resource': SYSTEM,
                      'time': opened[keep].reset_index(drop=True),
                      'staff': False, 'row': -1}),
        pd.DataFrame({'case': d['number'], 'activity': 'update', 'resource': d['sys_updated_by'].fillna(SYSTEM),
                      'time': d['sys_updated_at'], 'staff': d.index.isin(hum.index), 'row': d.index})])
    ev = ev.sort_values(['case', 'time', 'row'], kind='stable').reset_index(drop=True)
    cal = {'timezone': m['timezone'], 'hour_min': m['estimation_calendar']['hour_min']}
    ev['start'] = estimate_starts(ev, 'calendar_batch', cal)
    st = ev[ev['staff']].set_index('row')['start']
    hum['start'] = pd.to_datetime(st.reindex(hum.index), utc=True)
    # zero-length steps (start = completion: an update in the same minute as the ticket's
    # previous event) carry no work time; the miner drops them anyway
    n_zero = int((hum['start'] >= hum['sys_updated_at']).sum())
    hum = hum[hum['start'] < hum['sys_updated_at']]

    rows += list(zip(hum['number'], hum['activity'], ['start'] * len(hum), hum['sys_updated_by'], hum['start']))
    rows += list(zip(hum['number'], hum['activity'], ['complete'] * len(hum), hum['sys_updated_by'], hum['sys_updated_at']))
    out = pd.DataFrame(rows, columns=['case', 'activity', 'lifecycle', 'resource', 'time'])
    out['time'] = pd.to_datetime(out['time'], utc=True)
    # at equal times a completion comes before a start: a step that starts when the
    # ticket's previous step completes must not open before that one closes (the miner
    # pairs start -> complete per work item and would drop the earlier step)
    out = out.sort_values(['case', 'time', 'lifecycle'], kind='stable').reset_index(drop=True)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    out.to_parquet(OUT)

    dur = (hum['sys_updated_at'] - hum['start']).dt.total_seconds() / 60
    print(f'-> {OUT} ({len(out)} events); estimated human work steps: {len(hum)} ({n_zero} of zero length '
          f'dropped), minutes by stage:')
    print(dur.groupby(hum['activity']).describe(percentiles=[.5, .9])[['count', '50%', '90%', 'mean']].round(1))
    # open tickets (opening -> first resolution, or last update), daily at noon, mid-Mar to mid-May
    g = d.groupby('number')['sys_updated_at']
    fin = g.max()
    st_, en_ = opened[keep], fin.reindex(opened[keep].index).fillna(opened[keep])
    grid = pd.date_range('2016-03-15', '2016-05-15', freq='D', tz='UTC') + pd.Timedelta(hours=12)
    wip = pd.Series([int(((st_ <= t) & (en_ > t)).sum()) for t in grid])
    print(f'open tickets (mid-Mar to mid-May, daily at noon): median {int(wip.median())}, '
          f'p10 {int(wip.quantile(.1))}, p90 {int(wip.quantile(.9))}')
    json.dump({'validation_targets': {'open_cases': {'median': int(wip.median()), 'p10': int(wip.quantile(.1)),
                                                     'p90': int(wip.quantile(.9))}}},
              open(OUT.replace('.parquet', '_targets.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
