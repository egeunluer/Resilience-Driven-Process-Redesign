#!/usr/bin/env python3
"""
BPI Challenge 2013 (Volvo IT incident management) preprocessing for the stage-model miner
(feasibility check, 2026-12-02). Every event is a status change of the incident
(lifecycle:transition = sub-status) by a person (org:resource) at a time. There are no
start events, so the start of every human status change is estimated as for BPIC 2019
and the incident log (loan_model/start_times.py, start-time repair with calendar and
simultaneous batches) and written as a start event.

Scope:
- a case is an incident; only incidents whose first event is on or after 1 Apr 2012
  (96% of the log; all incidents in the log are completed by 22 May 2012);
- the case starts at its first event (synthetic stage `opened`, zero length, so that every
  case starts in the same stage) and ends at its first completion (Resolved or In Call,
  rarely Closed / Cancelled); later events (the closing) are dropped;
- stages = sub-statuses: queued (Awaiting Assignment), assigned, in_progress, wait_user
  (the D3 detour) and wait_other (Wait, Wait - Implementation / Vendor / Customer,
  Unmatched; workerless);
- a status change is work in the stage the incident was in before it (the change from
  Awaiting Assignment to In Progress is the work of picking it up); its worker is
  org:resource; 'Siebel' is the system; the first event (registration) is not counted
  as work; one step per incident, person and minute; zero-length steps are dropped;
  completions are sorted before starts at equal times (see prepare_incident.py).

  python3 -m loan_model.prepare_bpi2013
"""
import json
import os

import pandas as pd
from lxml import etree

from loan_model.start_times import estimate_starts

LOG = '../../Event Logs/BPI_Challenge_2013_incidents.xes'
MAP = '../../Module 1/artifacts/bpi2013_activity_map.json'
OUT = 'tmp_loan_training/bpi2013_events.parquet'
FROM = '2012-04-01'
SYSTEM = 'Siebel'
STAGE = {'Awaiting Assignment': 'queued', 'Assigned': 'assigned', 'In Progress': 'in_progress',
         'Wait - User': 'wait_user', 'Wait': 'wait_other', 'Wait - Implementation': 'wait_other',
         'Wait - Vendor': 'wait_other', 'Wait - Customer': 'wait_other', 'Unmatched': 'wait_other',
         'Resolved': 'END_completed', 'In Call': 'END_completed', 'Closed': 'END_completed',
         'Cancelled': 'END_completed'}


def load():
    rows = []
    for _, tr in etree.iterparse(LOG, tag='{*}trace'):
        cid = None
        for c in tr:
            t = c.tag.split('}')[-1]
            if t == 'string' and c.get('key') == 'concept:name':
                cid = c.get('value')
            elif t == 'event':
                a = {d.get('key'): d.get('value') for d in c}
                rows.append((cid, a.get('lifecycle:transition'), a.get('org:resource'), a.get('time:timestamp')))
        tr.clear()
        while tr.getprevious() is not None:
            del tr.getparent()[0]
    d = pd.DataFrame(rows, columns=['number', 'sub', 'res', 'time'])
    d['time'] = pd.to_datetime(d['time'], utc=True, format='ISO8601')
    d = d.sort_values(['number', 'time'], kind='stable').reset_index(drop=True)
    d['state'] = d['sub'].map(STAGE)
    return d


def main():
    m = json.load(open(MAP))
    d = load()
    opened = d.groupby('number')['time'].first()
    keep = opened[opened >= pd.Timestamp(FROM, tz='UTC')].index
    d = d[d['number'].isin(keep)].reset_index(drop=True)
    end = d['state'].eq('END_completed')
    after = end.groupby(d['number']).cumsum() - end
    d = d[after.eq(0)].reset_index(drop=True)
    first = ~d['number'].duplicated()
    d['prev'] = d.groupby('number')['state'].shift().fillna('opened')
    print(f'{d.number.nunique()} incidents opened from {FROM} ({len(d)} events up to the first completion)')

    rows = [(cid, 'state:opened', 'complete', SYSTEM, t) for cid, t in opened[keep].items()]
    ch = d[d['state'] != d['prev']]
    rows += list(zip(ch['number'], 'state:' + ch['state'], ['complete'] * len(ch), ch['res'].fillna(SYSTEM), ch['time']))
    items = m['stage_work_items']
    hum = d[(d['res'] != SYSTEM) & d['res'].notna() & ~first & d['prev'].map(items).notna()].copy()
    hum = hum[~hum.duplicated(['number', 'res', 'time'], keep='first')]
    hum['activity'] = hum['prev'].map(items)

    ev = pd.DataFrame({'case': d['number'], 'activity': 'update', 'resource': d['res'].fillna(SYSTEM),
                       'time': d['time'], 'staff': d.index.isin(hum.index), 'row': d.index})
    ev = ev.sort_values(['case', 'time', 'row'], kind='stable').reset_index(drop=True)
    cal = {'timezone': m['timezone'], 'hour_min': m['estimation_calendar']['hour_min']}
    ev['start'] = estimate_starts(ev, 'calendar_batch', cal)
    st = ev[ev['staff']].set_index('row')['start']
    hum['start'] = pd.to_datetime(st.reindex(hum.index), utc=True)
    n_zero = int((hum['start'] >= hum['time']).sum())
    hum = hum[hum['start'] < hum['time']]

    rows += list(zip(hum['number'], hum['activity'], ['start'] * len(hum), hum['res'], hum['start']))
    rows += list(zip(hum['number'], hum['activity'], ['complete'] * len(hum), hum['res'], hum['time']))
    out = pd.DataFrame(rows, columns=['case', 'activity', 'lifecycle', 'resource', 'time'])
    out['time'] = pd.to_datetime(out['time'], utc=True)
    out = out.sort_values(['case', 'time', 'lifecycle'], kind='stable').reset_index(drop=True)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    out.to_parquet(OUT)

    dur = (hum['time'] - hum['start']).dt.total_seconds() / 60
    print(f'-> {OUT} ({len(out)} events); estimated human work steps: {len(hum)} ({n_zero} of zero length '
          f'dropped), minutes by stage:')
    print(dur.groupby(hum['activity']).describe(percentiles=[.5, .9])[['count', '50%', '90%', 'mean']].round(1))
    fin = d.groupby('number')['time'].max()
    endt = out[out.activity == 'state:END_completed'].groupby('case').time.min()
    en_ = endt.reindex(opened[keep].index).fillna(fin.reindex(opened[keep].index))
    st_ = opened[keep]
    grid = pd.date_range('2012-04-15', '2012-05-06', freq='D', tz='UTC') + pd.Timedelta(hours=12)
    wip = pd.Series([int(((st_ <= t) & (en_ > t)).sum()) for t in grid])
    print(f'open incidents (15 Apr - 6 May, daily at noon): median {int(wip.median())}, p10 {int(wip.quantile(.1))}, '
          f'p90 {int(wip.quantile(.9))}')
    json.dump({'validation_targets': {'open_cases': {'median': int(wip.median()), 'p10': int(wip.quantile(.1)),
                                                     'p90': int(wip.quantile(.9))}}},
              open(OUT.replace('.parquet', '_targets.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
