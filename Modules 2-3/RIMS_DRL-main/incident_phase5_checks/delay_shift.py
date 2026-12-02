"""Delay-shift test on a log (no simulation): would a 72-120 h hold-up at a given point
raise or lower the share-based Loss?

For every case that enters `stage` (the point a shock hits) inside the window, the rest of
its life is shifted by H hours (do-nothing: it waits H longer in that stage). Extra open
time = H; extra off-track time = the off-track time of the shifted trajectory minus the
original (age against the p90 exit-age deadline of the stage it is in). A shock raises
the share-based Loss only if extra off-track / extra open exceeds the off-track share of
the open cases in normal operation.

  python3 delay_shift.py incident   (validation: the simulation gave 14-18% vs 39%)
  python3 delay_shift.py bpi2013 <xes>
"""
import sys

import numpy as np
import pandas as pd

H = 96 * 3600.0


def spells_incident():
    ev = pd.read_parquet('tmp_loan_training/incident_events.parquet')
    ms = ev[ev.activity.str.startswith('state:')][['case', 'time', 'activity']].copy()
    ms['stage'] = ms.activity.str[6:]
    return ms[['case', 'stage', 'time']], {'END_resolved'}, {'D1 (new, routing)': 'new', 'D2/D3 (awaiting_user)': 'awaiting_user',
                                                             'D1b (any stage, at the end)': '__end__'}


def spells_bpi2013(path):
    from lxml import etree
    rows = []
    for _, tr in etree.iterparse(path, tag='{*}trace'):
        cid = None
        for c in tr:
            t = c.tag.split('}')[-1]
            if t == 'string' and c.get('key') == 'concept:name':
                cid = c.get('value')
            elif t == 'event':
                a = {d.get('key'): d.get('value') for d in c}
                rows.append((cid, a.get('lifecycle:transition'), a.get('time:timestamp')))
        tr.clear()
        while tr.getprevious() is not None:
            del tr.getparent()[0]
    d = pd.DataFrame(rows, columns=['case', 'stage', 'time'])
    d['time'] = pd.to_datetime(d.time, utc=True, format='ISO8601')
    d['stage'] = d['stage'].replace({'In Call': 'END', 'Resolved': 'END', 'Closed': 'END', 'Cancelled': 'END',
                                     'Wait - Implementation': 'Wait', 'Wait - Vendor': 'Wait', 'Wait - Customer': 'Wait',
                                     'Unmatched': 'Wait'})
    st = d.groupby('case').time.min()
    d = d[d.case.isin(st[st >= '2012-04-01'].index)]
    return d, {'END'}, {'D1 (Awaiting Assignment)': 'Awaiting Assignment', 'D2/D3 (Wait - User)': 'Wait - User',
                        'D1b (any stage, at the end)': '__end__'}


def run(d, ends, points):
    d = d.sort_values(['case', 'time'], kind='stable')
    d = d[d.stage != d.groupby('case').stage.shift()]                     # stage changes only
    d['t0'] = d.groupby('case').time.transform('min')
    d['nt'] = d.groupby('case').time.shift(-1)
    first_end = d[d.stage.isin(ends)].groupby('case').time.min()
    d = d[d.case.isin(first_end.index)]
    d = d[d.time < d.case.map(first_end)]                               # up to the first end
    d['nt'] = d['nt'].fillna(d.case.map(first_end))
    d['a0'] = (d.time - d.t0).dt.total_seconds()
    d['a1'] = (d.nt - d.t0).dt.total_seconds()
    D = (d.groupby('stage').a1.quantile(0.9)).clip(lower=86400.0)
    d['D'] = d.stage.map(D)
    # normal off-track share of open case-time
    off = (d.a1 - np.maximum(d.a0, d.D)).clip(lower=0)
    print(f'  normal off-track share of open case-time: {off.sum() / (d.a1 - d.a0).sum():.3f}')
    for name, stg in points.items():
        ex_off = ex_open = 0.0
        for cid, g in d.groupby('case', sort=False):
            g = g.reset_index(drop=True)
            if stg == '__end__':
                k = len(g) - 1                                         # the last spell before the end
            else:
                hit = np.flatnonzero(g.stage.values == stg)
                if not len(hit):
                    continue
                k = hit[0]
            a0, a1, Dk = g.a0.values.copy(), g.a1.values.copy(), g.D.values
            base = np.clip(a1 - np.maximum(a0, Dk), 0, None).sum()
            a1[k] += H                                                  # held H longer in spell k
            a0[k + 1:] += H
            a1[k + 1:] += H
            new = np.clip(a1 - np.maximum(a0, Dk), 0, None).sum()
            ex_off += new - base
            ex_open += H
        print(f'  {name:30s} off-track share of the extra open time: {ex_off / ex_open:.3f}')


if __name__ == '__main__':
    if sys.argv[1] == 'incident':
        d, ends, pts = spells_incident()
    else:
        d, ends, pts = spells_bpi2013(sys.argv[2])
    print(sys.argv[1])
    run(d, ends, pts)
