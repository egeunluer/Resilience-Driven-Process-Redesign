"""Does the final made_sla verdict of the incident log follow a fixed limit on the
resolution time? Per ticket: time from opening to the first Resolved update under four
clocks (wall clock; without the Awaiting* states; business hours Mon-Fri 8-18; business
hours without Awaiting*). For each clock and priority: the best threshold T and the share
of tickets it classifies like made_sla (met <=> elapsed <= T)."""
import sys

import numpy as np
import pandas as pd

d = pd.read_csv(sys.argv[1], na_values='?', low_memory=False,
                usecols=['number', 'incident_state', 'made_sla', 'opened_at', 'sys_updated_at', 'sys_mod_count', 'priority'])
for c in ('opened_at', 'sys_updated_at'):
    d[c] = pd.to_datetime(d[c], format='%d/%m/%Y %H:%M')
d = d.sort_values(['number', 'sys_updated_at', 'sys_mod_count'], kind='stable').reset_index(drop=True)
d = d[d['opened_at'] >= '2016-03-01']
PAUSE = {'Awaiting User Info', 'Awaiting Vendor', 'Awaiting Problem', 'Awaiting Evidence'}


def business_h(a, b, h0=8, h1=18):
    if b <= a:
        return 0.0
    tot, day = 0.0, a.normalize()
    while day <= b:
        if day.weekday() < 5:
            s, e = max(a, day + pd.Timedelta(hours=h0)), min(b, day + pd.Timedelta(hours=h1))
            if e > s:
                tot += (e - s).total_seconds() / 3600
        day += pd.Timedelta(days=1)
    return tot


rows = []
for cid, g in d.groupby('number', sort=False):
    op = g['opened_at'].iloc[0]
    verdict = bool(g['made_sla'].iloc[-1])
    prev_t, prev_state = op, 'New'
    c = dict(wall=0.0, wall_nopause=0.0, biz=0.0, biz_nopause=0.0)
    done = False
    for st, t in zip(g['incident_state'], g['sys_updated_at']):
        seg, b = (t - prev_t).total_seconds() / 3600, business_h(prev_t, t)
        c['wall'] += seg
        c['biz'] += b
        if prev_state not in PAUSE:
            c['wall_nopause'] += seg
            c['biz_nopause'] += b
        if st in ('Resolved', 'Closed'):
            done = True
            break
        prev_t, prev_state = t, st
    if done:
        rows.append(dict(case=cid, pri=g['priority'].iloc[0], met=verdict, **c))
r = pd.DataFrame(rows)
print(f'{len(r)} tickets opened from 1 Mar with a resolution; met share {r.met.mean():.3f}')
for clock in ('wall', 'wall_nopause', 'biz', 'biz_nopause'):
    print(f'\nclock {clock}:')
    for pr, g in r.groupby('pri'):
        x, y = g[clock].values, g['met'].values
        Ts = np.unique(np.quantile(x, np.linspace(0, 1, 501)))
        acc = [((x <= T) == y).mean() for T in Ts]
        i = int(np.argmax(acc))
        print(f'  {pr:14s} n {len(g):6d}  met {y.mean():.3f}  best T {Ts[i]:8.1f} h  agreement {acc[i]:.3f}  '
              f'(met: p90 {np.quantile(x[y], .9) if y.any() else float("nan"):.1f} h; missed: p10 '
              f'{np.quantile(x[~y], .1) if (~y).any() else float("nan"):.1f} h)')
