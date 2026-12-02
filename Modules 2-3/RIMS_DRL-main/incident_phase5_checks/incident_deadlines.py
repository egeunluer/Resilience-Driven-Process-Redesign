"""Alternative deadline sets for the incident log: normal Q and the share-based harm of
D1-D3 (do-nothing minus zero-length twin, Q-days at day 50), plus the harm as off-track
ticket-days. Variants:
  exit_p90  -- current: p90 of case age at stage exit (as in the other logs)
  open_p90  -- p90 of the age of the tickets open in that stage (time-weighted, from an
               undisrupted run), so ~10% of open tickets are off track normally
  sla_91h   -- one deadline for the whole ticket, 91 h of wall-clock age (best fit of the
               made_sla verdict for Moderate tickets; 90% agreement)
Run from Modules 2-3/RIMS_DRL-main with RIMS_LOG=incident."""
import copy
import json
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, '.')
from loan_model.episode import Episode  # noqa: E402
from loan_model.logs import paths  # noqa: E402
from loan_model.simulator import Simulator, StageModel  # noqa: E402

M, D, C = paths()
cfg, cal0 = json.load(open(D)), json.load(open(C))
m0 = json.load(open(M))


def open_age_p90():
    sm = StageModel(copy.deepcopy(m0), pool=cal0['pool'])
    sim = Simulator(sm, seed=99).run(150)
    ages = {}
    for h in range(60 * 24, 150 * 24, 6):
        g = h * 3600
        for c in sim.cases.values():
            if c['arrival'] <= g and (c['end'] is None or c['end'] > g):
                st = [s for s, t0 in c['stages'] if t0 <= g][-1]
                ages.setdefault(st, []).append(g - c['arrival'])
    return {s: float(np.quantile(v, 0.9)) for s, v in ages.items()}


def variant(name, op90):
    m, cal = copy.deepcopy(m0), copy.deepcopy(cal0)
    if name == 'open_p90':
        m['deadlines'] = {s: op90.get(s, v) for s, v in m['deadlines'].items()}
    elif name == 'sla_91h':
        m['deadlines'] = {s: 91 * 3600.0 for s in m['deadlines']}
    cal['deadlines_s'] = {k: max(v, cal['deadline_floor_s']) for k, v in m['deadlines'].items()}
    return m, cal


def run(a):
    name, op90, sc, seed, dur = a
    m, cal = variant(name, op90)
    sm = StageModel(m, pool=cal['pool'])
    ep = Episode(sm, cfg, sc, '2', seed, cal, policy=lambda s, d: 'do_nothing', duration_h=dur, horizon_days=50)
    off = op = 0.0
    for h in range(1, 50 * 24 + 1):
        t = ep.onset + h * 3600
        ep.sim.env.run(until=t)
        ep.tr.advance(t)
        off += ep.tr.off
        op += ep.tr.open
    return ep.tr.loss / 86400, off / 24, op / 24


if __name__ == '__main__':
    op90 = open_age_p90()
    print('open-age p90 deadlines (d):', {k: round(v / 86400, 1) for k, v in op90.items()})
    print('exit-age p90 deadlines (d):', {k: round(v / 86400, 1) for k, v in m0['deadlines'].items()})
    n = 8
    ci = lambda x: f'{np.mean(x):+.3f} +- {1.96 * np.std(x, ddof=1) / np.sqrt(n):.3f}'
    with Pool(4) as p:
        for name in ('exit_p90', 'open_p90', 'sla_91h'):
            print(f'\n{name}:', flush=True)
            for sc in ('D1_assignment_outage', 'D2_telephony_outage', 'D3_user_info_surge'):
                tw = p.map(run, [(name, op90, sc, s, 0) for s in range(n)])
                dn = p.map(run, [(name, op90, sc, s, None) for s in range(n)])
                q = 1 - np.mean([b[1] / b[2] for b in tw])
                print(f'  {sc:22s} normal Q {q:.3f}  extra Loss (Q-days) {ci([a[0] - b[0] for a, b in zip(dn, tw)])}  '
                      f'extra off-track ticket-days {np.mean([a[1] - b[1] for a, b in zip(dn, tw)]):+.0f}  '
                      f'off-track share of the extra open ticket-days '
                      f'{np.mean([a[1] - b[1] for a, b in zip(dn, tw)]) / max(1e-9, np.mean([a[2] - b[2] for a, b in zip(dn, tw)])):.2f}',
                      flush=True)
