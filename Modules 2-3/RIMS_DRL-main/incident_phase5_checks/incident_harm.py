"""Phase 5 harm curves for the incident log: extra Loss of a disruption (do-nothing, and
always substitute / escalate / retry / reassign) against its zero-length twin, by day
after onset. Run from Modules 2-3/RIMS_DRL-main with RIMS_LOG=incident."""
import json
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, '.')
from loan_model.episode import Episode  # noqa: E402
from loan_model.logs import paths  # noqa: E402
from loan_model.simulator import StageModel  # noqa: E402

DAYS = [5, 10, 20, 30, 40, 50, 70, 90]
MODEL, DIS, CAL = paths()
cfg, cal = json.load(open(DIS)), json.load(open(CAL))


def curve(args):
    scen, seed, action, dur = args
    sm = StageModel(MODEL, pool=cal['pool'])
    pol = (lambda sim, d: 'do_nothing') if action == 'do_nothing' else (
        lambda sim, d: action if action in sim.allowed_actions(d) else 'do_nothing')
    ep = Episode(sm, cfg, scen, '2', seed, cal, policy=pol, duration_h=dur, horizon_days=max(DAYS))
    out = []
    for d in DAYS:
        ep.sim.env.run(until=ep.onset + d * 86400)
        ep.tr.advance(ep.onset + d * 86400)
        out.append(ep.tr.loss / 86400)
    return out, len(ep.sim.decisions), ep.sim.action_cost


if __name__ == '__main__':
    seeds = range(16)
    acts = {'D1_assignment_outage': ['substitute', 'escalate'], 'D2_telephony_outage': ['substitute', 'escalate'],
            'D3_user_info_surge': ['retry', 'reassign', 'escalate']}
    with Pool(7) as p:
        for scen, alist in acts.items():
            twin = p.map(curve, [(scen, s, 'do_nothing', 0) for s in seeds])
            dn = p.map(curve, [(scen, s, 'do_nothing', None) for s in seeds])
            t = np.array([x[0] for x in twin]); a = np.array([x[0] for x in dn])
            dec = [x[1] for x in dn]
            print(f'\n{scen}: decisions/episode mean {np.mean(dec):.0f} (min {min(dec)}, max {max(dec)}, '
                  f'empty {sum(x == 0 for x in dec)}/{len(dec)})')
            print('  extra Loss vs twin (Q-days) by day after onset:')
            for i, d in enumerate(DAYS):
                x = a[:, i] - t[:, i]
                print(f'    day {d:3d}: {x.mean():+.3f} +- {1.96 * x.std(ddof=1) / np.sqrt(len(x)):.3f}')
            for act in alist:
                r = p.map(curve, [(scen, s, act, None) for s in seeds])
                x = np.array([y[0] for y in r])[:, DAYS.index(50)] - a[:, DAYS.index(50)]
                print(f'  always {act:10s}: Loss at day 50 vs do-nothing {x.mean():+.3f} +- '
                      f'{1.96 * x.std(ddof=1) / np.sqrt(len(x)):.3f}, cost {np.mean([y[2] for y in r]):.1f}')
