"""Phase 5 check for the incident log: disruption harm as counts (off-track and open
ticket-days, sampled hourly over 50 days after onset), do-nothing vs zero-length twin.
Run from Modules 2-3/RIMS_DRL-main with RIMS_LOG=incident."""
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, '.')
from loan_model.episode import Episode  # noqa: E402
from loan_model.logs import paths  # noqa: E402
from loan_model.simulator import StageModel  # noqa: E402

M, D, C = paths()
cfg, cal = json.load(open(D)), json.load(open(C))


def run(a):
    sc, seed, dur = a
    sm = StageModel(M, pool=cal['pool'])
    ep = Episode(sm, cfg, sc, '2', seed, cal, policy=lambda s, d: 'do_nothing', duration_h=dur, horizon_days=50)
    off = op = 0.0
    for h in range(1, 50 * 24 + 1):
        t = ep.onset + h * 3600
        ep.sim.env.run(until=t)
        ep.tr.advance(t)
        off += ep.tr.off
        op += ep.tr.open
    return off / 24, op / 24, ep.tr.loss / 86400


if __name__ == '__main__':
    n = int(os.environ.get('N_SEEDS', 8))
    with Pool(4) as p:
        for sc in (sys.argv[1:] or ['D1_assignment_outage', 'D2_telephony_outage', 'D3_user_info_surge']):
            tw = p.map(run, [(sc, s, 0) for s in range(n)])
            dn = p.map(run, [(sc, s, None) for s in range(n)])
            ci = lambda x: f'{np.mean(x):+.3f} +- {1.96 * np.std(x, ddof=1) / np.sqrt(n):.3f}'
            print(f'{sc}: extra off-track ticket-days {ci([a[0] - b[0] for a, b in zip(dn, tw)])}; '
                  f'extra open ticket-days {ci([a[1] - b[1] for a, b in zip(dn, tw)])}; '
                  f'extra Loss (Q-days) {ci([a[2] - b[2] for a, b in zip(dn, tw)])}; '
                  f'twin: off-track {np.mean([b[0] for b in tw]):.0f}, open {np.mean([b[1] for b in tw]):.0f} ticket-days',
                  flush=True)
