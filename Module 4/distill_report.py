#!/usr/bin/env python3
"""
Module 4: the distilled DMN tables on the 64-episode benchmark against the oracle agent,
the rule and the strongest baseline per shock (paired differences, 95% intervals), with
the table sizes, fidelity and verification results, as markdown for training_results.md.

  python3 distill_viper.py bench --log bpic2019      # -> artifacts/bpic2019/bench_dmn_s200x64.json
  python3 distill_report.py --log bpic2019
"""
import argparse
import json
import os

import numpy as np

import rims_path  # noqa: F401  (Modules 2-3 on the path, working directory)
from baselines_loan import ci, objective
from loan_model.logs import paths

RUNS = 'tmp_loan_training'
ART = rims_path.ART
BASELINES = ('always_retry', 'always_reassign', 'always_substitute', 'always_escalate', 'greedy', 'rule')
# existing 64-episode benchmark files (seeds 200-263) and the oracle's policy name in them
BENCH = {
    'bpic2017': {'baselines': ['bpic2017_bench_s200x64.json'], 'oracle': ('bpic2017_bench_seeds12_s200x64.json', 'seed1')},
    'bpi2012': {'baselines': ['bpi2012_bench_lr1e4_s200x64.json', 'bpi2012_bench_alwaysx_s200x64.json'],
                'oracle': ('bpi2012_bench_seeds12_s200x64.json', 'seed1')},
    'bpic2019': {'baselines': ['bpic2019_bench_baselines_s200x64.json'],
                 'oracle': ('bpic2019_bench_seeds12_s200x64.json', 'seed2')},
}


def load(log, dmn_json, name):
    norm = json.load(open(paths(log)[2]))['loss_base_by_scenario']
    files = BENCH[log]['baselines'] + [BENCH[log]['oracle'][0], dmn_json]
    ep, dn_loss = {}, {}
    for f in files:
        R = json.load(open(f if os.path.isabs(f) or os.path.exists(f) else os.path.join(RUNS, f)))
        dn = {(r['scenario'], r['seed']): r for r in R if r['policy'] == 'do_nothing'}
        for k, r in dn.items():                      # every file must be the same world
            if k in dn_loss and dn_loss[k] != r['loss']:
                raise ValueError(f'do-nothing differs between benchmark files at {k}')
            dn_loss[k] = r['loss']
        for r in R:
            p = r['policy']
            if p == BENCH[log]['oracle'][1] and f == BENCH[log]['oracle'][0]:
                p = 'agent'
            elif f == dmn_json and p == name:
                p = 'tree'
            elif p not in BASELINES:
                continue
            k = (r['scenario'], r['seed'])
            ep.setdefault(p, {})[k] = {'objective': objective(r, norm, dn[k]), 'violations': r.get('violations', 0),
                                       'decisions': r['decisions']}
    return ep


def cells_of(ep):
    return sorted({k[0] for k in ep['tree']})


def summary(ep):
    out = {}
    for c in cells_of(ep) + ['Overall']:
        keys = sorted(k for k in ep['tree'] if c == 'Overall' or k[0] == c)
        mean = {p: float(np.mean([ep[p][k]['objective'] for k in keys])) for p in ep if all(k in ep[p] for k in keys)}
        strongest = min((p for p in BASELINES if p in mean), key=mean.get)
        diff = lambda p: ci(np.array([ep['tree'][k]['objective'] - ep[p][k]['objective'] for k in keys]))
        out[c] = {'tree': mean['tree'], 'agent': mean['agent'], 'rule': mean['rule'], 'strongest': strongest,
                  'strongest_objective': mean[strongest], 'vs_agent': diff('agent'), 'vs_rule': diff('rule'),
                  'vs_strongest': diff(strongest),
                  'violations_per_episode': float(np.mean([ep['tree'][k]['violations'] for k in keys])),
                  'episodes': len(keys)}
    return out


def markdown(log, s):
    f = lambda d: (f'**{d[0]:+.3f} ± {d[1]:.3f}**' if abs(d[0]) > d[1] else f'{d[0]:+.3f} ± {d[1]:.3f}')
    lines = [f'DMN tables of {log} on the benchmark (64 episodes per shock, seeds 200–263); difference tree − comparator '
             'with 95% interval, negative = tree better, bold = significant.', '',
             '| Shock | Tree | Agent | vs agent | Rule | vs rule | Strongest baseline | vs strongest | Mask violations per episode |',
             '|---|---|---|---|---|---|---|---|---|']
    for c, v in s.items():
        lines.append(f"| {c.split(':')[0]} | {v['tree']:.3f} | {v['agent']:.3f} | {f(v['vs_agent'])} | {v['rule']:.3f} | "
                     f"{f(v['vs_rule'])} | {v['strongest']} {v['strongest_objective']:.3f} | {f(v['vs_strongest'])} | "
                     f"{v['violations_per_episode']:.2f} |")
    root = os.path.join(ART, log)
    for name, title in (('export.json', 'Rules per table'), ('fidelity.json', 'Fidelity'),
                        ('verification.json', 'Verification')):
        p = os.path.join(root, name)
        if os.path.exists(p):
            x = json.load(open(p))
            if name == 'export.json':
                lines += ['', f"{title}: " + ', '.join(f'{k} {v}' for k, v in x['rules'].items())]
            elif name == 'fidelity.json':
                t, a = x['tree_distribution'], x['agent_distribution']
                lines += ['', f"{title} (weighted agreement with the agent): on the tree's own decisions "
                              f"{t['weighted']['overall']:.1%}, on the agent's {a['weighted']['overall']:.1%}; "
                              f"mask violations {t['violation_rate']['overall']:.2%}"]
            else:
                lines += ['', f'{title}: ' + '; '.join(f"{ft}: " + ', '.join(f'{k} {v["status"]}' for k, v in r.items()
                                                                           if isinstance(v, dict) and 'status' in v)
                                                       for ft, r in x.items() if isinstance(r, dict))]
    return '\n'.join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--log', required=True, choices=sorted(BENCH))
    ap.add_argument('--dmn-json', help='default: artifacts/<log>/bench_dmn_s200x64.json')
    ap.add_argument('--name', default='tree', help='policy name of the DMN tables in --dmn-json')
    args = ap.parse_args()
    s = summary(load(args.log, args.dmn_json or os.path.join(ART, args.log, 'bench_dmn_s200x64.json'), args.name))
    json.dump({k: v for k, v in s.items()}, open(os.path.join(ART, args.log, 'benchmark.json'), 'w'), indent=1)
    md = markdown(args.log, s)
    open(os.path.join(ART, args.log, 'benchmark.md'), 'w').write(md + '\n')
    print(md)


if __name__ == '__main__':
    main()
