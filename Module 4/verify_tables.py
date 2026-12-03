#!/usr/bin/env python3
"""
Module 4, verification of the delivered DMN tables (Module 4/module4_implementation_plan.md
§7; Bastani et al. §3: properties a tree allows to prove, a network does not). Every rule
is a box over the readable inputs; the domain is the range of each input.

  V1 completeness and uniqueness   no input matches no rule; no input matches two (Z3)
  V2 availability learned          no input with 0 free backup workers -> escalate, with 0
                                   retries left -> retry, or (alert table) an action the
                                   blocking failure does not allow (Z3)
  V3 urgency monotonicity          (a) escalate at some slack but not at a lower one;
                                   (b) do_nothing at some slack but acting at a higher one
                                   (Z3, two copies equal except slack)
  V4 robustness                    per evaluation decision: L-inf distance (scaled
                                   features, categories fixed) to the nearest rule with
                                   another action, the closed form of the paper's LP for
                                   boxes; and the slack-only change that flips it, in hours

A failed check is reported with its counterexample in readable units, and with how many
observed decisions fall in the rules involved.

  python3 verify_tables.py --log bpic2019        # the log's exported DMN + its records
  python3 verify_tables.py --selftest            # planted gap, overlap, violation, non-monotonicity
"""
import argparse
import json
import math
import os

import numpy as np
import rims_path  # noqa: F401  (Modules 2-3 on the path, working directory)
import z3

import dmn_tables as dt

ART = rims_path.ART
ESC = ('free_backup_workers', 'free_backup_workers_pct')
SLACK = 'slack_pct_of_deadline'
INF = math.inf


class Z:
    """Z3 encoding of one table: variables per input (suffix: a second copy)."""

    def __init__(self, table, units, causes, suffix=''):
        self.t, self.u, self.causes = table, units, list(causes)
        self.v, self.dom = {}, []
        for name, typ in table['inputs']:
            if typ == 'number':
                x = z3.Real(name + suffix)
                lo, hi = units.domain(name)
                self.dom += [x >= lo, x <= hi]
            elif typ == 'boolean':
                x = z3.Bool(name + suffix)
            else:
                x = z3.Int(name + suffix)
                self.dom += [x >= 0, x < len(self.cats(name))]
            self.v[name] = x

    def cats(self, name):
        return self.causes if name == 'cause' else self.u.categories(name)

    def cond(self, c, name):
        x = self.v[name]
        if c is None:
            return z3.BoolVal(True)
        if c[0] == 'num':
            parts = ([x > c[1]] if c[1] > -INF else []) + ([x <= c[2]] if c[2] < INF else [])
            return z3.And(*parts) if parts else z3.BoolVal(True)
        if c[0] == 'bool':
            return x == c[1]
        idx = [i for i, k in enumerate(self.cats(name)) if k in c[1]]
        if c[0] == 'cat':
            return z3.Or(*[x == i for i in idx]) if idx else z3.BoolVal(False)
        return z3.And(*[x != i for i in idx]) if idx else z3.BoolVal(True)

    def rule(self, j):
        conds, _ = self.t['rules'][j]
        return z3.And(*[self.cond(c, n) for c, (n, _) in zip(conds, self.t['inputs'])])

    def action_is(self, a):
        return z3.Or(*[self.rule(j) for j, (_, act) in enumerate(self.t['rules']) if act == a] or [z3.BoolVal(False)])

    def readable(self, m):
        out = {}
        for name, typ in self.t['inputs']:
            val = m.eval(self.v[name], model_completion=True)
            if typ == 'number':
                out[name] = float(val.as_fraction()) if hasattr(val, 'as_fraction') else float(str(val))
            elif typ == 'boolean':
                out[name] = z3.is_true(val)
            else:
                out[name] = self.cats(name)[val.as_long()]
        return out


def solve(*fs):
    s = z3.Solver()
    s.add(*fs)
    return s.model() if s.check() == z3.sat else None


def matched(table, values):
    return [j for j, (conds, _) in enumerate(table['rules'])
            if all(dt.matches(c, values.get(n)) for c, (n, _) in zip(conds, table['inputs']))]


def v1(table, units, causes):
    z = Z(table, units, causes)
    n = len(table['rules'])
    out = {}
    m = solve(*z.dom, z3.Not(z3.Or(*[z.rule(j) for j in range(n)])))
    out['complete'] = {'status': 'pass'} if m is None else {'status': 'fail', 'uncovered_input': z.readable(m)}
    overlaps = []
    for i in range(n):
        for j in range(i + 1, n):
            m = solve(*z.dom, z.rule(i), z.rule(j))
            if m is not None:
                overlaps.append({'rules': [i, j], 'input': z.readable(m)})
    out['unique'] = {'status': 'pass'} if not overlaps else {'status': 'fail', 'overlaps': overlaps[:10],
                                                             'n_overlaps': len(overlaps)}
    return out


def v2(table, units, ftype, allowed, causes):
    z = Z(table, units, causes)
    names = [n for n, _ in table['inputs']]
    out = {}
    for key, action, var in (('no_escalation_without_free_backup_worker', 'escalate', next((e for e in ESC if e in names), None)),
                             ('no_retry_without_retries_left', 'retry', 'retries_left' if 'retries_left' in names else None)):
        f = [*z.dom, z.action_is(action)] + ([z.v[var] == 0] if var else [])
        m = solve(*f)
        out[key] = {'status': 'pass'} if m is None else {
            'status': 'fail', 'input': z.readable(m), 'rules': matched(table, z.readable(m)),
            'note': '' if var else f'the table does not test the input, so the {action} rules apply at 0 too'}
    bad = []
    for j, (conds, a) in enumerate(table['rules']):
        if ftype != dt.ALERT:
            if a not in allowed[ftype]:
                bad.append({'rule': j, 'action': a, 'cause': ftype})
            continue
        for c in causes:
            if a in allowed[c]:
                continue
            f = [*z.dom, z.rule(j)] + ([z.v['cause'] == causes.index(c)] if 'cause' in names else [])
            if solve(*f) is not None:
                bad.append({'rule': j, 'action': a, 'cause': c})
    out['only_allowed_actions'] = {'status': 'pass'} if not bad else {'status': 'fail', 'cases': bad}
    return out


def v3(table, units, causes):
    names = [n for n, _ in table['inputs']]
    if SLACK not in names:
        return {'escalate_monotone': {'status': 'pass', 'note': 'slack not used'},
                'waiting_monotone': {'status': 'pass', 'note': 'slack not used'}}
    x, y = Z(table, units, causes), Z(table, units, causes, suffix="'")
    same = [x.v[n] == y.v[n] for n in names if n != SLACK]
    lower = y.v[SLACK] < x.v[SLACK]
    out = {}
    for key, f in (('escalate_monotone', z3.And(x.action_is('escalate'), z3.Not(y.action_is('escalate')))),
                   ('waiting_monotone', z3.And(y.action_is('do_nothing'), z3.Not(x.action_is('do_nothing'))))):
        m = solve(*x.dom, *y.dom, *same, lower, f)
        if m is None:
            out[key] = {'status': 'pass'}
        else:
            a, b = x.readable(m), y.readable(m)
            out[key] = {'status': 'fail', 'higher_slack': a, 'lower_slack_value': b[SLACK],
                        'rules': [matched(table, a)[0], matched(table, b)[0]]}
    return out


def v4(table, units, ftype, records, names_obs):
    """Robustness of the decisions in records (obs rows of this failure type)."""
    feat_of = {n: f for f, (n, *_) in units.numeric.items()}
    num = [(i, n) for i, (n, typ) in enumerate(table['inputs']) if typ == 'number']
    eps, flip_h = [], []
    for obs in records:
        vals = units.inputs_from_obs(obs)
        own = dt.evaluate(table, vals)
        o = dict(zip(names_obs, obs))
        best, best_s = INF, INF
        for conds, a in table['rules']:
            if a == own:
                continue
            if not all(dt.matches(c, vals.get(n)) for c, (n, typ) in zip(conds, table['inputs']) if typ != 'number'):
                continue
            dist, other_ok, ds = 0.0, True, 0.0
            for i, n in num:
                c = conds[i]
                if c is None:
                    continue
                f = feat_of[n]
                x = o[f]
                lo = units.scaled(f, c[1]) if c[1] > -INF else -INF
                hi = units.scaled(f, c[2]) if c[2] < INF else INF
                d = 0.0 if lo < x <= hi else min(abs(x - lo), abs(x - hi))
                dist = max(dist, d)
                if n == SLACK:
                    ds = 0.0 if lo < x <= hi else min(abs(vals[n] - c[1]), abs(vals[n] - c[2]))
                elif d > 0:
                    other_ok = False
            best = min(best, dist)
            if other_ok and SLACK in dict(table['inputs']):
                best_s = min(best_s, ds)
        eps.append(best)
        if best_s < INF and vals.get('stage') in units.deadlines_s:
            flip_h.append(best_s / 100 * units.deadlines_s[vals['stage']] / 3600)
    e = np.array(eps)
    fin = e[np.isfinite(e)]
    return {'decisions': len(e), 'never_flips_share': float(np.mean(~np.isfinite(e))) if len(e) else None,
            'eps_median': float(np.median(fin)) if len(fin) else None,
            'eps_p10': float(np.percentile(fin, 10)) if len(fin) else None,
            'share_eps_lt_0.05': float(np.mean(e < 0.05)) if len(e) else None,
            'slack_flip_hours_median': float(np.median(flip_h)) if flip_h else None,
            'slack_flip_hours_p10': float(np.percentile(flip_h, 10)) if flip_h else None,
            'slack_flip_decisions': len(flip_h)}


def in_practice(table, units, records, rules):
    """Observed decisions per rule of a counterexample."""
    counts = {j: 0 for j in rules}
    for obs in records:
        for j in matched(table, units.inputs_from_obs(obs)):
            if j in counts:
                counts[j] += 1
    return counts


def verify(tables, units, allowed, causes, records=None, names_obs=None):
    out = {}
    for ft, table in tables.items():
        r = {**v1(table, units, causes), **v2(table, units, ft, allowed, causes), **v3(table, units, causes)}
        rec = records.get(ft, []) if records else []
        for k, v in r.items():
            if v.get('status') == 'fail' and 'rules' in v and len(rec):
                v['observed_decisions_in_rules'] = in_practice(table, units, rec, v['rules'])
        if len(rec):
            r['robustness'] = v4(table, units, ft, rec, names_obs)
        out[ft] = r
    return out


def markdown(res):
    lines = ['| Table | ' + ' | '.join(k for k in next(iter(res.values())) if k != 'robustness') + ' | robustness ε median / p10 | '
             'slack change that flips (h, median) |', '']
    lines[1] = '|' + '---|' * (lines[0].count('|') - 1)
    for ft, r in res.items():
        cells = [r[k]['status'] for k in r if k != 'robustness']
        rob = r.get('robustness', {})
        f = lambda x: '–' if x is None else f'{x:.3f}'
        lines.append(f"| {ft} | " + ' | '.join(cells) + f" | {f(rob.get('eps_median'))} / {f(rob.get('eps_p10'))} | "
                     f"{f(rob.get('slack_flip_hours_median'))} |")
    for ft, r in res.items():
        for k, v in r.items():
            if isinstance(v, dict) and v.get('status') == 'fail':
                lines.append(f'\n**{ft}, {k}: counterexample** `{json.dumps({x: y for x, y in v.items() if x != "status"}, default=str)}`')
    return '\n'.join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--log')
    ap.add_argument('--dmn')
    ap.add_argument('--selftest', action='store_true')
    args = ap.parse_args()
    if args.selftest:
        return _selftest()
    import pandas as pd
    from distill_viper import Distiller
    D = Distiller(args.log)
    units = dt.Units.from_env(D.env)
    dmn = args.dmn or D.path(f'{args.log}_recovery.dmn')
    tables = dt.read_dmn(dmn)
    allowed = {k: v for k, v in D.cfg['recovery']['allowed'].items() if not k.startswith('_')}
    causes = [f for f in D.ftypes if f != dt.ALERT]
    sel = json.load(open(D.path('selected.json')))['run'] if os.path.exists(D.path('selected.json')) else None
    parts = [D.path('eval_agent_records.parquet')] + ([D.path(sel, 'final_records.parquet')] if sel else [])
    rec = pd.concat([pd.read_parquet(p) for p in parts if os.path.exists(p)], ignore_index=True)
    X = rec[[f'obs_{f}' for f in D.names]].to_numpy(np.float32)
    records = {ft: X[(rec['ftype'] == ft).to_numpy()] for ft in tables}
    res = verify(tables, units, allowed, causes, records, D.names)
    res['_source'] = {'dmn': dmn, 'records': parts, 'note': 'V4 on the 48 evaluation episodes (agent and tree decisions)'}
    json.dump(res, open(D.path('verification.json'), 'w'), indent=1, default=str)
    md = markdown({k: v for k, v in res.items() if not k.startswith('_')})
    open(D.path('verification.md'), 'w').write(md + '\n')
    print(md)


def _selftest():
    """Toy tables with a planted gap, overlap, unavailable action and non-monotone slack."""
    u = dt.Units(['esc_free', 'slack', 'retries_left'] + ['stage_a', 'stage_b'], ['a', 'b'], ['out', 'surge'], ['A', 'B'],
                 0.85, 4000, 86.0, 2, {'a': 86400.0, 'b': 2 * 86400.0}, {'out': 2, 'surge': 2},
                 {'out': ['do_nothing', 'substitute', 'escalate'], 'surge': ['do_nothing', 'retry', 'reassign', 'escalate']},
                 ['do_nothing', 'retry', 'reassign', 'substitute', 'escalate'])
    allowed, causes = u.allowed, ['out', 'surge']
    N = lambda lo, hi: ('num', lo, hi)
    good = {'inputs': [('free_backup_workers', 'number'), (SLACK, 'number')], 'allowed': allowed['out'],
            'rules': [([N(-INF, 0.5), N(-INF, 20)], 'substitute'), ([N(0.5, INF), N(-INF, 20)], 'escalate'),
                      ([None, N(20, INF)], 'do_nothing')]}
    bad = {'inputs': [('free_backup_workers', 'number'), (SLACK, 'number')], 'allowed': allowed['out'],
           'rules': [([None, N(-INF, 10)], 'escalate'),                 # escalates with 0 free workers
                     ([None, N(5, 30)], 'do_nothing'),                  # overlaps the first; waits at low slack
                     ([None, N(40, INF)], 'substitute'),                # 30..40 uncovered
                     ([None, N(30, 40)], 'retry')]}                     # retry not allowed in an outage; covers the gap
    gap = {'inputs': [(SLACK, 'number')], 'allowed': allowed['out'],
           'rules': [([N(-INF, 10)], 'escalate'), ([N(20, INF)], 'do_nothing')]}
    res = verify({'out': good}, u, allowed, causes)['out']
    assert all(v['status'] == 'pass' for v in res.values()), res
    rb = verify({'out': bad}, u, allowed, causes)['out']
    assert rb['unique']['status'] == 'fail'
    assert rb['no_escalation_without_free_backup_worker']['status'] == 'fail'
    assert rb['only_allowed_actions']['status'] == 'fail'
    assert rb['waiting_monotone']['status'] == 'fail'
    rg = verify({'out': gap}, u, allowed, causes)['out']
    assert rg['complete']['status'] == 'fail'
    # robustness: a decision at 0 free workers, slack 15% (do_nothing in `good`? no: substitute below 20%)
    obs = np.array([0.0, 0.15, 1.0, 1.0, 0.0], dtype=np.float32)
    rob = v4(good, u, 'out', [obs], u.obs_names)
    assert abs(rob['eps_median'] - 0.05) < 1e-6, rob                    # slack 15% -> 20%: 0.05 scaled
    assert abs(rob['slack_flip_hours_median'] - 0.05 * 24) < 1e-6, rob   # 5% of a 1-day deadline
    print('V1-V4 selftest passed: planted gap, overlap, escalation without a free worker, retry in an outage, '
          'waiting at lower slack found; robustness distances correct')


if __name__ == '__main__':
    main()
