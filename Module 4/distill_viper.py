#!/usr/bin/env python3
"""
Module 4: VIPER policy extraction (Bastani, Pu, Solar-Lezama, NeurIPS 2018) of the
recovery-action agent into one decision tree per failure type
(Module 4/module4_implementation_plan.md).

Oracle: the agent selected per log (ORACLES), played deterministically. At every
decision the agent labels the state: its action (argmax over the valid actions) and its
log-probabilities; the decision's weight is VIPER's l~(s) with Q = log pi (the paper's
choice for policy-gradient agents): max - min of the log-probabilities over the valid
actions (one valid action: 0).

Loop, per tree size K (rules per table) and weight cap:
  round 0   the agent on 24 rollout episodes (8 per shock), shared by all K and caps
  round r   resample all records so far with p ~ capped l~(s); fit one CART tree per
            shock cause (max_leaf_nodes = K, no minimum per leaf, as in the paper);
            roll out the trees on 24 new episodes, the agent labels every
            decision; score the trees on 24 evaluation episodes (seeds 1000-1007)
  then      the round with the best objective is scored on 48 evaluation episodes
            (seeds 1000-1015), the input of the size rule (select)
A tree's action that is masked at the moment is replaced by do_nothing and counted
(mask violation). SLA-risk alerts are not a disruption here: the simulation keeps them
(as in Modules 2-3), the agent answers them in every episode, and they get no table and
no metrics (their records are dropped when read). Seeds: rollouts 5000 + 8r + j, evaluation 1000+, benchmark 200+.

Run from the Module 4 folder (rims_path makes Modules 2-3/RIMS_DRL-main the working
directory; outputs in Module 4/artifacts/<log>/). Commands (RIMS_WORKERS, default
cpus - 1; every command except weights, capselect, select, fidelity and export plays
simulation episodes):
  python3 distill_viper.py round0    --log bpic2019        # + do-nothing / agent evaluation caches, weights
  python3 distill_viper.py weights   --log bpic2019        # weight distribution, long-tail verdict
  python3 distill_viper.py viper     --log bpic2019 --K 8 --cap none
  python3 distill_viper.py capselect --log bpic2019        # best cap of the K = 8 runs
  python3 distill_viper.py select    --log bpic2019 --cap p95
  python3 distill_viper.py export    --log bpic2019 --run K8_capp95     # DMN + BPMN, DMN == trees check
  python3 distill_viper.py fidelity  --log bpic2019 --run K8_capp95
  python3 distill_viper.py bench     --log bpic2019        # the DMN file on the 64 benchmark episodes per shock
  python3 distill_viper.py smoke     --log bpic2019        # Gate A: whole pipeline on a few episodes
"""
import argparse
import glob
import json
import os
import pickle
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

import rims_path  # noqa: F401  (Modules 2-3 on the path, working directory)
import dmn_tables as dt
from baselines_loan import ci, make_policy, objective
from loan_model.episode import run_episode
from loan_model.logs import paths

ART = rims_path.ART
RUNS = 'tmp_loan_training'
ORACLES = {
    'bpic2017': f'{RUNS}/loan_ppo_w1_s1_case_b0.5_seeds_100k/model_final.zip',
    'bpi2012': f'{RUNS}/bpi2012_loan_ppo_w1_s1_case_b0.5_protocol/best_model.zip',
    'bpic2019': f'{RUNS}/bpic2019_loan_ppo_w1_s2_case_b0.5_noprice_100k/best_model.zip',
}
ROLL_SEED, EVAL_SEED = 5000, 1000
PER_CELL, EVAL_ROUND, EVAL_FINAL, ROUNDS = 8, 8, 16, 10
MIN_RECORDS = 200
SIZES = (2, 4, 8, 12, 16, 24, 32)
CAPS = {'none': None, 'p99': 99, 'p95': 95, 'p90': 90}
LONG_TAIL = (0.01, 0.10)            # the top 1% of decisions carry > 10% of the weight


# ------------------------------------------------------------------------ trees
class TableTree:
    """The tree of one failure type: CART on the features `feats` (indices `idx` in the
    observation), or a constant action (too few records, one class)."""

    def __init__(self, ftype, feats, idx, clf=None, const=0):
        self.ftype, self.feats, self.idx, self.clf, self.const = ftype, list(feats), list(idx), clf, const

    def predict(self, obs):
        if self.clf is None:
            return self.const
        return int(self.clf.predict(np.asarray(obs, dtype=np.float32)[self.idx][None])[0])

    def predict_many(self, X):
        if self.clf is None:
            return np.full(len(X), self.const)
        return self.clf.predict(np.asarray(X, dtype=np.float32)[:, self.idx]).astype(int)

    @property
    def n_rules(self):
        return 1 if self.clf is None else int(self.clf.get_n_leaves())



def weights(df, actions):
    """VIPER's l~(s): max - min log-probability over the valid actions."""
    lp = df[[f'logp_{a}' for a in actions]].to_numpy(float)
    mk = df[[f'mask_{a}' for a in actions]].to_numpy(bool)
    lp = np.where(mk, lp, np.nan)
    return np.nanmax(lp, 1) - np.nanmin(lp, 1)


def cap_values(r0, cap, actions):
    """Per failure type, the percentile of the round-0 weights (None: no cap)."""
    if CAPS[cap] is None:
        return {}
    w = weights(r0, actions)
    return {ft: float(np.percentile(w[(r0['ftype'] == ft).to_numpy()], CAPS[cap]))
            for ft in r0['ftype'].unique()}


def fit_tables(df, K, caps, ftypes, names, actions, seed):
    """One TableTree per failure type on the VIPER-resampled records."""
    rng = np.random.default_rng(seed)
    dn = actions.index('do_nothing')
    w_all = weights(df, actions)
    trees = {}
    for ft in ftypes:
        sel = (df['ftype'] == ft).to_numpy()
        sub, w = df[sel], w_all[sel]
        n = len(sub)
        y = sub['agent'].to_numpy(int)
        if n < MIN_RECORDS or len(np.unique(y)) < 2:
            const = int(np.bincount(y).argmax()) if n else dn
            trees[ft] = TableTree(ft, [], [], const=const)
            continue
        if ft in caps:
            w = np.minimum(w, caps[ft])
        p = w / w.sum() if w.sum() > 0 else np.full(n, 1.0 / n)
        draw = rng.choice(n, size=n, replace=True, p=p)
        feats = [f for f in names if not f.startswith('scenario_') and sub[f'obs_{f}'].nunique() > 1]
        X = sub[[f'obs_{f}' for f in feats]].to_numpy(np.float32)[draw]
        clf = DecisionTreeClassifier(criterion='gini', max_leaf_nodes=K, random_state=0).fit(X, y[draw])
        trees[ft] = TableTree(ft, feats, [names.index(f) for f in feats], clf=clf)
    return trees


# ----------------------------------------------------------------- episode worker
_G = {}


def _init(log, oracle):
    import torch
    from sb3_contrib import MaskablePPO
    from loan_env import LoanEnv
    torch.set_num_threads(1)
    m, d, c = paths(log)
    env = LoanEnv(m, d, c, cycle=[tuple(x) for x in json.load(open(d))['training_cycle']['cells']][:1])
    _G.update(env=env, model=MaskablePPO.load(oracle, device='cpu'), torch=torch)


def _label(obs, mask):
    """The agent's log-probabilities over the actions (masked ones ~ -1e8)."""
    th = _G['torch']
    with th.no_grad():
        dist = _G['model'].policy.get_distribution(th.as_tensor(obs[None]), action_masks=mask[None])
        return dist.distribution.logits[0].numpy().astype(float)


def _episode(job):
    """One episode: kind 'do_nothing', 'agent' or 'tree' (job['trees']: pickled tables)."""
    env, cell, seed = _G['env'], tuple(job['cell']), job['seed']
    t0 = time.time()
    if job['kind'] == 'do_nothing':
        r = run_episode(env.sm, env.cfg, cell[0], cell[1], seed, env.cal,
                        policy=make_policy('do_nothing', env.cfg, env.cal, env.sm), duration_h=cell[2])
        r.update(seed=seed, policy='do_nothing', violations=0, wall_s=time.time() - t0)
        return r, None
    trees = pickle.loads(job['trees']) if job['kind'] == 'tree' else None
    if job['kind'] == 'dmn':
        if job['dmn'] not in _G.setdefault('dmn', {}):
            _G['dmn'][job['dmn']] = dt.DmnPolicy(job['dmn'], dt.Units.from_env(env))
        pol = _G['dmn'][job['dmn']]
    dn = env.actions.index('do_nothing')
    env.cycle, env.shock_cycle_index = [cell], 0
    obs, _ = env.reset(seed=seed)
    rec = {k: [] for k in ('ftype', 'obs', 'mask', 'logp', 'agent', 'act', 'violation')}
    viol, done = 0, False
    while not done:
        d = env._decision()
        ft = dt.ftype_of(env, d)
        mask = np.array(env.action_masks(), dtype=bool)
        logp = _label(obs, mask)
        agent = int(np.argmax(np.where(mask, logp, -np.inf)))
        v = False
        if ft == dt.ALERT:                 # not distilled: the agent answers SLA alerts
            act = agent
        elif job['kind'] == 'dmn':
            act = env.actions.index(pol.action(ft, obs))
            if not mask[act]:
                act, v = dn, True
                viol += 1
        elif trees is None:
            act = agent
            if job.get('check'):
                a, _ = _G['model'].predict(obs, action_masks=mask, deterministic=True)
                assert int(a) == agent, (int(a), agent)
        else:
            act = trees[ft].predict(obs)
            if not mask[act]:
                act, v = dn, True
                viol += 1
        if job.get('keep', True):
            for k, x in (('ftype', ft), ('obs', obs.copy()), ('mask', mask), ('logp', logp), ('agent', agent),
                         ('act', act), ('violation', v)):
                rec[k].append(x)
        obs, _, done, _, _ = env.step(act)
    r = env.ep.result()
    r.update(seed=seed, policy=job['kind'], violations=viol, wall_s=time.time() - t0)
    return r, (rec if job.get('keep', True) else None)


def frame(results, jobs, names, actions, rnd):
    """Records of the kept episodes as one DataFrame (one row per decision)."""
    parts = []
    for (r, rec), job in zip(results, jobs):
        if not rec or not rec['agent']:
            continue
        n = len(rec['agent'])
        df = pd.DataFrame(np.array(rec['obs'], dtype=np.float32), columns=[f'obs_{f}' for f in names])
        df[[f'mask_{a}' for a in actions]] = np.array(rec['mask'], dtype=bool)
        df[[f'logp_{a}' for a in actions]] = np.array(rec['logp'], dtype=float)
        df['ftype'], df['agent'], df['act'], df['violation'] = rec['ftype'], rec['agent'], rec['act'], rec['violation']
        df['round'], df['scenario'], df['seed'], df['step'] = rnd, r['scenario'], job['seed'], np.arange(n)
        parts.append(df)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


# ------------------------------------------------------------------- the driver
class Distiller:
    def __init__(self, log, root=None, workers=None, per_cell=PER_CELL, eval_round=EVAL_ROUND,
                 eval_final=EVAL_FINAL, rounds=ROUNDS):
        from loan_env import LoanEnv
        self.log = log
        self.root = root or os.path.join(ART, log)
        os.makedirs(self.root, exist_ok=True)
        m, d, c = paths(log)
        self.cfg, self.cal = json.load(open(d)), json.load(open(c))
        self.cells = [tuple(x) for x in self.cfg['training_cycle']['cells']]
        self.env = LoanEnv(m, d, c, cycle=self.cells)
        self.names, self.actions = list(self.env.obs_names), list(self.env.actions)
        self.ftypes = [self.cfg['scenarios'][c[0]]['failure_type'] for c in self.cells]   # no SLA-alert table
        self.norm = self.cal['loss_base_by_scenario']
        self.workers = int(os.environ.get('RIMS_WORKERS', max(1, (os.cpu_count() or 2) - 1)))
        if workers:
            self.workers = workers
        self.per_cell, self.eval_round, self.eval_final, self.rounds = per_cell, eval_round, eval_final, rounds
        self.pool = None

    # -- infrastructure
    def run(self, jobs):
        if self.pool is None:
            self.pool = Pool(self.workers, initializer=_init, initargs=(self.log, ORACLES[self.log]))
        order = sorted(range(len(jobs)), key=lambda i: jobs[i]['kind'] == 'do_nothing')
        out = self.pool.map(_episode, [jobs[i] for i in order], chunksize=1)
        res = [None] * len(jobs)
        for i, o in zip(order, out):
            res[i] = o
        return res

    def close(self):
        if self.pool is not None:
            self.pool.close()
            self.pool.join()
            self.pool = None

    def jobs(self, kind, seeds, trees=None, keep=True, check=False, dmn=None):
        blob = pickle.dumps(trees) if trees is not None else None
        return [dict(kind=kind, cell=c, seed=s, trees=blob, keep=keep, check=check, dmn=dmn)
                for c in self.cells for s in seeds]

    def path(self, *p):
        return os.path.join(self.root, *p)

    def read(self, path):
        """Decision records of the distilled failure types (SLA-alert decisions dropped)."""
        df = pd.read_parquet(path)
        return df[df['ftype'].isin(self.ftypes)].reset_index(drop=True)

    def eval_seeds(self, n):
        return range(EVAL_SEED, EVAL_SEED + n)

    def roll_seeds(self, r):
        return range(ROLL_SEED + 8 * r, ROLL_SEED + 8 * r + self.per_cell)

    @staticmethod
    def dump(obj, path):
        json.dump(obj, open(path, 'w'), indent=1, default=lambda x: x.item() if hasattr(x, 'item') else str(x))

    def do_nothing(self):
        """Do-nothing results on the 48 evaluation episodes (cached)."""
        p = self.path('eval_do_nothing.json')
        if not os.path.exists(p):
            R = [r for r, _ in self.run(self.jobs('do_nothing', self.eval_seeds(self.eval_final)))]
            self.dump(R, p)
        return {(r['scenario'], r['seed']): r for r in json.load(open(p))}

    def scored(self, R):
        """Objective per episode against the do-nothing cache."""
        dn = self.do_nothing()
        for r in R:
            r['objective'] = objective(r, self.norm, dn[(r['scenario'], r['seed'])])
        return R

    # -- round 0, caches, weights
    def round0(self):
        os.makedirs(self.path('round0'), exist_ok=True)
        p = self.path('round0', 'records_r00.parquet')
        if not os.path.exists(p):
            jobs = self.jobs('agent', self.roll_seeds(0), check=True)
            res = self.run(jobs)
            frame(res, jobs, self.names, self.actions, 0).to_parquet(p)
            self.dump([r for r, _ in res], self.path('round0', 'results_r00.json'))
        self.do_nothing()
        pa = self.path('eval_agent.json')
        if not os.path.exists(pa):
            jobs = self.jobs('agent', self.eval_seeds(self.eval_final))
            res = self.run(jobs)
            frame(res, jobs, self.names, self.actions, -1).to_parquet(self.path('eval_agent_records.parquet'))
            self.dump(self.scored([r for r, _ in res]), pa)
        return self.weight_report()

    def weight_report(self):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        r0 = self.read(self.path('round0', 'records_r00.parquet'))
        w = weights(r0, self.actions)
        rep = {}
        fts = [f for f in self.ftypes if (r0['ftype'] == f).any()]
        # only tables that get a tree are judged (fewer records: a single-rule table)
        judged = [f for f in fts if (r0['ftype'] == f).sum() >= MIN_RECORDS]
        fig, axes = plt.subplots(1, len(fts), figsize=(4 * len(fts), 3), squeeze=False)
        for ax, ft in zip(axes[0], fts):
            x = np.sort(w[(r0['ftype'] == ft).to_numpy()])[::-1]
            k = max(1, int(round(LONG_TAIL[0] * len(x))))
            top = float(x[:k].sum() / x.sum()) if x.sum() > 0 else 0.0
            rep[ft] = {'decisions': int(len(x)), 'zero_weight_share': float((x == 0).mean()),
                       **{f'p{q}': float(np.percentile(x, q)) for q in (50, 90, 95, 99)}, 'max': float(x.max()),
                       'top1pct_weight_share': top, 'judged': ft in judged,
                       'long_tail': ft in judged and top > LONG_TAIL[1]}
            pos = x[x > 0]
            if len(pos):
                ax.hist(pos, bins=np.logspace(np.log10(pos.min()), np.log10(pos.max() + 1e-9), 40))
                ax.set_xscale('log')
            ax.set_title(f'{ft}\n top 1% carry {top:.0%}', fontsize=9)
            ax.set_xlabel('l~(s) = max - min log pi (valid actions)', fontsize=8)
        fig.tight_layout()
        fig.savefig(self.path('weights_round0.png'), dpi=120)
        rep['_verdict'] = {'long_tail': any(v['long_tail'] for v in rep.values()),
                           'rule': f'top {LONG_TAIL[0]:.0%} of decisions carry > {LONG_TAIL[1]:.0%} of the weight '
                                   f'(tables with at least {MIN_RECORDS} round-0 decisions)'}
        self.dump(rep, self.path('weights_round0.json'))
        return rep

    # -- VIPER
    def run_dir(self, K, cap):
        return self.path(f'K{K}_cap{cap}')

    def viper(self, K, cap):
        d = self.run_dir(K, cap)
        os.makedirs(d, exist_ok=True)
        r0 = self.read(self.path('round0', 'records_r00.parquet'))
        caps = cap_values(r0, cap, self.actions)
        self.dump({'K': K, 'cap': cap, 'cap_values': caps, 'rounds': self.rounds, 'per_cell': self.per_cell,
                   'eval_round': self.eval_round, 'eval_final': self.eval_final}, os.path.join(d, 'config.json'))
        data = [r0]
        for r in range(1, self.rounds + 1):
            ev = os.path.join(d, f'eval_r{r:02d}.json')
            rec = os.path.join(d, f'records_r{r:02d}.parquet')
            if os.path.exists(ev):                     # resume
                data.append(self.read(rec))
                continue
            df = pd.concat(data, ignore_index=True)
            trees = fit_tables(df, K, caps, self.ftypes, self.names, self.actions, seed=r)
            pickle.dump(trees, open(os.path.join(d, f'trees_r{r:02d}.pkl'), 'wb'))
            roll = self.jobs('tree', self.roll_seeds(r), trees)
            score = self.jobs('tree', self.eval_seeds(self.eval_round), trees, keep=False)
            res = self.run(roll + score)
            new = frame(res[:len(roll)], roll, self.names, self.actions, r)
            new.to_parquet(rec)
            data.append(new)
            R = self.scored([x for x, _ in res[len(roll):]])
            self.dump({'round': r, 'objective': float(np.mean([x['objective'] for x in R])),
                       'rules': {ft: t.n_rules for ft, t in trees.items()},
                       'violations': int(sum(x['violations'] for x in R)),
                       'rollout_violation_rate': float(new['violation'].mean()) if len(new) else 0.0,
                       'episodes': R}, ev)
            print(f'{self.log} K={K} cap={cap} round {r}: objective {np.mean([x["objective"] for x in R]):.3f} '
                  f'({len(R)} evaluation episodes), rules {sum(t.n_rules for t in trees.values())}', flush=True)
        return self.final(K, cap)

    def final(self, K, cap):
        """Best round on the round scoring, then scored on all 48 evaluation episodes."""
        d = self.run_dir(K, cap)
        p = os.path.join(d, 'final_eval.json')
        if os.path.exists(p):
            return json.load(open(p))
        ev = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(d, 'eval_r*.json')))]
        best = min(ev, key=lambda e: (round(e['objective'], 6), sum(e['rules'].values())))
        trees = pickle.load(open(os.path.join(d, f'trees_r{best["round"]:02d}.pkl'), 'rb'))
        jobs = self.jobs('tree', self.eval_seeds(self.eval_final), trees)
        res = self.run(jobs)
        frame(res, jobs, self.names, self.actions, best['round']).to_parquet(os.path.join(d, 'final_records.parquet'))
        R = self.scored([x for x, _ in res])
        out = {'K': K, 'cap': cap, 'round': best['round'], 'rules': best['rules'],
               'objective': float(np.mean([x['objective'] for x in R])), 'episodes': R}
        self.dump(out, p)
        return out

    # -- selection
    def paired(self, R, ref):
        a = {(r['scenario'], r['seed']): r['objective'] for r in R}
        b = {(r['scenario'], r['seed']): r['objective'] for r in ref}
        keys = sorted(set(a) & set(b))
        return ci(np.array([a[k] - b[k] for k in keys]))

    def capselect(self, K=8):
        res = {}
        for cap in CAPS:
            p = os.path.join(self.run_dir(K, cap), 'final_eval.json')
            if os.path.exists(p):
                res[cap] = json.load(open(p))['objective']
        if not res:
            raise FileNotFoundError(f'no finished K={K} runs in {self.root}')
        out = {'K': K, 'objective_48': res, 'chosen': min(res, key=res.get)}
        self.dump(out, self.path('cap_choice.json'))
        return out

    def select(self, cap):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        agent = json.load(open(self.path('eval_agent.json')))
        rows = []
        for K in SIZES:
            p = os.path.join(self.run_dir(K, cap), 'final_eval.json')
            if not os.path.exists(p):
                continue
            fe = json.load(open(p))
            m, h = self.paired(fe['episodes'], agent)
            fr = self.read(os.path.join(self.run_dir(K, cap), 'final_records.parquet'))
            rows.append({'K': K, 'round': fe['round'], 'objective': fe['objective'], 'vs_agent': m, 'ci': h,
                         'rules': fe['rules'], 'total_rules': sum(fe['rules'].values()),
                         'weighted_agreement': agreement(fr, self.actions, weighted=True)['overall'],
                         'agreement': agreement(fr, self.actions, weighted=False)['overall']})
        if not rows:
            raise FileNotFoundError(f'no finished runs with cap {cap}')
        ok = [r for r in rows if r['vs_agent'] - r['ci'] <= 0]
        if ok:
            chosen, why = ok[0], 'smallest K not significantly worse than the agent (48 evaluation episodes)'
        else:
            chosen, why = rows[-1], 'no K reaches the agent: the K after which a larger K is no significant improvement'
            for cur, nxt in zip(rows, rows[1:]):
                fc = json.load(open(os.path.join(self.run_dir(cur['K'], cap), 'final_eval.json')))
                fn = json.load(open(os.path.join(self.run_dir(nxt['K'], cap), 'final_eval.json')))
                m, h = self.paired(fn['episodes'], fc['episodes'])
                if m + h >= 0:
                    chosen = cur
                    break
        agent_obj = float(np.mean([r['objective'] for r in agent]))
        out = {'cap': cap, 'agent_objective_48': agent_obj, 'curve': rows, 'chosen_K': chosen['K'], 'rule': why}
        self.dump(out, self.path('size_curve.json'))
        self.dump({'run': f'K{chosen["K"]}_cap{cap}', **chosen}, self.path('selected.json'))
        fig, ax = plt.subplots(figsize=(6, 3.5))
        ks = [r['K'] for r in rows]
        ax.errorbar(ks, [r['objective'] for r in rows], yerr=[r['ci'] for r in rows], marker='o', label='tree (48 ep.)')
        ax.axhline(agent_obj, ls='--', c='k', label='agent')
        ax.set_xlabel('rules per table (K)')
        ax.set_ylabel('objective (lower is better)')
        ax2 = ax.twinx()
        ax2.plot(ks, [r['weighted_agreement'] for r in rows], 's:', c='tab:green', label='weighted agreement')
        ax2.set_ylabel('weighted agreement')
        ax.legend(loc='upper right', fontsize=8)
        fig.tight_layout()
        fig.savefig(self.path('size_curve.png'), dpi=120)
        return out

    # -- export and fidelity
    def chosen_trees(self, run):
        fe = json.load(open(self.path(run, 'final_eval.json')))
        return pickle.load(open(self.path(run, f'trees_r{fe["round"]:02d}.pkl'), 'rb')), fe

    def export(self, run):
        units = dt.Units.from_env(self.env)
        trees, fe = self.chosen_trees(run)
        train = pd.concat([self.read(self.path('round0', 'records_r00.parquet'))]
                          + [self.read(self.path(run, f'records_r{r:02d}.parquet')) for r in range(1, fe['round'])],
                          ignore_index=True)
        w = weights(train, self.actions)
        tables = []
        allowed = {k: v for k, v in self.cfg['recovery']['allowed'].items() if not k.startswith('_')}
        for ft in self.ftypes:
            tt = trees[ft]
            rules = dt.tree_rules(tt, units)
            sel = (train['ftype'] == ft).to_numpy()
            X, y, ww = train[[f'obs_{f}' for f in self.names]].to_numpy(np.float32)[sel], train['agent'].to_numpy()[sel], w[sel]
            leaf = tt.clf.apply(X[:, tt.idx]) if tt.clf is not None else np.zeros(len(X), int)
            notes = []
            for r in rules:
                inl = np.isin(leaf, r['leaf'])
                a = self.actions.index(r['action'])
                agree = float(ww[inl][y[inl] == a].sum() / ww[inl].sum()) if ww[inl].sum() > 0 else float('nan')
                notes.append(f'{inl.mean():.1%} of decisions; agrees with the agent on {agree:.0%} (weighted)')
            acts = sorted({a for k, v in allowed.items() for a in v} if ft == dt.ALERT else allowed[ft],
                          key=self.actions.index)
            tables.append((ft, rules, dt.table_inputs(rules, units, tt), acts, notes))
        dmn = self.path(f'{self.log}_recovery.dmn')
        dt.write_dmn(dmn, self.log, tables, units)
        bpmn = self.path(f'{self.log}_recovery.bpmn')
        dt.write_bpmn(bpmn, self.log, self.cfg, os.path.basename(dmn))
        dt.check_bpmn(bpmn)
        # the delivered file decides like the trees on every held-out decision
        fr = self.read(self.path(run, 'final_records.parquet'))
        pol = dt.DmnPolicy(dmn, units)
        X = fr[[f'obs_{f}' for f in self.names]].to_numpy(np.float32)
        mism = sum(pol.action(ft, x) != self.actions[trees[ft].predict(x)] for ft, x in zip(fr['ftype'], X))
        out = {'run': run, 'dmn': dmn, 'bpmn': bpmn, 'rules': {t[0]: len(t[1]) for t in tables},
               'dmn_vs_trees_mismatches': int(mism), 'checked_decisions': int(len(fr))}
        self.dump(out, self.path('export.json'))
        if mism:
            raise AssertionError(f'DMN differs from the trees on {mism} of {len(fr)} decisions')
        return out

    def bench(self, dmn=None, seeds=64, seed0=200, out=None):
        """The delivered DMN file on the benchmark episodes (every shock x seeds 200-263),
        with do-nothing on the same episodes, in the format of baselines_loan.py."""
        dmn = os.path.abspath(dmn or self.path(f'{self.log}_recovery.dmn'))
        ss = range(seed0, seed0 + seeds)
        res = self.run(self.jobs('dmn', ss, keep=False, dmn=dmn) + self.jobs('do_nothing', ss))
        R = []
        for r, _ in res:
            r['policy'] = 'tree' if r['policy'] == 'dmn' else r['policy']
            R.append(r)
        out = out or self.path(f'bench_dmn_s{seed0}x{seeds}.json')
        self.dump(R, out)
        return {'file': out, 'episodes': len(R)}

    def fidelity(self, run):
        trees, fe = self.chosen_trees(run)
        fr = self.read(self.path(run, 'final_records.parquet'))
        ag = self.read(self.path('eval_agent_records.parquet'))
        X = ag[[f'obs_{f}' for f in self.names]].to_numpy(np.float32)
        ag = ag.copy()
        ag['act'] = [trees[ft].predict(x) for ft, x in zip(ag['ftype'], X)]
        ag['violation'] = [not m for m in ag[[f'mask_{a}' for a in self.actions]].to_numpy(bool)[np.arange(len(ag)), ag['act']]]
        out = {'run': run, 'round': fe['round'],
               'tree_distribution': {'weighted': agreement(fr, self.actions, True),
                                     'unweighted': agreement(fr, self.actions, False),
                                     'violation_rate': violation_rates(fr),
                                     'classification': classification(fr, self.actions)},
               'agent_distribution': {'weighted': agreement(ag, self.actions, True),
                                      'unweighted': agreement(ag, self.actions, False),
                                      'violation_rate': violation_rates(ag),
                                      'classification': classification(ag, self.actions)}}
        self.dump(out, self.path('fidelity.json'))
        return out


def agreement(df, actions, weighted):
    """Share of decisions where the tree's action (before a masked action is replaced)
    equals the agent's, per failure type and overall; weighted by l~(s)."""
    if not len(df):
        return {'overall': float('nan')}
    w = weights(df, actions) if weighted else np.ones(len(df))
    tree = df['act'].to_numpy()
    if 'violation' in df:              # a replaced action was a disagreement
        tree = np.where(df['violation'].to_numpy(bool), -1, tree)
    ok = (tree == df['agent'].to_numpy()).astype(float)
    out = {ft: float((ok * w)[(df['ftype'] == ft).to_numpy()].sum() / max(w[(df['ftype'] == ft).to_numpy()].sum(), 1e-12))
           for ft in df['ftype'].unique()}
    out['overall'] = float((ok * w).sum() / max(w.sum(), 1e-12))
    return out


def classification(df, actions):
    """The tree as a classifier of the agent's action, per failure type: accuracy, the
    majority-class baseline, Cohen's kappa, per-action precision / recall / F1, macro-F1
    and the confusion matrix (rows: agent, columns: tree; a masked tree action counts as
    the tree's choice)."""
    from sklearn.metrics import cohen_kappa_score, confusion_matrix, precision_recall_fscore_support
    out = {}
    for ft in df['ftype'].unique():
        sub = df[df['ftype'] == ft]
        y, p = sub['agent'].to_numpy(int), sub['act'].to_numpy(int)
        if 'violation' in sub:                 # the played action was do_nothing; the tree chose a masked one
            p = np.where(sub['violation'].to_numpy(bool), -1, p)
        labs = sorted(set(y) | set(p) - {-1})
        P, R, F, S = precision_recall_fscore_support(y, p, labels=labs, zero_division=0)
        out[ft] = {'decisions': int(len(y)), 'accuracy': float(np.mean(y == p)),
                   'majority_baseline': float(np.bincount(y).max() / len(y)),
                   'kappa': float(cohen_kappa_score(y, p)) if len(set(y) | set(p)) > 1 else float('nan'),
                   'macro_f1': float(F.mean()),
                   'per_action': {actions[l]: {'precision': float(a), 'recall': float(b), 'f1': float(c), 'support': int(d)}
                                  for l, a, b, c, d in zip(labs, P, R, F, S)},
                   'confusion': {'labels': [actions[l] for l in labs],
                                 'matrix': confusion_matrix(y, p, labels=labs).tolist()}}
    return out


def violation_rates(df):
    out = {ft: float(df.loc[df['ftype'] == ft, 'violation'].mean()) for ft in df['ftype'].unique()}
    out['overall'] = float(df['violation'].mean())
    return out


# ------------------------------------------------------------------------ smoke
def smoke(log):
    """Gate A: the whole pipeline on a few episodes (2 per shock), timing included."""
    D = Distiller(log, root=os.path.join(ART, log, 'smoke'), per_cell=2, eval_round=2, eval_final=2, rounds=2)
    t0 = time.time()
    try:
        rep = D.round0()
        t_r0 = time.time() - t0
        fe = D.viper(8, 'none')
        exp = D.export('K8_capnone')
        fid = D.fidelity('K8_capnone')
        # determinism: one tree episode twice
        trees, _ = D.chosen_trees('K8_capnone')
        job = D.jobs('tree', [ROLL_SEED], trees)[:1]
        a, b = D.run(job + job)
        same = (a[0]['loss'] == b[0]['loss'] and a[1]['act'] == b[1]['act'] and a[1]['agent'] == b[1]['agent'])
        # pairing: our do-nothing equals the stored benchmark's do-nothing (first cell, seed 200)
        from distill_report import BENCH
        ref = next(r for r in json.load(open(os.path.join(RUNS, BENCH[log]['baselines'][0])))
                   if r['policy'] == 'do_nothing' and r['seed'] == 200 and r['scenario'].startswith(D.cells[0][0]))
        (mine, _), = D.run(D.jobs('do_nothing', [200])[:1])
        pairing = {'benchmark_loss': ref['loss'], 'ours': mine['loss'], 'equal': bool(mine['loss'] == ref['loss'])}
        # the delivered DMN file plays exactly like the trees in the simulator
        (rd, _), (rt, _) = D.run(D.jobs('dmn', [200], keep=False, dmn=exp['dmn'])[:1] + D.jobs('tree', [200], trees, keep=False)[:1])
        dmn_play = {'dmn_loss': rd['loss'], 'tree_loss': rt['loss'], 'equal': bool(rd['loss'] == rt['loss'])}
    finally:
        D.close()
    by = {}
    files = [os.path.join(D.root, 'round0', 'results_r00.json'), D.path('eval_do_nothing.json'), D.path('eval_agent.json')]
    files += sorted(glob.glob(os.path.join(D.root, 'K8_capnone', 'eval_r*.json'))) + [D.path('K8_capnone', 'final_eval.json')]
    for f in files:
        x = json.load(open(f))
        for r in (x['episodes'] if isinstance(x, dict) else x):
            by.setdefault(r['policy'], []).append(r['wall_s'])
    out = {'round0_s': t_r0, 'total_s': time.time() - t0, 'workers': D.workers,
           'wall_s_per_episode': {k: float(np.mean(v)) for k, v in by.items()},
           'pairing': pairing, 'dmn_plays_like_trees': dmn_play, 'deterministic': bool(same), 'weights': rep['_verdict'],
           'final_objective': fe['objective'], 'export': exp,
           'fidelity_overall_weighted': fid['tree_distribution']['weighted']['overall']}
    D.dump(out, os.path.join(D.root, 'smoke.json'))
    print(json.dumps(out, indent=1, default=str))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=['round0', 'weights', 'viper', 'capselect', 'select', 'export', 'fidelity', 'bench',
                                    'smoke'])
    ap.add_argument('--log', required=True, choices=sorted(ORACLES))
    ap.add_argument('--K', type=int, default=8)
    ap.add_argument('--cap', default='none', choices=list(CAPS))
    ap.add_argument('--run', help='run folder, e.g. K8_capnone')
    args = ap.parse_args()
    if args.cmd == 'smoke':
        smoke(args.log)
        return
    D = Distiller(args.log)
    try:
        out = {'round0': D.round0, 'weights': D.weight_report, 'viper': lambda: D.viper(args.K, args.cap),
               'capselect': D.capselect, 'select': lambda: D.select(args.cap),
               'export': lambda: D.export(args.run), 'fidelity': lambda: D.fidelity(args.run),
               'bench': D.bench}[args.cmd]()
    finally:
        D.close()
    if isinstance(out, dict):
        print(json.dumps({k: v for k, v in out.items() if k != 'episodes'}, indent=1, default=str))


if __name__ == '__main__':
    # run through the importable module, so the pickled trees refer to distill_viper.TableTree
    import distill_viper
    distill_viper.main()
