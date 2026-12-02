"""
Phase 7: gymnasium environment for the recovery-action agent on the stage-model
simulator (MaskablePPO compatible: action_masks()).

One episode = one disruption (loan_model.episode.Episode): warm-up, onset, fixed
horizon. Every step answers one decision -- a case blocked by the disruption, routed
into the documents loop during a surge, or an SLA-risk alert -- with a recovery action;
the simulation then runs on until the next decision or the horizon.

Loss = integral of (1 - Q) dt, with no threshold: every off-track moment of every case
counts (metrics.QTracker). Normal operation accrues Loss too (Q ~ 0.90), so the
disruption is measured by what it adds: Loss_base[e] is the mean extra Loss of a
do-nothing episode over its undisrupted twin, Loss_normal[e] the twin's mean Loss, N[e]
the decisions per episode, averaged over the scenario's cells of the training cycle
(calibrate_loan_resilience.py, Phase 8). Episode objective (evaluation, benchmark):
    objective = w * (Loss - Loss_normal[e]) / Loss_base[e]  +  sum(kappa) / N[e]
about 1 for do-nothing, 0 if the disruption did no harm at no cost. With the do-nothing
twin (below) the episode's own do-nothing Loss replaces the calibrated mean:
    objective = w * (1 + (Loss - Loss_twin) / Loss_base[e])  +  sum(kappa) / N[e]
the same in expectation, without the episode-to-episode spread of normal operation
(sd ~ Loss_base); exactly 1 for a do-nothing policy.

Do-nothing twin (twin=True, per-case reward): at the end of every episode the same
episode is replayed (same seed; the simulator's random streams are per source and per
case, so the replay is the same world) with every decision answered do_nothing, and
the reward counts only the difference: a case's own share minus its share in the twin
over the same interval, the process Loss minus the twin's. Lateness that happens
anyway (normal operation, ~180 cases late at any moment, or the disruption left
alone) cancels case by case; what is left is what the actions changed. The twin does
not depend on the agent's actions, so subtracting it does not change the best policy.
Each episode is simulated twice.

Shadow price of the backup workers (shadow=True, per-case reward): the per-case reward
cannot see that an escalation keeps a scarce backup worker from the next case. Every
escalation is charged (1 - beta) * price[cause], the value of one escalation's worker
time to the rest of the process, measured from the process under the current policy
(measure_shadow_price.py; calibration 'escalation_shadow_price'). The same for every
escalation of a team -- it never looks at the case's own urgency -- so the agent still
has to learn when an escalation is worth it. (1 - beta): the case's own benefit enters
the reward at that weight, so both sides of the comparison are in the same units.
Reward only: the objective holds the real cost already, in the Loss.

Global reward (reward='global', the first setup): between two decisions
    r = -( w * dLoss / Loss_base[e]  +  kappa[a] * c_p[e] ),  c_p = 1 / N[e]
dLoss is the Loss accrued since the previous decision (the Loss after the last
decision, up to the horizon, goes into the last step).

Per-case reward (reward='case'): the decisions of one case form their own chain, and
each decision is charged its case's share of the Loss (metrics.QTracker.case_loss)
from this decision to the case's next decision (or the horizon), so the credit no
longer has to travel through hundreds of other cases' decisions:
    r_i = -N[e] * ( w * [(1-beta) dL_case,i + beta S_i] / Loss_base[e]  +  kappa[a] c_p )
          = -( w N[e] [(1-beta) dL_case,i + beta S_i] / Loss_base[e]  +  kappa[a] )
The beta part S_i is a share of the process-wide Loss, for the effect on other cases:
in D3 the cases with a decision carry only ~5% of the Loss, which comes 3-6 weeks
later on cases queued behind the extra document loops. Windowed sharing: the Loss
accrued at time s is split equally among the decisions made in [s - window_h, s]
(window_h None: since the onset), so S_i is bounded by the Loss of its own window and
shared with every decision taken alongside it. (The first version, the process-wide
Loss between a decision and the next, gave the last decision of an episode all the
Loss still to come, on one random case, and made training collapse: run
loan_ppo_w1_s0_case_b0.2.) Both parts are only known later: step() returns the cost,
and at the episode end info['case_trace'] carries, per step, the case id and the
delayed part; loan_ppo.CaseMaskablePPO assembles the chains. The factor N[e] puts rewards in per-decision units (an action costs kappa);
it is a positive constant per scenario, so it does not change the best policy.
The episode objective (evaluation, benchmark) is the same in both modes.

Scenario selection per reset: a fixed `cycle` of (scenario, level, duration_h) cells
(duration_h None: drawn from the level), stepped through in order like the shock
cycle of gym_env; `shock_cycle_index` is reset by EvalPolicyCallback so evaluation
episode j always gets the same cell.
"""
import json

import numpy as np
from gymnasium import Env, spaces

from loan_model.disruptions import cycle_key, scenario_key
from loan_model.episode import Episode, HORIZON_DAYS, WARMUP_DAYS
from loan_model.simulator import StageModel

DAY = 86400.0
EMPTY_RETRIES = 10      # resets with no decision in the whole episode are redrawn


class LoanEnv(Env):
    metadata = {'render_modes': []}

    def __init__(self, stage_model, disruptions, calibration, cycle, w=1.0, norm=None,
                 reward='global', beta=0.0, window_h=None, twin=True, shadow=True, warmup_days=None,
                 horizon_days=None):
        """stage_model / disruptions / calibration: paths or dicts. The calibration's
        "pool" (constrained worker pool) is applied to the stage model. `norm` maps
        cycle_key(scenario, level) to {'loss_base': seconds, 'n_decisions': N}; default:
        the calibration's loss_base_by_scenario."""
        super().__init__()
        load = lambda x: json.load(open(x)) if isinstance(x, str) else x
        self.cal = load(calibration)
        self.cfg = load(disruptions)
        base = load(stage_model)
        self.sm = StageModel(base, pool=self.cal.get('pool'))
        self.cycle = [tuple(c) for c in cycle]
        self.w = w
        if reward not in ('global', 'case'):
            raise ValueError(f'reward must be global or case, not {reward!r}')
        self.reward, self.beta = reward, beta
        self.window_s = window_h * 3600 if window_h else None
        self.twin = twin and reward == 'case'
        self.shadow = (self.cal.get('escalation_shadow_price', {}) if shadow and reward == 'case' else {})
        self.norm = norm if norm is not None else self.cal.get('loss_base_by_scenario', {})
        missing = [self._key(c) for c in self.cycle if self._key(c) not in self.norm]
        if missing:
            raise ValueError(f'no Loss_base / N for {missing}: run calibrate_loan_resilience.py (Phase 8) '
                             'or pass norm=')
        self.warmup_days, self.horizon_days = warmup_days, horizon_days
        rc = self.cfg['recovery']
        self.actions = list(rc['actions'])
        self.kappa = rc['kappa']
        self.max_retries = rc['retry'].get('max_per_case') or 1
        self.causes = sorted({s['failure_type'] for s in self.cfg['scenarios'].values()})
        self.alert_type = self.cfg.get('sla_alert', {}).get('failure_type', 'sla_risk')
        self.stages = [s for s in self.sm.m['stages'] if s not in self.sm.end_stages]
        self.scenarios = list(self.cfg['scenarios'])
        self.deadline = self.cal['deadlines_s']
        self.normal_daily_arrivals = (sum(self.sm.m['arrivals']['rates_per_hour_of_week']) / 7
                                      * self.sm.m['arrivals'].get('scale', 1.0))
        # observation scales per log (disruption config "observation"); defaults = the
        # loan logs' values, so their observations are unchanged
        self.open_scale = self.cfg.get('observation', {}).get('open_cases_scale', 4000)
        # Q feature: (Q - centre) / 0.15; BPI 2013 runs at Q ~0.78 and would clip at -1
        self.q_center = self.cfg.get('observation', {}).get('q_center', 0.85)
        pt = self.sm.m.get('payment_terms')
        self.due_grace = pt['grace_s'] if pt else 0.0
        self.action_space = spaces.Discrete(len(self.actions))
        self.obs_names = self._obs_names()
        self.observation_space = spaces.Box(-1.0, 1.0, shape=(len(self.obs_names),), dtype=np.float32)
        self.shock_cycle_index = 0
        self.ep = None
        self.last_episode_info = {}
        self.empty_episodes = 0

    @staticmethod
    def _key(cell):
        return cycle_key(cell[0], cell[1])

    # ------------------------------------------------------------------ episode
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        cell = self.cycle[self.shock_cycle_index % len(self.cycle)]
        self.shock_cycle_index += 1
        scenario, level, duration_h = cell
        base_seed = seed if seed is not None else int(self.np_random.integers(2**31 - 1))
        for k in range(EMPTY_RETRIES):
            ep = Episode(self.sm, self.cfg, scenario, level, base_seed + 1_000_003 * k, self.cal,
                         duration_h=duration_h, warmup_days=self.warmup_days, horizon_days=self.horizon_days)
            if ep.run_to_decision():
                self._seed = base_seed + 1_000_003 * k
                break
            self.empty_episodes += 1
        else:
            raise RuntimeError(f'no decision in {EMPTY_RETRIES} episodes of {scenario_key(*cell)}')
        self.ep, self.cell = ep, cell
        n = self.norm[self._key(cell)]
        self.loss_base = n['loss_base']
        self.loss_normal = n['loss_normal']
        self.c_p = 1.0 / n['n_decisions']
        self._loss_mark = 0.0
        self.cost = 0.0
        self.steps = 0
        self.scale = n['n_decisions'] if self.reward == 'case' else 1.0
        self._trace = []          # per step: (case id, its Loss share at the decision)
        self._dec_t = []          # per step: decision time
        self._loss_at = {}        # time -> process Loss, at decisions and window ends
        return self._obs(), {}

    def _mark_loss(self, t):
        """Record the process Loss at t (end of a decision's window)."""
        yield self.ep.sim.env.timeout(t - self.ep.now)
        self.ep.tr.advance(t)
        self._loss_at[t] = self.ep.tr.loss

    def _decision(self):
        return self.ep.sim.pending[0]

    def action_masks(self):
        allowed = set(self.ep.sim.allowed_actions(self._decision()))
        return [a in allowed for a in self.actions]

    def step(self, action):
        ep = self.ep
        d = ep.sim.pending.popleft()
        name = self.actions[int(action)]
        if self.reward == 'case':
            ep.tr.advance(ep.now)
            self._trace.append((d.cid, ep.tr.case_loss(d.cid)))
            self._dec_t.append(ep.now)
            self._loss_at[ep.now] = ep.tr.loss
            if self.window_s and ep.now + self.window_s < ep.end:
                ep.sim.env.process(self._mark_loss(ep.now + self.window_s))
        if name not in ep.sim.allowed_actions(d):
            raise ValueError(f'action {name!r} is masked for {d}')
        d.event.succeed(name)
        # let the case act on it now, so e.g. an escalation holds its worker before the
        # mask of a decision pending at the same instant is computed
        ep.sim.env.run(until=d.event)
        self.steps += 1
        self.cost += self.kappa[name] * self.c_p
        pending = ep.run_to_decision()
        d_loss = ep.tr.loss - self._loss_mark
        self._loss_mark = ep.tr.loss
        wg = 0.0 if self.reward == 'case' else 1.0      # case: the Loss parts come in case_trace
        r = -self.scale * (self.w * wg * d_loss / self.loss_base + self.kappa[name] * self.c_p)
        if name == 'escalate' and self.shadow:
            r -= self.w * (1 - self.beta) * self.shadow.get(d.cause or d.failure_type, 0.0)
        info = {}
        if not pending:
            res = ep.result()
            if self.twin:
                self._tw = self._run_twin()
                loss_ratio = 1.0 + (res['loss'] - self._tw['loss'][ep.end]) / self.loss_base
            else:
                loss_ratio = (res['loss'] - self.loss_normal) / self.loss_base
            self.last_episode_info = {
                'objective': self.w * loss_ratio + self.cost,
                'loss_ratio': loss_ratio, 'cost_ratio': self.cost,
                'loss_q_days': res['loss_q_days'], 'time_to_recover_d': res['time_to_recover_d'],
                'recovered': float(res['recovered']), 'min_rolling_q': res['min_rolling_q'],
                'delay_expiries': res['delay_expiries'], 'decisions': res['decisions'],
                'cases_hit': res['cases_hit'], 'duration_h': res['duration_h'],
                **{f'n_{a}': res['actions'].get(a, 0) for a in self.actions},
            }
            info['resilience'] = {'shock': res['scenario'], **self.last_episode_info}
            if self.reward == 'case':
                info['case_trace'] = self._case_trace()
            obs = np.zeros(self.observation_space.shape, dtype=np.float32)
        else:
            obs = self._obs()
        return obs, float(r), not pending, False, info

    def _run_twin(self):
        """Replay the episode with every decision answered do_nothing, through the same
        controller path as step(); returns the twin's tracker and G and the Loss at
        every time the reward reads (decision times, window ends, the horizon)."""
        scenario, level, duration_h = self.cell
        ep = Episode(self.sm, self.cfg, scenario, level, self._seed, self.cal, duration_h=duration_h,
                     warmup_days=self.warmup_days, horizon_days=self.horizon_days)
        tr = ep.tr
        tr.log_spells()
        times = sorted(set(self._loss_at) | {self.ep.end})
        g, loss = {}, {}

        def sample():
            for t in times:
                if t > ep.now:
                    yield ep.sim.env.timeout(t - ep.now)
                tr.advance(t)
                g[t], loss[t] = tr.g, tr.loss
        ep.sim.env.process(sample())
        while ep.run_to_decision():
            d = ep.sim.pending.popleft()
            d.event.succeed('do_nothing')
            ep.sim.env.run(until=d.event)
        for t in times:                 # the horizon ends the run before a sample there
            if t not in g:
                tr.advance(t)
                g[t], loss[t] = tr.g, tr.loss
        return {'tr': tr, 'g': g, 'loss': loss}

    def _case_trace(self):
        """Case id and delayed reward per step of the finished episode: the case's Loss
        share up to its next decision or the horizon, and (beta) the windowed share;
        with the twin, both minus the twin's over the same interval."""
        tr, k, end = self.ep.tr, self.scale * self.w / self.loss_base, self.ep.end
        if self.twin:
            tw, g = self._tw['tr'], self._tw['g']
            own_twin = lambda cid, t: tw.case_loss_at(cid, t, g.__getitem__)
        nxt = {}
        delayed = [0.0] * len(self._trace)
        for i in range(len(self._trace) - 1, -1, -1):
            cid, at = self._trace[i]
            t_i = self._dec_t[i]
            later, t_later = nxt[cid] if cid in nxt else (tr.case_loss(cid), end)
            d = later - at
            if self.twin:
                d -= own_twin(cid, t_later) - own_twin(cid, t_i)
            delayed[i] = -k * (1 - self.beta) * d
            nxt[cid] = (at, t_i)
        if self.beta:
            delayed = (np.array(delayed) - k * self.beta * self.window_shares()).tolist()
        return {'cid': [c for c, _ in self._trace], 'delayed': delayed}

    def window_shares(self):
        """Per step, its share of the process Loss: the Loss accrued in each interval
        goes in equal parts to the decisions whose window [t_i, t_i + window) holds it.
        The shares add up to the Loss from the first decision on (up to the end of the
        last window); with the twin, to the Loss minus the twin's (can be negative)."""
        end = self.ep.end
        t = np.array(self._dec_t)
        t_end = np.minimum(t + self.window_s, end) if self.window_s else np.full(len(t), end)
        self._loss_at[end] = self.ep.tr.loss
        cuts = np.array(sorted(self._loss_at))
        cuts = cuts[cuts <= t_end.max()]
        loss = np.array([self._loss_at[c] for c in cuts])
        if self.twin:
            loss = loss - np.array([self._tw['loss'][c] for c in cuts])
        shares = np.zeros(len(t))
        for a, dl in zip(cuts[:-1], np.diff(loss)):
            on = (t <= a) & (t_end > a)
            if dl and on.any():
                shares[on] += dl / on.sum()
        return shares

    @property
    def mean_cycle_time(self):
        """Episode objective (lower is better), under the name EvalPolicyCallback reads."""
        return self.last_episode_info.get('objective', float('nan'))

    # -------------------------------------------------------------- observation
    def _obs_names(self):
        return (['disruption_active', 'since_onset', 'since_end', 'working_hours', 'hour_of_day',
                 'esc_free', 'pending', 'blocked', 'blocked_slack_lt2d', 'blocked_slack_2_7d',
                 'q', 'rolling_q', 'open_cases', 'arrivals_24h', 'queued']
                + [f'scenario_{s}' for s in self.scenarios]
                + [f'cause_{c}' for c in self.causes] + ['alert']
                + [f'stage_{s}' for s in self.stages]
                + ['slack', 'age', 'expiry_left', 'attempts', 'retries_left', 'visit', 'offers', 'fraud',
                   'spike_cohort'])

    def _obs(self):
        ep, sim, tr = self.ep, self.ep.sim, self.ep.tr
        d = self._decision()
        now, dis = ep.now, ep.d
        c = sim.cases[d.cid]
        # slack of the cases currently blocked by the disruption (who competes for the backup workers)
        slacks = []
        for cid in tr.hits:
            cs = tr.case.get(cid)
            if cs is not None and cs[1] in self.deadline:
                slacks.append(cs[0] + self.deadline[cs[1]] - now)
        slacks = np.array(slacks)
        n_blk = max(1, len(slacks))
        local = sim.local(now)
        g = [
            float(dis.active),
            min(1.0, (now - ep.onset) / (7 * DAY)),
            min(1.0, max(0.0, now - dis.end) / (7 * DAY)) if not dis.active else 0.0,
            float(bool(sim.on_shift)),
            (local.hour + local.minute / 60) / 24,
            len(sim.escalation_free(d.cause)) / max(1, sim.escalation_size(d.cause)),
            min(1.0, len(sim.pending) / 100),
            min(1.0, len(tr.hits) / 500),
            float((slacks < 2 * DAY).sum()) / n_blk if len(slacks) else 0.0,
            float(((slacks >= 2 * DAY) & (slacks < 7 * DAY)).sum()) / n_blk if len(slacks) else 0.0,
            (tr.q - self.q_center) / 0.15,              # Q in [0.7, 1] -> [-1, 1] (normal ~0.90)
            (tr.rolling_q(now) - self.q_center) / 0.15,
            min(1.0, tr.open / self.open_scale),
            # demand: arrivals of the last 24 h against 3x a normal day; work waiting for a worker
            min(1.0, sum(n for _, n in sim.arrival_log) / (3 * self.normal_daily_arrivals)),
            min(1.0, sum(len(q) for q in sim.queues.values()) / 200),
        ]
        g += [float(dis.name == s) for s in self.scenarios]
        g += [float(d.cause == x) for x in self.causes] + [float(d.failure_type == self.alert_type)]
        g += [float(d.stage == s) for s in self.stages]
        dl = self.deadline.get(d.stage)
        slack = (c['arrival'] + dl - now) / dl if dl else 1.0
        # time left until the case's external deadline: offer expiry (BPIC 2017) or
        # payment due date + grace (BPIC 2019)
        exp = c.get('expiry_at')
        if exp is None and 'due' in c:
            exp = c['due'] + self.due_grace
        g += [
            float(np.clip(slack, -1, 1)),
            min(1.0, (now - c['arrival']) / (60 * DAY)),
            min(1.0, (exp - now) / (31 * DAY)) if exp is not None else 1.0,
            min(1.0, d.attempts / 5),
            max(0, self.max_retries - c.get('retries', 0)) / self.max_retries,
            min(1.0, sum(1 for s, _ in c['stages'] if s == d.stage) / 3),
            min(1.0, c['offers'] / 3),
            float('fraud' in c['flags']),
            float(d.cid in sim.cohort),
        ]
        return np.clip(np.array(g, dtype=np.float32), -1.0, 1.0)
