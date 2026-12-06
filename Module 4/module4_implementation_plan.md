# Module 4 implementation plan: VIPER distillation into DMN + BPMN

Status: approved by the user on 2026-12-03. Summary of the method in `New_Approach_Implementation_Plan.md`, Phase 10.

## Context

Modules 1–3 are finished for three logs: BPIC 2017, BPI 2012 and BPIC 2019. In each log a MaskablePPO agent
picks a recovery action per disrupted case. BPI 2013 and the incident log were dropped. Module 4 turns
each log's agent into a white-box artifact:
- one small decision tree per failure type, extracted with **VIPER** (Bastani, Pu, Solar-Lezama, NeurIPS
  2018; `Module 4/docs/Bastani et al 2019 copy.pdf`);
- exported as **DMN 1.3** decision tables inside a generated **BPMN 2.0** fragment;
- verified (V1–V4);
- benchmarked as a policy against the agent, the rule and the baselines.

The approach was decided with the user on 2026-12-03 and committed (53bcaa6, Phase 10 of the plan). This
document fixes every implementation detail.

**Hard rule:** no simulation run (rollouts, evaluation, benchmark, training) starts without the user's
explicit go-ahead. Implementation stops at each ⏸ gate below. Offline self-tests that run no simulation
(synthetic trees, toy tables, a few seconds) are part of implementation.

## Decisions (all confirmed by the user)

| Topic | Decision |
|---|---|
| Method | VIPER (Q-DAgger with resampling ∝ l̃(s), CART, best round on held-out rollouts) |
| Agents | one per log, the one selected by evaluation score (table below) |
| Trees | one per shock cause. The SLA alert is not distilled (user, 2026-12-05): the simulation keeps it unchanged, the agent answers it in every episode, it gets no table and no metrics |
| Size | measured in rules (`max_leaf_nodes` = K); sweep K ∈ {2, 4, 8, 12, 16, 24, 32}, ascending |
| Size rule | smallest K whose tree is not significantly worse than the agent on 48 evaluation episodes (paired 95% CI of tree − agent contains 0 or is below 0); if none, the K where the curve flattens, max 32 |
| Unavailable actions | no fallback output; availability is an input; mask violations are measured (case gets do-nothing, counted) and checked (V2) |
| Weights | l̃(s) = max − min of the agent's log-probabilities over the valid actions; cap decided from the data (below) |
| Cap test | once, at K = 8: no cap / p99 / p95 / p90, best on 48 evaluation episodes; the winner is fixed for the size sweep |
| Budget | N = 10 rounds × M = 24 rollout episodes per K; each round scored on 24 evaluation episodes, the chosen round of each K on all 48 |
| Verification | V1–V4 on the exported tables, Z3 + closed-form box distances |
| Not planned | distilling every seed; the VIPER vs behaviour-cloning ablation |

### Oracles

| Log | Agent | File (`Modules 2-3/RIMS_DRL-main/tmp_loan_training/`) |
|---|---|---|
| BPIC 2017 | seed 1, final model | `loan_ppo_w1_s1_case_b0.5_seeds_100k/model_final.zip` |
| BPI 2012 | seed 1, 31k checkpoint | `bpi2012_loan_ppo_w1_s1_case_b0.5_protocol/best_model.zip` |
| BPIC 2019 | seed 2, best model | `bpic2019_loan_ppo_w1_s2_case_b0.5_noprice_100k/best_model.zip` |

The agent is always played deterministically: argmax over valid actions, as `model.predict(...,
deterministic=True)` does.

### Failure types (one table each)
These come from the disruption configs. The table key is `d.cause`; SLA-alert decisions (`d.failure_type == cfg['sla_alert']['failure_type']`)
are answered by the agent and dropped from the records when read (user, 2026-12-05).
- **BPIC 2017 / BPI 2012:** `offer_dispatch_outage`, `telephony_outage`, `documents_missing`.
- **BPIC 2019:** `payment_run_outage`, `vendor_channel_outage`, `invoice_mismatch`.
- **Allowed actions** (`cfg['recovery']['allowed']`):
  - outages: do_nothing / substitute / escalate;
  - surge: do_nothing / retry / reassign / escalate;
  - alert: the actions of the cause that blocked the case.
- **Typical decisions per episode** (benchmarks): BPIC 2017 D1 alert 266, D2 alert 21; BPI 2012 alert ≤ 23;
  BPIC 2019 alert ≤ 2. A table whose failure type has fewer than 200 records over all rounds gets one rule:
  the agent's most frequent action.

### Seeds (never overlapping)
- **Rollouts:** round r ∈ 0..10, cell c, seeds `5000 + 8·r + j` (j = 0..7) per cell, i.e. 24 episodes per
  round.
- **Evaluation:** every cell × seeds 1000–1015 (48 episodes). Round scoring uses seeds 1000–1007 (24
  episodes).
- **Benchmark:** every cell × seeds 200–263 (64 per shock), as before. Never used for fitting or selection.

## Architecture (reuse first)

All Module 4 code lives in `Module 4/` (user, 2026-12-03: Modules 2–3 stay untouched). `Module 4/rims_path.py`
puts `Modules 2-3/RIMS_DRL-main` on the import path and makes it the working directory, so the simulator,
the log artifacts and the trained agents are used unchanged. Scripts are run from `Module 4/`. Outputs go to
`Module 4/artifacts/<log>/`.

**Reused unchanged:**
- `loan_env.LoanEnv`: observations (`_obs`, `obs_names`), `action_masks()`, `step()`, `ep.result()`.
  Built as in `baselines_loan._agent_episode`: `LoanEnv(*paths(log), cycle=[cell])`, default reward
  'global', so there is no twin replay (cheaper). The objective is computed against a separate
  do-nothing episode.
- `baselines_loan.objective / loss_ratio / norm_of / ci`, `run_episode` for do-nothing episodes, and the
  `_init` / `Pool` pattern (7 workers; each loads the env and MaskablePPO once, `torch.set_num_threads(1)`).
- `loan_model.logs.paths`, the calibration `loss_base_by_scenario`.

**New files:**

| File | Content |
|---|---|
| `distill_viper.py` | oracle labelling, rollouts, VIPER loop, weight report, cap test, size selection, fidelity |
| `dmn_tables.py` | tree → rules (boxes), unit conversion, DMN 1.3 export, DMN parser + evaluator (the executable policy), BPMN 2.0 fragment with DI |
| `verify_tables.py` | V1–V4 |
| `distill_report.py` | paired comparison of the DMN policy vs agent / rule / strongest baseline on the benchmark JSONs (format of `training_results.md`) |
| `rims_path.py` | path bootstrap (Modules 2–3 on the import path, working directory) |

## 1. Decision records (`distill_viper.py`)

One record per decision:
- `log, round, cell, seed, step`;
- `ftype` (table key);
- `obs` (38 floats);
- `mask` (5 bools);
- `agent_action` (argmax over valid);
- `logp` (5 floats, log-softmax of the masked logits);
- `tree_action` (the action played; equals `agent_action` in round 0);
- `violation` (the tree's action was masked).

Saved per round as `records_rXX.parquet`.

**Agent labelling:**
- `dist = model.policy.get_distribution(obs_t, action_masks=mask)`;
- `logp = torch.log_softmax(dist.distribution.logits, -1)`. Masked logits are −1e8, valid ones stay
  finite, so there is no −inf.

**Episode worker** `_rollout(policy_spec, cell, seed)`:
- reset LoanEnv with `cycle=[cell]` and the seed;
- at each decision: obs, mask, agent label; the acting action comes from the agent (round 0) or from the
  trees (pickled in the job);
- a masked tree action is replaced by do_nothing and counted;
- returns the records plus `ep.result()` (for the objective).

## 2. Weights and the cap

- **Weight:** l̃(s) = max_{valid a} logp − min_{valid a} logp. One valid action gives 0, so the decision is
  never resampled.
- **Weight report** (after round 0, per log and table):
  - histogram (log x axis), quantiles p50/p90/p95/p99/max;
  - share of the total weight carried by the top 1% of decisions;
  - `weights_round0.png`, `weights_round0.json`.
- **"Long tail" criterion:** the top 1% of decisions carry > 10% of the total weight (uniform would be
  1%). If no table has a long tail, use no cap; the cap test is skipped and reported as such.
- **Cap test** (only with a long tail): VIPER at K = 8 with cap ∈ {none, p99, p95, p90}. The percentile is
  taken per table over the round-0 weights and fixed for the run. Winner: the best objective of the
  chosen round on the 48 evaluation episodes.
- **Fallback** if all four are worse than the K = 8 tree by more than the noise: weight = max π − min π.
  This needs a user decision before use.

## 3. VIPER loop (`distill_viper.py viper --log L --K k --cap c`)

1. **Round 0:** the agent on 24 rollout episodes, shared by every K and cap of a log (computed once).
2. **Round r = 1..10:**
   - **Resample:** for each table, draw n_type records from all records so far, with replacement, p ∝
     capped l̃;
   - **Fit:** `DecisionTreeClassifier(criterion='gini', max_leaf_nodes=K, random_state=0)`, no minimum per
     leaf, as in the paper (user, 2026-12-05; the earlier 1% minimum was not in the paper and blocked rare actions) on the features below, target `agent_action`;
   - **Roll out** the trees on the round's 24 seeds; every decision is labelled by the agent; the records
     are added;
   - **Score** the round's trees on the 24 evaluation episodes (seeds 1000–1007 × 3 cells): objective,
     loss ratio, cost, violations.
3. **Choose the round** with the best mean objective on the 24 episodes; ties go to fewer total rules.
   Score it on all 48.

- **Features:**
  - drop `scenario_*` (a duplicate of the cause in every table; the alert table keeps `cause_*`);
  - drop features constant within the table's records;
  - everything else stays.
- **Do-nothing baseline per evaluation episode:** run once per log with `run_episode(..., policy=do_nothing)`
  and cached in `eval_do_nothing.json`. The objective comes from `baselines_loan.objective`.
- **Resumable:** every round writes `trees_rXX.pkl`, `records_rXX.parquet` and `eval_rXX.json`. A rerun
  continues from the last complete round (the Mac may sleep).
- **Run folder:** `Module 4/artifacts/<log>/K{k}_cap{c}/`.

## 4. Size selection (`distill_viper.py select --log L`)

- **Order:** K ascending from the cap-test winner's run. Each finished K is compared with the agent on
  the same 48 evaluation episodes; the agent's own 48 are run once and cached.
- **Stop** at the first K that meets the rule, then run the next larger K as well, to show the curve
  flattening.
- **If none meets the rule** up to 32: take the K after which the objective improves by less than its
  paired CI half-width, and report the gap.
- **Output:** `size_curve.json` and `size_curve.png` (objective with CI, weighted agreement, total rules vs
  K), and `selected.json`.

## 5. Readable DMN (`dmn_tables.py`)

### Unit conversion
The inverse of `loan_env._obs`, per log, from the env attributes:

| Feature | Readable input | Conversion |
|---|---|---|
| since_onset, since_end | hours since shock start / end | x·168 h (≥ 168 when the threshold is at the cap) |
| hour_of_day | hour | x·24 |
| esc_free | free backup workers | x·escalation_size(cause) |
| pending, blocked, queued | count | x·100 / x·500 / x·200 |
| blocked_slack_lt2d, blocked_slack_2_7d | % of blocked cases | x·100 |
| q, rolling_q | Q in % | (q_center + 0.15x)·100 |
| open_cases | count | x·open_scale |
| arrivals_24h | arrivals in 24 h | x·3·normal_daily_arrivals |
| slack | % of the stage deadline (the annotation gives days per stage) | x·100 |
| age, expiry_left | days | x·60 / x·31 |
| attempts, retries_left, visit, offers | count | x·5 / x·max_retries / x·3 / x·3 |
| booleans (disruption_active, working_hours, alert, fraud, spike_cohort) | yes/no | > 0.5 |
| one-hot groups (stage_*, cause_*) | one string input each (`stage`, `cause`) | `"x"` / `not("x")`, combined along a path |

- A split threshold in a clipped region is written as "≥ cap".
- **Thresholds:** 6 significant digits. Inputs keep only the features the table uses.

### DMN 1.3
- Namespace `https://www.omg.org/spec/DMN/20191111/MODEL/`.
- One `<decision>` + `<decisionTable hitPolicy="UNIQUE">` per table. Typed inputs: number / boolean /
  string.
- One output `action`, string, with the allowed values listed.
- One rule per leaf. The annotation column holds the leaf's share of decisions, its weighted agreement,
  and slack in days per stage where the stage is fixed.
- File: `Module 4/artifacts/<log>/<log>_recovery.dmn`.

### Executable policy
- `DmnPolicy(path)` parses the delivered XML (our FEEL subset: `< <= > >= [a..b)`, `-`, string lists,
  `not(...)`, booleans).
- It converts the observation to readable inputs and returns the unique matching rule's action.
- A self-test asserts 100% agreement with the sklearn trees on all held-out records. Any mismatch is a
  bug.

### BPMN 2.0 fragment
- **Structure**, generated per log with DI coordinates so it renders:
  - one task per blocked step, from the disruption config `blocks` (transitions / work items) or the surge
    stage;
  - a boundary error event (error code = cause) → a business-rule task `Decide recovery (<cause>)` that
    references the DMN decision → an exclusive gateway → the cause's allowed recovery tasks (wait, retry,
    reassign, substitute, escalate) → a merge → back to the step;
- **File:** `<log>_recovery.bpmn`.
- **Viewer check:** the user opens both files in Camunda Modeler or demo.bpmn.io. I check that the XML is
  well-formed and every reference resolves.

## 6. Fidelity (`distill_viper.py fidelity --log L`)

- **On the selected trees' 48 evaluation rollouts** (agent-labelled):
  - agreement, unweighted and l̃-weighted, per table and overall (target ≥ 90% weighted);
  - mask-violation rate per table (target 0).
- **On the agent's own distribution:** the agent on the same 48 episodes, with the tree's prediction
  compared. This shows both distributions.
- **Output:** `fidelity.json`.

## 7. Verification (`verify_tables.py --log L`)

Works on the exported DMN (the delivered artifact). Each rule is a box over the readable inputs, and the
domain is the feature ranges after conversion. Results go to `verification.json` and a readable
`verification.md`, with counterexamples in units.

- **V1, completeness and uniqueness.**
  - Z3: (domain ∧ no rule matches) is unsat, so the table is complete.
  - For every pair of rules: (rule i ∧ rule j) is unsat, so no rules overlap.
- **V2, availability learned.** Z3 searches for any input with:
  - free backup workers = 0 that maps to escalate;
  - retries left = 0 that maps to retry;
  - (alert table) an action not allowed for the input's cause.

  Reported together with the observed mask-violation rate.
- **V3, urgency monotonicity.** Two copies x, x′ equal except slack′ < slack. Z3 checks two properties:
  - (a) table(x) = escalate ∧ table(x′) ≠ escalate;
  - (b) table(x′) = do_nothing ∧ table(x) ≠ do_nothing, i.e. waiting at low slack while acting at higher
    slack.

  Sat gives a counterexample. It is reported with whether any observed decision lies in the
  counterexample's rule pair, i.e. whether the violation happens in practice.
- **V4, robustness per decision.**
  - For each benchmark decision, ε = the L∞ distance (scaled features, categoricals fixed) to the nearest
    rule box with a different action. This is closed form for boxes and equivalent to the paper's LP.
  - Also reported: the slack-only flip distance in hours.
  - Distribution per table: median, p10, share with ε < 0.05.
- **Dependency:** `z3-solver` (installed by the user, 2026-12-03; 5.4.1).

## 8. Benchmark and report

- `distill_viper.py bench --log L` plays the delivered DMN file through LoanEnv on every shock × seeds
  200–263, with do-nothing on the same episodes, in the record format of `baselines_loan.py`. Masked →
  do_nothing, counted in the record (`violations`). Output: `artifacts/<log>/bench_dmn_s200x64.json`.
- `distill_report.py`: pairs with the existing benchmark JSONs (do-nothing reproduces exactly) and gives
  per shock and overall the tree's objective and its paired CI against:
  - the oracle agent;
  - the rule;
  - the strongest baseline per shock.

  Plus rules per table, weighted agreement and V1–V4 status, as markdown for a new **Module 4** section in
  `training_results.md`.

## Implementation steps and gates

1. **Write the docs.**
   - Copy this plan to `Module 4/module4_implementation_plan.md`.
   - Align Phase 10 in `New_Approach_Implementation_Plan.md`: seeds 1000–1015 per cell, round scoring on
     24, cap test at K = 8, file names.
   - Commit.
2. **Write the code** in `Module 4/`: `distill_viper.py` (with the `bench` command), `dmn_tables.py`,
   `verify_tables.py`, `distill_report.py`, `rims_path.py`.
   - Offline self-tests, no simulation: a synthetic tree on random data goes through export → parse →
     evaluate (100% agreement), thresholds and units round-trip, and the BPMN XML is well-formed.
3. **`z3-solver`** (installed by the user). Self-test V1–V4 on toy tables with a known overlap, gap,
   violation and monotonicity counterexample. Commit the code.
4. ⏸ **Gate A: smoke run** (BPIC 2019; round 0 with 6 episodes, 2 VIPER rounds at K = 8, 6 evaluation
   episodes). Checks the pipeline end to end and measures the time per episode, so the budget can be
   corrected. **Stop and wait for the user.**
5. ⏸ **Gate B: BPIC 2019 round 0** (24 episodes) plus the do-nothing and agent evaluation caches (48 + 48),
   then the weight report and the cap decision. **Stop; show the weights.**
6. ⏸ **Gate C: BPIC 2019 cap test at K = 8** (if there is a long tail), then the size sweep. **Each
   started only on the user's call;** progress reported per K.
7. ⏸ **Gate D: BPIC 2019 export, fidelity, V1–V4, 64-episode benchmark, report.** The user checks the DMN
   and BPMN in a viewer. Results go into `training_results.md`, then commit.
8. ⏸ **Gates B–D for BPIC 2017, then BPI 2012,** each run on the user's call.

**Time estimates** (to be corrected after the smoke run): BPIC 2019 ≈ 250 episodes/h on 7 cores. One K
is 24 + 10 × (24 + 24) + 48 episodes ≈ 2 h. Round 0 plus the caches ≈ 0.5 h. The cap test is about 3 × 2 h.
The benchmark is ≈ 1 h. BPIC 2017 and BPI 2012 are probably 2–3× slower per episode.

## Verification of the implementation (end to end)

- **Self-tests (step 2–3):**
  - DMN round trip agrees 100% with sklearn;
  - Z3 finds the planted overlap, gap, violation and monotonicity counterexample in the toy tables;
  - the BPMN parses.
- **Smoke run (Gate A):**
  - records have the expected fields;
  - weights are finite;
  - trees fit per table;
  - DmnPolicy == trees on every smoke decision;
  - do-nothing objective = 1 on the cached episodes;
  - the agent's deterministic actions in round 0 equal `model.predict` (assert).
- **Determinism:** the same seed and trees give identical records (rerun 1 episode).
- **Pairing:** the DMN benchmark's do-nothing equals the existing benchmark's do-nothing on all 192
  episodes, as checked for the agent seeds.
