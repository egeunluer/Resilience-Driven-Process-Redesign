# New Approach — Implementation Plan and Progress (branch `new-approach`)

White-box resilience engine on the original BPIC2017 log. Design rationale:
`drl_resilience_design_decisions.md`. Parameter sources: `Modules 2-3/Assumptions_Table.md`.

**Status legend:** ✅ done · 🔄 in progress · ⬜ not started

| Phase | Content | Status |
|---|---|---|
| 0 | Housekeeping: pending changes committed, assumptions table | ✅ |
| 1 | Small triage proof of concept | ✅ passed on 3 of 3 training seeds |
| 2 | Mine the full-log stage model | ✅ BPIC2017 mined; BPI2012 mined with the same code |
| 3 | Base simulator + validation against the log | ✅ BPIC2017 9/9 checks; BPI2012 runs unchanged |
| 4 | Q(t), Loss and recovery tracking | ✅ exact tracker; Q_ref later removed (Loss = ∫(1−Q)dt, Phase 9) |
| 5 | Disruptions D1, D2, D3, D6 (then D4, D5) | ✅ fixed 50-day episodes; customer patience deferred |
| 6 | Recovery actions, scarce resources, costs | ✅ implemented and checked with fixed policies |
| 7 | Environment | ✅ per-case reward, do-nothing twin, shadow price |
| 8 | Calibration and baselines | ✅ BPIC2017; BPI2012 (common Loss_base) |
| 9 | Training | 🔄 BPIC2017 model 1 done (training_results.md); BPI2012 in progress |
| 10 | Distillation to BPMN + DMN (Module 4, VIPER) | ⬜ planned 2026-12-03 |
| 11 | Experiments | ⬜ |

---

## Context

The thesis pivots away from resource allocation. A learned allocator converges to
"pick the fastest resource": on Consulta our best agent reached CPL ratio 0.54 against
0.47 for the fastest-resource rule. That's cycle-time efficiency, not resilience.

The new agent decides **which recovery action** a case gets when a disruption hits it,
sharing a scarce recovery capacity across many cases at once. The learned policy is
distilled into a BPMN + DMN decision table.

**Decisions taken**
- Data: the **original, full BPIC2017 log** (A_/O_/W_ events), not the W_-only subset.
- Q(t) = **share of open cases that are on track**.
- First action menu: **do-nothing, retry, reassign, substitute, escalate**.
- Disruptions D1–D6 below. Start with D1, D2, D3 and D6, then add D4 and D5.

**Log facts that drive the design** (from `Event Logs/BPI Challenge 2017.xes`)
- **Size:** 31,509 cases, 86 arrivals/day, about 1,900 open cases.
- **Cycle time:** median 19.1 days, p90 35.1 days, mostly customer waiting. Offer sent
  to returned: median 7.8 days. W_ work takes minutes per item.
- **Real 30-day offer expiry:** 76% of cancellations are automatic (`User_1`), 30.7 days
  after the last offer was sent.
- **Real missing-documents loop:** `A_Incomplete` in 48% of cases.
- **Real fraud specialist path:** `W_Assess potential fraud`, 1% of cases, 38 workers.
- **Real alternative offer channel:** `O_Sent (online only)`.
- **Automated steps:** 65% of applications are online and created by `User_1`.
- **Workforce:** about 38 workers active per weekday.

## Disruptions and the activities they hit

| ID | Disruption | Type | Real activities | What's mined vs assumed | Actions |
|---|---|---|---|---|---|
| D1 | Offer dispatch system outage | Service outage | `O_Create Offer`, `O_Created`, `O_Sent (mail and online)` | Mined: volumes, channel shares. Assumed: outage rate and repair time | do-nothing, retry, substitute (= `O_Sent (online only)`), escalate |
| D2 | Telephony / contact-centre outage | Service outage | `W_Call after offers`, `W_Call incomplete files` | Mined: call volumes, durations. Assumed: outage parameters | do-nothing, retry, substitute (written contact), escalate |
| D3 | Missing-documents surge | Data exception | `W_Validate application → A_Incomplete → W_Call incomplete files` | Mined: base rate per round, 1-day turnaround. Assumed: surge size | do-nothing, retry, reassign, escalate |
| D4 | Staff absence (later) | Resource unavailability | Validation and call teams | Mined: who can do what, calendars. Assumed: share and length | reassign, escalate |
| D5 | Fraud alert surge (later) | Exception | `W_Assess potential fraud` | Mined: base rate, team size. Assumed: surge size | do-nothing, escalate, reassign |
| D6 | SLA-breach risk | Deadline | Any open case near its deadline / the 30-day expiry | Mined: expiry, stage deadlines. Assumed: alert threshold | do-nothing, reassign, escalate |

## Q(t) — share of open cases on track

- A case is **on track** if its age ≤ `D_k`, the p90 (from the log) of case age when
  leaving its current stage k. For cases waiting on the customer, the real 30-day offer
  expiry counts.
- **Loss = ∫ max(0, Q_base − Q(t)) / Q_base dt**, integrated exactly. Normalised by the
  do-nothing Loss per scenario.
- **Hard penalties:** expiry auto-cancel, or a case finishing past its deadline.
- **Reported on top:** on-time completion rate, time to recover, number of auto-cancellations.
- **Why this definition:** cases take 20–35 days, so a completion-based measure would
  react weeks late. The share on track moves at once and uses all ~1,900 open cases.

## Architecture

A **new SimPy stage model** in `Modules 2-3/RIMS_DRL-main/loan_model/`. The RIMS Petri-net
`Token` isn't extended, for two reasons:
- Its control flow has only XOR weights: no timers, no races, no resource-free customer waits.
- Every RIMS agent step is a resource assignment.

RIMS files stay untouched, so the Consulta pipeline keeps working.

**Config-driven stage model (portability to other logs).** The simulator reads the process
from a stage-model config file instead of hard-coding loan origination. The code is
written once, and each event log is a config plus a mapping:
- **Log-independent (code):** simulator engine, disruption layer, Q(t) and Loss, recovery
  actions and scarce resources, environment, training, baselines, distillation, Module 1
  duration mining.
- **Log-specific (config, `Module 1/artifacts/<log>_stage_model.json`):**
  - stages;
  - transitions with mined probabilities;
  - resource-free waits (empirical quantiles);
  - work items (which W_-type activities need a worker);
  - timers and races (e.g. the 30-day offer expiry);
  - loops;
  - stage deadlines `D_k`;
  - which disruptions can hit which stage.
- **Mapping file (`<log>_activity_map.json`):** log activity names → stages and roles.
  - **BPIC2017 → BPI2012:** the same bank and process, so only a mapping is needed
    (`W_Nabellen offertes` ↔ `W_Call after offers`, `O_SENT_BACK` ↔ `O_Returned`, …)
    plus a rerun of the mining.
  - **A different process** (Helpdesk, Consulta, …): a new config, no new code. Timers and
    races have to be identified by hand, since they can't be mined automatically.
- **Thesis value:** this also supports doc §14's requirement of several BPIC logs to show
  the method generalises.

**Reused**
- **Worker calendars:** `RoleSimulator` (`role_simulator.py`).
- **Arrival profile:** empirical weekly arrivals (`mine_arrival_profile.py`, `inter_trigger_timer.py`).
- **W_ durations and qualified workers:** Module 1 per-(resource, W_ activity) durations
  (`bpi2017.json`, `bpi2017_min3activities_pool.json`).
- **Shock schedule:** `shock.py` (cycle schedule, `shock_key`).
- **Area integration:** the exact integration from `gym_env._integrate_phi_area`.
- **Training infrastructure:** `callbacks.py` and the `train_DRL.py` setup (MaskablePPO,
  constant LR, resume, TensorBoard).
- **Benchmark harness:** the paired benchmark pattern.

## Phases

### Phase 0 — Housekeeping ✅
- Constant-LR and 32-episode evaluation changes committed on `main` (84ae2fe, not pushed);
  `new-approach` fast-forwarded to it.
- `Modules 2-3/Assumptions_Table.md` created; filled in as phases progress.

### Phase 1 — Small triage proof of concept ✅
- **Goal:** check cheaply that DRL is justified before the full build (doc §16).
- **Code:** `loan_model/toy.py` and `toy_poc.py`.
- **World:**
  - 30 cases with their own deadlines;
  - 1 outage of uncertain length (short 1–4 h or long 12–36 h);
  - 1 escalation slot and 1 backup server shared by all cases;
  - substitute can cause rework later.
- **Pass criterion:** PPO beats always-retry, always-escalate and greedy on paired seeds,
  with a 95% interval above zero.
- **Seeds:** calibration 0–15, checkpoint selection 1000–1063, benchmark 200–455.
- **Result (training seed 0, 3M steps, selected checkpoint 1.75M):** PASSED.
  - vs greedy: +0.16 ± 0.16 (borderline);
  - vs always-escalate: +7.5;
  - vs always-retry: +13.2;
  - vs do-nothing: +2.9.
  
  PPO uses the escalation slot more selectively than greedy. It misses fewer deadlines
  (2.30 vs 2.93) and has lower Loss (0.27 vs 0.46), at a slightly higher action cost.
- **Lessons for the full model:**
  1. An entropy bonus and reward normalisation are needed; without them PPO collapsed to do-nothing.
  2. The observation must contain system urgency (other open cases near their deadline,
     arrivals still to come); without it PPO stayed below greedy.
  3. The exact Loss integral matches a brute-force integral.
- **Robustness: 3 training seeds** (3M steps each, checkpoint selected on seeds 1000–1063,
  benchmark on 256 paired episodes); all three pass:

  | Training seed | Return | Loss ratio | Missed | vs greedy | vs always-escalate | vs always-retry |
  |---|---|---|---|---|---|---|
  | 0 | −5.21 | 0.272 | 2.30 | +0.16 ± 0.16 | +7.5 ± 1.0 | +13.2 ± 2.0 |
  | 1 | −5.09 | 0.246 | 2.16 | +0.28 ± 0.16 | +7.6 ± 1.0 | +13.3 ± 2.0 |
  | 2 | −5.20 | 0.254 | 2.26 | +0.17 ± 0.16 | +7.5 ± 1.0 | +13.2 ± 2.0 |
  | greedy (for reference) | −5.37 | 0.456 | 2.93 | — | — | — |

### Phase 2 — Mine the full-log stage model ✅
- **Define the stage-model config schema** (see "Config-driven stage model" above) and
  write `bpic2017_activity_map.json` (activity → stage / role).
- **Mining script:** generic, driven by the mapping (`loan_model/mine_stage_model.py`), so
  the same script later mines BPI2012 from `bpi2012_activity_map.json`.

The mining script writes `Module 1/artifacts/bpic2017_stage_model.json` (planned contents):
- **Arrivals:** hour-of-week profile; online share.
- **Routing:**
  - online → `W_Handle leads`;
  - offers per case;
  - `O_Sent` channel split;
  - customer returns vs cancels;
  - `A_Incomplete` per validation round;
  - fraud flag;
  - final outcome.
- **Resource-free delays** as empirical quantiles: customer response, documents back,
  customer cancellation timing.
- **Expiry:** 30-day offer expiry.
- **Work:** W_ work durations and qualified workers (Module 1). A_/O_ milestones take zero time.
- **Q(t) deadlines:** stage deadlines `D_k`.

**Done (outputs):**
- `loan_model/STAGE_MODEL_SCHEMA.md`: config schema and how the simulator reads it.
- `Module 1/artifacts/bpic2017_activity_map.json` (by hand) and
  `loan_model/mine_stage_model.py` (generic miner) → `bpic2017_stage_model.json`.
- **Model:** 5 stages
  `intake → complete → await_customer → validation ⇄ incomplete → accepted / denied / cancelled`.
  Each stage has one work item, e.g. `W_Validate application`. Mined:
  - routing per visit number;
  - work sessions per worker;
  - resource-free waits (initial delay, gaps, tail);
  - the offer-expiry timer (30.7 d, explains 85% of await_customer cancellations);
  - stage deadlines;
  - calendar (Mon–Sat 07–21 local);
  - weekly arrival profile;
  - validation targets.
- **Work is mined as active sessions** (start/resume → suspend/complete/abort), not with
  Module 1's start→complete pairing: BPIC2017 work items are suspended for days while
  waiting on the customer, so that pairing mixes waiting into work time. Module 1's W_
  durations are therefore not reused.
- **Portability check passed early:** `bpi2012_activity_map.json` runs through the same
  miner (BPI2012: 13,087 cases, 53 workers). It needed two small, generic additions:
  - entry keys of the form `ACTIVITY@lifecycle` (BPI2012 marks validation only by
    `W_Valideren aanvraag@schedule`);
  - skipping sessions without a recorded resource.
  
  BPI2012 also shows the **same 30.7-day offer expiry**, an independent confirmation of
  the timer.
- **Open points for Phase 3/4:**
  1. The mined waits include the real queueing time, so the simulator's own queueing may
     double-count it. Phase 3 validation checks this.
  2. Intake's p90 deadline is 7.8 min, too tight to be meaningful; set a floor in Phase 4.

### Phase 3 — Base simulator + validation ✅
- **`loan_model/simulator.py`:** a **generic stage-model engine** that reads the config,
  with a SimPy process per case. Nothing is specific to BPIC2017 in the code.
  - Worker pools with calendars.
  - A fixed dispatcher (per-activity FIFO, fastest free qualified worker).
  - Customer delays and the expiry race.
  - An event log for comparison with the real one.
  - About 40 simulated days of warm-up until ~1,900 cases are open. The simulation starts
    empty, while the real bank always has ~1,900 open cases spread over all stages; cases
    live 19–35 days, so the warm-up must run about one case lifetime.
  - Warm-up cost is measured here. **Fallback if too slow:** start from the real log's open
    cases on a given date (stage and age from the log; "short-term simulation", Rozinat et
    al. 2009), or simulate the warm-up once per seed and reuse the state.
- **`validate_loan_model.py`** checks against the log:
  - cycle-time distribution;
  - outcome shares;
  - incomplete share and validation rounds;
  - offers per case;
  - open cases;
  - worker utilisation;
  - weekly pattern.
- **Also measure here:** how heavily workers are loaded, which decides whether D4 can bite.
- **Must pass before any disruption is added.**

**Done (outputs):**
- `loan_model/simulator.py`: a generic engine that reads the stage-model JSON (no
  BPIC2017-specific code).
  - Workers are capacity-1 servers, present per day with their mined probability, on
    shift Mon–Sat 07–21 local.
  - Fixed dispatcher: fastest free qualified worker, FIFO queue per work item.
  - The offer-expiry timer races the customer wait (`simpy.AnyOf`).
  - Records an event log (stage entries, sessions with request time).
- `loan_model/calendar_time.py`: working-time clock shared by miner and simulator.
- `validate_loan_model.py`: simulated vs log comparison (3 seeds × 240 days, cases
  arriving on days 45–150).
- **Fix found by validation:** with wall-clock waits the cycle-time median was +14%,
  because waits ending at night queued until the morning shift, counting off-hours twice
  (the log's waits always end inside a shift). Waits that end in a session are now mined
  and replayed in **working time** (`*_w` fields). After the fix, queueing for workers
  is ~0.

**Validation result, BPIC2017 (all 9 checks ok):**

| Metric | Simulated | Log |
|---|---|---|
| Cycle time p50 / p90 | 20.4 / 36.4 d | 19.1 / 35.0 d |
| KS distance (cycle time) | 0.066 | — |
| Accepted / cancelled / denied | 53.6 / 34.3 / 12.0 % | 54.7 / 33.1 / 11.9 % |
| Cases with incomplete loop | 46.3 % | 47.6 % |
| Validation rounds 0 / 1 / 2 / 3 | 31.8 / 32.1 / 24.5 / 8.4 % | 30.6 / 32.4 / 25.0 / 8.6 % |
| Offers per case 1 / 2 / 3 | 72.5 / 21.2 / 4.3 % | 72.8 / 20.9 / 4.3 % |
| Open cases (median) | 1,904 | 1,937 |
| Arrivals per day | 86.0 | 86.2 |

**Findings that matter for the next phases:**
- **Warm-up:** open cases reach 95% of steady state on day 35, so 40 days is enough.
  A 40-day warm-up takes ~1.1 s, so no shortcut is needed for now (revisit if training
  needs many thousands of episodes).
- **Worker utilisation is ~4%.** The log only records the minutes a work item is open
  (~13 min of logged work per case, 18.6 h per day for ~40 workers). Capacity is
  therefore not a bottleneck. **D4 (staff absence) would only bite if almost the whole
  team were absent**, so it stays deprioritised. D1/D2/D3/D6 don't depend on worker
  capacity. The scarce resource for triage is the escalation team (Phase 6).
- **Open-case level:** the median matches, but the log's spread (p10–p90 1,507–2,343)
  comes from month-to-month swings in arrivals. The weekly arrival profile is
  stationary, so the simulated spread is narrower (1,851–1,964). Acceptable for one-shock
  episodes; seasonal level could become a scenario parameter later.
- **Stage-level gaps** (cycle time is fine overall): validation visit median 0.50 vs
  0.86 d, incomplete median 1.83 vs 1.09 d. These come from sampling the waits within a
  visit independently; to look at if a disruption targets these stages specifically.
- **BPI2012 portability:** mined, simulated and validated with the same code. KS 0.035;
  outcomes within 2 pp; open cases 731 vs 726; cycle-time p50 / p90 0.91 / 27.0 vs
  0.81 / 30.5 d.

### Phase 4 — Q(t), Loss and recovery tracking ✅
- **`loan_model/metrics.py`:** on-track status, Q(t), exact Loss, penalties.
- **Recovery:**
  - the disruption has ended;
  - all cases it hit have left the affected stage;
  - Q(t), averaged over one working day, is back at or above Q_base − tolerance.
- **Episode horizon:** capped at 60 days after onset.

**Done (outputs):**
- `loan_model/metrics.py` (`QTracker`): an observer of the simulator. It tracks Q(t)
  exactly; deadline crossings sit in a heap and are processed lazily.
  - Q, Loss and the 24 h rolling Q match brute-force integrals on fine grids (to the
    second, and to 5 decimals).
  - It counts expiries caused by delay (the timer won the race).
  - `hit()` / `clear_hit()` mark blocked steps.
- `calibrate_loan_resilience.py` → `Module 1/artifacts/bpic2017_resilience_calibration.json`
  (16 seeds × 120 days, 1.5 min).

**Decisions (made with data):**
1. **Q(t) as agreed:** case age ≤ D_k of its current stage, over all open cases.
   Compared with three alternatives on a 3-day full work stop (day 70, steady state):

   | Variant | Daily noise (sd) | Drop, 1-day stop | Drop, 3-day stop | S/N (3-day) |
   |---|---|---|---|---|
   | age, all open (chosen) | 0.0073 | 0.033 | 0.066 | 9.1 |
   | time in stage, all open | 0.0094 | 0.035 | 0.079 | 8.5 |
   | age, bank stages only | 0.0117 | 0.060 | 0.072 | 6.1 |
   | time in stage, bank stages only | 0.0182 | 0.061 | 0.097 | 5.3 |

   Restricting Q to the bank's own stages makes it drop more but also adds as much noise.
   About 1,300 of the ~1,900 open cases wait on the customer, so they dilute Q; this is
   a property of the process.
2. **Deadline floor of 24 h:** only affects intake (p90 age at exit = 7.8 min).
3. **Loss below a normal-operation floor `Q_ref`**, not below the mean:
   - Without disruption, Q has mean 0.904 and daily sd 0.009.
   - **Q_ref = 0.890**, the 5th percentile of daily means.
   - **Loss = ∫ max(0, Q_ref − Q) / Q_ref dt.**
   - Baseline Loss without disruption is ~12 s per day, i.e. noise barely counts.
4. **Hard penalty only for expiries caused by delay**, the 30-day timer firing because a
   case was held up. Baseline: 1.4 per day, from customer responses sampled just past the
   timer. Customers who never respond are not penalised.
5. **Recovery:**
   - the disruption is over;
   - every blocked step has been carried out (cleared by the disruption layer; leaving the
     stage clears it as a fallback);
   - the 24 h rolling Q is ≥ Q_ref.
   
   Clearing hits only when the case leaves its stage was too strict: cases in validation /
   incomplete wait on the customer for weeks.

**End-to-end check** (Monday work stop, 4 seeds):

| Stop | Recovery after | Loss at recovery | Delay expiries |
|---|---|---|---|
| 0 d | immediately | 0 | 0–1 |
| 1 d | 1.6 d | 0.003 Q-days | 1–5 |
| 3 d | 4.2 d | 0.046 Q-days | 3–7 |

**Open point:** some effects come after recovery (delayed cases crossing deadlines later,
expiries ~30 days on). The expiry count can be followed past the episode end in the
evaluation (Phase 8) if it matters.

### Phase 5 — Disruptions ✅
- **`loan_model/disruptions.py`:** D1, D2, D3, D6 first; one scenario per episode,
  cycling through types and strengths.
- **Failure hook:** a failed step creates a decision event, and the case waits until the
  agent decides.

**Done so far:**
- **Constrained pool option** (`StageModel(..., pool=top_k_pool(model, k))`). It still
  passes validation down to the top-3 workers per work item:

  | Pool | Workers | Utilisation | Cycle time p50 / p90 | Checks passed |
  |---|---|---|---|---|
  | full | 145 | 4% | 20.4 / 36.4 d | 9/9 |
  | top 10 per work item | 39 | 11% | 20.1 / 36.4 d | 9/9 |
  | top 5 per work item | 24 | 19% | 20.8 / 36.6 d | 9/9 |
  | **top 3 per work item** (working default) | **16** | **36%** | 20.8 / 36.4 d | 9/9 |
  | top 2 per work item | 10 | 63% | 21.2 / 36.9 d | 8/9 |

  With the top-3 pool, queues start to form (8–9% of requests wait over an hour).

  **Why a constrained pool (the reason for the top-3 rule).** With all 145 workers of BPIC 2017 the
  simulated staff is busy 4% of the time, so cases almost never wait for a worker. Then a shock leaves
  no backlog (the held-back cases are cleared at once after the restore), the actions that work
  through capacity have nothing to act on (escalate sends the case to a backup worker, reassign moves
  it to the front of the queue), and the trade-off the agent should learn (spend scarce help on this
  case or keep it for a more urgent one) does not exist. The pool was therefore shrunk step by step
  (the k most active workers per work item) while checking the validation: **top 3 is the smallest
  pool that still passes all 9 checks** (36% utilisation, cycle times as in the log); top 2 fails one.
  The constrained pool also defines the escalation team: the next-ranked real workers just outside the
  pool, who only take escalations (Phase 6). For consistency the same top-3 rule is used for every log
  (BPI 2012, BPIC 2019, BPI 2013); where the pool cannot carry the full volume, the volume is scaled
  instead (BPIC 2019 10%, BPI 2013 9.1%). For a log without a resource column (e.g. `sp2020.csv`) the
  rule cannot be applied: a pool of 3 + 2 anonymous workers would be an assumption for consistency
  only, and the check that justifies the size (smallest pool that still reproduces the log) is not
  available, because the processing times would themselves be calibrated to the assumed pool.
  Q_ref is still from the full pool and must be recalibrated for the chosen pool.
- `Module 1/artifacts/bpic2017_disruptions.json`: log-specific scenarios, 2 levels each.
  - **D1 offer dispatch outage:** blocks the complete → await_customer transition.
  - **D2 telephony outage:** blocks `W_Call after offers` and `W_Call incomplete files`.
  - **D3 missing-documents surge:** validation → incomplete × (1 + m).
  - **D6 SLA-risk alert:** a blocked, waiting case gets a second decision at 48 h slack.
  - Outage lengths come from a short/long mixture the agent never sees.
- `loan_model/disruptions.py`: generic mechanisms (outage, routing surge, alert).
- **Simulator hooks:** blocked steps create `Decision`s, answered by a policy or
  queued in `sim.pending` for the environment.
- `loan_model/episode.py`: warm-up, onset at a random time in the following week, run
  until recovery (60-day cap).

**Smoke test (do-nothing, top-3 pool, 6 seeds):**
- Every scenario creates 200–700 decisions on 130–690 cases per episode, which meets
  the "many concurrent cases" requirement.
- All episodes recover; an episode takes ~1.3 s.

**Problem found — impact:**
- Up to the declared recovery, Loss ≈ 0 for everything except D1 level 2. The delays are
  1–3 days, the age deadlines are 28–35 days, so delayed cases only cross their
  deadlines weeks after the episode has ended.
- Measured over a fixed 45 days after onset (8 paired seeds, vs no disruption):

  | Scenario | Extra Loss | Extra delay expiries | Extra late completions |
  |---|---|---|---|
  | D1:2 | +0.186 ± 0.143 Q-days | +1.0 | +17 |
  | D2:2 | +0.098 ± 0.060 Q-days | +7.8 | +58 |
  | D3:2 | +0.012 ± 0.033 (n.s.) | +2.9 | +18 |

  The harm exists for D1 and D2 but arrives late. D3 is close to harmless in this model.
**How long the effects last** (strongest levels, 12 paired seeds, 70 days, do-nothing):

| Scenario | When the harm happens | 95% of total harm reached by |
|---|---|---|
| D1:2 | week 1 | day 6 |
| D2:2 | weeks 5–6, when delayed cases reach their deadlines | day 40 |
| D3:2 | weeks 3–6 | day 33 |

From week 7 on, the differences are only noise.

**Decisions:**
1. **Episodes end at a fixed horizon of 50 days after onset**, not at recovery. 50 rather
   than 45 days gives margin for the longest outages, which shift D2's tail by a few days.
   Time to recover is still reported. Decisions happen only during the disruption (and
   alerts); the episode then runs on to the horizon so late harm is counted.
2. **D3 stays as it is for now.** Its effect is small (n.s. at 45 days).
3. **Q_ref recalibrated for the top-3 pool:** 0.886 (mean 0.901, daily sd 0.010;
   `bpic2017_pool3_resilience_calibration.json`).

**Deferred option (documented, not implemented): customer patience.** Today, whether a
customer returns the offer or cancels is drawn on stage entry, regardless of delay, so a
disruption delays cases but never loses a customer. The option:
- each case accumulates "disruption delay": time blocked, waiting for an outage to end,
  retrying, or queuing for escalation;
- when the block ends, the customer cancels with probability 1 − exp(−β · delay); the case
  ends as `END_cancelled` and counts as a lost customer (hard penalty);
- β is assumed and swept (e.g. 0 / 5 / 15 % per day of delay); β = 0 is the current model;
- rough anchor: about 24% of BPIC2017 cancellations are made by a person rather than the
  timer, and their timing relative to waiting time can be mined (observational, so β
  stays a swept assumption).

Effect if switched on: harm appears during the disruption instead of weeks later, D2/D3
matter more, and the agent's actions change how many customers are lost. To reconsider
if the agent's learning signal turns out too weak with the 50-day horizon alone.

### Phase 6 — Recovery actions, scarce resources, costs ✅
- **`loan_model/recovery.py`:**
  - **do-nothing / retry / substitute** as in the proof of concept.
  - **reassign:** the case moves to the front of its queue with the fastest free qualified worker.
  - **escalate:** uses the scarce senior pool (capacity 1–3); masked when no slot is free.
- **Costs:** κ = retry 0.05, reassign 0.15, substitute 0.30, escalate 0.50 (× c_p, swept).

**Done (outputs):**
- `"recovery"` block in `bpic2017_disruptions.json` (all values assumed, swept):
  - **costs** κ: retry 0.05, reassign 0.15, substitute 0.30, escalate 0.50;
  - **allowed actions** per failure type; an SLA-risk alert inherits the actions of the
    failure that blocked the case;
  - **retry:** 1 working hour; a re-fetch finds missing documents with p = 0.4;
  - **substitute:**
    - D1: online-only channel, 20% chance the offer has to be re-sent 1–3 days later;
    - D2: written contact, customer responds 1–3 days later;
  - **escalate:** senior team, 2 shared slots, 0.5–2 working hours per case, success 0.95,
    masked when no slot is free;
  - **reassign:** the case's incomplete-file calls go to the front of the queue.
- **Simulator:**
  - `attach_disruption()`, `allowed_actions()` (the action mask);
  - the action effects (`_recover`, `_documents_decision`, `_escalate`);
  - the escalation team as a shared `simpy.Resource`;
  - action-cost accounting.
- **Bug fixed:** results changed between processes. The dispatcher looped over each
  worker's work items as a *set*, whose order depends on the per-process hash seed, and
  ties between equally old requests are common (many waits end exactly at 07:00). Now
  sorted. Results are identical across hash seeds, and identical policies give
  identical results.

**Fixed-policy check (level 2, top-3 pool, 8 paired seeds, 50-day horizon):**

| Scenario | do-nothing Loss | Best action | Best Loss (vs do-nothing) |
|---|---|---|---|
| D1 offer outage | 0.124 | substitute | 0.006 (−0.118 ± 0.117) |
| D2 telephony outage | 0.053 | substitute | 0.017 (−0.037 ± 0.050, n.s.) |
| D3 documents surge | 0.006 | none helps | no difference |

Other findings:
- **Escalation** helps a little but is capped by its 2 slots (~65 escalations per episode).
- **Retrying every hour during a long outage** brings nothing and creates up to 24,000
  decisions per episode.

**Follow-up (decided with the user):**
- **Retries capped at 2 per case** (`retry.max_per_case`; retry is masked afterwards).
  Decisions per episode drop from up to 24,000 to ~1,100 (D1) and ~2,100 (D2).
- **D3 made stronger.** The base incomplete share is already 0.69 on the first round, so
  raising it changed little. The faulty portal now also holds up the customer's upload
  (level 1: 24–96 h, level 2: 72–168 h). Reassign means a caseworker chases the
  documents directly, so the case skips that delay.
- **Rerun (level 2, 8 paired seeds):**

  | Scenario | do-nothing Loss | Best fixed action | Its Loss (vs do-nothing) |
  |---|---|---|---|
  | D1 offer outage | 0.124 | substitute | 0.006 (−0.118 ± 0.117) |
  | D2 telephony outage | 0.053 | substitute | 0.017 (−0.037 ± 0.050, n.s.) |
  | D3 documents surge | 0.048 | retry (re-fetch) | 0.010 (−0.039 ± 0.032) |

  Reassign also helps on D3 (0.016), and retry no longer hurts D1/D2 much. Each scenario
  now has a different best action, which is what the agent has to learn.
- **Reward scale:** settled in Phase 7, below.
- **Variance from outage length:** settled in Phase 8 (fixed length cycle), below.

### Phase 7 — Environment ✅
- **`loan_env.py`:** gymnasium Env, MaskablePPO compatible. `reset` runs the warm-up, then
  the scenario, then runs until the first decision.
- **Observation:**
  - outage flags and elapsed time;
  - free workers, escalation slots, open cases;
  - Q(t) / Q_base;
  - **system urgency aggregates** (Phase 1 lesson);
  - for the deciding case: stage, failure type, slack, days left until expiry, attempts so far.
- **Reward** for the step between decision t and the next one:
  `r_t = −( w · ΔLoss_t / Loss_base[e, ℓ]  +  κ_a · c_p[e] )`, with γ = 1.
  - **Loss term:** ΔLoss_t is the Loss accrued since the last decision. It is divided by
    the do-nothing Loss of the same scenario e and outage length ℓ (Phase 8), so a
    do-nothing episode sums to −w and a perfect one to 0, whatever the scenario. The
    Loss after the last decision, up to day 50, goes into the last step's reward.
  - **Cost term:** `c_p[e] = 1 / N_e`, where N_e is the mean number of decisions per
    episode under do-nothing. Acting on every case then costs κ in total: substitute
    everywhere ≈ 0.3, escalate everywhere ≈ 0.5, retry ≈ 0.05. Costs are then on the
    same 0–1 scale as the normalised Loss. With the Phase 6 numbers (w = 1):
    - D1: substitute everywhere ≈ 0.05 Loss + 0.17 cost = 0.22, against 1.0 for doing nothing;
    - D2: substitute ≈ 0.31 + 0.35 = 0.66, a real trade-off;
    - D3: retry ≈ 0.20 + 0.05 = 0.25.
  - **w** sets resilience against cost. Default 1, swept in Phase 11 for the Pareto front.
  - **No separate expiry penalty.** Expiries are ~70 per episode under every policy:
    almost all are the normal 30-day expiry, not caused by the disruption. Their harm
    is already in Loss.
  - Reward normalisation (VecNormalize) is kept on top, as in the proof of concept.
- **Episode-end info:** `info['resilience']`, for the existing callbacks.


**Done (outputs):**
- **`loan_model/episode.py`:** an `Episode` class, shared by `run_episode` (fixed policy)
  and the environment:
  - warm-up, onset and fixed horizon;
  - hourly recovery check and the lowest 24 h rolling Q;
  - `run_to_decision()` stops the simulation exactly when a decision is pending.
  - **Onset now drawn in working time:** an outage that falls entirely at night blocks
    nothing and would give an episode with no decision. Episodes that still have no
    decision are redrawn and counted (`empty_episodes`).
- **`loan_model/disruptions.py`:** an optional fixed `duration_h` (for the Phase 8 cycle);
  cell keys such as `D1_offer_outage:2:24h`.
- **Simulator:**
  - a `decision_ready` event, so the environment can wait for the next decision;
  - the case's offer-expiry time (`expiry_at`), which the agent observes.
- **`loan_env.py`:** `LoanEnv` (gymnasium, MaskablePPO `action_masks()`):
  - **actions:** 5 (do-nothing, retry, reassign, substitute, escalate);
  - **observation:** 33 features in [−1, 1]:
    - disruption on, time since onset, time since its end;
    - working hours, hour of day;
    - free escalation slots, pending decisions, blocked cases;
    - share of blocked cases with slack < 2 d and 2–7 d;
    - Q / Q_ref and rolling Q / Q_ref;
    - open cases;
    - scenario, cause and alert flags;
    - for the case: stage, slack, age, time to offer expiry, attempts, retries left,
      validation round, offers, fraud flag;
  - **reward:** as above. Needs `Loss_base` and `N` per cell from Phase 8 (or `norm=`);
    the environment refuses to start without them;
  - **scenario cycle** `(scenario, level, duration_h)` with `shock_cycle_index`, as
    `EvalPolicyCallback` expects;
  - **episode end:** `info['resilience']` and `last_episode_info` with objective,
    loss_ratio, cost_ratio, Loss, time to recover, min rolling Q, expiries, decisions and
    counts per action. `mean_cycle_time` returns the objective, so `EvalPolicyCallback`
    can select on it (renamed properly in Phase 9).
  - **After an action, the case acts on it at once.** An escalation then holds its slot
    before the mask of another decision at the same instant is computed.

**Checks (placeholder normalisation from the Phase 6 level-2 do-nothing runs):**
- **Same results as the fixed-policy runner:** do-nothing through the environment gives
  exactly the Loss and decision count of `run_episode` (3 scenarios).
- **Rewards add up:** the per-step rewards sum to −objective.
- **Masks and observations:** masks never empty, observations always in bounds.
- **Reproducible:** same seed and actions give an identical episode, also across hash seeds.
- **Speed:** ~2.8 s per episode, ~250 steps/s with MaskablePPO, so ~35 min per 500k steps.
- **MaskablePPO + VecNormalize + `ResilienceCallback`** run without errors.
- **Gymnasium's `check_env` does not apply:** it resets twice expecting the same episode
  (the cycle moves on) and steps with masked actions (rejected on purpose).

### Phase 8 — Calibration and baselines ✅
- **Fixed outage-length cycle** (like the demand-spike magnitudes in the previous
  approach). In training, the disruption length is no longer drawn from the mixture.
  Episodes cycle through a fixed grid of (scenario, length) pairs, e.g.:
  - D1, D2: 8, 24, 72, 168 h;
  - D3 surge: 72, 168, 240 h.

  The agent still does not observe the length: it only sees the elapsed time, so
  "wait or substitute?" remains a decision under uncertainty. The cycle:
  - covers short and long outages equally in every batch;
  - lets `Loss_base` be calibrated per (scenario, length), so the reward is normalised
    against the matching do-nothing episode, which removes most of the length-driven
    variance;
  - makes evaluation and benchmark episodes comparable cell by cell, with paired seeds
    per cell.

  The random lengths of the mixture are kept as a robustness check on the benchmark
  (lengths between and beyond the grid).
- **`calibrate_loan_resilience.py`:** Q_base, `Loss_base[e, ℓ]` and `N_e` (decisions per
  episode) under do-nothing for each cell of the cycle (seeds 0–15).
- **`baselines_loan.py`:**
  - do-nothing;
  - always-X;
  - greedy;
  - hand-written rules (SmartPM / P20 style);
  - a Metzger-style binary trigger.
- **Benchmark:** paired, 64+ episodes.


**Done (outputs):**
- **Training cycle** in `bpic2017_disruptions.json` (`training_cycle`), 11 cells:
  - D1 and D2 at 8, 24, 72 and 168 h;
  - D3 surge at 72, 168 and 240 h.

  Plus `robustness_cells`: the same scenarios with the length drawn from level 2.
- **`calibrate_loan_resilience.py --scenarios`:** do-nothing Loss_base and N per cell
  (seeds 0–15), plus their mean per scenario over the cycle.
- **`baselines_loan.py`:** do-nothing, always-X, greedy (myopic and deadline-aware),
  rule (SmartPM / P20 style), and a paired benchmark on seeds 200+.
- **Metzger binary trigger:** needs training, so it moves to Phase 9.

**Calibration (do-nothing, top-3 pool, 16 seeds):**

| Cell | 8 h | 24 h | 72 h | 168 h |
|---|---|---|---|---|
| D1 offer outage, Loss (Q-days) | 0.005 | 0.005 | 0.008 | 0.497 |
| D2 telephony outage, Loss (Q-days) | 0.007 | 0.009 | 0.015 | 0.178 |
| D3 surge (72 / 168 / 240 h), Loss (Q-days) | — | — | 0.016 / 0.026 | 0.063 (240 h) |

- **Short outages are almost harmless.** Up to 72 h, the Loss stays at the level of normal
  day-to-day noise (~0.01 over 50 days, sd ~0.01): blocked cases are held for at most
  3 days, and the age deadlines (p90) leave that much slack. Only the week-long outages
  hurt.
- **So the reward is normalised per scenario, not per cell.** It uses the cycle mean:
  D1 0.129, D2 0.052, D3 0.035 Q-days; N = 451 / 590 / 474. Dividing by a short cell's
  own Loss_base would blow pure noise up ~100×. Short outages now give small rewards,
  correctly, because little is at stake.
- **Pairing and VecNormalize** handle the remaining variance.

**Baseline benchmark (11 cycle cells × 8 seeds, paired; objective = Loss/Loss_base +
cost/N, do-nothing ≈ 1, lower is better):**

| Policy | Objective | vs do-nothing (95% CI) | Loss part | Cost part |
|---|---|---|---|---|
| do-nothing | 1.017 | — | 1.017 | 0 |
| always retry | 0.914 | −0.10 ± 0.16 | 0.848 | 0.066 |
| always reassign | 1.013 | −0.00 ± 0.16 | 0.966 | 0.047 |
| always substitute | 0.608 | −0.41 ± 0.27 | 0.422 | 0.186 |
| always escalate | 0.774 | −0.24 ± 0.18 | 0.707 | 0.067 |
| greedy | 0.748 | −0.27 ± 0.25 | 0.717 | 0.032 |
| **rule** | **0.583** | **−0.43 ± 0.22** | 0.450 | 0.132 |

- **No single policy wins every cell:**
  - short outages: do-nothing (substituting wastes money);
  - D1 168 h: substitute (0.49);
  - D3: retry or escalate.

  Picking the best fixed policy per cell gives ~0.34. That bound knows the outage
  length, which the agent does not, but it shows the room left above the rule (0.58).
- **The rule is the baseline to beat.** It is also best on the robustness cells (0.26 vs
  do-nothing 0.34).
- **Noise:** with 88 paired episodes, the 95% CI is still ±0.2, driven by the
  week-long cells. The Phase 9 benchmark should use ≥ 16 seeds per cell (176+ episodes),
  ~25 min for all baselines.

**Follow-up: escalation by real backup workers** (decided with the user, replacing the
2 abstract slots):
- **Who:** for each work item an escalation does by hand, the 2 workers with the most
  sessions for it *outside* the top-3 pool (the next ranks after the pool's):
  - D1 → `W_Complete application`: User_10, User_61;
  - D2 → `W_Call after offers`: User_24, User_28;
  - D3 → `W_Call incomplete files`: User_29, User_28.
- **Mined:** who they are, what they are qualified for, and their attendance (share of days
  present). They work the normal shift and take only escalations.
- **Escalate is masked** while none of them is on shift and free, so it is unavailable at
  night and on Sundays.
- **Still assumed:**
  - that such a backup role exists, and its size of 2 per work item (swept in sensitivity);
  - the handling time, 0.5–2 working hours: a manual workaround is slower than the logged
    session (0.3–2.7 min median), and with logged times two workers could clear ~50
    cases an hour, so escalation would no longer be scarce;
  - the success probability, 0.95.
- **Do-nothing runs are unchanged** (the team's attendance has its own random stream), so
  the Loss_base calibration stays valid; checked bit-for-bit on D2 168 h.
- **Baseline benchmark rerun** (same 11 cells × 8 seeds). Policies that never escalate are
  unchanged:

  | Policy | Before (2 slots) | Now (backup workers) |
  |---|---|---|
  | do-nothing | 1.017 | 1.017 |
  | always substitute | 0.608 | 0.608 |
  | always escalate | 0.774 | 0.856 |
  | greedy | 0.748 | 0.671 |
  | rule | 0.583 | 0.672 |

  - **Escalation is scarcer now:** the backup workers are absent on some days and at
    night.
  - **The rule lost most on D2 168 h** (3.28 → 4.51, worse than do-nothing); not yet
    diagnosed.
  - **Best baseline is now always-substitute (0.61)**, then greedy and rule (0.67). On the
    robustness cells all are within noise of do-nothing (0.33–0.36).

### Phase 9 — Training 🔄
- **`train_loan_DRL.py`:** MaskablePPO with constant LR and entropy bonus.
- **Evaluation and selection:** 33-episode fixed-seed evaluation (3 per cell); keep every
  checkpoint and pick the final model on the benchmark seeds (200+).
- **`baselines_loan.py --agent NAME=PATH`** benchmarks trained models on the same episodes
  as the baselines.

**Run 1: process-wide reward** (`loan_ppo_w1_s0`, 500k steps, reward = change in the
process-wide Loss between two decisions, VecNormalize):
- Healthy training (entropy −1.12 → −0.85, explained variance 0.94–0.99, approx_kl ≈ 0.01),
  but the evaluation score swung between 0.57 and 0.89 without a trend.
- Benchmark (11 cells × 8 seeds): best checkpoint 0.811 (276k), against always-substitute
  0.608, greedy 0.671, rule 0.672, do-nothing 1.017. The checkpoint with the best
  evaluation score (0.566) scored 0.891: 3 episodes per cell are too few to select on.
- Learned the documents surge (D3 168/240 h: 0.30–0.60 vs do-nothing 0.98/1.39), not
  the long D1 outage (3.1–3.6 vs substitute 0.49): it retried instead of substituting.
- **Diagnosis:** the reward was badly attributed. ΔLoss between two decisions is the
  damage of all ~1,900 open cases, and a delay shows up weeks later, hundreds of
  decisions on; with gae_lambda 0.95 the credit fades within ~100 decisions. The cost of
  substituting was immediate and certain, its benefit invisible.

**Changes after run 1:**
- **Retry masked in D1/D2 outages.** A waiting case resumes the moment the service is
  restored, so retry could only resume it later and at a cost; it stays for missing
  documents (re-fetch). The rule baseline now waits in an outage unless the deadline is
  within 7 days (then escalate, or substitute without a free backup worker).
- **Per-case reward** (`RIMS_REWARD=case`, default; `global` reproduces run 1):
  - `QTracker.case_loss()`: at every instant the Loss rate is split equally among the
    off-track cases, so the shares add up to the Loss exactly (checked to 1e-14). In
    D1 168 h the cases that get decisions hold ~60% of the Loss, in D2 72 h / D3 ~21–26%.
  - An expired case is charged as if it stayed off track until the horizon, otherwise
    leaving the open set would make an expiry free.
  - r_i = −( w·N[e]·[(1−β)·ΔL_case,i + β·ΔLoss_i] / Loss_base[e] + κ_a ), β = 0.2:
    the case's own share up to its next decision or the horizon, plus a fifth of the
    process-wide term for the effects on other cases (reassign, scarce backup workers).
    Scaled by N[e] (per-decision units, a positive constant per scenario), no VecNormalize.
  - **`loan_ppo.CaseMaskablePPO`:** collects whole disruption episodes, regroups the
    steps into per-case chains (1.1–1.3 decisions long), recomputes values and
    log-probs with the current policy, then the usual GAE and PPO update.
  - The evaluation objective is unchanged, so runs are directly comparable; trained
    from scratch.

**Run 2: per-case reward, β = 0.2** (`loan_ppo_w1_s0_case_b0.2`, 100k steps): collapsed to
do-nothing (entropy −0.83 → −0.15, explained variance ≈ 0, value loss 26–100).
- **Cause:** the β part charged the process-wide Loss *until the next decision*. After the
  last decision of an episode (day 7 in D2 168 h) that is all the remaining Loss, up to
  day 50: one random case was charged ~1,100 against a normal 0–3. That outlier dominated
  the value targets and the normalised advantages, and only the certain cost κ remained.
- **The per-case part itself points the right way:** in D1 168 h a case costs 1.4–1.6
  when waiting and 0.31–0.34 when substituted; in D1 24 h ~0 vs 0.30. With β = 0 the
  largest per-case cost is ~19. A bounded process-wide term (e.g. a fixed 24 h window
  after the decision) is left for later.

**Environment v2** (decided with the user):
- **Every shock lasts 72–120 h** (uniform, hidden); short outages removed; the training
  cycle is one cell per scenario, length drawn.
- **D4 demand spike**, arrivals × 3 for the shock's length. Do-nothing sweep
  (`sweep_demand_spike.py`, 16 seeds, paired with the same episodes without a spike):

  | Factor | Extra applications | Loss (Q-days) | Lowest 24 h Q | Waits > 1 working day |
  |---|---|---|---|---|
  | 1 | 0 | 0.005 | 0.886 | 8 |
  | 2 | 327 | 0.035 | 0.877 | 13 |
  | 3 | 682 | 0.138 | 0.866 | 3–7 |
  | 5 | 1,370 | 0.56 | 0.828 | 50 |
  | 8 | 2,469 | 1.41 | 0.765 | 2,190 |

  At × 3 the pool absorbs the work; Q first *rises* (young cases), and the Loss comes at
  days ~30–45, when the spike's cohort reaches its deadlines together. So the planned
  "waits > 1 working day" trigger would fire ~5 times per episode.
- **D4 trigger (option A):** a spike-cohort case in `await_customer` or `incomplete`, on
  track, slack ≤ 48 h, once per stage visit, in working hours. Actions: reassign (calls
  first), substitute (written reminder: remaining customer waits × U[0.7, 0.9]),
  escalate (personal call by a `W_Call after offers` backup worker: × U[0.3, 0.6],
  success 0.95). Only cohort cases get shortenable waits, so D1–D3 are bit-for-bit
  unchanged (checked against their calibration).
- **Observation: 38 features** (+ scenario D4, cause overload, arrivals of the last 24 h,
  work waiting for a worker, spike-cohort flag).
- **Calibration (do-nothing, seeds 0–15):**

  | Scenario | Loss_base (Q-days) | sd | N decisions |
  |---|---|---|---|
  | D1 offer outage | 0.056 | 0.053 | 649 |
  | D2 telephony outage | 0.030 | 0.035 | 872 |
  | D3 documents surge | 0.016 | 0.014 | 276 |
  | D4 demand spike | 0.149 | 0.084 | 250 |

- **Training settings for run 3:** per-case reward with **β = 0** (now the default);
  evaluation on **8 episodes per scenario** (32, seeds 1000+), since 3 per cell picked
  lucky checkpoints in run 1.
- **Baselines on v2** (4 scenarios × 16 seeds, seeds 200+; lower is better):

  | Policy | Objective | vs do-nothing | D1 | D2 | D3 | D4 |
  |---|---|---|---|---|---|---|
  | do-nothing | 1.164 | — | 1.16 | 0.95 | 1.41 | 1.14 |
  | always retry | 0.954 | −0.21 ± 0.23 | 1.16 | 0.95 | 0.57 | 1.14 |
  | always reassign | 1.085 | −0.08 ± 0.23 | 1.16 | 0.95 | 0.96 | 1.26 |
  | always substitute | 0.967 | −0.20 ± 0.20 | 0.34 | 0.98 | 1.41 | 1.14 |
  | always escalate | 1.068 | −0.10 ± 0.23 | 0.95 | 0.97 | 1.23 | 1.13 |
  | greedy | 0.931 | −0.23 ± 0.29 | 0.23 | 0.84 | 1.47 | 1.18 |
  | **rule** | **0.814** | **−0.35 ± 0.27** | 0.37 | 1.30 | 0.57 | 1.01 |

  The best baseline per scenario would give ~0.66: room for an agent that adapts. D2
  has little room (written contact adds about as much delay as the rest of the outage);
  D4 barely responds to any action with the assumed effect sizes.
- **Note on noise:** an action that draws random numbers (handling time, effects) shifts
  the main random stream, so paired episodes diverge after the first action (e.g. a
  Saturday with no worker on shift, P = 0.03, in one run and not the other).

#### Run 3 (β = 0, 100k) and run 4 (windowed β = 0.5, 100k)
- **Run 3** (`loan_ppo_w1_s0_case_b0_100k`), benchmark on seeds 200+ × 16: best 0.944
  (92k), final 1.176 (do-nothing everywhere). Only D1 substitute learned; D3 retry
  dropped from 35% to 7%.
- **Diagnosis:** in D3 the cases with a decision carry only ~5% of the Loss; it comes at
  days 25–45 on other cases (arrived before the onset or after the surge), so the
  case-only reward cannot see retry's benefit. A 48 h window would hold none of it.
- **Windowed shared term** (commit 7fa0caf): the Loss at time s is split equally among
  the decisions made before s (window = whole horizon), weight β = 0.5. Shares sum to
  the Loss exactly; the largest single share ~1× the mean (worst step ~3.4 vs ~1,096
  with the old β term).
- **Run 4** (`loan_ppo_w1_s0_case_b0.5_100k`): best 0.951 (61k), final 0.993; D1 kept,
  D3 still do-nothing under the deterministic policy (retry 19% when sampled).
- **Marginal-benefit check** (treat 10/25/50% at random): the treated case's own benefit
  fell below κ between 10% and 25% in D1 (where the agent settled, ~20%) and was below κ
  at every rate in D3, while the objective kept improving up to ~50%. Half of all
  deadline misses cost the case nothing (charged only while Q < Q_ref, ~8% of the time).

#### Threshold-free Loss, new κ, D4 out of the cycle
- **Q_ref removed:** Loss = ∫ (1 − Q) dt; a case is charged dt/open for every off-track
  moment. Recovery (reported only) uses the normal mean Q, 0.901.
- **κ:** do_nothing 0, retry 0.05, reassign 0.15, substitute 0.20, escalate 0.30.
- **Normalisation:** normal operation accrues 4.68 ± 0.17 Q-days per episode, so each
  calibration episode is paired with its undisrupted twin (same seed and onset,
  zero-length disruption). objective = (Loss − Loss_normal)/Loss_base + Σκ/N.

  | Scenario | Loss_base = extra Loss (Q-days) | sd | N decisions |
  |---|---|---|---|
  | D1 offer outage | 0.173 | 0.138 | 649 |
  | D2 telephony outage | 0.168 | 0.219 | 872 |
  | D3 documents surge | 0.172 | 0.159 | 276 |
  | D4 demand spike | 0.031 | 0.207 | 250 |

- **D4 left out of the training cycle:** it adds no measurable Loss under this
  definition (the spike's new cases are on track and lift Q at first), and dividing by
  its tiny Loss_base made its objective pure noise.
- **Baselines** (D1–D3 × 16 seeds, seeds 200+):

  | Policy | Objective | vs do-nothing | D1 | D2 | D3 |
  |---|---|---|---|---|---|
  | do-nothing | 0.916 | — | 0.93 | 0.91 | 0.91 |
  | always retry | 0.817 | −0.10 ± 0.14 | 0.93 | 0.91 | 0.61 |
  | always reassign | 0.900 | −0.02 ± 0.15 | 0.93 | 0.91 | 0.86 |
  | always substitute | 0.821 | −0.09 ± 0.26 | 0.48 | 1.08 | 0.91 |
  | always escalate | 0.987 | +0.07 ± 0.29 | 1.21 | 0.96 | 0.80 |
  | greedy | 0.827 | −0.09 ± 0.27 | 1.06 | 0.63 | 0.79 |
  | **rule** | **0.595** | **−0.32 ± 0.29** | 0.43 | 0.93 | 0.43 |

  Best baseline per scenario ≈ 0.50.

#### Common random numbers and the do-nothing twin
- **Problem:** without Q_ref every case's normal lateness enters its reward (per-case
  reward ~ −21 against action effects ~1), and with one random stream two runs of the
  same seed diverge after the first action, so paired comparisons kept the full spread
  of normal operation (±0.17 Q-days per episode, about Loss_base).
- **Random streams:** separate streams for arrivals, attendance, the escalation team,
  and per case (per stage visit for routing/waits and for work durations; one for its
  action outcomes). Validation unchanged (9/9, KS 0.059); run time unchanged after
  creating per-case streams lazily and sampling choices by inverse CDF.
- **Do-nothing twin** (`loan_env`, `twin=True`): every episode is replayed with every
  decision do_nothing; both reward parts and the objective count the difference.
  Check: an all-do-nothing agent equals its twin exactly (Loss terms ~1e-14, objective
  1.000000; the baselines' inline do_nothing gives the same episode).
- **Own benefit per treated case** (β = 0, treat 10/25/50% at random): D1 substitute
  1.72 / 1.42 / 1.20 (κ 0.20), D3 retry 1.18 / 1.00 / 1.03 (κ 0.05), D2 substitute
  ~0.14 ± 0.21 (κ 0.20). Untreated D3 cases: 0.004 ± 0.14. Before: D3 retry 0.01–0.04.
- **Recalibration** (paired with the undisrupted twin): Loss_base D1 0.178, D2 0.152,
  D3 0.110 Q-days; spread of the extra Loss 0.105 / 0.091 / 0.045 (was 0.14 / 0.22 / 0.16).
- **Baselines** (paired objective 1 + (Loss − Loss_do-nothing)/Loss_base + cost; D1–D3 ×
  16 seeds, seeds 200+); intervals 3–6× tighter than before:

  | Policy | Objective | vs do-nothing | D1 | D2 | D3 |
  |---|---|---|---|---|---|
  | do-nothing | 1.000 | — | 1.00 | 1.00 | 1.00 |
  | always retry | 0.758 | −0.24 ± 0.11 | 1.00 | 1.00 | 0.27 |
  | always reassign | 0.923 | −0.08 ± 0.05 | 1.00 | 1.00 | 0.77 |
  | always substitute | 0.772 | −0.23 ± 0.14 | 0.24 | 1.08 | 1.00 |
  | always escalate | 0.872 | −0.13 ± 0.05 | 0.92 | 0.98 | 0.72 |
  | greedy | 0.785 | −0.22 ± 0.07 | 0.57 | 0.99 | 0.79 |
  | **rule** | **0.371** | **−0.63 ± 0.17** | 0.26 | 0.97 | −0.11 |

  Below 0 (rule in D3): the episode ends with less lateness than without the
  disruption, since the actions also spare cases the documents loop they would have
  gone through anyway.

#### Runs with the twin (100k + 100k) and the escalation shadow price
- **Run `loan_ppo_w1_s0_case_b0.5_twin_100k`** (benchmark seeds 200+ × 16, paired
  objective): 0.394 at 61k, flat to 200k (0.394–0.398). Against the rule (7 d):
  D1 tie, D2 −0.17 ± 0.08 (agent better), D3 +0.26 ± 0.12 (rule better), overall tie.
- **Rule threshold sweep** (`rule_<days>d`): 1 d 0.359, 2 d 0.360, 4 d 0.370, 7 d 0.371,
  10 d 0.413, 14 d 0.465, 21 d 0.572; best per scenario 0.355. The agent ties the
  tuned rule as well.
- **D3 diagnosis:** not reassign (for urgent cases reassign is worse than retry in
  reward and policy). The agent escalates every case whenever a backup worker is
  free, at any slack: escalate beats retry in each case's own reward (+0.35 even at
  14+ days of slack), but the worker is then busy when an urgent case arrives.
  "Escalate only if urgent, else retry" scores −0.09 against the agent's 0.18 (seeds 300+).
- **Fix: shadow price of the backup workers**, measured from the process
  (`measure_shadow_price.py`): extra Loss per escalation forgone with one backup
  worker fewer, under the current agent. D1 0 (it hardly escalates), D2 0 (no
  measurable cost), D3 1.19 per escalation. `loan_env` charges (1 − β) × price to
  every escalation, reward only. With it, escalate − retry in D3: +2.90 at < 2 days
  slack, ~0 at 2–14 days, −0.25 at 14+ days.

- **Continuation from 200k with the price** (`…_twin_shadow`, to ~304k): D1/D2 slightly
  better (0.386–0.391 overall), D3 unchanged (0.149). The near-deterministic policy
  kept escalating whenever a backup worker was free; the new signal (≈0 at 2–14 days of
  slack, −0.25 ± 0.34 beyond) was too weak to break the habit.
- **Fresh run with the price** (`loan_ppo_w1_s0_case_b0.5_shadow_fresh_100k`): learned
  an urgency line by itself. It escalates when a backup worker is free in 99% of
  overdue cases, 88% at 2–4 days, 70% at 4–7, 21% at 7–14 and 0% beyond 14 days, so
  the backup workers are free ~45–50% of the time (was 14–16%). Benchmark: 0.436 (31k)
  → 0.327 → 0.318 → **0.303** (final; D1 0.226, D2 0.792, D3 −0.108). Against the
  rule (7 d): **−0.067 ± 0.051** (D1 −0.03 ± 0.04, D2 −0.17 ± 0.10, D3 +0.00 ± 0.10).
  Against the best-tuned rule (1 d): **−0.055 ± 0.048**. First agent to beat the rule
  significantly; still improving at 100k.
- **Shadow price re-measured** under the fresh agent: D1 0, D2 1.34 (0.35–2.64),
  D3 3.54 (1.29–5.85). It is about 3× higher in D3, since escalations now go to cases
  that need them. **Decision: keep the first prices (D1 0, D2 0, D3 1.19)**, since the
  agent trained with them already beats the rule; the re-measurement is reported as a
  check.

#### Second log: BPI 2012 (same shocks, same method)
- **Decision:** the shocks stay exactly as in BPIC 2017 (D1, D2, D3, 72–120 h). Some do
  less harm in 2012, which is a result, not something to engineer away. Candidates
  aimed at 2012's busiest steps (completion outage 0.220, intake outage 0.373 Q-days
  of harm) were tested and not adopted.
- **Setup (commit `d18ca37`):**
  - `bpi2012_disruptions.json`: the 2017 config with the work items renamed
    (`W_Nabellen offertes`, `W_Nabellen incomplete dossiers`, `W_Completeren aanvraag`).
  - D1 substitute: the online-only channel is observed in 2017 and assumed for 2012
    (2012 has a single `O_SENT`).
  - `loan_model/logs.py`: `RIMS_LOG=bpi2012` selects the log in every script; 2012
    runs get a `bpi2012_` name prefix.
- **Validation (top-3 pool, 16 workers):** 8/9 checks; KS 0.042; median cycle time
  1.06 vs 0.81 d is off (most cases are denied within a day). The process differs from
  2017: 58% denied (2017 12%), 13% go through the documents loop (47%), ~750 open
  cases (~1,900).
- **Calibration:** normal Q mean 0.819 (2017 0.902). Per shock, against the
  undisrupted twin:

  | Shock | Own Loss_base, 16 seeds | Own Loss_base, 64 seeds | N decisions |
  |---|---|---|---|
  | D1 offer outage | 0.0165 | 0.0125 | 169 |
  | D2 telephony outage | 0.0851 | 0.0784 | 410 |
  | D3 documents surge | 0.0061 | 0.0107 | 66 |

  D1 and D3 do little harm: most 2012 cases are denied before they reach offer
  dispatch or the documents loop. The 16-seed values were unstable (D3 off by almost
  a factor of 2), so the calibration was redone with 64 seeds.
- **Noise problem and the fix: a common Loss_base.** Divided by their own tiny
  Loss_base, D1 and D3 scores were dominated by noise and by side benefits of the
  actions on the normal process (scores down to −2.6, overall intervals ±0.36–0.66),
  and an agent's reward would have been scaled about 10× more in D3 than in 2017.
  `calibrate_loan_resilience.py --common-base` gives every cycle shock the **mean of
  their own Loss_base: 0.0339 Q-days** (own values kept as `loss_base_own`; commit
  `d7405e0`). Each shock then counts by its real harm in one unit; N stays per shock.
  The shocks themselves are unchanged.
- **2012 baselines** (seeds 200–215 × 16 per shock, common Loss_base):

  | Policy | Overall | vs do-nothing | D1 | D2 | D3 |
  |---|---|---|---|---|---|
  | do-nothing | 1.000 | — | 1.000 | 1.000 | 1.000 |
  | always retry | 0.925 | −0.08 ± 0.14 | 1.000 | 1.000 | 0.776 |
  | always reassign | 0.866 | −0.13 ± 0.11 | 1.000 | 1.000 | 0.597 |
  | always substitute | 0.655 | −0.35 ± 0.26 | 0.287 | 0.679 | 1.000 |
  | always escalate | 0.959 | −0.04 ± 0.16 | 0.984 | 0.865 | 1.027 |
  | greedy | 0.556 | −0.44 ± 0.14 | 0.511 | 0.838 | 0.318 |
  | **rule (7 d)** | **0.175** | **−0.83 ± 0.25** | 0.207 | 0.391 | −0.074 |
  | rule 1 / 2 / 4 / 10 / 14 d | 0.317 / 0.359 / 0.285 / 0.311 / 0.268 | | | | |

  With their own Loss_base the same runs gave the rule −1.089 and intervals up to
  ±0.66. The best threshold in 2012 is 7 days (2017: 1 day). 2012 stays noisier than
  2017 (fewer decisions per episode, ~220 vs ~590).
- **Step 5a, no shadow price** (`bpi2012_loan_ppo_w1_s0_case_b0.5_noprice_100k`,
  ~102k steps): evaluation 0.90 → 0.80 → 0.93; explained variance only 0.01–0.02
  (2017: 0.15–0.27); reward per case 0.9 → ~1.5–1.9. Training mix in the last third:
  D1 substitute 69%, D2 do-nothing 51% / substitute 43%, D3 reassign 56%. To be
  continued for another 100k steps before the shadow price is measured.

#### Third log: ConsultaDataMining201618 (Phase 2 done, 2026-11-18)

Course-credit recognition (*homologación*) requests at a Colombian university, Feb–Jun 2016:
954 cases, 6.4 arrivals/day, ~148 open cases, median cycle time 5.3 d (p90 46 d), 49% cancelled.
Chosen over the other logs in the repo because it is real, has individual staff, a real
alternative path (group recognition vs course-by-course evaluation), a real cancellation
outcome and a semester-driven arrival surge.

**Miner changes (generic, opt-in through the activity map):**
- `wide_start`: start and completion on one row (`start:timestamp`) are split into start/complete events.
- `requester_activity`: sessions by the case's own requester (the student who files the request,
  resource = their ID) are not staff work. Without it, ~100 repeat petitioners would become "workers".
- `first_end_stage_decides`: the cancellation notice decides the outcome, not Disco's artificial `End` after it.

**Activity map** (`Module 1/artifacts/consulta_activity_map.json`): no schedule events exist, so a
stage is entered when its work item starts; the wait before the next work item is the tail of
the stage before it. 11 stages: submission (student, no staff work) → validation → review /
homologation / documents → evaluation (faculty) → pre-homologation / final validation → approval
→ credit transfer, plus cancellation. Ignored: the student-information lookup (instant, done by
the student), document follow-up, course-level cancellation.

**Mined** (`consulta_stage_model.json`): 68 staff workers with ≥3 sessions; outcome 51% done / 49%
cancelled; deadlines (p90 age at stage exit) 6 d (submission) to 88 d (credit transfer).

**Known issues for Phase 3:**
- Credit transfer has no worker with ≥3 sessions (8 sessions in total, 88% of its visits have no
  work session); documents has 2 qualified workers, pre-homologation 4.
- Zero-length sessions (start = complete) are dropped, as in the other logs: about half of
  `Revisar curso` rows, so review is often a pure wait.
- Arrivals fall from ~55/week (Feb–Apr) to ~25/week (May–Jun, semester end); the weekly profile averages them.
- The log ends on 1 Jul 2016, so cases still open then look finished (no completion milestone).
- Only ~150 open cases (BPIC 2017 ~1,900), so far fewer decisions per disruption.

**Phase 3 (simulator + validation), 2026-11-18** — `validate_loan_model.py`, 3 seeds × 240 days
(`tmp_loan_training/validate_consulta_{full,pool3}.log`). Code: a work item with no qualified
worker in the pool (credit transfer) takes its logged session time without a worker (only
Consulta has such an item; BPIC 2017 / BPI 2012 unchanged); the validation reads the outcomes
from the model instead of the loan names.

| Check | Simulated (full / top-3 pool) | Log | |
|---|---|---|---|
| cycle time KS | 0.058 / 0.066 | — | ok |
| cycle time p50 | 6.4 / 6.7 d | 5.3 d | +20% |
| cycle time p90 | 38 / 39 d | 46 d | −17% |
| done / cancelled | 0.508 / 0.492 | 0.514 / 0.486 | ok |
| arrivals per day | 6.4 | 6.4 | ok |
| open cases (median) | 95 / 95 | 148 | −36% |
| stage visit durations (p50/p90) | close for all stages except approval p90 8.0 vs 4.6 d and documents | | |
| worker utilisation | 0.07 / 0.15 | | |

Per outcome the cycle times are close (done p50 7.2 vs 6.5 d, cancelled 5.3 vs 4.1 d; p90 43 vs 53 d
and 31 vs 31 d). **The open-case gap is the log's non-stationarity, not the simulator:** cases
that arrived in March (semester start) took 26 d on average, those of February 16 d, those of
May–June 2–7 d (partly censored by the log's end). The open-case target is measured in
mid-March to mid-May, at the backlog's peak (time average 150); the mined model pools all
periods, and Little's law on the log's own arrivals and mean cycle time (6.6/day × 14.2 d ≈ 93)
gives what the simulator shows. The same pooling shortens the simulated tail (p90).

Smaller issues: documents (23 cases) had 2 qualified workers who are rarely present (queue p50
144 h); fixed by `workerless_items` in the activity map (logged session duration, no worker):
documents visit p90 now 0.4 d. Approval (Visto Bueno) queues for its 3 pool workers (visit p50
0.5 vs 0.03 d, p90 9.1 vs 4.6 d).

**Accepted (user, 2026-11-18)**, with the top-3 pool as for the other logs: 10 workers (document
reception excluded), utilisation 0.15; cycle time KS 0.064, p50 6.6 d, p90 38.8 d, outcomes and
arrivals ok, open cases 95 (the log's 148 is its March backlog peak, see above).

**Phase 4 (Q(t), Loss), 2026-11-18** — `RIMS_LOG=consulta python3 calibrate_loan_resilience.py --pool-k 3`
(16 seeds × 120 days, `consulta_pool3_resilience_calibration.json`, log `tmp_loan_training/consulta_calibration_q.log`).
No code changes: Q(t) and the threshold-free Loss are generic.

| | Consulta | BPI 2012 | BPIC 2017 |
|---|---|---|---|
| Q mean (undisrupted) | 0.771 | 0.819 | 0.903 |
| Q daily sd | **0.045** | 0.014 | 0.010 |
| Q daily p1 | 0.671 | 0.788 | — |
| baseline Loss per day | 0.23 Q-day | 0.18 | 0.10 |
| open cases | ~91 | ~750 | ~1,900 |
| delay expiries | none (no timer) | 1.24/day | — |

- Deadlines (p90 age at stage exit, floor 1 d): submission 6.2 d, validation 15.8, cancellation 24.8,
  homologation 25.3, review 36.5, documents 46.2, evaluation 73.7, pre-homologation 81.0,
  final validation 84.4, approval 84.7, credit transfer 88.3.
- 23% of open cases are off track at a random moment although each deadline is a p90: slow cases stay
  open longer, so they are over-represented among the open ones (same effect, smaller, in the loan logs).
  Off track by stage: submission 42%, review 43%, validation 23%, cancellation 23%, evaluation 6%.
- **Q is 3–5× noisier day to day than in the loan logs** (about 90 open cases: one case = 1.1 pp of Q).
  The do-nothing twin removes this noise from the reward, but a disruption has to move Q by clearly more
  than ~0.05 for a day to stand out, and Loss_base must be measured on enough seeds (64, as for BPI 2012).
- Cancellation is an outcome, not a recovery action: a cancelled request leaves Q like a finished one;
  it only counts as harm while it was off track.

**Consulta dropped (2026-11-19).** Its own shocks C1–C3 did no measurable harm at 72–120 h, and C2
(evaluator outage) and C3 (semester surge) *lowered* the share-based Loss at every length tested (up to
5 weeks): with ~90 open cases, holding on-track cases open or adding new (on-track) ones raises the
on-track share (one case = 1.1 pp of Q; BPIC 2017: 0.05 pp). The loan logs' D1–D3, mapped as closely as
Consulta allows (result dispatch blocked, cancellation notice blocked, validation → documents ×1.5), did
no harm either (−0.04 to −0.01 Q-days; at most +4 off-track case-days against +370–450 in the loan logs):
its result step sits where deadlines are 85–88 d, it has no contact work, and only 3% of cases enter the
documents loop. Changing the shocks per log was rejected (user): every log keeps D1–D3. Consulta's
profiling, stage model and these tests stay in the repo as a documented negative case; the harm table is
evidence for a limitation of the share-based Q in small processes.

Other logs profiled and rejected: Road Traffic Fines (no resources on 10 of 11 activities, dates only),
Hospital Billing (completion events only, shifted timestamps, back-office resources 89–98% missing),
Sepsis, Helpdesk, Productions, PurchasingExample, confidential_1000.

#### Third log: BPI Challenge 2019 (purchase-to-pay), scope decisions (2026-11-19)

Profile (`Event Logs/BPI_Challenge_2019.xes`): 251,734 purchase-order items, 1.6M events, 42 activities,
essentially 2018; ~700 new items/day, ~55,000 open, cycle time median 64 d (p90 126 d). Completion events
only. Main flow: create PO item → vendor invoice → goods receipt (warehouse, 187 users) → record invoice
(accounts payable, 25 users, top 10 do 97%) → remove payment block (24% of items, 9 users) → clear invoice
(payment), 75% on Thursdays: a weekly payment run. D1–D3 map onto it with real grounding: D1 payment run
fails (`Clear Invoice` blocked), D2 vendor channel down (order confirmations / invoice intake), D3 surge
of invoice/goods-receipt mismatches (more payment blocks; the loop exists for 24% of items).

Decisions (user, 2026-11-19):

1. **Main item category only.** BPIC 2019 has four item categories with different control flow:
   "3-way match, invoice before GR" (221,010 items, 88%), "3-way match, invoice after GR" (15,182),
   "Consignment" (14,498, no invoice), "2-way match" (1,044, no goods receipt). Only the first is mined
   and simulated. Meaning here: a case is an item whose invoice is matched against both the purchase
   order and the goods receipt, and which may be booked before the goods arrive; when invoice and goods
   receipt do not match, the invoice gets a payment block. This is the category where the D3 loop
   exists. The other three are dropped (they would need their own stage routes; together 12%).
2. **Item level.** A case is one purchase-order item (`concept:name` of the trace, a purchase document
   + item number), as in the log, not the purchase document. Meaning here: the 221,010 items of the
   main category are simulated as independent cases, each with its own route, waits and deadlines.
   Known simplification: one purchase document holds 3.3 items on average, and its goods receipts and
   invoices often cover several items at once (same time, same user); the simulator does not couple
   them. This is accepted and stated; aggregating to documents (76,349) would change what a "case" is.
3. **10% scale** (first 5%, changed to 10% by the user on 2026-11-19). The simulator generates 10% of
   the mined arrival rate (~61 items/day instead of ~606; open items ~5,300 instead of ~53,000, more than
   BPIC 2017's ~1,900). Meaning here: the simulated process has the same flow, routing and waits as the
   log at 1/10 of its volume; absolute counts (items, decisions per episode, Loss in case-days) are 1/10
   of the real ones, shares and ratios (Q, objective) are unchanged. Why: ~53,000 open items would make
   an episode far slower than in BPIC 2017. Activity-map key `simulation_scale`, copied to
   `arrivals.scale`.
4. **Top-3 worker pool, as for the other logs.** For every work item, the 3 users with the most
   events for it (batch users excluded) form the pool; the next-ranked users outside it are the
   escalation team. The pool is not scaled with the volume. Consequence of combining it with the 10%
   scale: each pool worker gets ~27 events/day (create PO item, goods receipt, record invoice) where
   the same people did 58–128/day in the log; remove payment block ~5/day vs 50.5/day. In BPIC 2017
   the top-3 pool took the full volume and was busier than in the log; here it is less busy. Since the
   log has no start events, work durations (and so utilisation) are assumed anyway; validation checks
   that queueing for workers stays realistic, and the scale (not the pool rule) is the knob if the
   pool is too idle for D1–D3 to bite through capacity.

Still to decide in Phase 4/5: the episode horizon (~90 d, cycle times are months).

**Work durations from a completion-only log (decision A2, 2026-11-19).** BPIC 2019 records only when a
step was completed, so the simulator's session durations per (worker, step) cannot be measured as in
BPIC 2017 / BPI 2012 (start/resume → suspend/complete). We estimate the missing start times with the
established start-time repair method and check it first on the two logs where the truth is known.

| Work | What it contributes | How we use it |
|---|---|---|
| Wombacher & Iacob (2013), start-time estimation in semi-structured processes | *enablement*: a step can start once the case's previous non-parallel step has completed | the enablement part of the estimate |
| Zabka et al. (resource availability) | *availability*: a worker can start once their own previous step has completed | the availability part of the estimate |
| Chapela-Campa, López-Pintado, Dumas et al. (2022), "Repairing Activity Start Times to Improve Business Process Simulation" (arXiv 2208.12224; Simod/Prosimos) | combines both: start = max(enablement, availability); "parallel" decided by a concurrency oracle mined from the log (two activities that follow each other in both orders are concurrent); availability only counts the worker's working time (resource calendars); evaluated by how well the resulting simulation reproduces the log, not per event | **the method we apply.** `Module 1/concurrency_oracle_estimator.py` reimplements the core (oracle + max rule) but without calendars; we add the calendar (availability starts no earlier than the start of the worker's working day, from the mined calendar) |
| Martin, Swennen, Depaire, Jans, Caris, Vanhoof (2015), "Batch Processing: Definition and Event Log Identification" (SIMPDA); Martin, Pufahl, Mannhardt (2021), "Detection of batch activities from event logs" (Information Systems) | a *simultaneous batch*: events of one worker for one activity with the same timestamp were handled together | 59% of consecutive invoice bookings of the same AP clerk share one timestamp (one invoice covers several items). Such events form one batch: its start is estimated once (latest enablement of its items, worker availability) and its duration is split evenly over its items, instead of giving the first item all of it and the others 0 s |
| Fracca, de Leoni, Asnicar, Turco (CAiSE 2022), start timestamps via process simulation | alternative: search duration profiles whose simulation fits the log | not used (needs many simulation runs per profile); cited as the alternative |

**Check before use.** On BPIC 2017 and BPI 2012 the real work sessions are known. We hide their starts
(keep only the completion of every session and milestone), estimate them, and compare per event and per
(worker, step) against the real sessions, for: the naive estimate (time since the case's previous
event), the current Module 1 estimator (oracle + max rule), + calendar, + calendar + batches. Baseline
from the existing check (`Module 1/validate_concurrency_oracle.py` on BPIC 2017, against Module 1's
start→complete pairs): naive median absolute error 27.8 h, oracle estimator 0.8 h but still ~9× too long
at the median (it counts idle time, breaks and nights as work). The estimate is used for BPIC 2019 only if
the extended version is clearly better than the current one; otherwise durations are assumed per step.
Either way the durations are swept in the sensitivity analysis, and Phase 3 validation (does the
simulation reproduce the log) is the final test, as in Chapela-Campa et al.

**Check result (`validate_start_times.py`, `loan_model/start_times.py`), 2026-11-19.** Hidden: every
start/resume; kept: the completion of every work session and milestone. Truth: the real sessions the
simulator uses (not Module 1's start→complete pairs, which include suspended time).

| | BPIC 2017 (252,808 sessions) | BPI 2012 (63,363 sessions) |
|---|---|---|
| naive (since the case's previous event): median error / est÷real / within 2× (events, pairs) | 8.6 min / 1.01 / 41%, 43% | 44.7 min / 17.4 / 10%, 6% |
| oracle + max rule (Module 1 version) | 0.11 min / 1.01 / 70%, 69% | 0.80 min / 1.22 / 59%, 63% |
| + calendar | 0.11 min / 1.01 / 70%, 69% | 0.81 min / 1.21 / 58%, 64% |
| + calendar + batches | same as + calendar (these logs have no simultaneous batches) | same |

Per work item the medians match within ~1 min (BPIC 2017: validate 2.2 vs 2.1 min, call after offers
1.3 vs 1.0, complete 1.8 vs 2.7); the p90 is overestimated for rare items (fraud 202 vs 22 min). The
calendar cuts the worst tails (BPI 2012 fraud p90 2,258 → 242 min; BPIC 2017 fraud 1,024 → 202 min).
**Correction:** the earlier "~9× too long" came from Module 1's ground truth (start→complete pairs
that include days of suspension) and is not the method's error. Batch splitting cannot be checked on
these logs (no simultaneous events); it rests on Martin et al. Decision: the estimate (calendar +
batches) is used for BPIC 2019.

**Phase 2 (mining), 2026-11-19.** `python3 -m loan_model.prepare_bpic2019` then
`python3 -m loan_model.mine_stage_model --map "../../Module 1/artifacts/bpic2019_activity_map.json"
--out "../../Module 1/artifacts/bpic2019_stage_model.json"`. Decisions A1–A6 as recommended:
stages order → goods receipt / invoice (either order) → payment block → paid or deleted; estimated
durations; waits and routing from the 154,844 items created Jan–Aug 2018, arrivals (606/day, PO-item
creation, all 2018 items) and the open-item target (53,123, Mar–Aug) from all 220,810 items; outcomes
paid / deleted / open; batch users = automated; the 200 items with bad dates dropped.

- Estimated work per step (median / p90): create PO item 2.1 / 48 min, goods receipt 1.0 / 73 min,
  record invoice 1.0 / 9 min, remove payment block 0.5 / 7.4 min.
- Qualified workers (≥3 sessions): create PO item 132, goods receipt 171, record invoice 25, remove
  payment block 9; 308 in total.
- Routing: order → goods receipt 88%, → invoice first 8%, → deleted 4%; invoice → paid 72%, → payment
  block 19%, → goods receipt 9%; payment block → paid 98%.
- Outcomes (mined items): paid 93.2%, deleted 3.7%, open 3.1%; cycle time p50 79 d, p90 133 d.
- Deadlines (p90 age at stage exit): order 34 d, goods receipt 74 d, invoice 124 d, payment block 136 d.
- Calendar Mon–Sat, 6–19 h (Saturday 1.9% of sessions).
- About 220 items had their purchase order created months after their first event (retroactive
  orders); the arrival rate is therefore taken from PO-item creation over 2018, not from the mined
  items' span (which would give 440/day).

**Payment run, mined from the log (user, 2026-11-19).** 98.8% of payments are booked in moments when
≥10 items are paid together; a *run* is a day with ≥200 payments: 51 run days carry 96% of payments
(`batch_release` in the activity map). Mined:
- the schedule: 94% of weeks have a run, 91% of those one run (9% two); weekday Thursday 82%, Friday
  14%, Tuesday/Wednesday 2% each; time of day p10/p50/p90 12.4 / 13.8 / 15.5 h;
- per transition to *paid*, the **due lag**: from the end of the item's last work to the moment it
  became payable. An item paid in run R_k was not paid in R_(k−1), so it became payable in
  (max(ready, R_(k−1)), R_k]; the lag is drawn uniformly in that interval (interval-censored). Median
  32–39 d (invoice 38.6 d, payment block 31.6 d; p90 ~92–95 d), i.e. the payment terms;
- the share of payments made by a run (invoice 97%, payment block 96%); the rest keep the mined tail.

Simulator (`batch_release`): a run process draws each week whether there is a run, how many, on which
weekdays and at what time (own random stream); an item that is due waits for the next run. Over 20
seeds × 52 weeks: 53 runs per year, Thursday 76%, Friday 18% (log 82% / 14%). D1 (payment run fails)
will block this release.

**Phase 3 (validation), 2026-11-19** — top-3 pool (12 workers), 10% scale, warm-up 150 d (cycle times
are months), 3 seeds × 420 d (`tmp_loan_training/validate_bpic2019_pool3.log`):

| Check | Simulated | Log | |
|---|---|---|---|
| cycle time KS | 0.070 | — | ok |
| cycle time p50 / p90 | 76.0 / 141.6 d | 78.8 / 133.1 d | ok (−4% / +6%) |
| paid / deleted (finished items) | 0.963 / 0.037 | 0.962 / 0.038 | ok (log 0.932 / 0.037 / 3.1% still open) |
| open items (median) | 5,150 | 5,312 (10% of 53,123) | ok |
| arrivals per day | 59.3 | 60.6 | ok |
| stage visit p50 / p90 | order 9.4/32.1, goods receipt 8.8/46.2, invoice 30.3/90.2, payment block 34.9/97.1 d | 9.2/34.4, 8.3/48.1, 29.2/90.3, 33.0/97.2 d | close |
| worker utilisation | 0.33 | — | |
| queueing for a worker, p90 | create PO 24 h, goods receipt 43 h, invoice 39 h, payment block 51 h | — | |

The validation script now scales count targets by `arrivals.scale` and takes `--warmup` / `--window`.
The two "CHECK" rows of the script are the log's 3.1% items still open at its end (the simulation
counts finished items only); relative to finished items the shares match.

**Phase 4 (Q(t), Loss), 2026-11-19** — `RIMS_LOG=bpic2019 python3 calibrate_loan_resilience.py --pool-k 3
--warmup 150` (new `--warmup` option: open items need ~150 d to settle; 16 seeds × 120 d,
`bpic2019_pool3_resilience_calibration.json`, `tmp_loan_training/bpic2019_calibration_q.log`).

| | BPIC 2019 (10%) | BPI 2012 | BPIC 2017 | Consulta |
|---|---|---|---|---|
| Q mean | 0.859 | 0.819 | 0.903 | 0.771 |
| Q daily sd | 0.015 | 0.014 | 0.010 | 0.045 |
| Q daily p1 | 0.833 | 0.788 | — | 0.671 |
| baseline Loss per day | 0.14 Q-day | 0.18 | 0.10 | 0.23 |
| open items | ~5,000 | ~750 | ~1,900 | ~91 |

- Deadlines (p90 age at stage exit): order 34.4 d, goods receipt 73.9 d, invoice 123.9 d, payment block 136.4 d.
- Off track at a random moment: 14% (order 20%, goods receipt 20%, invoice 9%, payment block 11%).
- One item is 0.02 pp of Q (Consulta 1.1 pp), so the share artefact is negligible here.
- The payment run leaves a small weekly pattern: Q at noon 0.855 Mon–Wed, 0.861–0.863 Thu–Sat.
- **Point for Phase 5 (D1 = payment run fails):** the items a failed run holds back are mostly on track
  (they are paid ~79 d after creation against a 124 d invoice deadline), so missing one run delays them
  a week without making them late. Q measures lateness against the mined p90 deadlines, not against
  the payment due date, so D1's harm may be small; its harm curve is measured first in Phase 5.
- The episode warm-up (40 d in `loan_model/episode.py`) and horizon (50 d) are too short for this log
  (cycle times of months); both are set in Phase 5 from the harm curves.

**Phase 5 (disruptions), 2026-11-19.** `bpic2019_disruptions.json`: the same three shock types, lengths
(72–120 h), actions and κ as the loan logs. D1 payment run fails (the transitions to *paid* are blocked;
items that fail wait for the first run after the restore); D2 vendor channel down (`Record Invoice
Receipt` blocked); D3 invoice/goods-receipt mismatch surge (invoice → payment block ×1.5, vendor's
correction delayed 72–168 h). Actions: D1 substitute = manual payment outside the run, escalate = a
backup AP worker pays by hand; D2 substitute = invoice by e-mail/paper (+24–72 h), escalate = a backup AP
worker records it; D3 retry = automatic re-match, reassign = front of the block queue, escalate = a
backup block handler. Episode: warm-up 150 d, horizon 90 d (new `episode` block in the disruption
config, read by `loan_model/episode.py`).

*First test, stage deadlines only (16 seeds, extra Loss vs twin):* D1 +0.003 ± 0.003, D2 −0.003 ± 0.002,
D3 −0.007 ± 0.004 Q-days at day 90, no action better than waiting. Deadlines of 34–136 d are not
reached by a delay of days. *3- and 4-week shocks (test only, user):* D1 +0.13 / +0.27 (substitute
removes all of it), D2 first *negative* for ~3 months (−0.08 / −0.12 at day 90, the share artefact),
+0.22 / +0.42 only at day 150, D3 ≤ +0.03 — rejected (and lengths must stay the same across logs).

**Option 1 (user, 2026-11-19): payment due date as a second, mined deadline.** The real harm in
purchase-to-pay is paying after the invoice is due. Mined (`prepare_bpic2019.payment_terms`): due date =
the vendor's invoice date (`Vendor creates invoice`, 93.6% of items) + payment term. The log has no due
date, only the paying run: an item ready before run R_(k−1) but paid in R_k became due in (R_(k−1), R_k];
drawn uniformly there (interval-censored); items ready only after R_(k−1) (13,813) are not used, since
their own processing may have held them up (this biases the terms slightly towards longer ones).
Terms p10 / p50 / p90 = 28 / 61 / 103 d (125,452 items); invoice date p50 9.6 d after the PO item.
Simulator: each item draws its invoice date and due date at arrival from its own stream (disruptions and
actions never move them; the twin has the same ones); it is paid by the first run once it is ready and
due. Q: a case is also off track once unpaid 7 d after its due date (= after the first weekly run
following it; `QTracker.set_case_deadline`). Same Q definition otherwise; in the thesis: "mined stage
deadlines plus, where the log has one, a real external deadline: offer expiry in BPIC 2017, payment due
date in BPIC 2019".

- Validation with due dates: cycle time KS 0.073, p50 83.4 vs 78.8 d, p90 129.1 vs 133.1 d (p10 41 vs
  27 d: the fastest items are slower, consistent with the slightly long terms), open items 5,332 vs
  5,312, paid / deleted 96.4 / 3.6% (`tmp_loan_training/validate_bpic2019_pool3_due.log`).
- Q recalibrated: mean 0.849 (was 0.859), daily sd 0.015, p1 0.800.
- Harm at 72–120 h, 16 seeds (`tmp_loan_training/bpic2019_harm_due_72_120.log`):

| | decisions / episode | extra Loss at day 30 / 90 / 150 (Q-days) | best fixed action vs do-nothing (day 90) |
|---|---|---|---|
| D1 payment run | 233 (1 of 16 empty: no run in the outage) | +0.116 / +0.116 / +0.116 (± 0.076) | substitute −0.116 ± 0.076 (all of it), escalate −0.002 |
| D2 vendor channel | 214 | +0.010 / +0.014 / +0.016 (± 0.006) | none (substitute −0.002 ± 0.004) |
| D3 mismatch surge | 43 | +0.014 / +0.024 / +0.027 (± 0.006–0.009) | reassign −0.010 ± 0.003; retry +0.012 (worse) |

  All three now do harm with the right sign from the start. D1 is as large as the loan logs' shocks
  (0.11–0.15) and arrives within 10 days; D2 and D3 are an order of magnitude smaller, as D1/D3 were in
  BPI 2012 (0.0125 / 0.0107; there handled with a common Loss_base). Horizon 90 d captures ~90% of D2/D3's
  harm by day 150.

**Phase 6 (recovery actions)** is part of the disruption config above (actions, masks, escalation teams
from the next-ranked workers outside the pool, κ unchanged); the smoke tests exercised every action.

**Phase 7 (environment), 2026-11-20.** `LoanEnv` runs on BPIC 2019 unchanged in structure: 6 smoke
episodes with random actions (twin on, β = 0.5) took 7–9 s each including the twin (BPIC 2017 ~12 s),
6–304 decisions per episode. Three observation features were fixed, without changing the loan logs'
observations:
- `open_cases` was stuck at 1 (~5,000 open items / 4,000): the divisor is now per log (disruption
  config `observation.open_cases_scale`, BPIC 2019 10,000, default 4,000) → mean 0.52;
- `arrivals_24h` compared simulated arrivals with the unscaled normal rate (0.04): now × `arrivals.scale`
  → mean 0.42 (normal day ≈ 1/3 of the 3× reference, as in the loan logs);
- `expiry_left` (time to the case's external deadline, /31 d) was always 1: it now also reads the
  payment due date + grace (BPIC 2019; the offer expiry in BPIC 2017) → −1 when overdue, 1 when more
  than a month away (75% of decisions).

**Phase 8 (calibration and baselines), 2026-11-20.** `baselines_loan.py` generalised (loan logs
unchanged): the slack is the earlier of the stage deadline and the payment due date + grace; any
routing-surge shock is handled like the documents loop (its loop = the surge stage + its exit stage);
greedy adds half a week for a blocked transition into the payment run (the next run after the restore).

Loss_base and N, 64 seeds (`calibrate_loan_resilience.py --scenarios --warmup 150`,
`tmp_loan_training/bpic2019_calibration_scenarios_64.log`): D1 0.129 Q-days (sd 0.125, N 266), D2 0.012
(sd 0.011, N 211), D3 0.023 (sd 0.012, N 43); Loss_normal 13.36 Q-days per 90 d.

Baselines, 64 episodes per shock, seeds 200–263 (`tmp_loan_training/bpic2019_bench_baselines_s200x64.*`),
objective (lower is better, do-nothing = 1):

| Policy | D1 (own base) | D2 (own) | D3 (own) | Overall (own) | Overall (common base 0.0546) |
|---|---|---|---|---|---|
| do-nothing | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| always retry | 1.000 | 1.000 | 1.382 | 1.127 | 1.062 |
| always reassign | 1.000 | 1.000 | **0.701 ± 0.056** | 0.900 | 0.989 |
| always substitute | 0.017 ± 0.318 | 0.971 ± 0.106 | 1.000 | 0.662 | 0.198 ± 0.269 |
| always escalate | 0.984 | 0.822 ± 0.068 | 1.092 | 0.966 | 1.001 |
| greedy | 0.545 | 0.974 | 1.249 | 0.922 | 0.638 |
| rule (urgent < 7 d) | **−0.014 ± 0.325** | **0.478 ± 0.173** | 1.304 ± 0.099 | **0.589 ± 0.148** | 0.158 ± 0.278 |
| rule, 1 / 2 / 4 / 14 d | 0.327 / 0.204 / 0.036 / −0.013 | 0.52 / 0.52 / 0.50 / 0.47 | 1.34 / 1.33 / 1.32 / 1.31 | 0.728 / 0.683 / 0.619 / 0.588 | 0.473 / 0.369 / 0.221 / 0.162 |

- The rule is the strongest baseline in D1 (escalate/substitute when urgent ≈ manual payment) and D2,
  but in D3 it is *worse* than doing nothing: its non-urgent action, retry (automatic re-match), costs time
  and rarely helps here (always retry 1.382), while reassign (front of the block queue) helps (0.701).
  In BPIC 2017 retry was the best D3 action; the agent has to find the difference.
- Best baseline per shock combined: (−0.014 + 0.471 + 0.701) / 3 ≈ 0.386 against the rule's 0.589: room
  for a policy that reads the shock and the case.
- Own vs common Loss_base: with own bases the scores per shock are sane (no blow-ups; D1 ± 0.33, D2 ± 0.17,
  D3 ± 0.06). With a common base D1 dominates the overall score (down to −1.6 ± 0.8) and D2/D3 shrink to
  ≈ 1 ± 0.04, so the overall score is mostly D1's noise. (In BPI 2012 the common base was needed because
  the small shocks' own scores blew up, down to −2.6; here they do not.)

**Escalation shadow price, measured afterwards (2026-12-03).** BPIC 2019 had been trained without a price
(inherited from BPI 2012's setup, never measured). Measured with `measure_shadow_price.py --seeds 32`
(seeds 300–331) under the seed 2 agent (`bpic2019_loan_ppo_w1_s2_case_b0.5_noprice_100k/best_model.zip`):
D1 +0.105 (95% −1.50..+2.32; only 0.1 escalations forgone per episode, the agent hardly escalates:
unmeasurable), **D2 +4.06 (+2.77..+5.59)**, D3 −7.93 (−58.1..+0.93; 0.1 forgone per episode). Stored in
the calibration file as D1 0, D2 4.06, D3 0 (user). Not used for training yet.

#### Fourth log: incident management (ServiceNow), dropped after Phase 5 (2026-12-02)

Source: `Event Logs/incident_event_log.csv`, the UCI "Incident management process enriched event log"
(ServiceNow instance of an IT company; Amaral et al. 2018): 24,918 tickets, 141,712 rows, 36 columns,
Feb 2016 – Feb 2017. Every row is one **update of the ticket record**: the ticket's state after the
update (`incident_state`), who made it (`sys_updated_by`), when (`sys_updated_at`, minutes), plus the
assignee, team, priority, contact type, SLA flag and counters. All identities are anonymised per column
("Updated by 21", "Resolver 89", "Resolved by 149"), so the same person cannot be matched across columns.

Profile (from the screen and the Phase 2 profiling):
- 98% of the tickets (24,437) were opened 1 Mar – 31 May 2016; the other months have 5–94 each.
  In that window: 334 new tickets per weekday (266 per calendar day), about 1,300–1,400 open.
- States: New → Active (48%), → Resolved (39%), → Awaiting User Info (12%); Active → Resolved (75%),
  → Awaiting User Info (23%). Awaiting User Info: 5,471 tickets, median 3.7 d, p90 18 d; afterwards 80%
  resolved, 20% back to Active. Awaiting Vendor (259 tickets, median 26 d), Awaiting Problem (247, 3.3 d),
  Awaiting Evidence (38 rows), "-100" (5 rows).
- *Closed* follows *Resolved* after 5 days (p10 5.0, p50 5.0, p90 7.4 d); `Updated by 908` makes 98.7%
  of the closings and 25% of all updates: the system.
- 751 people make updates, about 110 per weekday; the top 20 make 52% of the human updates.
  38% of tickets change team at least once (`reassignment_count` > 0 for 46%).
- Human updates by hour: 8–18 h with a lunch dip; 6% between 19 and 7 h. Mon–Fri, Saturday/Sunday ~5%.
- 99% of tickets come in by phone; priority is "3 – Moderate" for 95%.
- **`made_sla` is not usable as a deadline:** tickets count as missed after 0.0 h and as met after
  738 h, and Critical/High tickets almost never meet it (1.9% / 0.5%). The rule behind the flag is not in
  the log.

Decisions (user, 2026-12-01):

1. **Cases and window.** A case is a ticket. Only tickets opened 1 Mar – 31 May 2016 (24,437).
2. **End = first resolution.** A case ends at its first update to *Resolved* (or *Closed* without
   *Resolved*). The automatic *Closed* 5 days later and reopens (1%) are dropped. Note: this end is the
   state change, not the log's `resolved_at` field; time to resolution is therefore median 0.47 d
   (p90 14.2 d), against 0.9 d (p90 15.6 d) from `resolved_at`. The difference is checked in Phase 3.
3. **Stages = ticket states:** `new` (first handling), `active` (working on the solution),
   `awaiting_user` (the D3 detour), `awaiting_vendor` and `awaiting_problem`. Awaiting Evidence and
   "-100" keep the state before. Every stage has one work item (`Work <stage>`); the two vendor/problem
   items are **workerless**: their updates take their (estimated) time without a worker, so these stages
   are waits.
4. **Work durations: start-time repair as for BPIC 2019, worker = `sys_updated_by`.** An update by a
   person is the completion of a work step **in the state the ticket was in before the update** (the
   update that moves a ticket from New to Active is the triage work of New). Its start is estimated as
   the latest of the ticket's previous event (its opening or previous update), the same person's
   previous update, and the start of their working day (8:00; the 5% quantile of the hour of human
   updates, 8:03; the 1% quantile, 1:24, lies in the night tail). Updates of one person in the same
   minute on different tickets form a simultaneous batch whose duration is split evenly (Martin et al.);
   several updates of **one ticket** by one person in the same minute are one work step (the first one
   is kept). Steps of zero length (the update falls in the same minute as the ticket's previous event)
   carry no work time and are dropped (5,016). No concurrency oracle: the process is sequential, so
   enablement is the previous event. `Updated by 908` = system (no work). The log has no true start
   times, so the estimate cannot be checked on it; it rests on the check on BPIC 2017 / BPI 2012
   (Phase 2 of BPIC 2019 above). Result: 82,462 work steps, all paired by the miner (see the Phase 3
   corrections below).
5. **Worker pool and volume (option 1).** See below.
6. **Deadlines:** p90 of case age at stage exit, as for the other logs (not `made_sla`).
7. **D1 and D2** are decided in Phase 5. D3 = the Awaiting User Info detour. Candidates: D2 a telephony
   outage (99% of tickets come in by phone; substitute = self-service / e-mail); D1 has no natural
   failing step yet.

**Decision 5 in detail: top 10 per work item, scale 48.3% (user, option 1, 2026-12-01; replaced on 2026-12-02 by the top-3 pool of the other logs, scale 28.5%, see Phase 5).** The other logs
use the top-3 workers per work item and simulate the full volume (BPIC 2019: 10% of it). In this log the
work is spread over many people: the same few lead every work item (new: 44, 60, 131; active: 60, 44,
131; awaiting_user: 60, 44, 573), so top-3 gives a pool of only **5 people**. The rule used here:

- **Pool:** the top *k* workers per work item (by number of work steps; union over the three human work
  items), **k = 10 → 18 workers** (44, 60, 109, 129, 131, 133, 135, 213, 214, 241, 265, 429, 533, 573, 713,
  777, 859, 974), present on a median 98% of the weekdays of Mar–May.
- **Scale = the pool's share of the log's work steps:** the simulator generates that share of the mined
  arrival rate. Every simulated work step is done by a pool worker at that worker's own mined step
  duration, so with this scale each pool worker handles on average as many steps as in the log and
  carries the same estimated workload. For k = 10 the share is **48.3%** (scaled arrivals 128.6 per
  calendar day).
- Check (Phase 3): the pool does 425 steps / 78 h of work per day in the simulation against 413 steps /
  70 h in the log (Mar–May, per calendar day); utilisation 0.41.

| k | Pool | Pool's share of work steps = scale | (share of work hours) |
|---|---|---|---|
| 3 | 5 | 28.5% | 10.0% |
| 5 | 8 | 33.7% | 14.6% |
| **10** | **18** | **48.3%** | 27.1% |
| 15 | 29 | 60.5% | 38.2% |

Why k = 10 and not 3: with top-3 the rule gives 28.5% of the volume, ~500 open tickets (Little's law,
below), and a core of 5 people; k = 10 gives ~860 open tickets (one ticket = 0.12 pp of Q, BPI 2012 has
~750 open cases) with a core of 18 regular workers. Larger k would add volume but make the pool less of a
constrained core. The escalation team is drawn, as in the other logs, from the next-ranked workers
outside the pool. This deviates from the top-3 rule of the other logs and is reported as such: in
BPIC 2017 the top-3 pool did a much larger share of the work.

Corrections on the way (same day):
- *Presence.* The first estimate put each worker's presence over the whole log span (Mar 2016 – Feb
  2017), although 97% of the work lies in Mar–May, which made every presence ~3× too low (person 44:
  115 days with work, 66 weekdays in Mar–May). The miner now takes an optional `presence_window` from
  the activity map (here 1 Mar – 1 Jun 2016); without it presence is measured as before (other logs
  unchanged).
- *Scale by hours → by steps.* The scale was first set to the pool's share of the work *hours* (28.7%,
  then 19 workers). Phase 3 showed utilisation 0.12: the simulator gives the pool all steps at the pool's
  own durations, and the pool members are the fast, frequent updaters (52% of the steps, 29% of the
  hours), so the hours rule undercounts their load. The steps rule above fixes this.

**Files (Phase 2).** `python3 -m loan_model.prepare_incident` (reads the CSV, writes
`tmp_loan_training/incident_events.parquet` with estimated start events and `incident_events_targets.json`
with the open-ticket target), then `python3 -m loan_model.mine_stage_model --map
"../../Module 1/artifacts/incident_activity_map.json" --out "../../Module 1/artifacts/incident_stage_model.json"`.
Pool and scale: `--pool-k 10` for validation/calibration, `simulation_scale` 0.483 in the activity map.
Opt-in miner keys used: `presence_window`, `mean_preserving_top_bin` (Phase 3).

**Mined model.**
- Arrivals 266.2 per day (scaled: 128.6); open-ticket target from the log median 1,326 (p10 1,193,
  p90 1,714; biased low, see Phase 3), measured daily at noon, mid-Mar to mid-May, from opening to first
  resolution.
- Routing (first visit): new → active 58%, → resolved 33%, → awaiting_user 9%, → vendor / problem 0.3%
  each; active → resolved 76%, → awaiting_user 22%, → vendor / problem 1% each; awaiting_user → resolved
  80%, → active 19%; awaiting_vendor → resolved 73%; awaiting_problem → resolved 63%.
- Estimated work per step (median / p90): new 4 / 31 min, active 4 / 74 min, awaiting_user 5 / 131 min
  (vendor 6 / 324, problem 14 / 294, workerless). 213 people with ≥3 work steps (187 qualified for new,
  188 for active, 154 for awaiting_user).
- Deadlines: new 3.9 d, active 13.8 d, awaiting_user 28.0 d, awaiting_problem 53.0 d, awaiting_vendor
  209.9 d.
- Calendar Mon–Sat, 8–23 h (the 99% quantile of work starts; the evening tail), Saturday 1.4% of the work.
- Outcome: every ticket of the window is resolved (or closed); time to resolution p10 0.0 d, p50 0.47 d,
  p75 5.5 d, p90 14.2 d, mean 6.69 d.

**Phase 3 (simulator + validation), 2026-12-01.** `python3 validate_loan_model.py --model
"../../Module 1/artifacts/incident_stage_model.json" --pool-k 10` (3 seeds × 240 days, 4.4 s per run;
`tmp_loan_training/validate_incident_pool10.{log,json}`). No simulator changes; three corrections in
preparation and mining (below).

| Check | Simulated | Log | |
|---|---|---|---|
| time to resolution KS | 0.082 | — | ok |
| time to resolution mean | 6.71 d | 6.69 d | ok |
| time to resolution p50 | 0.83 d | 0.47 d | limitation 3, see below |
| time to resolution p90 | 15.2 d | 14.2 d | ok |
| p25 / p75 / p95 | 0.02 / 5.6 / 27.9 d | 0.01 / 5.5 / 26.9 d | |
| share > 30 d / > 60 d | 5.0% / 2.1% | 4.4% / 2.1% | |
| resolved share | 1.000 | 1.000 | ok |
| arrivals per day (scaled) | 128.0 | 128.6 | ok |
| open tickets (median, days 60–240) | 837 | 640 (1,326 × 0.483), Little's law 859 | ok vs Little, see below |
| visit p50 / p90: new | 0.02 / 3.4 d | 0.01 / 3.9 d | |
| active | 0.20 / 8.1 d | 0.10 / 8.0 d | |
| awaiting_user | 3.4 / 19.6 d | 3.7 / 17.2 d | |
| awaiting_vendor | 23.0 / 72.7 d | 26.0 / 129 d | limitation 4, see below |
| awaiting_problem | 3.5 / 44.0 d | 4.0 / 49.6 d | |
| pool utilisation (work / shift time) | 0.41 | | |
| pool work per day | 425 steps, 78 h | 413 steps, 70 h | ok |
| queueing for a worker, share > 1 h | new 7%, active 8%, awaiting_user 12% | | |

Gaps found and how they were handled (user asked to look into each, 2026-12-01; 1 and 2 fixed, 3 and 4 kept as limitations):

1. **Pool load (utilisation 0.12 at first).** Two causes. (a) The miner lost 22% of the work steps: two
   updates of one ticket by one person in the same minute got one start (simultaneous batch) and only one
   was paired, with half the time; and back-to-back steps (step 2 starts when step 1 completes) were sorted
   start-before-complete at equal times, so step 2 opened before step 1 closed and replaced it.
   `prepare_incident.py` now keeps one step per ticket, person and minute, drops zero-length steps and
   sorts completions before starts at equal times: 82,462 of 82,462 steps are paired. (b) The scale rule
   by hours undercounted the pool's load (see decision 5): now by steps. Result: utilisation 0.41, pool
   work 78 vs 70 h per day.
   *Open point for BPIC 2019:* `prepare_bpic2019.py` sorts starts before completions at equal times as
   well; whether it loses steps the same way has not been checked (its model and agents are unchanged).
2. **Open tickets (1,022 against 640 after fix 1).** The log's target is biased low: the extract
   contains only tickets opened from 1 Mar (the older long-running ones are missing on 15 Mar) and
   arrivals fall over the window (Mar 8,995, Apr 7,934, May 7,508), so the log's open count falls from
   1,718 on 15 Mar to ~1,180 in May. The right target is Little's law on the log's own numbers:
   265.6 arrivals/day × 6.69 d = 1,778 open, scaled **859**. The simulation obeyed Little's law at its
   own mean, 8.4 d: visits per ticket matched the log exactly (new 1.00, active 0.63, awaiting_user 0.23,
   vendor / problem 0.01), the extra time was in the visits' long tails. Cause: the simulator samples the
   101 mined quantiles by inverse CDF with linear interpolation, so the top 1% of a wait averages
   (p99 + maximum) / 2; with a single extreme maximum (e.g. a gap of 143 d) the top 1% supplied 30–70% of a
   wait's sampled mean. Fix (opt-in activity-map key `mean_preserving_top_bin`, other logs unchanged):
   the miner replaces the maximum by the value that gives the top bin the log's own mean above p99
   (2 · mean − p99); quantiles up to 99% are unchanged. Result: mean time to resolution 6.71 d (log
   6.69), open tickets 837 (Little 859). Open tickets by simulated day: 639 (day 30), 732 (45), 749 (60),
   780 (90), then ~810–880. *For Phase 4:* the episodes' 40-day warm-up ends at ~700 open tickets,
   ~15% below the level; a 60-day warm-up would be closer.
3. **Median time to resolution (0.83 against 0.47 d).** Off-hours tickets, not a simulator fault. For
   tickets opened on weekdays 8–19 h (84% of the tickets) the simulation matches: resolved within 0.47 d
   49.9% vs 48.1%, within 2 h 36.5% vs 39.2%. Tickets opened at night or on weekends (16%) are resolved
   within 2 h in about half the cases in the log (weekday 19–23 h 53%, 0–8 h 51%, weekend 51%), in the
   simulation in 31%, 17% and 9%: the log has an off-hours service, while all simulated workers share one
   calendar (Mon–Sat, 8–23 h). Between 0.25 d and 1 d the curve is flat (8% of tickets), so these 16%
   move the median by 8 h. **Kept as a limitation (user, 2026-12-01).** Why it hardly matters for the
   experiment: a ticket is off track only after its stage deadline (new 3.9 d, active 13.8 d), which a
   delay of a few hours up to a weekend almost never crosses, so Q(t) and Loss barely change; D1–D3 last
   72–120 h and do their harm over days. KS, mean and p90 are within tolerance. A fix would need separate
   shift calendars per worker in the shared simulator (opt-in possible). Check in Phase 4: Q(t) and Loss
   with and without the off-hours tickets.
4. **awaiting_vendor p90 (72.7 against 129 d).** A rare stage (246 visits, 1% of tickets). In the log
   its long visits are long in every part: visits with 1 work step take p50 17.9 d, with 4+ steps 110.5 d.
   The simulator draws each wait of a visit independently from the pooled distribution, so the sums are
   narrower than the log's. **Kept as a limitation (user, 2026-12-01): independent waits within a visit.**
   Why it hardly matters: the stage holds 1% of the tickets and its deadline is 210 d, so these tickets
   are almost never off track and add almost nothing to Loss; the D3 detour is awaiting_user, not
   vendor; the overall tail matches (2.1% of tickets > 60 d in both). A fix would need correlated waits
   within a visit (e.g. one fast/slow class per visit) in the shared simulator.

**Accepted (user, 2026-12-01)** with gaps 3 and 4 as limitations.

**Phase 4 (Q(t), Loss), 2026-12-01.** `RIMS_LOG=incident python3 calibrate_loan_resilience.py --pool-k 10
--warmup 60` (16 seeds × 120 days after a 60-day warm-up, user's choice instead of 45; 55 s;
`incident_pool10_resilience_calibration.json`, log `tmp_loan_training/incident_calibration_q.log`).
`loan_model/logs.py` knows the log as `RIMS_LOG=incident`. No code changes: Q(t) and the Loss are generic.

| | Incident | Consulta | BPI 2012 | BPIC 2017 |
|---|---|---|---|---|
| Q mean (undisrupted) | **0.596** | 0.771 | 0.819 | 0.903 |
| Q daily sd | 0.024 | 0.045 | 0.014 | 0.010 |
| Q daily p1 | 0.545 | 0.671 | 0.788 | — |
| baseline Loss per day | 0.40 Q-day | 0.23 | 0.18 | 0.10 |
| open cases | ~840 | ~91 | ~750 | ~1,900 |
| delay expiries | none (no timer) | none | 1.24/day | — |

- **Q is low: 40% of the open tickets are off track in normal operation.** The same definition gives a
  similar level in the log itself: computed directly on the log (open tickets daily at noon, age against
  the deadline of the current stage), Q is 0.82 in the first week of the window and falls to 0.52 in its
  last week (mean 0.62; late Apr – mid May 0.53), because the extract starts empty on 1 Mar and fills up
  with old tickets. The simulation's 0.59 lies between; the log never reaches a steady state.
- Why so low: time to resolution is heavy-tailed (median 0.47 d, mean 6.7 d), so the open tickets at any
  moment are mostly the slow ones, and many of them are past the p90 exit age of their stage (the same
  length bias as in the other logs, much stronger here).
- Off track by stage (simulation days 60–180 vs log late Apr – mid May): new 60% vs 58%, active 44% vs
  48%, awaiting_user 27% vs 37%, awaiting_problem 9% vs 19%, awaiting_vendor 0% vs 0%. Open tickets by
  stage: new 27% vs 27%, active 37% vs 40%, awaiting_user 30% vs 31%, awaiting_problem 2% vs 2%,
  awaiting_vendor 4.1% vs 0.7% (the log's vendor tickets are still accumulating from 1 Mar).
- Noise: one ticket = 0.12 pp of Q; the daily sd (0.024) is between the loan logs and Consulta. The
  do-nothing twin removes this noise from the reward, as in the other logs.
- **Limitation 3 check (off-hours tickets).** Q over all open tickets vs Q without the tickets opened at
  night or on weekends: log 0.566 vs 0.552 (+0.014), simulation 0.593 vs 0.589 (+0.004). In the
  simulation these tickets stay open longer (16.5% of the open tickets vs 8.4% in the log), but they
  move Q by only ~0.01. Confirmed as a minor limitation.

**Phase 5 (disruptions), 2026-12-01/02.** Disruption config `incident_disruptions.json` (user's choice
D1 option A, D2 option A): D1 assignment/routing outage (blocks new → active; substitute = manual dispatch
by a service-desk worker with 20% misrouting rework; escalate = backup worker dispatches), D2 telephony
outage on user follow-up (blocks Work awaiting_user; substitute = e-mail / portal, +24–72 h), D3
missing-information surge (active → awaiting_user × 1.5, user's reply held up 72–168 h). Same actions,
masks (D1/D2: do-nothing, substitute, escalate; D3: do-nothing, retry, reassign, escalate), costs and
lengths as the other logs. Episodes: warm-up 60 d, horizon 50 d. Check scripts (not part of the pipeline;
run from `Modules 2-3/RIMS_DRL-main` with `RIMS_LOG=incident`) in `incident_phase5_checks/`:
`incident_harm.py` (harm curves and always-x), `incident_counts.py [scenario ...]` (off-track and open
ticket-days), `incident_deadlines.py` (deadline variants), `sla_clock.py <csv>` (made_sla clocks); their
outputs in the local `tmp_loan_training/incident_phase5_*.log`.

**Result: all three shocks lower the share-based Loss, although they clearly harm tickets.** Do-nothing
minus its zero-length twin, 16 seeds (top-10 pool):

| | Decisions / episode | Extra Loss at day 50 (Q-days) | Recovery actions vs do-nothing |
|---|---|---|---|
| D1 routing outage | 492 | −0.160 ± 0.048 | substitute +0.103, escalate +0.026 (worse) |
| D2 telephony | 176 | −0.107 ± 0.030 | substitute +0.007, escalate +0.023 (worse) |
| D3 user-info surge | 88 | −0.209 ± 0.038 | retry +0.107, reassign +0.135, escalate +0.109 (worse) |

Counted directly (8 seeds, 50 d after onset), the same shocks add **+133 ± 32 / +68 ± 26 / +105 ± 37
off-track ticket-days**, but **+747 / +409 / +724 open ticket-days**, of which only 18% / 17% / 14% are
off track, against 39% of the open ticket-days in normal operation. Q is a share, so the extra, mostly
on-track tickets a shock holds open raise Q and lower the Loss; every recovery action that releases them
looks harmful. An agent would learn to do nothing.

**Why the loan logs do not have this problem.** A shock adds share-based harm only if the cases it holds
back are off track more often than the average open case. In BPIC 2017 / BPI 2012 the normal off-track
share is low (~10% / ~18%), the deadlines sit close to every case's pace (cycle time median 19 d, p90
35 d), and a delay carries forward through the later customer waits, so the held-back cases end up off
track far more often than average (+370–450 off-track case-days per shock). In the incident log most
tickets are fast and far from their deadlines (median 0.47 d against deadlines of 3.9–28 d), while the
40% off track in normal operation are a separate group of very slow tickets that a shock does not create.

**Tests (user asked to keep the experimental design and check alternatives):**
1. *Pool size.* Top-3 pool as in the other logs (5 workers: 44, 60, 131, 429, 573), scale = their share
   of the work steps, **28.5%** (`--pool-k 3`; activity map and `logs.py` switched,
   `incident_pool3_resilience_calibration.json`). Validation as good as top-10: open tickets 493 (Little's
   law at this scale 507), mean and p90 time to resolution ok, utilisation 0.53. Normal Q 0.598 (top-10
   0.596); D1–D3 extra Loss −0.2 / −0.1 / −0.2 Q-days, extra off-track ticket-days +89 ± 29 / +42 ± 18 /
   +63 ± 20. The pool is not the cause.
2. *Deadline variants* (8 seeds each). `made_sla` was checked first as a per-ticket deadline (as the
   payment due date in BPIC 2019): it is a verdict written at closing (9,154 of its 9,215 "false" values
   are on the Closed row), and no fixed limit on the resolution time reproduces it under any clock (wall
   clock, without Awaiting states, business hours, both): best agreement 90% for Moderate (91 h), and
   Critical/High tickets are "missed" even after 1 h.

   | Deadlines | Normal Q | D1 | D2 | D3 (extra Loss, Q-days) |
   |---|---|---|---|---|
   | p90 of age at stage exit (current, 3.9–210 d) | 0.61 | −0.171 ± 0.052 | −0.105 ± 0.034 | −0.216 ± 0.042 |
   | p90 of the open tickets' age per stage (~50 d) | 0.92 | −0.046 ± 0.012 | −0.010 ± 0.007 | −0.046 ± 0.012 |
   | one 91 h deadline per ticket (best `made_sla` fit) | 0.27 | −0.221 ± 0.047 | **+0.062 ± 0.014** | **+0.106 ± 0.034** |

   Loose deadlines give a healthy normal Q but no delay crosses them (1–13 extra off-track ticket-days);
   the tight 91 h deadline turns D2 and D3 positive but leaves 73% of the tickets off track in normal
   operation, and D1, which holds brand-new tickets, stays negative. No deadline level works for all three.
3. *D1 option B* (resolution step outage: tickets cannot be set to Resolved from any stage; substitute =
   resolution sent by e-mail at once; escalate = backup worker resolves): extra Loss **−0.231 ± 0.037**,
   +61 ± 16 off-track and +603 ± 138 open ticket-days, only 10% of them off track. Most tickets reach
   Resolved young (half within 0.47 d), so "end of life" is not "close to the deadline" here (unlike
   BPIC 2019, whose items reach the payment run after weeks).

**Incident log dropped (user, 2026-12-02).** Every shock definition tried (D1 options A and B, D2 option
A, D3) holds back ordinary tickets, which in this log are fast and far from their deadlines; under the
share-based Q that always dilutes, whatever the pool, the scale or the deadline level. Reported as a
documented negative case, together with Consulta, with a general finding: **the share-based Q needs a low
off-track share in normal operation and shocks that push the delayed cases past their deadlines; when a
shock mainly holds young, on-track cases open, the share rises and the Loss gets the wrong sign.** The
Consulta explanation (small process, ~90 open cases) is a special case: the incident log has ~500–840
open tickets and fails for the same reason. Kept in the repo as evidence: preparation script, activity
map, stage model (top-3), calibration, disruption config (D1 A, D1 B, D2, D3) and the Phase 5 logs.

#### Fifth log: BPI Challenge 2013 (Volvo IT incidents), feasibility check passed (2026-12-02)

`Event Logs/BPI_Challenge_2013_incidents.xes`: 7,554 incidents, 65,533 status changes (sub-statuses
In Progress, Awaiting Assignment, Assigned, Wait – User / Implementation / Vendor / Customer, Resolved, In
Call, Closed), 1,440 named people in 649 support teams (Sweden 32%, Poland 22%, India 13%, Brazil 10%, USA
7% of the human events), `Siebel` = system (9.4% of the events). 96% of the incidents were opened 1 Apr –
6 May 2012; every incident in the log is completed by 22 May 2012 (completed-only extract). Time to the
first completion (Resolved or In Call): median 0.17 d, p90 12.8 d, mean 3.8 d.

**Delay-shift test on the log (before building).** Because the incident log failed on the share-based
Q, every case that passes the point a shock hits was shifted by 96 h (do-nothing) on the log itself, and
the off-track share of the extra open time was compared with the normal off-track share (age against
p90 exit-age stage deadlines). Validation on the incident log: 0.25 / 0.13 / 0.14 against 0.44 normal
(the simulation had found 0.14–0.19, all below, i.e. the wrong sign). BPI 2013: normal 0.196; D1 at the
assignment queue **0.251**, D2/D3 at Wait – User **0.222**, D1 option B at the end 0.165. D1 and D2/D3
pass, narrowly (script `incident_phase5_checks/delay_shift.py`).

**Build (as for the incident log, top-3 pool).**
- `loan_model/prepare_bpi2013.py`: incidents opened from 1 Apr 2012, from the first event (synthetic
  zero-length stage `opened`) to the first completion; stages queued (Awaiting Assignment), assigned,
  in_progress, wait_user (D3 detour), wait_other (other waits, workerless); a status change by a person
  is work in the stage before it, starts estimated (start-time repair with calendar from 6:00 Stockholm
  time, the 5% quantile of human events, and batches); one step per incident, person and minute; zero-length
  steps dropped (2,275); 40,780 work steps. Activity map `bpi2013_activity_map.json`, stage model
  `bpi2013_stage_model.json` (816 people with ≥ 3 steps), `RIMS_LOG=bpi2013` in `logs.py`.
- Miner: logs shorter than 90 days measure the open cases over the whole span (the override file gives the
  target); other logs unchanged.
- Routing (first visit): opened → in_progress 84%, → queued 15%; queued → in_progress 99%; in_progress →
  queued 44% (back to the assignment queue: hand-over between teams), → completed 40%, → wait_user 7%,
  → wait_other 5%, → assigned 4%; wait_user → completed 43%, → in_progress 36%, → queued 15%.
- Deadlines (p90 age at stage exit): queued 7.3 d, in_progress 8.1 d, assigned 12.2 d, wait_other 14.9 d,
  wait_user 16.0 d.
- **Top-3 pool: 6 people (Brecht, Cezary, Krzysztof, Marcin, Marika, Pawel); scale 9.1%** (user,
  2026-12-02): ~19 incidents per day, ~70 open. Rule for all logs: full volume unless the top-3 pool
  cannot carry it; then reduce the volume until the pool's load is comparable to the other logs.
  BPIC 2017 and BPI 2012 run at full volume (their top-3 pools did 28% / 48% of the logged work steps, so
  they carry ~3.5× / ~2× their logged load; BPI 2012 utilisation 0.44); BPIC 2019 runs at 10% for speed
  only (~53,000 open items; its pool then carries ~0.25× its logged load, utilisation 0.33). In BPI 2013
  the work is spread over 816 people and the pool did only 9.1% of the work steps: at full volume it would
  face ~11× its logged load (utilisation ~4.5, unbounded queues). At 9.1% each pool worker carries its
  logged load and the utilisation is 0.41, as in BPI 2012 (0.44) and close to BPIC 2019 (0.33). A 19%
  scale (twice the volume) was considered and not used: utilisation ~0.85, busier than any other log.
  Consequence: a small process (Consulta ~90 open cases).

**Validation** (`validate_loan_model.py --pool-k 3`, 3 seeds × 240 d): time to completion p90 12.4 vs
12.8 d, p75 5.0 vs 5.1 d, median 0.34 vs 0.17 d (the off-hours effect of the incident log, calendar
Mon–Fri 6–23 h), KS 0.114; arrivals 18.8 vs 19.3 per day; open incidents 69 against Little's law 73
(the log's 90 is biased by the completed-only, five-week extract); stage visits close (wait_user p50 / p90
1.04 / 9.75 vs 1.04 / 9.97 d); utilisation 0.41.

**Q (Phase 4)** (`calibrate_loan_resilience.py --pool-k 3 --warmup 60`): Q mean **0.781**, daily sd 0.051,
p1 0.655; baseline Loss 0.22 Q-day per day. As noisy as Consulta (one incident = 1.4 pp of Q).

**Disruptions (Phase 5)** (`bpi2013_disruptions.json`, mapped as for the incident log): D1 assignment
outage (queued → in_progress; substitute = manual dispatch by a pool worker with 20% rework; escalate =
backup worker dispatches), D2 telephony outage on user contact (Work wait_user; substitute = e-mail,
+24–72 h), D3 missing-information surge (in_progress → wait_user × 1.5, reply held up 72–168 h); same
actions, masks, costs and lengths; warm-up 60 d, horizon 50 d.

| | Decisions / episode | Extra Loss at day 50 (Q-days) | Extra off-track ticket-days | Off-track share of the extra open time |
|---|---|---|---|---|
| D1 | 81 | **+0.342 ± 0.207** | +75 ± 30 | 0.32 |
| D2 | 41 | **+0.196 ± 0.112** | +45 ± 17 | 0.30 |
| D3 | 42 | **+0.323 ± 0.228** | +76 ± 25 | 0.29 |

(16 seeds, do-nothing minus its zero-length twin; normal off-track share 0.22.) **All three shocks do
measurable harm with the right sign**, and every recovery action reduces it (Loss at day 50 vs
do-nothing): D1 substitute −0.272 ± 0.166, escalate −0.086 ± 0.057; D2 substitute −0.113 ± 0.071, escalate
−0.131 ± 0.062; D3 retry −0.131 ± 0.123, reassign −0.219 ± 0.144, escalate −0.243 ± 0.147. The harm builds
up by day 30–40 and stays flat to day 90, so the 50-day horizon holds it. In the first days D1–D3 still
lower the Loss (the held-back incidents are young and dilute the share) before the delayed incidents
cross their deadlines.

**Weak points:** small process (~70 open incidents, 41–81 decisions per episode against hundreds in the
other logs) and noisy Q (Loss_base intervals ± 50–70% on 16 seeds); five-week, completed-only extract
(validation against the log is weaker); off-hours resolutions not modelled (median time to completion).

**Phase 8 calibration (2026-12-02).** `RIMS_LOG=bpi2013 calibrate_loan_resilience.py --pool-k 3 --scenarios
--seeds 0..63` (76 s; `tmp_loan_training/bpi2013_calibration_scenarios_64.log`): own Loss_base per shock,
as for BPIC 2017 / BPIC 2019 (all three clearly positive, of similar size): D1 0.286 Q-days (sd 0.298,
N 71), D2 0.131 (sd 0.165, N 35), D3 0.218 (sd 0.342, N 37); Loss_normal 10.82 Q-days per 50 d.

**Phase 7 (environment), 2026-12-02.** `LoanEnv` runs unchanged in structure: 6 smoke episodes with random
masked actions (twin on, β = 0.5) took ~1.5 s each including the twin (BPIC 2017 ~12 s), 44–132 decisions.
One observation fixed without changing the other logs: the Q features are `(Q − 0.85) / 0.15`, built for
Q ≈ 0.82–0.90; BPI 2013 runs at Q ≈ 0.78 (p1 0.65) and clipped at −1. The centre is now per log
(disruption config `observation.q_center`, default 0.85; BPI 2013 0.78): `q` mean +0.07 (−0.58..+0.65),
`rolling_q` −0.02, never clipped. `open_cases_scale` 200 (~70 open incidents): mean 0.39.

**Phase 8 baselines** (64 episodes per shock, seeds 200–263, `tmp_loan_training/bpi2013_bench_baselines_s200x64.*`),
objective (lower is better, do-nothing = 1):

| Policy | D1 | D2 | D3 | Overall | vs do-nothing |
|---|---|---|---|---|---|
| do-nothing | 1.000 | 1.000 | 1.000 | 1.000 | — |
| always retry | 1.000 | 1.000 | 0.548 | 0.849 | −0.151 ± 0.103 |
| always reassign | 1.000 | 1.000 | 0.243 | 0.748 | −0.252 ± 0.105 |
| always substitute | 0.498 | 0.597 | 1.000 | 0.698 | −0.302 ± 0.109 |
| always escalate | 0.845 | 0.558 | 0.528 | 0.644 | −0.356 ± 0.148 |
| greedy | 0.726 | 0.822 | 0.763 | 0.770 | −0.230 ± 0.075 |
| **rule (urgent < 7 d)** | **0.167** | **0.146** | **−0.055** | **0.086** | **−0.914 ± 0.155** |

- The rule is by far the strongest baseline in every shock (overall 0.086); every always-x baseline helps
  (0.64–0.85), but far less. Unlike the incident log, every action reduces the harm.
- Decisions per episode 46–51 (loan logs 225–595), so the agent learns from few decisions per episode.

**Phase 9 (training), 2026-12-02/03.**
- *Seed 0 without a price* (`bpi2013_loan_ppo_w1_s0_case_b0.5_noprice_100k`, 105k steps, 50 min). Evaluation
  0.153 (31k), 0.173 (62k), 0.151 (93k). Benchmark (64 episodes per shock, best checkpoint 92k): overall
  0.423, **significantly worse than the rule in every shock** (D1 +0.368 ± 0.100, D2 +0.332 ± 0.209, D3
  +0.312 ± 0.242, overall +0.337 ± 0.111), far better than do-nothing (−0.577 ± 0.169). Loss ratio 0.163 vs
  the rule's −0.040, cost ratio 0.260 vs 0.126: it acts on almost every incident (D1 do-nothing 2.0 of 88)
  and escalates 1.5–3× as often as the rule (D1 31.9 vs 21.2, D2 20.7 vs 6.9, D3 25.1 vs 13.3), never retries
  in D3 (rule: retry 23.0).
- *The evaluation cannot rank checkpoints in this log.* The objective varies by sd ≈ 1.2 per episode (rule
  1.1), so 24 evaluation episodes give a 95% interval of ±0.48: on 8 evaluation seeds per shock with the
  benchmark's computation the agent scores 0.695 and the rule 0.299 (benchmark 0.423 / 0.086). Paired
  differences on 64 episodes stay usable (±0.10–0.11). All checkpoints are equal on the benchmark (31k
  0.414, 61k 0.434, 92k 0.423, final 0.424; D3 identical, 0.257): the policy settled by 31k. For BPI 2013
  the final model is used, as for BPIC 2017.
- *Why the rule is so strong here.* The rule (slack < 7 d: escalate / substitute in an outage, escalate /
  reassign in the surge; otherwise wait, or retry in the surge) leaves the incidents with large slack
  alone and acts only on the few close to their deadline, with the cheapest fitting action. With 35–71
  decisions per episode each action weighs heavily in the cost ratio (Σκ / N), so restraint pays. Both
  policies get the same decision points: the SLA alert (second decision at 48 h slack) is part of the
  simulator, and the rule received none (it acts on the urgent cases at once; the cases it leaves have too
  much slack to reach 48 h within the outage), the agent 1.9–2.2 per episode.
- *Shadow price* (`measure_shadow_price.py --seeds 64`, seeds 300–363, under the unpriced final model): D1
  +0.203 (95% −0.011..+0.426), **D2 +0.620 (+0.096..+1.220)**, D3 +0.991 (−0.038..+2.079); stored as
  point estimates (option A, user, as BPIC 2017).
- *Seed 0 with the price* (`bpi2013_loan_ppo_w1_s0_case_b0.5_price_70k`, 74k steps, 40 min; 70k chosen by
  the user since training had settled by ~30k). Evaluation 0.097 (31k), 0.041 (62k). Benchmark:

  | | Rule | Without price (final) | With price (final) | Price − no price | Price − rule |
  |---|---|---|---|---|---|
  | D1 | 0.167 | 0.540 | 0.408 | **−0.132 ± 0.057** | **+0.241 ± 0.081** |
  | D2 | 0.146 | 0.475 | 0.276 | **−0.198 ± 0.095** | +0.130 ± 0.173 |
  | D3 | −0.055 | 0.257 | 0.030 | −0.227 ± 0.314 | +0.085 ± 0.328 |
  | Overall | 0.086 | 0.424 | 0.238 | **−0.186 ± 0.111** | **+0.152 ± 0.126** |

  Checkpoints: 31k 0.319, 61k 0.222, final 0.238 (improved from 31k to 61k, mostly in D2, then flat). The
  price halves the gap to the rule; D2 and D3 are no longer significantly worse (D3 escalations 25.1 → 4.3
  per episode, reassign instead), D1 stays significantly worse: its price is small and the agent now
  substitutes nearly every incident (72.2 per episode, do-nothing 0.5; rule waits on 29.9), and substitute
  carries no price. Loss ratio 0.043, cost ratio 0.195.

Next (pending the user): seeds 1 and 2 with the price, as for the other logs.

**BPI 2013 given up (user, 2026-12-03).** The agent stays worse than the rule; kept as a documented
negative case (results in `training_results.md`, entry 4).

#### Candidate logs considered and rejected (2026-12-06)

**BPI Challenge 2018 (EU direct payments, Germany).** 43,809 applications, 2.51 M events, application
years 2015–2017. Rejected on the profile alone, without building:
- one arrival wave per year (99% of the applications start in April–May), not a continuous stream;
- cases last 9 months (median 267 d, p90 622 d), so a 72–120 h shock is negligible;
- payment is one batch run per year (2015 paid in Feb 2016, 2016 in Jan 2017, 2017 in Jan 2018), so
  lateness is decided per year, not per case;
- user `727350` has 749k events (30% of the log, ~5,600 per day): a batch account under a human-looking
  id; 57% of the remaining human-looking events are marked automatic;
- strongly seasonal human work (≈1k events in May, 47–67k in December).

**sp2020.csv (device repair).** 23,906 repair cases, 178k events, Jan 2018 – Jun 2019, ~44 devices
received per day; columns case, activity, timestamp, `REPAIR_IN_TIME_5D`, device type, service point;
**no resource column**.
- Mined: `REPAIR_IN_TIME_5D` is exactly InDelivery − DeviceReceived ≤ 5 calendar days (100% agreement),
  a real per-case deadline; 35% of the cases meet it. Two paths: 63% received → repaired → shipped;
  37% received → diagnosed → quote sent (Transmission) → customer approves (median 20 h) → repaired →
  shipped (14% in time). StockEntry happens on the shipping day (outgoing stock, not a wait for parts).
  InDelivery, Letter and StockEntry carry only a date. Workshop calendar Mon–Sat 7–16 h.
- Without workers the start-time repair used for BPIC 2019 (start = max(enablement, availability)) loses
  its availability part and falls back to the naive estimate (on BPI 2012: 17× too long). Processing
  times can only be **calibrated through simulation** (Fracca et al., CAiSE 2022).
- **Calibration test** (`Module 1/sp2020_feasibility/calibrate_sp2020.py`, outputs `calibration.json/.md`;
  standalone SimPy model, not the pipeline): 3 anonymous workers per pool (pool A: repair without quote
  and diagnosis; pool B: repair after approval), lognormal processing times (cv 1), arrivals and customer
  approval times replayed from the log, starting guess p10 of the task times, 1-D search per pool and
  volume scale, validation against the log.

  | Scale | Mean processing A / B (h) | Utilisation A / B | Without quote: days to ship (p10/p25/p50/p75/p90) | In time |
  |---|---|---|---|---|
  | log | – | – | 0 / 1 / 6 / 15 / 29 | 0.35 |
  | 1.0 | 0.48 / 1.12 | 0.91 / 0.79 | 0 / 0 / 1 / 11 / 17 | 0.56 |
  | 0.5 | 0.84 / 1.96 | 0.80 / 0.69 | 0 / 0 / 1 / 2 / 5 | 0.84 |
  | 0.25 | 1.96 / 4.55 | 0.93 / 0.79 | 0 / 1 / 3 / 12 / 19 | 0.50 |
  | 0.1 | 4.55 / 10.57 | 0.89 / 0.74 | 1 / 1 / 4 / 10 / 14 | 0.44 |

  1. The processing time follows the assumed staffing, not the data: from 0.5 h at full volume to 4.6 h
     at 10%, utilisation ~0.8–0.9 every time (the fit saturates 3 workers at any volume).
  2. No scale reproduces the log (median 1–4 d against 6 d, in time 44–84% against 35%): a 3-worker
     queue gives short waits or bursty backlogs near saturation, not the log's moderate median with a
     long tail.
  3. Most of the delay is probably time without any worker and nothing logged (external repair, parts,
     devices set aside). A workerless wait replayed from the log would fit, but then the processing
     time is not identified at all.
- **Rejected (user, 2026-12-06):** processing times, staffing and volume scale would all be fitted
  assumptions, the queueing model still does not reproduce the delays, and every other log mines its
  workers and their work times. Reported as considered: an explicit per-case SLA, but no resources.

### Phase 10 — Distillation (Module 4) ⬜

Method: **VIPER** (Bastani, Pu, Solar-Lezama, *Verifiable Reinforcement Learning via Policy
Extraction*, NeurIPS 2018; `Module 4/docs/Bastani et al 2019 copy.pdf`), adapted as below.
Decided with the user on 2026-12-03: one agent per log, verification checks included. BPI 2013 was
given up on the same day and is not distilled.

**Why VIPER and not plain imitation.** Copying the agent's decisions with a decision tree (behaviour
cloning, or DAgger) treats every decision as equally important. In our process most decisions are
uncritical (waiting or acting leads to about the same result), and a few are critical (escalating a
case close to its deadline while a backup worker is free; paying by hand or waiting for the next
payment run). VIPER weights each decision by how much a wrong action would cost there, so a small
tree spends its few rules on the critical decisions. It also rolls out the tree itself, so the tree
learns the states its own choices lead to (the agent never visits them). The paper's guarantee: the
tree's cost is within T·ε of the agent's (DAgger: T²); its trees are about 10× smaller than DAgger's
for the same reward.

#### 10.1 Oracle (the agent to distil): one per log
The agent selected across runs by evaluation score, the rule already used for reporting:

| Log | Agent | Model |
|---|---|---|
| BPIC 2017 | seed 1 (evaluation 0.352, benchmark 0.319) | `loan_ppo_w1_s1_case_b0.5_seeds_100k/model_final.zip` |
| BPI 2012 | seed 1, 31k checkpoint (evaluation 0.552, benchmark ≈ seed 0) | `bpi2012_loan_ppo_w1_s1_case_b0.5_protocol/best_model.zip` |
| BPIC 2019 | seed 2 (evaluation 0.384, benchmark 0.360) | `bpic2019_loan_ppo_w1_s2_case_b0.5_noprice_100k/best_model.zip` |

The agent is used deterministically (the action with the highest probability), as in the benchmark.

#### 10.2 Data: decisions and their weight
- One record per decision: the observation (38 features, `loan_env._obs_names()`), the failure type
  (the cause; SLA-alert decisions are answered by the agent and not distilled, user 2026-12-05), the valid actions (`action_masks()`), the agent's action and the agent's
  action probabilities.
- **How critical a decision is** (VIPER's l̃(s)): the gap between the best and the worst valid action,
  measured with the agent's own log probabilities: l̃(s) = max_a log π(a|s) − min_a log π(a|s) over
  the valid actions (the paper's choice for policy-gradient agents, which have no Q-function).
  - A decision with one valid action gets weight 0: it is forced and teaches the tree nothing.
  - **Cap on the weights** (user, 2026-12-03): the agent is often near-certain, so a few decisions
    could get very large weights and dominate the resampling. The cap is decided from the data, not
    set beforehand:
    1. after round 0 (the agent's own decisions), plot the distribution of l̃(s) per log and failure
       type;
    2. without a long tail: no cap, as in the paper;
    3. with a long tail: compare no cap and caps at the 99th, 95th and 90th percentile of l̃(s)
       (winsorising: larger weights are set to the percentile); run once at K = 8 (user, 2026-12-03);
       the option whose selected tree scores best on the 48 evaluation episodes is kept and fixed for
       the size sweep; the comparison is reported as a sensitivity result.
    - "Long tail": the top 1% of decisions carry more than 10% of the total weight.
  - Fallback, only if all four options behave badly: the weight as the gap in probabilities,
    max_a π(a|s) − min_a π(a|s), bounded in [0, 1] (a departure from the paper's formula).

#### 10.3 VIPER loop (one tree per failure type)
1. Round 0: roll out the **agent** on M = 24 episodes (8 per shock D1–D3, level 2, 72–120 h), record
   every decision.
2. Rounds i = 1..N (N = 10):
   - draw a new training set: resample all records collected so far with probability ∝ l̃(s), as many
     draws as records;
   - fit one CART tree (scikit-learn `DecisionTreeClassifier`, Gini, best-first growth) **per failure
     type** on its own records, with at most K rules (`max_leaf_nodes` = K) and no minimum per leaf, as in
     the paper (user, 2026-12-05);
   - roll out the **tree policy** (each decision goes to the tree of its failure type) on M = 24 new
     episodes; the agent labels every decision the trees meet; add them to the records.
3. Round selection: every round's set of trees is scored on 24 evaluation episodes (every shock ×
   seeds 1000–1007); the best objective wins, ties go to the smaller tree; the chosen round is then
   scored on all 48 evaluation episodes (every shock × seeds 1000–1015) for the size rule (user,
   2026-12-03: lighter round scoring). The benchmark seeds 200–263 are never used for fitting or
   selection.
- Rollout seeds: round r, every shock × seeds 5000 + 8r .. 5000 + 8r + 7 (disjoint from evaluation and
  benchmark).
- One tree per failure type, because each becomes one DMN table behind one BPMN error event. Failure
  types per log: the three shock causes (the SLA alert stays in the simulation, the agent answers it). A type with fewer than 200 records over all
  rounds gets a single-rule table (the agent's most frequent action).
- **Tree size** (user, 2026-12-03), following the paper's Fig. 4a (reward vs tree size; the smallest
  tree that plays as well as the network):
  - size is measured in rules (leaves), the unit a DMN reader counts, not in depth;
  - sweep K = 2, 4, 8, 12, 16, 24, 32 rules per table; one VIPER run per K; the selected round of each
    K is scored on the 48 evaluation episodes, giving the curve of objective and agreement vs size
    (the simplicity–fidelity–resilience curve for RQ3);
  - **selection rule:** the smallest K whose trees are not significantly worse than the agent on the
    48 evaluation episodes (paired difference tree − agent, 95% interval contains 0 or is below 0);
  - if no K reaches the agent: the K where the curve flattens, at most 32 rules (readability
    ceiling), and the remaining gap is reported;
  - K is one limit for all tables of a log; CART uses fewer rules where a failure type is simpler
    (e.g. missing documents in BPI 2012: 2 rules).
- Features: the agent's features without those constant within a failure type (its cause one-hot, its
  scenario one-hot). No other feature is dropped beforehand.

#### 10.4 Unavailable actions (no second rule)
The tables get no fallback output. Availability is already an input: `esc_free` (share of backup
workers free) and `retries_left` are features, so the tree can learn by itself that the agent never
escalates without a free backup worker and never retries after the limit. Whether it does is measured,
not assumed (user, 2026-12-03):
- **mask violations:** share of decisions where the tree prescribes an action that is unavailable at
  that moment, per failure type (target 0);
- when it happens in a rollout, the case gets do-nothing (it waits, the default of the process and of
  the always-x baselines) and the decision is counted as a violation;
- V2 (10.7) checks the same thing on the table itself.

#### 10.5 Readable rules
Trees are fitted on the scaled features; when exported, every threshold is converted back to real units
using the scaling in `loan_env._obs()`: slack as a share of the stage deadline and in days, share of
backup workers free, hours since onset, number of blocked cases, Q in %, etc. A threshold that falls
in a clipped part of a feature (e.g. above the cap of `blocked`) is written as "≥ cap".

#### 10.6 Fidelity (both directions)
- **Tree → agent (agreement):** share of decisions where the tree's action equals the agent's, on
  held-out decisions (tree rollouts of the evaluation episodes, labelled by the agent); unweighted and
  weighted by l̃(s); per failure type and overall. Target ≥ 90% weighted.
- **Agent → tree (performance):** the selected trees, **executed from the exported DMN file** (not from
  scikit-learn, so the tested artifact is the delivered one), on the 64-episode paired benchmark
  (seeds 200–263, D1–D3). Paired differences with 95% intervals against the agent, the rule and the
  strongest baseline per shock, in the format of `training_results.md`.

#### 10.7 Verification checks (on the DMN tables)
Following the paper's §3: properties that can be proved for a tree but not for a network. Each check is
run per table and its result reported; a failed check is reported with its counterexample (as the
paper's toy-Pong counterexample), not hidden.
- **V1 completeness and uniqueness:** every input combination hits exactly one rule (DMN hit policy
  UNIQUE). True for a tree by construction; checked independently on the exported rules (the rule boxes
  must cover the input space without overlap).
- **V2 availability learned:** is there any input with no backup worker free (`esc_free` = 0) that the
  table maps to escalate, or any input with no retries left that it maps to retry? Checked with Z3 on
  the rules; reported together with the mask violations observed in the rollouts (10.4).
- **V3 urgency monotonicity:** lowering a case's slack, everything else equal, never changes escalate
  (or substitute) to a weaker action. Checked with the Z3 solver (`z3-solver`, to be installed) as
  "is there a pair of inputs that differ only in slack and violate this?". The rule baseline satisfies
  it by construction; the agent need not.
- **V4 robustness of each decision:** the paper's ε(s₀) linear program: how far a decision's features
  can move before the action changes. Reported on the benchmark decisions in readable units (e.g.
  hours of slack), as a distribution per failure type.

#### 10.8 Export: the white-box resilience engine
- **DMN 1.3 XML**, one decision table per failure type (inputs in readable units, output `action`,
  hit policy UNIQUE, one annotation per rule with its share of decisions and its
  agreement with the agent).
- **BPMN 2.0 fragment** per log, generated: each step a shock can block gets a boundary error event → a business-rule task that calls the failure type's DMN table →
  an exclusive gateway → the recovery paths (wait, retry, reassign, substitute, escalate) → back to
  the step.
- Check: both files open in Camunda Modeler or bpmn.io without errors.

#### 10.9 Code and files
All Module 4 code is in `Module 4/` (Modules 2–3 untouched; `rims_path.py` uses their simulator and agents):
- `distill_viper.py`: data collection, VIPER loop, size sweep (K rules), weight cap, selection, export,
  fidelity, and the benchmark of the delivered DMN file (`bench`).
- `dmn_tables.py`: DMN and BPMN export, and the DMN policy the benchmark plays.
- `verify_tables.py`: V1–V4.
- `distill_report.py`: paired comparison of the DMN policy on the benchmark.
- Outputs in `Module 4/artifacts/<log>/`: the trees per round (pickled), the DMN and BPMN files, the
  fidelity and verification reports. Results written to `training_results.md` (new Module 4 section).

#### 10.10 Order of work and runs
Every run below starts only on the user's go-ahead.
1. Code, then a smoke test on BPIC 2019 (N = 2, M = 6, K = 8).
2. Round 0 on BPIC 2019 and the weight distribution (cap decision), the cap test at K = 8, then VIPER
   for K = 2–32 (per K about 10 × (24 rollout + 24 evaluation) + 48 episodes, ~2 h at ~250 episodes
   per hour on 7 workers; the small K first, stopping once the selection rule is met), then BPIC 2017
   and BPI 2012.
3. Benchmark of the selected tree (size and cap chosen as above) per log (64 episodes per shock), fidelity, V1–V4.
4. DMN/BPMN export and viewer check.

Full implementation detail and the run gates: `Module 4/module4_implementation_plan.md`.

Not planned (user, 2026-12-03): distilling every seed; the VIPER vs plain behaviour cloning ablation
(possible later, on the same data).

### Phase 11 — Experiments ⬜
- **Strength sweeps:** curves of Loss vs disruption strength.
- **Out-of-distribution test:** held-out combined scenarios.
- **Cost sweeps:** κ and w sweeps, giving the resilience-vs-cost Pareto.
- **Seeds:** 3 or more training seeds, significance tests.

## Verification
- **Phase 1:** paired benchmark vs baselines, over 3 training seeds.
- **Phase 2/3 portability check:** the BPI2012 mapping + mining runs through the same scripts
  and simulator without code changes. Validating BPI2012 fully against its log comes later.
- **Phase 3:** simulator matches the log (cycle-time median / p90 within ~10%, outcome
  shares within ~3 percentage points, open cases ≈ 1,900); reviewed with the user.
- **Phases 4–7:**
  - smoke tests: do-nothing episodes recover and Loss > 0;
  - masks never empty;
  - Loss equals a brute-force integral;
  - fixed seeds give identical episodes.
- **Phases 8–9:** baseline ladder, then the agent on the paired benchmark.
- **Phase 10:** weighted agreement ≥ 90%; the DMN policy on the 64-episode benchmark against the
  agent, the rule and the strongest baseline; V1–V4 reported; the DMN and BPMN load in a viewer.
