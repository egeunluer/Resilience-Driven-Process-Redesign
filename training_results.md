# Training results

Successful trained models, one entry each. Scores are on the benchmark episodes:
paired, every policy on the same episodes, with 95% intervals.

- **Objective** = Loss ratio + Cost ratio. Do-nothing = 1; lower is better.
- **Loss ratio** = 1 + (Loss − Loss of do-nothing on the same episode) / Loss_base.
- **Cost ratio** = Σκ / N.

---

## 1. BPIC 2017: per-case recovery agent

| | |
|---|---|
| Event log | BPI Challenge 2017 (full log), top-3 worker pool (16 workers) |
| Shock types | D1 offer dispatch outage, D2 telephony outage, D3 missing-documents surge (level 2, 72–120 h) |
| Run | `Modules 2-3/RIMS_DRL-main/tmp_loan_training/loan_ppo_w1_s0_case_b0.5_shadow_fresh_100k/` |
| Model | `model_final.zip` (104,436 steps) |
| Training | from scratch, training seed 0, learning rate 3·10⁻⁴, entropy 0.01, 6 environments, β = 0.5, twin on, shadow price D1 0 / D2 0 / D3 1.19 |
| Code | commit `088871d` (with the shadow prices restored to the values above) |
| Date | 2026-11-06 |
| Evaluation score | 0.36 (24 episodes, seeds 1000+) |
| Benchmark | 64 episodes per shock type, seeds 200–263, deterministic policy (seeds 200–215 from the first benchmark, 216–263 added on 2026-11-20; the first 16 reproduce exactly with the current code) |

### Overall (D1–D3)

| Policy | Objective | Loss ratio | Cost ratio | vs do-nothing |
|---|---|---|---|---|
| do-nothing | 1.000 | 1.000 | 0.000 | — |
| always retry | 0.770 | 0.754 | 0.016 | −0.230 ± 0.052 |
| always reassign | 0.916 | 0.858 | 0.058 | −0.084 ± 0.023 |
| always substitute | 0.784 | 0.676 | 0.109 | −0.216 ± 0.070 |
| always escalate | 0.880 | 0.853 | 0.027 | −0.120 ± 0.024 |
| greedy | 0.771 | 0.754 | 0.017 | −0.229 ± 0.035 |
| rule (urgent < 7 d) | 0.379 | 0.309 | 0.070 | −0.621 ± 0.082 |
| **DRL agent** | 0.317 | 0.243 | 0.074 | −0.683 ± 0.074 |

Best baseline in each shock type, combined: 0.378 (D1 always substitute, D2 rule, D3 rule).

### Per shock type

**D1: offer dispatch outage**

| Policy | Objective | Loss ratio | Cost ratio | vs do-nothing |
|---|---|---|---|---|
| do-nothing | 1.000 | 1.000 | 0.000 | — |
| always retry | 1.000 | 1.000 | 0.000 | +0.000 ± 0.000 |
| always reassign | 1.000 | 1.000 | 0.000 | +0.000 ± 0.000 |
| always substitute | 0.251 | 0.143 | 0.108 | −0.749 ± 0.109 |
| always escalate | 0.929 | 0.911 | 0.018 | −0.071 ± 0.017 |
| greedy | 0.577 | 0.542 | 0.035 | −0.423 ± 0.064 |
| rule (urgent < 7 d) | 0.255 | 0.141 | 0.114 | −0.745 ± 0.109 |
| **DRL agent** | 0.242 | 0.171 | 0.071 | −0.758 ± 0.103 |

**D2: telephony outage**

| Policy | Objective | Loss ratio | Cost ratio | vs do-nothing |
|---|---|---|---|---|
| do-nothing | 1.000 | 1.000 | 0.000 | — |
| always retry | 1.000 | 1.000 | 0.000 | +0.000 ± 0.000 |
| always reassign | 1.000 | 1.000 | 0.000 | +0.000 ± 0.000 |
| always substitute | 1.102 | 0.884 | 0.218 | +0.102 ± 0.077 |
| always escalate | 0.984 | 0.973 | 0.011 | −0.016 ± 0.014 |
| greedy | 0.984 | 0.982 | 0.002 | −0.016 ± 0.013 |
| rule (urgent < 7 d) | 0.976 | 0.962 | 0.013 | −0.024 ± 0.018 |
| **DRL agent** | 0.819 | 0.741 | 0.077 | −0.181 ± 0.051 |

**D3: missing-documents surge**

| Policy | Objective | Loss ratio | Cost ratio | vs do-nothing |
|---|---|---|---|---|
| do-nothing | 1.000 | 1.000 | 0.000 | — |
| always retry | 0.310 | 0.262 | 0.049 | −0.690 ± 0.072 |
| always reassign | 0.747 | 0.573 | 0.174 | −0.253 ± 0.049 |
| always substitute | 1.000 | 1.000 | 0.000 | +0.000 ± 0.000 |
| always escalate | 0.726 | 0.675 | 0.051 | −0.274 ± 0.051 |
| greedy | 0.752 | 0.740 | 0.012 | −0.248 ± 0.041 |
| rule (urgent < 7 d) | −0.093 | −0.176 | 0.083 | −1.093 ± 0.112 |
| **DRL agent** | −0.109 | −0.182 | 0.073 | −1.109 ± 0.102 |

### DRL agent minus each baseline (same episodes; negative = agent better)

| Baseline | D1 | D2 | D3 | Overall |
|---|---|---|---|---|
| do-nothing | **−0.758 ± 0.103** | **−0.181 ± 0.051** | **−1.109 ± 0.102** | **−0.683 ± 0.074** |
| always retry | **−0.758 ± 0.103** | **−0.181 ± 0.051** | **−0.419 ± 0.056** | **−0.453 ± 0.054** |
| always reassign | **−0.758 ± 0.103** | **−0.181 ± 0.051** | **−0.856 ± 0.103** | **−0.598 ± 0.066** |
| always substitute | −0.009 ± 0.015 | **−0.284 ± 0.042** | **−1.109 ± 0.102** | **−0.467 ± 0.076** |
| always escalate | **−0.687 ± 0.093** | **−0.165 ± 0.045** | **−0.835 ± 0.088** | **−0.562 ± 0.061** |
| greedy | **−0.335 ± 0.046** | **−0.165 ± 0.049** | **−0.861 ± 0.092** | **−0.454 ± 0.057** |
| rule (7 d) | −0.013 ± 0.015 | **−0.157 ± 0.039** | −0.016 ± 0.052 | **−0.062 ± 0.024** |

Bold: the 95% interval excludes 0. Agent vs rule, paired t-test / Wilcoxon: D1 p = 0.09 / 0.12, D2 p = 6e-11 / 2e-09, D3 p = 0.55 / 0.72, overall p = 1e-06 / 2e-06.

### Action mix per episode (agent vs rule)

| Shock | Rule | DRL agent |
|---|---|---|
| D1 | substitute 312.4, escalate 37.8 | do-nothing 380.7, substitute 221.0, escalate 6.4 |
| D2 | do-nothing 818.9, substitute 30.1, escalate 19.5 | do-nothing 599.1, substitute 301.3, escalate 28.8 |
| D3 | retry 228.6, escalate 28.5, reassign 24.7 | retry 250.4, escalate 28.0 |

### Training seeds 0, 1, 2

Two more agents trained with the same setup and only the training seed changed (seed 1: `loan_ppo_w1_s1_case_b0.5_seeds_100k/`, seed 2: `loan_ppo_w1_s2_case_b0.5_seeds_100k/`; 100k steps each, `model_final.zip`, 2026-11-29/30), benchmarked on the same 64 episodes per shock. Do-nothing reproduces exactly on all 192 episodes, so the new agents pair with the rule and seed 0 above.

Evaluation score (24 episodes, seeds 1000+):

| Steps | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| ~35k | 0.487 | 0.411 | 0.510 |
| ~66k | 0.378 | 0.362 | 0.380 |
| ~92k | 0.363 | 0.352 | 0.365 |

Benchmark objective:

| | Seed 0 | Seed 1 | Seed 2 | Mean of 3 | Rule |
|---|---|---|---|---|---|
| D1 | 0.242 | 0.248 | 0.255 | 0.248 | 0.255 |
| D2 | 0.819 | 0.813 | 0.820 | 0.817 | 0.976 |
| D3 | −0.109 | −0.102 | −0.099 | −0.104 | −0.093 |
| Overall | 0.317 | 0.319 | 0.325 | 0.321 | 0.379 |

Agent minus rule (same episodes; the mean of 3 averages the three agents per episode first):

| | Seed 0 | Seed 1 | Seed 2 | Mean of 3 |
|---|---|---|---|---|
| D1 | −0.013 ± 0.015 | −0.008 ± 0.013 | −0.000 ± 0.015 | −0.007 ± 0.013 |
| D2 | **−0.157 ± 0.039** | **−0.162 ± 0.034** | **−0.156 ± 0.033** | **−0.158 ± 0.035** |
| D3 | −0.016 ± 0.052 | −0.009 ± 0.053 | −0.006 ± 0.059 | −0.011 ± 0.052 |
| Overall | **−0.062 ± 0.024** | **−0.060 ± 0.024** | **−0.054 ± 0.025** | **−0.059 ± 0.024** |

In D1 the mean of 3 against always-substitute is −0.002 ± 0.013.

- **Training is stable across seeds.** The overall objective lies between 0.317 and 0.325 (standard deviation 0.004); per shock the three agents differ by at most 0.013, well inside the episode intervals.
- **The conclusions hold for every seed:** significantly better than the rule in D2 and overall, better but not significantly in D1 and D3.
- **Agent selected across runs by evaluation score:** seed 1 (0.352). Its benchmark (0.319) is practically that of seed 0 (0.317).
- Results: `tmp_loan_training/bpic2017_bench_seeds12_s200x64.json/.log`.

### Notes
- **16 → 64 episodes.** Overall objective agent 0.303 → 0.317, rule 0.371 → 0.379; agent minus rule overall −0.067 ± 0.051 → −0.062 ± 0.024. The conclusions of the 16-episode benchmark hold; the D2 advantage is the source of the overall gain.
- **Rule threshold 1 d** (best tuned on 16 episodes: overall 0.359, agent minus rule −0.055 ± 0.048) was not rerun on the 48 added seeds.
- Results: `tmp_loan_training/bpic2017_bench_s200x64.json` (merged), `bpic2017_bench_s216x48.json/.log` (added seeds).

---

## 2. BPI 2012: per-case recovery agent

Not better than the rule overall. D1 and D2 are on par with the rule, D3 is clearly worse (see *Why D3 fails*).

| | |
|---|---|
| Event log | BPI Challenge 2012, top-3 worker pool |
| Shock types | same as entry 1: D1 offer dispatch outage, D2 telephony outage, D3 missing-documents surge (level 2, 72–120 h). D1 substitute = online channel (assumed, option A) |
| Calibration | common Loss_base for D1–D3 (0.0339, mean of the three scenario values over 64 seeds), no shadow price |
| Run | `Modules 2-3/RIMS_DRL-main/tmp_loan_training/bpi2012_loan_ppo_w1_s0_case_b0.5_noprice_300k_lr1e-4/` |
| Model | `checkpoints/model_266106_steps.zip` (266,106 steps; best evaluation score of the run) |
| Training | from scratch to 204,666 steps at learning rate 3·10⁻⁴ (`..._noprice_100k`, `..._noprice_200k`), then at 1·10⁻⁴ (run continued to 307,314 steps; the 266k checkpoint is used). Training seed 0, entropy 0.01, 6 environments, β = 0.5, twin on, cycle D1, D2, D3 |
| Code | commit `5ecbcd4` (the `train_order` option added since is not used) |
| Date | 2026-11-18 |
| Evaluation score | 0.74 at 266k steps (24 episodes, seeds 1000+; 0.83 at 235k, 0.79 at 297k) |
| Benchmark | 64 episodes per shock type, seeds 200–263, deterministic policy |

### Overall (D1–D3)

| Policy | Objective | Loss ratio | Cost ratio | vs do-nothing |
|---|---|---|---|---|
| do-nothing | 1.000 | 1.000 | 0.000 | — |
| always retry | 0.968 | 0.950 | 0.018 | −0.032 ± 0.067 |
| always reassign | 0.957 | 0.899 | 0.058 | −0.043 ± 0.063 |
| always substitute | 0.718 | 0.589 | 0.129 | −0.282 ± 0.117 |
| always escalate | 0.840 | 0.794 | 0.047 | −0.160 ± 0.086 |
| greedy | 0.678 | 0.668 | 0.010 | −0.322 ± 0.080 |
| **rule (urgent < 7 d)** | **0.308** | **0.206** | 0.102 | **−0.692 ± 0.141** |
| DRL agent, 202k steps | 0.556 | 0.411 | 0.145 | −0.444 ± 0.132 |
| **DRL agent (266k)** | 0.552 | 0.404 | 0.148 | −0.448 ± 0.136 |

The always-* baselines were first benchmarked on 16 episodes only (seeds 200–215, `bpi2012_bench_baselines_common_s200x16.log`: always retry 0.925, always reassign 0.866, always substitute 0.655, always escalate 0.959; rule 0.175 and greedy 0.556 on the same 16 episodes). They were rerun on the same 64 episodes as the agents on 2026-12-02 (`tmp_loan_training/bpi2012_bench_alwaysx_s200x64.json/.log`; do-nothing reproduces exactly on all 192 episodes); the tables show the 64-episode values.

### Per shock type

**D1: offer dispatch outage**

| Policy | Objective | Loss ratio | Cost ratio | vs do-nothing |
|---|---|---|---|---|
| do-nothing | 1.000 | 1.000 | 0.000 | — |
| always substitute | **0.346** | **0.188** | 0.158 | −0.654 ± 0.188 |
| always escalate | 0.857 | 0.819 | 0.038 | −0.143 ± 0.126 |
| greedy | 0.676 | 0.668 | 0.008 | −0.324 ± 0.111 |
| rule | 0.372 | 0.201 | 0.172 | −0.628 ± 0.195 |
| DRL agent, 202k | 0.401 | 0.282 | 0.118 | −0.599 ± 0.192 |
| DRL agent | 0.359 | 0.243 | **0.116** | −0.641 ± 0.177 |

Always retry and always reassign equal do-nothing in D1 and D2 (not offered in an outage).

**D2: telephony outage**

| Policy | Objective | Loss ratio | Cost ratio | vs do-nothing |
|---|---|---|---|---|
| do-nothing | 1.000 | 1.000 | 0.000 | — |
| always substitute | 0.807 | 0.578 | 0.229 | −0.193 ± 0.275 |
| always escalate | 0.732 | 0.709 | 0.023 | −0.268 ± 0.138 |
| greedy | 0.785 | 0.779 | 0.006 | −0.215 ± 0.124 |
| rule | 0.497 | 0.456 | 0.041 | −0.503 ± 0.210 |
| DRL agent, 202k | **0.394** | **0.288** | 0.106 | −0.606 ± 0.214 |
| **DRL agent** | 0.424 | 0.307 | 0.118 | −0.576 ± 0.210 |

**D3: missing-documents surge**

| Policy | Objective | Loss ratio | Cost ratio | vs do-nothing |
|---|---|---|---|---|
| do-nothing | 1.000 | 1.000 | 0.000 | — |
| always retry | 0.903 | 0.850 | 0.053 | −0.097 ± 0.200 |
| always reassign | 0.871 | 0.697 | 0.174 | −0.129 ± 0.189 |
| always escalate | 0.932 | 0.852 | 0.080 | −0.068 ± 0.177 |
| greedy | 0.574 | 0.557 | 0.017 | −0.426 ± 0.159 |
| **rule** | **0.054** | **−0.038** | 0.092 | **−0.946 ± 0.248** |
| DRL agent, 202k | 0.873 | 0.662 | 0.210 | −0.127 ± 0.249 |
| DRL agent | 0.873 | 0.662 | 0.210 | −0.127 ± 0.249 |

### DRL agent minus each baseline (same episodes; negative = agent better)

| Baseline | D1 | D2 | D3 | Overall |
|---|---|---|---|---|
| do-nothing | **−0.641 ± 0.177** | **−0.576 ± 0.210** | −0.127 ± 0.249 | **−0.448 ± 0.136** |
| always retry | **−0.641 ± 0.177** | **−0.576 ± 0.210** | −0.030 ± 0.266 | **−0.416 ± 0.133** |
| always reassign | **−0.641 ± 0.177** | **−0.576 ± 0.210** | +0.002 ± 0.201 | **−0.405 ± 0.120** |
| always substitute | +0.013 ± 0.117 | **−0.383 ± 0.214** | −0.127 ± 0.249 | **−0.166 ± 0.118** |
| always escalate | **−0.498 ± 0.177** | **−0.308 ± 0.193** | −0.059 ± 0.186 | **−0.288 ± 0.110** |
| greedy | **−0.317 ± 0.145** | **−0.360 ± 0.207** | **+0.299 ± 0.281** | −0.126 ± 0.136 |
| rule (7 d) | −0.013 ± 0.118 | −0.072 ± 0.191 | **+0.819 ± 0.247** | **+0.244 ± 0.126** |
| agent, 202k | −0.042 ± 0.089 | +0.030 ± 0.118 | 0.000 | −0.004 ± 0.050 |
| agent, 307k (final) | −0.030 ± 0.076 | +0.045 ± 0.129 | 0.000 | +0.005 ± 0.052 |

Bold: the 95% interval excludes 0. Paired t-test / Wilcoxon p-values agree with the intervals; agent vs greedy overall: p = 0.073 / 0.086 (not significant). Agent vs rule: D1 p = 0.83, D2 p = 0.46, D3 and overall p < 0.001.

### Action mix per episode (agent vs rule)

| Shock | Rule | DRL agent |
|---|---|---|
| D1 | substitute 113.6, escalate 21.2 | substitute 79.3, do-nothing 46.4, escalate 12.5 |
| D2 | do-nothing 332.8, substitute 49.2, escalate 22.7 | do-nothing 265.1, substitute 193.4, escalate 31.7 |
| D3 | retry 56.3, reassign 7.9, escalate 6.9 | reassign 56.9, escalate 17.8, retry 0 |

### Training seeds 0, 1, 2

Two more agents trained with the same protocol and only the training seed changed: 100k steps at learning rate 3·10⁻⁴, +100k at 3·10⁻⁴, +100k at 1·10⁻⁴ (~308k steps), one run directory per seed (`bpi2012_loan_ppo_w1_s{1,2}_case_b0.5_protocol/`, script `tmp_loan_training/bpi2012_seed_protocol.sh`, 2026-11-30). As for seed 0, the agent is the checkpoint with the best evaluation score of the run (`best_model.zip`), benchmarked on the same 64 episodes per shock. Do-nothing reproduces exactly on all 192 episodes, so the new agents pair with the rule and seed 0 above.

Seed 1's first resume stopped with NaN logits: the last minibatch of an update held a single step, and normalising its advantage divides by the standard deviation of one value. `loan_ppo.py` now carries the last case chains over to the next rollout when that would happen; runs that never hit the case (all earlier agents) are unchanged. Seed 1 was resumed from its 100k model.

Evaluation score (24 episodes, seeds 1000+):

| Segment | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| 1 (3·10⁻⁴) | 0.899 / 0.804 / 0.932 | **0.552** / 0.63 / 0.62 | 0.590 / **0.577** / 0.628 |
| 2 (3·10⁻⁴) | 0.796 / 0.828 / 0.810 | 0.694 / 0.865 / 0.881 | 0.607 / 0.742 / 0.612 |
| 3 (1·10⁻⁴) | 0.826 / **0.736** / 0.790 | 0.780 / 0.873 / 0.581 | 0.650 / 0.892 / 0.837 |

Chosen checkpoints: seed 0 266k, seed 1 31k, seed 2 62k. Seeds 1 and 2 peak early; later segments scatter between 0.58 and 0.89 and do not improve the score.

Benchmark objective:

| | Seed 0 (266k) | Seed 1 (31k) | Seed 2 (62k) | Mean of 3 | Rule |
|---|---|---|---|---|---|
| D1 | 0.359 | 0.324 | 0.402 | 0.362 | 0.372 |
| D2 | 0.424 | 0.471 | 0.388 | 0.428 | 0.497 |
| D3 | 0.873 | 0.867 | 0.815 | 0.851 | 0.054 |
| Overall | 0.552 | 0.554 | 0.535 | 0.547 | 0.308 |

Agent minus rule (same episodes; the mean of 3 averages the three agents per episode first):

| | Seed 0 | Seed 1 | Seed 2 | Mean of 3 |
|---|---|---|---|---|
| D1 | −0.013 ± 0.118 | −0.048 ± 0.098 | +0.029 ± 0.066 | −0.011 ± 0.075 |
| D2 | −0.072 ± 0.191 | −0.026 ± 0.172 | −0.109 ± 0.197 | −0.069 ± 0.177 |
| D3 | **+0.819 ± 0.247** | **+0.813 ± 0.202** | **+0.761 ± 0.231** | **+0.797 ± 0.201** |
| Overall | **+0.244 ± 0.125** | **+0.246 ± 0.110** | **+0.227 ± 0.116** | **+0.239 ± 0.108** |

Against seed 0, overall: seed 1 +0.002 ± 0.087, seed 2 −0.017 ± 0.083.

D1 against always substitute, the strongest D1 baseline on 64 episodes (0.346; rule − always substitute +0.027 ± 0.114): seed 0 +0.013 ± 0.117, seed 1 −0.022 ± 0.106, seed 2 +0.056 ± 0.121, mean of 3 +0.016 ± 0.098 (worse, not significantly).

D3 decisions per episode:

| | Retry | Reassign | Escalate | D3 objective |
|---|---|---|---|---|
| Seed 0 | 0 | 56.9 | 17.8 | 0.873 |
| Seed 1 | 53.0 | 0 | 17.5 | 0.867 |
| Seed 2 | 45.0 | 8.0 | 17.5 | 0.815 |
| Rule | 56.3 | 7.9 | 6.9 | 0.054 |

- **Same picture in every seed:** better than the rule in D1 and D2 but not significantly, significantly worse in D3 and overall. The D3 gap is a property of the method, not of one run.
- **Seed 1's evaluation score (0.552) was evaluation noise:** on the benchmark it equals seed 0. The 24-episode evaluation is much noisier in BPI 2012 than in BPIC 2017.
- **Longer training does not help in BPI 2012:** in all three seeds the later segments do not improve the evaluation score, as the 61k, 202k and 266k checkpoints of seed 0 were equal on the benchmark.
- Results: `tmp_loan_training/bpi2012_bench_seeds12_s200x64.json/.log`.

### Why D3 fails

**Revised with the seeds 1 and 2 (open).** The first explanation was that the per-case reward ranks reassign above retry: seed 0 never retries and reassigns almost every case, while the reassigned case's own gain counts in full and the delay it causes the cases it jumps ahead of only reaches the reward through the shared term (weight β, diluted and noisy). Seeds 1 and 2 do not fit this: seed 1 retries as often as the rule (53.0 vs 56.3) and never reassigns, yet scores as badly as seed 0 (0.867 vs 0.873). Reassign vs retry is therefore not the cause.

What the three agents share is about 17.5 escalations per episode against the rule's 6.9. Escalating too often is now the most likely cause, but the support is weaker than first thought: on 16 episodes always-escalate was worse than do-nothing in this shock (1.027), on 64 episodes it is better (0.932 ± 0.177 vs 1.000), so escalation itself does not hurt; what remains is that the agents escalate 2.5× as often as the rule and score 0.82–0.87 against its 0.054, and that every always-x baseline (0.871–1.000) is as poor as the agents, i.e. only the rule's mix (retry most cases, escalate few) works here. The nearly identical count in all three seeds suggests the agents escalate whenever a backup worker is free, so that the backup capacity sets the number. Test (not yet run): benchmark seed 1 with escalate masked in D3.

**Shadow price.** BPI 2012 trains without an escalation shadow price because the measurement gave nothing usable (see Other notes): the price is the extra Loss per escalation forgone when the backup team shrinks from 2 to 1 workers per step, measured under the 202k agent, and estimates that are negative or inconclusive are set to 0. That agent already escalated heavily, so freeing a backup worker may have been worth little in that state, while under a policy that escalates less the same worker could be worth more. This is reported as a limitation of measuring the price under one policy; the price is not refitted, since that would change the experiment's frame (as for the reassign shadow price below).

Two tests show that more training or more D3 data does not change the D3 decisions:
- **D3 weighted 3× in training** (cycle D1, D2, D3, D3, D3; run `..._noprice_d3x3_100k`, 16-episode benchmark): every checkpoint made exactly the same D3 decisions as the 202k agent (reassign 56.9, escalate 15.6, retry 0).
- **100k more steps at learning rate 1·10⁻⁴** (this entry): no change against the 202k agent in any shock type; D3 decisions identical at 266k and 307k.

A reassign shadow price (charging queue jumping like the escalation price) was considered and not used: it would change the experiment's frame to obtain the wanted D3 behaviour. D3 in BPI 2012 is reported as a limitation of the per-case reward.

### Other notes
- **More training has converged.** Against the 202k agent, overall: 266k −0.004 ± 0.050, 307k −0.009 ± 0.055 (64 episodes, 307k: objective 0.547, D1 0.389, D2 0.379). The 266k checkpoint is chosen by its evaluation score, not by the benchmark.
- **The 16-episode benchmark overstated the agent in D1/D2.** On seeds 200–215 the rule scored D1 0.21 / D2 0.39; on 64 episodes 0.37 / 0.50. Use 64 episodes for 2012.
- **Escalation shadow price:** measured under the 202k agent (16 seeds), inconclusive for all three teams (D1 undefined, D2 −2.5 with interval −13.2..+8.8, D3 0.02); left at 0, as D1/D2 in entry 1.

---

## 3. BPIC 2019: per-case recovery agent

Better than the rule overall and better than the best fixed baseline per shock type combined. D1 and D2 are on par with the best baselines; in D3 the agent beats every baseline, including always-reassign.

| | |
|---|---|
| Event log | BPI Challenge 2019, item category "3-way match, invoice before GR", purchase-order items as cases, 10% arrival scale, top-3 worker pool |
| Deadlines | stage deadlines (p90 age at stage exit) plus a per-case payment deadline: mined due date (invoice date + payment term) + 7 d grace |
| Shock types | D1 payment run outage, D2 vendor channel outage (invoice receipt), D3 price/quantity mismatch surge (invoice → payment block ×1.5); level 2, 72–120 h, same as entries 1–2 |
| Episodes | warm-up 150 d, horizon 90 d after onset |
| Calibration | own Loss_base per shock type (64 seeds): D1 0.129, D2 0.012, D3 0.023 Q-days; no shadow price |
| Run | `Modules 2-3/RIMS_DRL-main/tmp_loan_training/bpic2019_loan_ppo_w1_s0_case_b0.5_noprice_100k/` |
| Model | `best_model.zip` (30,726 steps; best evaluation score of the run) |
| Training | from scratch to 101,256 steps (98 min), training seed 0, learning rate 3·10⁻⁴, entropy 0.01, 6 environments, β = 0.5, twin on, cycle D1, D2, D3 |
| Code | commit `cab9771` |
| Date | 2026-11-20 |
| Evaluation score | 0.404 at 30.7k steps (24 episodes, seeds 1000+; 0.416 at 61.4k, 0.410 at 92.2k) |
| Benchmark | 64 episodes per shock type, seeds 200–263, deterministic policy |

### Overall (D1–D3)

| Policy | Objective | Loss ratio | Cost ratio | vs do-nothing |
|---|---|---|---|---|
| do-nothing | 1.000 | 1.000 | 0.000 | — |
| always retry | 1.127 | 1.110 | 0.017 | +0.127 ± 0.043 |
| always reassign | 0.900 | 0.849 | 0.051 | −0.100 ± 0.027 |
| always substitute | 0.662 | 0.542 | 0.120 | −0.338 ± 0.129 |
| always escalate | 0.966 | 0.939 | 0.027 | −0.034 ± 0.031 |
| greedy | 0.922 | 0.886 | 0.036 | −0.078 ± 0.066 |
| rule (urgent < 7 d) | 0.589 | 0.499 | 0.091 | −0.411 ± 0.148 |
| rule (urgent < 14 d) | 0.588 | 0.492 | 0.095 | −0.412 ± 0.149 |
| best baseline per shock type (rule / rule 14 d / always reassign) | 0.386 | | | |
| **DRL agent (30.7k)** | **0.367** | **0.284** | 0.084 | **−0.633 ± 0.126** |

### Per shock type

**D1: payment run outage**

| Policy | Objective | Loss ratio | Cost ratio | vs do-nothing |
|---|---|---|---|---|
| do-nothing | 1.000 | 1.000 | 0.000 | — |
| always substitute | 0.017 | −0.147 | 0.163 | −0.983 ± 0.318 |
| always escalate | 0.984 | 0.977 | 0.007 | −0.016 ± 0.006 |
| greedy | 0.545 | 0.458 | 0.086 | −0.455 ± 0.148 |
| **rule** | **−0.014** | −0.168 | 0.153 | −1.014 ± 0.325 |
| DRL agent | 0.017 | −0.147 | 0.164 | −0.983 ± 0.318 |

Retry and reassign do nothing in D1 (1.000).

**D2: vendor channel outage**

| Policy | Objective | Loss ratio | Cost ratio | vs do-nothing |
|---|---|---|---|---|
| do-nothing | 1.000 | 1.000 | 0.000 | — |
| always substitute | 0.971 | 0.774 | 0.197 | −0.029 ± 0.106 |
| always escalate | 0.822 | 0.772 | 0.050 | −0.178 ± 0.068 |
| greedy | 0.974 | 0.973 | 0.001 | −0.026 ± 0.016 |
| rule | 0.478 | 0.444 | 0.035 | −0.522 ± 0.173 |
| **rule (14 d)** | **0.471** | 0.428 | 0.043 | −0.529 ± 0.179 |
| DRL agent | 0.474 | 0.436 | 0.038 | −0.526 ± 0.166 |

Retry and reassign do nothing in D2 (1.000).

**D3: mismatch surge**

| Policy | Objective | Loss ratio | Cost ratio | vs do-nothing |
|---|---|---|---|---|
| do-nothing | 1.000 | 1.000 | 0.000 | — |
| always retry | 1.382 | 1.331 | 0.051 | +0.382 ± 0.106 |
| always reassign | 0.701 | **0.547** | 0.154 | −0.299 ± 0.056 |
| always escalate | 1.092 | 1.069 | 0.023 | +0.092 ± 0.044 |
| greedy | 1.249 | 1.228 | 0.021 | +0.249 ± 0.043 |
| rule | 1.304 | 1.220 | 0.084 | +0.304 ± 0.099 |
| **DRL agent** | **0.611** | 0.561 | **0.049** | **−0.389 ± 0.061** |

Substitute does nothing in D3 (1.000).

### DRL agent minus each baseline (same episodes; negative = agent better)

| Baseline | D1 | D2 | D3 | Overall |
|---|---|---|---|---|
| do-nothing | **−0.983 ± 0.318** | **−0.526 ± 0.166** | **−0.389 ± 0.061** | **−0.633 ± 0.126** |
| always retry | **−0.983 ± 0.318** | **−0.526 ± 0.166** | **−0.771 ± 0.116** | **−0.760 ± 0.128** |
| always reassign | **−0.983 ± 0.318** | **−0.526 ± 0.166** | **−0.090 ± 0.016** | **−0.533 ± 0.130** |
| always substitute | 0.000 ± 0.000 | **−0.497 ± 0.092** | **−0.389 ± 0.061** | **−0.295 ± 0.047** |
| always escalate | **−0.967 ± 0.314** | **−0.348 ± 0.112** | **−0.481 ± 0.082** | **−0.599 ± 0.120** |
| greedy | **−0.528 ± 0.194** | **−0.500 ± 0.159** | **−0.638 ± 0.082** | **−0.555 ± 0.088** |
| rule (7 d) | **+0.031 ± 0.008** | −0.005 ± 0.038 | **−0.693 ± 0.096** | **−0.222 ± 0.058** |
| rule (14 d) | **+0.029 ± 0.007** | +0.003 ± 0.032 | **−0.694 ± 0.092** | **−0.220 ± 0.057** |
| best baseline per shock type | **+0.031 ± 0.008** | +0.003 ± 0.032 | **−0.090 ± 0.016** | **−0.018 ± 0.014** |

Bold: the 95% interval excludes 0. Paired t-test / Wilcoxon p-values agree with the intervals. Agent vs rule: D1 p < 0.001 (rule better), D2 p = 0.81 / 0.67, D3 and overall p < 0.001. Agent vs always substitute in D1: p = 0.15 / 0.12 (the agent substitutes almost every case, as always-substitute does).

### Action mix per episode (agent vs rule)

| Shock | Rule | DRL agent |
|---|---|---|
| D1 | substitute 199.4, do-nothing 15.1, escalate 3.2 | substitute 217.0, escalate 0.5 |
| D2 | do-nothing 178.8, escalate 15.0, substitute 14.0 | do-nothing 178.4, escalate 19.5, substitute 10.8 |
| D3 | retry 32.5, reassign 10.6, escalate 1.4 | do-nothing 30.3, reassign 14.1, escalate 0.1, retry 0 |

### Notes
- **D3 is where the agent adds value.** Retrying the automatic re-match costs time and rarely succeeds in this log (always retry 1.38), so the rule, which retries non-urgent cases, is worse than doing nothing. The agent never retries, reassigns about a third of the D3 cases and leaves the rest waiting; this selective reassignment beats reassigning every case (−0.090 ± 0.016) at a third of its cost (cost ratio 0.049 vs 0.154). In entry 1 (BPIC 2017) retry was the best D3 action; here the agent learned the opposite from the process.
- **D1:** the agent sends almost every blocked payment to a manual payment, like always-substitute. The rule is slightly better (+0.031), because it leaves the non-urgent cases for the next run and saves cost.
- **D2:** on par with the rule; neither of the rule thresholds is significantly different.
- **Training converged early.** The evaluation score stayed at 0.40–0.42 from 30k steps on; the later checkpoints (61k, 92k, final) were not benchmarked.
- **Own Loss_base** per shock type (unlike entry 2): BPIC 2019's small shocks do not blow up the per-shock scores, while a common Loss_base (0.0546) would let D1's variance dominate the overall score (D1 −1.6 ± 0.8, D2/D3 ≈ 1 ± 0.04 for the baselines).
- Results: `tmp_loan_training/bpic2019_bench_ppo30k_s200x64.json` (agent, do-nothing, rule) and `bpic2019_bench_baselines_s200x64.json` (all baselines, same seeds).

### Training seeds 0, 1, 2

Two more agents trained with the same setup and only the training seed changed (seed 1: `bpic2019_loan_ppo_w1_s1_case_b0.5_noprice_100k/`, seed 2: `bpic2019_loan_ppo_w1_s2_case_b0.5_noprice_100k/`; 100k steps each, 2026-12-01/02). As for seed 0, the agent is the checkpoint with the best evaluation score of the run (`best_model.zip`), benchmarked on the same 64 episodes per shock. Do-nothing reproduces exactly on all 192 episodes against both earlier files, so the new agents pair with the rule, seed 0 and the always-x baselines above.

Evaluation score (24 episodes, seeds 1000+):

| Steps | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| ~32k | **0.404** | 0.441 | 0.411 |
| ~64k | 0.416 | 0.390 | 0.400 |
| ~95k | 0.410 | **0.386** | **0.384** |

Chosen checkpoints: seed 0 31k, seed 1 92k, seed 2 92k.

Benchmark objective:

| | Seed 0 (31k) | Seed 1 (92k) | Seed 2 (92k) | Mean of 3 | Rule | Strongest baseline |
|---|---|---|---|---|---|---|
| D1 | 0.017 | −0.011 | −0.008 | −0.001 | −0.014 | rule |
| D2 | 0.474 | 0.468 | 0.464 | 0.469 | 0.478 | rule |
| D3 | 0.611 | 0.707 | 0.623 | 0.647 | 1.304 | always reassign 0.701 |
| Overall | 0.367 | 0.388 | 0.360 | 0.372 | 0.589 | rule |

Agent minus the strongest baseline (same episodes; the mean of 3 averages the three agents per episode first):

| | Seed 0 | Seed 1 | Seed 2 | Mean of 3 |
|---|---|---|---|---|
| D1 vs rule | **+0.031 ± 0.008** | **+0.003 ± 0.002** | **+0.006 ± 0.003** | **+0.013 ± 0.004** |
| D1 vs always substitute | 0.000 | **−0.028 ± 0.007** | **−0.025 ± 0.007** | **−0.018 ± 0.004** |
| D2 vs rule | −0.005 ± 0.038 | −0.010 ± 0.029 | −0.014 ± 0.033 | −0.010 ± 0.030 |
| D3 vs always reassign | **−0.090 ± 0.016** | +0.006 ± 0.064 | **−0.077 ± 0.033** | **−0.054 ± 0.030** |
| Overall vs rule | **−0.222 ± 0.058** | **−0.201 ± 0.049** | **−0.230 ± 0.055** | **−0.218 ± 0.053** |

Actions per episode:

| | D1 | D2 | D3 |
|---|---|---|---|
| Seed 0 | substitute 217.0, do-nothing 0.1, escalate 0.5 | do-nothing 178.4, escalate 19.5, substitute 10.8 | do-nothing 30.3, reassign 14.1, retry 0 |
| Seed 1 | substitute 202.2, do-nothing 16.4, escalate 1.0 | do-nothing 179.1, escalate 17.8, substitute 11.9 | do-nothing 23.4, reassign 10.1, retry 9.4, escalate 1.6 |
| Seed 2 | substitute 205.5, do-nothing 13.3, escalate 0.3 | do-nothing 182.7, escalate 18.4, substitute 8.1 | do-nothing 30.0, reassign 11.7, retry 1.9, escalate 0.8 |
| Rule | substitute 199.4, do-nothing 15.1, escalate 3.2 | do-nothing 178.8, escalate 15.0, substitute 14.0 | retry 32.5, reassign 10.6, escalate 1.4 |

- **Overall, every seed is significantly better than the rule** (0.360–0.388 against 0.589); the overall result is a property of the method, not of one run.
- **D1: the gap to the rule nearly closes.** Seeds 1 and 2 leave 13–16 items per episode for the next payment run, as the rule does (15.1), where seed 0 paid almost every item by hand. The rule is still significantly better, by 0.003–0.006; both seeds are significantly better than always-substitute. This answers the open question on BPIC 2019 D1: the agent can learn the rule's cost saving, seed 0 had not.
- **D2:** every seed slightly better than the rule, never significantly.
- **D3 depends on the seed.** Seeds 0 and 2 are significantly better than always-reassign; seed 1 is not (+0.006 ± 0.064): it retries 9.4 times per episode, and retry hurts in this log (always retry 1.382). The mean of 3 is still significantly better (−0.054 ± 0.030).
- **Agent selected across runs by evaluation score:** seed 2 (0.384). Its benchmark (0.360) is the best of the three.
- Results: `tmp_loan_training/bpic2019_bench_seeds12_s200x64.json/.log`.

### Escalation shadow price (measured and tested 2026-12-03)

Measured under the seed 2 agent, 32 seeds (300–331): D1 +0.105 (95% −1.50..+2.32), **D2 +4.06 (+2.77..+5.59)**, D3 −7.93 (−58.1..+0.93). The agent hardly escalates in D1 and D3 (0.1 escalations forgone per episode), so only D2 is measurable; stored as D1 0, D2 4.06, D3 0. In D2 the price is about 13× the escalation cost κ (0.30): the backup team for invoice recording is a bottleneck, and the agent escalates 18.4 times per episode there. All three agents above were trained without a price.

**Seed 0 retrained with the price** (`bpic2019_loan_ppo_w1_s0_case_b0.5_price_70k/`, 70k steps, `RIMS_SHADOW=1`, otherwise the setup of seed 0; evaluation 0.447 at 31k, **0.415 at 61k** (best, benchmarked), against 0.404 / 0.416 / 0.410 for the unpriced seed 0). 64-episode benchmark, same episodes; difference priced − comparator with 95% CI, negative = priced better:

| Shock | Priced | vs rule | vs always-reassign | vs unpriced seed 0 | vs seed 2 | vs mean of 3 (unpriced) |
|---|---|---|---|---|---|---|
| D1 | 0.013 | **+0.027 ± 0.007** | — | **−0.004 ± 0.002** | **+0.021 ± 0.006** | **+0.014 ± 0.004** |
| D2 | 0.480 | +0.001 ± 0.033 | — | +0.006 ± 0.036 | +0.016 ± 0.031 | +0.011 ± 0.030 |
| D3 | 0.605 | **−0.700 ± 0.087** | **−0.096 ± 0.039** | −0.006 ± 0.038 | −0.019 ± 0.026 | **−0.042 ± 0.028** |
| Overall | 0.366 | **−0.224 ± 0.057** | — | −0.001 ± 0.017 | +0.006 ± 0.014 | −0.006 ± 0.014 |

Actions per episode in D2: escalate 11.1 (unpriced seed 0: 19.5, seed 2: 18.4), substitute 12.7 (10.8), do-nothing 184.5 (178.4); action cost 5.9 (8.0).

- **The price changes behaviour but not the result.** The agent escalates about 40% less in D2, as the price asks, but the D2 objective does not move (+0.006 ± 0.036 against the unpriced seed 0): the freed backup capacity is not worth anything in this objective. D1 and D3 carry no price and stay within noise of the unpriced seed 0 (D1 differs by 0.004, the priced agent leaves 3.3 items per episode for the next payment run).
- **Verdict against the baselines unchanged:** overall and D3 significantly better than the rule (and D3 than always-reassign), D2 equal to the rule, D1 slightly but significantly worse.
- **The price is neutral for BPIC 2019**, unlike BPI 2013 (entry 4), where it reduced the gap to the rule from +0.337 to +0.152. The reported BPIC 2019 agents stay the unpriced ones (seed 2 selected); the priced run is kept as a check.
- Results: `tmp_loan_training/bpic2019_bench_price_s200x64.json/.log`.

---

## 4. BPI 2013 (Volvo IT incidents): per-case recovery agent, seed 0

Worse than the rule, which is very strong in this log; the escalation shadow price halves the gap.

| | |
|---|---|
| Event log | BPI Challenge 2013 (incidents), opened 1 Apr – 6 May 2012, top-3 worker pool (6 people), 9.1% volume scale (pool load as in BPI 2012) |
| Shock types | D1 assignment outage (queued → in progress), D2 telephony outage on user contact, D3 missing-information surge (in progress → wait for user × 1.5); level 2, 72–120 h, same as entries 1–3 |
| Episodes | warm-up 60 d, horizon 50 d; ~70 open incidents, 35–71 decisions per episode |
| Calibration | own Loss_base per shock type (64 seeds): D1 0.286, D2 0.131, D3 0.218 Q-days |
| Runs | `bpi2013_loan_ppo_w1_s0_case_b0.5_noprice_100k/` (no price, 105k steps), `bpi2013_loan_ppo_w1_s0_case_b0.5_price_70k/` (price D1 0.203, D2 0.620, D3 0.991; 74k steps) |
| Model | `model_final.zip` (the 24-episode evaluation cannot rank checkpoints in this log, see below) |
| Training | from scratch, training seed 0, learning rate 3·10⁻⁴, entropy 0.01, 6 environments, β = 0.5, twin on |
| Benchmark | 64 episodes per shock type, seeds 200–263, deterministic policy |
| Date | 2026-12-02/03 |

### Objective per shock type

| Policy | D1 | D2 | D3 | Overall |
|---|---|---|---|---|
| do-nothing | 1.000 | 1.000 | 1.000 | 1.000 |
| always retry | 1.000 | 1.000 | 0.548 | 0.849 |
| always reassign | 1.000 | 1.000 | 0.243 | 0.748 |
| always substitute | 0.498 | 0.597 | 1.000 | 0.698 |
| always escalate | 0.845 | 0.558 | 0.528 | 0.644 |
| greedy | 0.726 | 0.822 | 0.763 | 0.770 |
| **rule (urgent < 7 d)** | **0.167** | **0.146** | **−0.055** | **0.086** |
| agent, no price (final) | 0.540 | 0.475 | 0.257 | 0.424 |
| agent, with price (final) | 0.408 | 0.276 | 0.030 | 0.238 |

### Agent minus the rule (same episodes; negative = agent better)

| | D1 | D2 | D3 | Overall |
|---|---|---|---|---|
| no price | **+0.368 ± 0.100** | **+0.332 ± 0.209** | **+0.312 ± 0.242** | **+0.337 ± 0.111** |
| with price | **+0.241 ± 0.081** | +0.130 ± 0.173 | +0.085 ± 0.328 | **+0.152 ± 0.126** |
| with price − no price | **−0.132 ± 0.057** | **−0.198 ± 0.095** | −0.227 ± 0.314 | **−0.186 ± 0.111** |

(No-price figures above for the best checkpoint, 92k, which equals the final model within 0.001 overall.)

### Action mix per episode

| Shock | Rule | Agent, no price | Agent, with price |
|---|---|---|---|
| D1 | do-nothing 29.9, escalate 21.2, substitute 19.5 | substitute 54.4, escalate 31.9, do-nothing 2.0 | substitute 72.2, escalate 12.2, do-nothing 0.5 |
| D2 | do-nothing 20.2, escalate 6.9, substitute 1.7 | escalate 20.7, do-nothing 8.4, substitute 4.4 | do-nothing 15.1, escalate 14.1, substitute 2.8 |
| D3 | retry 23.0, escalate 13.3, reassign 6.6 | escalate 25.1, reassign 20.8 | reassign 39.2, escalate 4.3 |

### Notes
- **Why the rule is so strong.** It leaves the incidents with large slack alone and acts only on the few close to their deadline, with the cheapest fitting action (retry in the surge). With 35–71 decisions per episode, every action weighs heavily in the cost ratio. The agent without a price acts on almost everything (cost ratio 0.260 vs 0.126) and still removes less Loss (Loss ratio 0.163 vs −0.040).
- **Fair comparison.** Both get the same decision points: the SLA alert is part of the simulator, and the rule received none (it handles urgent cases at once; the others never reach 48 h of slack within the outage), the agent 1.9–2.2 per episode.
- **The evaluation cannot rank checkpoints here.** Per-episode sd of the objective ≈ 1.2, so 24 evaluation episodes give ±0.48 (evaluation score 0.151 vs benchmark 0.423 for the same agent). All checkpoints of the unpriced run are equal on the benchmark (0.414–0.434); the priced run improved from 31k (0.319) to 61k (0.222), then stayed flat (final 0.238).
- **The shadow price works where escalations were the problem** (D2, D3: no longer significantly worse than the rule; D3 escalations 25.1 → 4.3). D1 stays significantly worse: the agent substitutes nearly every incident instead of waiting, and substitute carries no price.
- Shadow price measured under the unpriced final model, 64 seeds (300–363): D1 +0.203 (95% −0.011..+0.426), D2 +0.620 (+0.096..+1.220), D3 +0.991 (−0.038..+2.079); point estimates used, as in entry 1.
- Results: `tmp_loan_training/bpi2013_bench_seed0_s200x64.*`, `bpi2013_bench_ckpts_s200x64.*`, `bpi2013_bench_eval_s1000x8.*`, `bpi2013_bench_price_s200x64.*`, `bpi2013_bench_baselines_s200x64.*`, `bpi2013_shadow_price_64.log`.

---

## Comparison across the three logs

### Agent vs the strongest baseline

The strongest baseline is the one with the best objective in that cell, measured on the same episodes as the agent. Differences are paired (same episodes), with 95% intervals; negative = agent better. 64 episodes per shock type in every log. In BPI 2012 D1 the strongest baseline is always substitute (0.346, rule 0.372) since the always-* baselines were rerun on the agents' 64 episodes (2026-12-02); on 16 episodes it had looked even stronger (0.287). The rows below are for seed 0; the verdicts for the mean of the three training seeds are in the results artifact and the seed sections of entries 1–3.

**Agent significantly better**

| Log | Shock | Strongest baseline | Agent − baseline |
|---|---|---|---|
| BPIC 2017 | D2 | rule | −0.157 ± 0.039 |
| BPIC 2017 | Overall | rule | −0.062 ± 0.024 |
| BPIC 2019 | D3 | always reassign | −0.090 ± 0.016 |
| BPIC 2019 | Overall | rule | −0.222 ± 0.058 |

**Agent better, not significantly**

| Log | Shock | Strongest baseline | Agent − baseline |
|---|---|---|---|
| BPIC 2017 | D1 | always substitute | −0.009 ± 0.015 |
| BPIC 2017 | D3 | rule | −0.016 ± 0.052 |
| BPI 2012 | D2 | rule | −0.072 ± 0.191 |
| BPIC 2019 | D2 | rule | −0.005 ± 0.038 |

**Agent worse, not significantly**

| Log | Shock | Strongest baseline | Agent − baseline |
|---|---|---|---|
| BPI 2012 | D1 | always substitute | +0.013 ± 0.117 |

**Agent significantly worse**

| Log | Shock | Strongest baseline | Agent − baseline |
|---|---|---|---|
| BPI 2012 | D3 | rule | +0.819 ± 0.247 |
| BPI 2012 | Overall | rule | +0.244 ± 0.125 |
| BPIC 2019 | D1 | rule | +0.031 ± 0.008 |

### Reading the intervals

Significance is decided by the interval of the paired difference, not by whether one policy's mean lies inside the other's interval. Each policy's own interval mostly reflects how hard the episodes are (disruption length, onset in a busy week), and that difficulty is shared: every policy runs on the same episodes with the same random numbers. The paired difference cancels the shared part.
- BPIC 2019 D3: the separate intervals overlap (agent 0.611 ± 0.061, always reassign 0.701 ± 0.056), but the paired difference is −0.090 ± 0.016 (p ≈ 10⁻¹⁶).
- BPIC 2019 D1: both intervals are about ± 0.32, yet the rule is better by 0.031 ± 0.008.

Non-overlapping separate intervals do imply a significant difference; overlapping ones do not imply the opposite.

### Diagnosed reasons

**Always-substitute appears to beat the rule and the agent**
- **BPI 2012 D1: always substitute is the strongest baseline on 64 episodes** (0.346 vs rule 0.372, agent 0.359; all differences far from significant). On 16 episodes it had looked stronger still (0.287, rule 0.207, agent 0.194).
- **In D1, substituting is the right action for almost every case**, so everything that substitutes a lot scores about the same. Waiting costs the whole remaining outage (in BPIC 2019 also the wait for the next weekly payment run); substituting removes the wait at once (online offer with 20% rework in the loan logs, manual payment in BPIC 2019). BPIC 2017: rule − always substitute +0.005 ± 0.007, agent − always substitute −0.009 ± 0.015. BPIC 2019: the agent substitutes every item, so its episodes equal always-substitute's exactly.
- **The one real gap is BPIC 2019 D1**, where the rule beats both (+0.031 ± 0.008): it leaves non-urgent items for the next payment run and saves the substitute cost (κ = 0.20).

**The agent fails in BPI 2012 D3** (all three training seeds: +0.761 to +0.819 vs the rule)
- Seed 0 never retries; per episode it reassigns 56.9 cases and escalates 17.8. The rule retries 56.3 times and scores 0.054.
- First explanation: the per-case reward ranks reassign above retry in this log (reward-level D3 check). **Contradicted by seed 1**, which retries 53.0 times, never reassigns and scores as badly (0.867).
- Not a lack of data or training: D3 weighted 3× in training and 100k more steps at learning rate 1·10⁻⁴ left the D3 decisions unchanged.
- **Most likely cause now: too many escalations.** All three seeds escalate about 17.5 times per episode (rule 6.9). BPI 2012 trains without an escalation shadow price (measured ≈ 0 under a heavily escalating agent; BPIC 2017 D3: 1.19), Weaker support since the 64-episode rerun: always-escalate is better than do-nothing in this shock (0.932; 1.027 on 16 episodes), and seed 0 is on par with always-reassign (+0.002 ± 0.201; +0.315 ± 0.289 on 16 episodes). Every always-x baseline scores 0.87–1.00 here, as poorly as the agents; only the rule's mix (retry most, escalate few) reaches 0.054. Seed 0's cost ratio, 0.210, is the highest in the cell.

**The agent beats every baseline in BPIC 2017 D2**
- It substitutes (written contact instead of a call) for 301.3 cases per episode, escalates 28.8 and leaves 599.1 waiting. The rule substitutes only urgent cases (30.1; objective 0.976); always-substitute is worse than do-nothing (1.102), because for many cases the written reply's 24–72 h delay is longer than the remaining outage, and each substitute costs 0.20.
- The gain therefore comes from choosing which cases to substitute: neither all nor only the urgent ones.

**Retry hurts in BPIC 2019 D3, helps in the loan logs**
- BPIC 2019: always retry 1.382; the rule retries non-urgent items and scores 1.304. The agent never retries, reassigns about a third of the items (14.1 per episode) and beats always-reassign at a third of its cost (cost ratio 0.049 vs 0.154).
- Loan logs: every case routed to the incomplete loop during the surge is a decision, including those that would have gone there anyway (59% of validations in BPIC 2017). A successful retry (40%) skips the loop, so the process ends better than without the disruption (loss ratio < 0 in BPIC 2017 D3).

### Open questions (not yet tested)

| Question | Hypothesis | Test |
|---|---|---|
| Why does the agent not learn the rule's cost saving in BPIC 2019 D1? | **Partly answered (seeds 1 and 2, entry 3):** they do learn it (13–16 items per episode left for the next run, rule 15.1) and close the gap to +0.003 / +0.006; seed 0 had stopped at 31k steps. The gain per decision is tiny next to the Loss noise | Per-case reward of substituting a non-urgent item vs leaving it |
| Is over-escalation the cause of the BPI 2012 D3 failure? | All three seeds escalate ~17.5 times per episode (rule 6.9), probably whenever a backup worker is free; retry vs reassign is not the cause (seed 1 retries like the rule and fails alike) | Benchmark seed 1 with escalate masked in D3; escalations vs free backup workers |
| Why is escalation harmful in BPI 2012 D3? | Backup workers are often unavailable, so escalated cases wait | Waiting and handling times of escalations |
| What drives the agent's D2 choice in BPIC 2017? | Time since onset (early in a 72–120 h outage substituting pays, late waiting does); call type | Substitute share vs hours since onset; decision tree on the D2 decisions (Phase 10) |
| Why does the D2 advantage not carry over to BPIC 2019 and BPI 2012? | — | Same analysis on those logs |
| Why does avoiding the payment block not help in BPIC 2019 D3? | A successful retry or escalation sends the item to the stage's other exits by their mined probabilities: in the loan logs mostly *accepted* (median 0.7 d), in BPIC 2019 mostly the wait for payment (invoice → paid, median 42 d). **A:** measurement artefact: the payment-block stage has a looser deadline (136 d) than the invoice stage (124 d), so a blocked item stays on track longer; **B:** the re-routed item starts a fresh invoice → paid wait that is longer than the route through the block | Cycle times and on-track status of retried vs non-retried items; if A holds, it is a limitation of stage deadlines and also explains always-escalate (1.092) and greedy (1.249) |
| The BPI 2012 always-* baselines | **Done (2026-12-02):** rerun on 64 episodes; always substitute is the strongest D1 baseline, always escalate is better than do-nothing in D3 | — |

---

## Module 4: distilled DMN tables (VIPER)

Method and gates: `Module 4/module4_implementation_plan.md`. One agent per log (the one selected by evaluation score) is distilled with VIPER (Bastani et al., NeurIPS 2018) into one decision tree per failure type, exported as DMN 1.3 decision tables inside a BPMN 2.0 fragment, verified (V1–V4) and benchmarked by playing the delivered DMN file. Tree size K = maximum rules per table; the size rule is still open (user, 2026-12-03); per log the size is chosen by the user.

### 5. BPIC 2019 (oracle: seed 2), K = 4, 2026-12-03

> **Superseded settings.** This run used a minimum of 1% of the records per rule and an SLA-alert table. Both were dropped on 2026-12-05 (section 6); the numbers below are kept as the first result, not the current one.

| | |
|---|---|
| Oracle | `bpic2019_loan_ppo_w1_s2_case_b0.5_noprice_100k/best_model.zip` (agent: 0.385 on the 48 evaluation episodes, 0.360 on the benchmark) |
| Weights | no long tail (top 1% of decisions carry 1.3–1.6% of the weight), so no cap; the SLA-alert table stays one rule (17 alerts in round 0, < 200; user: option 1) |
| VIPER | 10 rounds × 24 rollout episodes, round scoring on 24 evaluation episodes, chosen round on 48 |
| Files | `Module 4/artifacts/bpic2019/`: `bpic2019_recovery.dmn`, `bpic2019_recovery.bpmn` (render in Camunda Modeler / bpmn.io, user), `size_curve.json`, `fidelity.json`, `verification.json/.md`, `bench_dmn_s200x64.json`, `benchmark.md` |

**Size curve** (48 evaluation episodes; tree − agent with 95% interval):

| K | Rules (after merging same-action splits) | Objective | vs agent | Mask violations per episode | Weighted agreement |
|---|---|---|---|---|---|
| 2 | 7 | 0.382 | −0.002 ± 0.037 | 5.75 (vendor channel: escalates without a free backup worker) | 98.4% |
| **4** | **10** | **0.377** | −0.008 ± 0.034 | **0** | 99.0% |
| 8 | 18 | 0.380 | −0.004 ± 0.037 | 0.06 (the alert table becomes a tree fitted on noise, κ −0.03) | 99.0% |

K = 8 − K = 4: +0.004 ± 0.008. K = 4 chosen by the user: the smallest size as good as the agent that learned availability by itself (the original rule, smallest K not significantly worse than the agent, gives K = 2).

**The tables** (days = days to the payment due date + grace; n = decisions on the 48 evaluation episodes, with the agent's agreement):

| Table | If | Then | n | Agent agrees |
|---|---|---|---|---|
| Payment run outage | ≤ 14.2 days | substitute (pay by hand) | 4,165 | 100% |
| | otherwise | wait for the next run | 306 | 87% |
| Vendor channel outage | ≤ 13.0 days, no backup worker free | wait | 276 | 62% |
| | ≤ 13.0 days, backup worker free | escalate | 306 | 100% |
| | otherwise | wait | 2,927 | 99% |
| Invoice mismatch | ≤ 11.7 days, no backup worker free | reassign | 206 | 94% |
| | ≤ −8.7 days, backup worker free | reassign | 8 | 62% |
| | −8.7 to 11.7 days, backup worker free | escalate | 11 | 82% |
| | otherwise | wait (normal loop) | 544 | 95% |
| SLA alert | always | substitute | 77 | 91% |

**Benchmark** (the DMN file on 64 episodes per shock, seeds 200–263; difference tables − comparator, negative = tables better, bold = significant):

| Shock | Tables | Agent | vs agent | Rule | vs rule | vs strongest baseline |
|---|---|---|---|---|---|---|
| D1 payment run | −0.015 | −0.008 | **−0.007 ± 0.003** | −0.014 | **−0.001 ± 0.001** | rule |
| D2 vendor channel | 0.522 | 0.464 | **+0.058 ± 0.037** | 0.478 | **+0.043 ± 0.043** | rule |
| D3 mismatch | 0.615 | 0.623 | −0.008 ± 0.025 | 1.304 | **−0.689 ± 0.093** | always reassign 0.701: **−0.085 ± 0.025** |
| Overall | 0.374 | 0.360 | +0.014 ± 0.016 | 0.589 | **−0.215 ± 0.058** | rule |

**Fidelity** (the tables as classifiers of the agent's action; on the tables' own decisions of the 48 evaluation episodes): weighted agreement 99.0%, unweighted 97.3%, mask violations 0.

| Table | Accuracy | Majority class | Cohen's κ | Macro-F1 |
|---|---|---|---|---|
| Payment run outage | 0.990 | 0.940 | 0.915 | 0.641 |
| Vendor channel outage | 0.961 | 0.873 | 0.798 | 0.643 |
| Invoice mismatch | 0.941 | 0.671 | 0.870 | 0.670 |
| SLA alert | 0.909 | 0.909 | 0 | 0.317 |

Main actions are reproduced with precision and recall ≥ 0.87 (escalate in the vendor channel: precision 1.00, recall 0.90); rare actions are dropped (retry in the mismatch 38, substitute in the vendor channel 115, escalate in the payment run 5 decisions in 48 episodes: recall 0). Per-action figures and confusion matrices in `fidelity.json`.

**Verification:** payment run, vendor channel and invoice mismatch pass V1–V3 (complete, unique, no escalation without a free backup worker, no retry without retries left, only allowed actions, monotone in urgency). The one-rule SLA-alert table fails "only allowed actions": substitute is not allowed when an invoice mismatch blocked the case (too few alerts in this log to learn from; reported as a finding). V4: median L∞ distance to the nearest rule with another action 0.37–0.62 (scaled inputs); no table uses the stage slack, so no slack-flip distance.

**Reading:**
- 10 rules reproduce the agent: overall equal to the agent and significantly better than the rule (−0.215), D3 significantly better than every baseline.
- D1: the tables are slightly but significantly better than the agent and the rule; the agent was significantly worse than the rule there.
- D2 is the price of simplicity: dropping the agent's occasional substitution in the vendor channel makes the tables significantly worse than the agent (+0.058) and borderline worse than the rule. It did not show on the 48 evaluation episodes (tables 0.527, agent 0.551), only on the independent benchmark.
- The whole policy reads off one input, the days to the payment due date, plus the availability of a backup worker.

### 6. All three logs at K = 16, final settings, 2026-12-05

**Settings changed on 2026-12-05 (user):**
- **No SLA-alert table.** The alert is not treated as a disruption. The simulation keeps it unchanged (as in Modules 2–3), and the agent answers every alert in every episode, also when the tables play. Alert decisions get no table and no metrics, and the BPMN fragment has no alert event. Each log therefore has three tables, one per shock cause.
- **No minimum per rule.** CART is limited only by K (`max_leaf_nodes`), as in Bastani et al.; the paper sets no minimum leaf size. The earlier 1% minimum was our addition and blocked rare actions: with it, BPIC 2017 offer dispatch never learned substitute (613 agent decisions, but only 0.6% of the VIPER weight, about 120 of 21,600 resampled rows, fewer than the 217–300 a rule needed).
- Unchanged: oracles, VIPER weights (no cap; no log has a long tail, top 1% of decisions carry ≤ 1.6% of the weight), 10 rounds × 24 rollout episodes, round scoring on 24 and the chosen round on 48 evaluation episodes (seeds 1000–1015), round 0 and the agent / wait-only evaluation runs.
- Old BPIC 2017 runs (K = 4, 8, 16 with the old settings) are kept in `Module 4/artifacts/bpic2017/_old_minleaf1pct_with_alert/`.
- Not yet done with the new settings: size rule, export (DMN/BPMN), V1–V4, 64-episode benchmark.

**Overview** (48 evaluation episodes; tables − agent with 95% interval, negative = tables better, bold = significant):

| Log | K | Chosen round | Tables | Agent | Tables − agent | Rules (after merging) | Weighted agreement | Mask violations |
|---|---|---|---|---|---|---|---|---|
| BPIC 2017 | 8 | 1 | 0.334 | 0.359 | −0.025 ± 0.025 | 21 (8 / 7 / 6) | 93.8% | 1.31 per D1 episode |
| BPIC 2017 | 16 | 10 | 0.339 | 0.359 | **−0.019 ± 0.017** | 48 (16 / 16 / 16) | 98.7% | 0 |
| BPIC 2019 | 16 | 8 | 0.366 | 0.385 | −0.019 ± 0.029 | 47 (16 / 16 / 15) | 99.5% | 0.06 per D2 episode (1 of 3,508 decisions) |
| BPI 2012 | 16 | 10 | 0.365 | 0.348 | +0.017 ± 0.060 | 34 (16 / 16 / 2) | 98.6% | 0 |

BPIC 2017 K = 16 − K = 8: +0.005 ± 0.020.

**Per shock** (tables − agent):

| Log, K | D1 | D2 | D3 |
|---|---|---|---|
| BPIC 2017, K = 8 | +0.003 ± 0.007 | −0.009 ± 0.025 | −0.068 ± 0.065 |
| BPIC 2017, K = 16 | +0.006 ± 0.021 | **−0.021 ± 0.019** | −0.042 ± 0.040 |
| BPIC 2019, K = 16 | +0.001 ± 0.002 | −0.062 ± 0.082 | +0.006 ± 0.023 |
| BPI 2012, K = 16 | −0.032 ± 0.045 | +0.083 ± 0.174 | 0.000 ± 0.000 |

BPIC 2017 D1–D3: offer outage, telephony outage, missing documents. BPIC 2019: payment-run outage, vendor-channel outage, invoice mismatch. BPI 2012: as BPIC 2017.

**Classification** (the tables as classifiers of the agent's action, on the tables' own decisions in the 48 evaluation episodes; P = of the table's choices of the action, the share where the agent chose it too; R = of the agent's choices of the action, the share where the table chose it too; n = the agent's choices; a masked table choice counts as a miss):

BPIC 2017, K = 8 → K = 16:

| Table | Accuracy (majority class) | κ | Macro-F1 | Action | Precision | Recall | n (K = 16) |
|---|---|---|---|---|---|---|---|
| Offer dispatch | 0.968 → 0.986 (0.95) | 0.66 → 0.86 | 0.78 → 0.89 | wait | 0.978 → 0.991 | 0.989 → 0.995 | 4,935 |
| | | | | substitute | 0.786 → 0.859 | 0.591 → 0.709 | 103 |
| | | | | escalate | 0.830 → 0.909 | 0.593 → 0.898 | 177 |
| Telephony | 0.870 → 0.953 (0.69) | 0.73 → 0.89 | 0.65 → 0.89 | wait | 0.861 → 0.964 | 0.958 → 0.969 | 9,826 |
| | | | | substitute | 0.888 → 0.930 | 0.953 → 0.939 | 4,026 |
| | | | | escalate | 0.990 → 0.903 | 0.072 → 0.677 | 344 |
| Missing documents | 0.976 → 0.985 (0.90) | 0.87 → 0.92 | 0.94 → 0.96 | retry | 0.978 → 0.989 | 0.995 → 0.993 | 3,884 |
| | | | | escalate | 0.958 → 0.941 | 0.827 → 0.910 | 454 |

BPIC 2019, K = 16:

| Table | Accuracy (majority class) | κ | Macro-F1 | Action | Precision | Recall | n |
|---|---|---|---|---|---|---|---|
| Payment-run outage | 0.992 (0.940) | 0.93 | 0.65 | wait | 0.961 | 0.928 | 265 |
| | | | | substitute | 0.994 | 0.997 | 4,201 |
| | | | | escalate | 0.000 | 0.000 | 5 |
| Vendor-channel outage | 0.983 (0.875) | 0.92 | 0.91 | wait | 0.985 | 0.995 | 3,069 |
| | | | | substitute | 0.857 | 0.696 | 112 |
| | | | | escalate | 1.000 | 0.963 | 327 |
| Invoice mismatch | 0.967 (0.671) | 0.93 | 0.87 | wait | 0.985 | 0.992 | 516 |
| | | | | retry | 0.742 | 0.605 | 38 |
| | | | | reassign | 0.966 | 0.980 | 202 |
| | | | | escalate | 0.846 | 0.846 | 13 |

BPI 2012, K = 16:

| Table | Accuracy (majority class) | κ | Macro-F1 | Action | Precision | Recall | n |
|---|---|---|---|---|---|---|---|
| Offer dispatch | 0.955 (0.874) | 0.77 | 0.59 | wait | 0.000 | 0.000 | 8 |
| | | | | substitute | 0.954 | 0.996 | 1,812 |
| | | | | escalate | 0.957 | 0.693 | 254 |
| Telephony | 0.953 (0.546) | 0.92 | 0.97 | wait | 0.960 | 0.954 | 3,976 |
| | | | | substitute | 0.936 | 0.945 | 2,849 |
| | | | | escalate | 1.000 | 1.000 | 456 |
| Missing documents | 1.000 (0.806) | 1.00 | 1.00 | retry | 1.000 | 1.000 | 831 |
| | | | | escalate | 1.000 | 1.000 | 200 |

**Reading:**
- At K = 16 the tables are at least as good as the agent in all three logs (BPIC 2017 significantly better overall), with no or almost no mask violations: availability of a backup worker is learned from the observation, without a fallback rule.
- Removing the minimum per rule brought back the rare actions that matter: substitute in BPIC 2017 offer dispatch (0 / 0 before) and escalate in BPIC 2017 telephony (recall 0.07 at K = 8, 0.68 at K = 16).
- Actions that stay at 0 / 0 are tiny classes with no measurable cost: escalate in the BPIC 2019 payment run (5 of 4,471 decisions; D1 +0.001) and wait in BPI 2012 offer dispatch (8 of 2,074; D1 −0.032). They lower macro-F1, not accuracy or score.
- K = 8 vs K = 16 in BPIC 2017: same score (difference +0.005 ± 0.020), K = 16 much more faithful (weighted agreement 93.8% → 98.7%, telephony escalate recall 0.07 → 0.68, no violations), at 48 instead of 21 rules.
- BPI 2012 D2 is too noisy on 48 episodes (±0.174) to separate the tables from the agent; its chosen round is the last one, so more rounds might still help.

#### 6a. BPIC 2017, K = 16: export, verification and benchmark (Gate D, 2026-12-06)

K = 16 chosen by the user (not worse than the agent, no mask violations, all rare actions learned). Files in `Module 4/artifacts/bpic2017/`: `bpic2017_recovery.dmn`, `bpic2017_recovery.bpmn`, `export.json`, `fidelity.json`, `verification.json/.md`, `bench_dmn_s200x64.json`, `benchmark.md`. The DMN file decides like the trees on all 23,749 evaluation decisions (0 mismatches); 16 rules per table, 48 in total.

**Benchmark** (the DMN file on 64 episodes per shock, seeds 200–263; the agent answers SLA alerts; tables − comparator, negative = tables better, bold = significant):

| Shock | Tables | Agent | vs agent | Rule | vs rule | Strongest baseline | vs strongest |
|---|---|---|---|---|---|---|---|
| D1 offer outage | 0.251 | 0.248 | +0.003 ± 0.005 | 0.255 | −0.004 ± 0.012 | always substitute 0.251 | +0.000 ± 0.013 |
| D2 telephony outage | 0.830 | 0.813 | **+0.017 ± 0.013** | 0.976 | **−0.145 ± 0.033** | rule | **−0.145 ± 0.033** |
| D3 missing documents | −0.124 | −0.102 | −0.021 ± 0.026 | −0.093 | −0.031 ± 0.055 | rule | −0.031 ± 0.055 |
| Overall | 0.319 | 0.319 | −0.000 ± 0.010 | 0.379 | **−0.060 ± 0.023** | rule | **−0.060 ± 0.023** |

Mask violations: 0 per episode on every shock. Fidelity (weighted agreement with the agent): 98.7% on the tables' own decisions, 98.8% on the agent's.

**Verification:**

| Table | V1 complete / unique | V2 availability | V3 urgency monotone (escalate / wait) | V4 ε median / p10 | Slack change that flips (h, median) |
|---|---|---|---|---|---|
| Offer dispatch | pass / pass | pass | fail / fail | 0.158 / 0.036 | 100 |
| Telephony | pass / pass | pass | pass / pass | 0.171 / 0.023 | 61 |
| Missing documents | pass / pass | fail (retry without retries left) | fail / pass | 0.250 / 0.127 | 221 |

- Missing documents, V2: the table never tests "retries left", so its main retry rule (572 observed decisions) would also fire after a case's two retries are used. It never happened on the benchmark (0 violations), but the table does not guarantee it.
- Offer dispatch, V3: Z3 finds a case escalated at −36% slack but not at −54% (rules 14 and 4); rule 4 covers no observed decision, so this is in the table's logic but did not occur.
- Missing documents, V3: escalated at 41% slack but not at 30% (rules 13 and 3, 13 and 59 observed decisions): can occur in practice.

**Reading:**
- On the independent benchmark 48 rules reproduce the agent overall (0.319 vs 0.319) and keep its significant advantage over the rule (−0.060).
- D2 is the price of simplicity: the only shock where the tables are significantly worse than the agent (+0.017), although they were better on the 48 evaluation episodes (−0.021). The same pattern as BPIC 2019 (section 5): a small D2 gap shows only on the benchmark.
- Availability is learned without a fallback rule: no mask violation in 192 benchmark episodes; the one V2 failure is a guarantee the table does not give, not an observed error.

#### 6b. BPIC 2019, K = 16: export, verification and benchmark (Gate D, 2026-12-06)

K = 16 chosen by the user (same size on all logs). Files in `Module 4/artifacts/bpic2019/` (they replace the K = 4 files of section 5; those stay in commit 44091ff). The DMN file decides like the trees on all 8,748 evaluation decisions (0 mismatches); rules: payment run 16, vendor channel 16, invoice mismatch 15 (47 in total).

**Benchmark** (the DMN file on 64 episodes per shock, seeds 200–263; the agent answers SLA alerts; tables − comparator, negative = tables better, bold = significant):

| Shock | Tables | Agent | vs agent | Rule | vs rule | Strongest baseline | vs strongest | Mask violations per episode |
|---|---|---|---|---|---|---|---|---|
| D1 payment run | −0.009 | −0.008 | −0.000 ± 0.001 | −0.014 | **+0.005 ± 0.004** | rule | **+0.005 ± 0.004** | 0.08 |
| D2 vendor channel | 0.468 | 0.464 | +0.004 ± 0.021 | 0.478 | −0.011 ± 0.035 | rule | −0.011 ± 0.035 | 0.12 |
| D3 mismatch | 0.619 | 0.623 | −0.004 ± 0.023 | 1.304 | **−0.685 ± 0.089** | always reassign 0.701 | **−0.082 ± 0.031** | 0 |
| Overall | 0.359 | 0.360 | −0.000 ± 0.010 | 0.589 | **−0.230 ± 0.056** | rule | **−0.230 ± 0.056** | 0.07 |

Fidelity (weighted agreement with the agent): 99.5% on the tables' own decisions and on the agent's; mask violations 0.01% of decisions.

**Verification:**

| Table | V1 complete / unique | V2 availability | V3 urgency monotone (escalate / wait) | V4 ε median / p10 |
|---|---|---|---|---|
| Payment run | pass / pass | fail (escalate without a free backup worker) | pass / fail | 0.336 / 0.131 |
| Vendor channel | pass / pass | fail (escalate without a free backup worker) | pass / pass | 0.342 / 0.184 |
| Invoice mismatch | pass / pass | fail (retry without retries left) | pass / pass | 0.402 / 0.124 |

- Payment run, V2: one escalate rule (2 observed decisions) does not test free backup workers. Vendor channel, V2: one escalate rule (2 observed decisions) allows 0 free backup workers. Together they give the 0.08 and 0.12 violations per benchmark episode.
- Invoice mismatch, V2: the retry rule (20 observed decisions) does not test "retries left"; no violation occurred on the benchmark.
- Payment run, V3: waits at 38.7% slack but acts at 38.2% (rules 14 and 13, 18 observed decisions each): can occur in practice, within a 0.5-point slack band.

**Reading:**
- The K = 16 tables equal the agent on every shock and overall (0.359 vs 0.360); the D2 gap of the old K = 4 tables (+0.058, section 5) is gone, because substitute in the vendor channel is now learned.
- Against the rule: overall −0.230, D3 −0.685 and better than the strongest baseline (always reassign) by −0.082; D1 slightly worse than the rule (+0.005), as the agent itself.
- The price of the larger tables: a few rarely used rules (2 decisions each) escalate without checking for a free backup worker, about one violation per ten episodes.

#### 6c. BPI 2012, K = 16: export, verification and benchmark (Gate D, 2026-12-06)

K = 16 chosen by the user (same size on all logs). Files in `Module 4/artifacts/bpi2012/`: `bpi2012_recovery.dmn`, `bpi2012_recovery.bpmn`, `export.json`, `fidelity.json`, `verification.json/.md`, `bench_dmn_s200x64.json`, `benchmark.md`. The DMN file decides like the trees on all 10,386 evaluation decisions (0 mismatches); rules: offer dispatch 16, telephony 16, missing documents 2 (34 in total).

**Benchmark** (the DMN file on 64 episodes per shock, seeds 200–263; the agent answers SLA alerts; tables − comparator, negative = tables better, bold = significant):

| Shock | Tables | Agent | vs agent | Rule | vs rule | Strongest baseline | vs strongest |
|---|---|---|---|---|---|---|---|
| D1 offer outage | 0.307 | 0.324 | −0.017 ± 0.067 | 0.372 | −0.065 ± 0.099 | always substitute 0.346 | −0.038 ± 0.083 |
| D2 telephony outage | 0.403 | 0.471 | −0.068 ± 0.111 | 0.497 | −0.094 ± 0.195 | rule | −0.094 ± 0.195 |
| D3 missing documents | 0.867 | 0.867 | 0.000 ± 0.000 | 0.054 | **+0.813 ± 0.202** | rule | **+0.813 ± 0.202** |
| Overall | 0.526 | 0.554 | −0.028 ± 0.043 | 0.308 | **+0.218 ± 0.115** | rule | **+0.218 ± 0.115** |

Mask violations: 0 per episode on every shock. Fidelity (weighted agreement with the agent): 98.6% on the tables' own decisions, 99.0% on the agent's.

**The missing-documents table** (2 rules, identical to the agent in every benchmark episode):

| If | Then |
|---|---|
| no backup worker free | retry |
| a backup worker free | escalate |

**Verification:**

| Table | V1 complete / unique | V2 availability | V3 urgency monotone (escalate / wait) | V4 ε median / p10 | Slack change that flips (h, median) |
|---|---|---|---|---|---|
| Offer dispatch | pass / pass | pass | fail / pass | 0.250 / 0.057 | 58 |
| Telephony | pass / pass | pass | pass / pass | 0.030 / 0.011 | – (slack not used) |
| Missing documents | pass / pass | fail (retry without retries left) | pass / pass | 0.250 / 0.250 | – (slack not used) |

- Missing documents, V2: the retry rule (1,662 observed decisions) does not test "retries left"; no violation on the benchmark.
- Offer dispatch, V3: escalates at 43.9% slack but not at 43.4% (rules 6 and 5, 2 and 3 observed decisions): a 0.5-point band, rare in practice.
- Telephony, V4: median distance to a rule with another action 0.030 (scaled inputs), the smallest of all tables: its decisions lie close to rule borders, so small changes in the state can flip them.

**Reading:**
- The tables equal or beat the agent on every shock (none significant) and never pick an unavailable action.
- They inherit the agent's D3 failure exactly (0.867, rule 0.054), and the 2-rule table explains it: the agent escalates whenever a backup worker is free and retries otherwise. This confirms the open hypothesis of section 2 ("Why D3 fails": the agents escalate whenever a backup worker is free, so the backup capacity sets the number of escalations) directly from the distilled policy.
- Overall the tables are significantly worse than the rule (+0.218), for the same reason as the agent (D3).
