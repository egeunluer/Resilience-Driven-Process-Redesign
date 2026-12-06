DMN tables of bpic2019 on the benchmark (64 episodes per shock, seeds 200–263); difference tree − comparator with 95% interval, negative = tree better, bold = significant.

| Shock | Tree | Agent | vs agent | Rule | vs rule | Strongest baseline | vs strongest | Mask violations per episode |
|---|---|---|---|---|---|---|---|---|
| D1_payment_run_outage | -0.009 | -0.008 | -0.000 ± 0.001 | -0.014 | **+0.005 ± 0.004** | rule -0.014 | **+0.005 ± 0.004** | 0.08 |
| D2_vendor_channel_outage | 0.468 | 0.464 | +0.004 ± 0.021 | 0.478 | -0.011 ± 0.035 | rule 0.478 | -0.011 ± 0.035 | 0.12 |
| D3_mismatch_surge | 0.619 | 0.623 | -0.004 ± 0.023 | 1.304 | **-0.685 ± 0.089** | always_reassign 0.701 | **-0.082 ± 0.031** | 0.00 |
| Overall | 0.359 | 0.360 | -0.000 ± 0.010 | 0.589 | **-0.230 ± 0.056** | rule 0.589 | **-0.230 ± 0.056** | 0.07 |

Rules per table: payment_run_outage 16, vendor_channel_outage 16, invoice_mismatch 15

Fidelity (weighted agreement with the agent): on the tree's own decisions 99.5%, on the agent's 99.5%; mask violations 0.01%

Verification: payment_run_outage: complete pass, unique pass, no_escalation_without_free_backup_worker fail, no_retry_without_retries_left pass, only_allowed_actions pass, escalate_monotone pass, waiting_monotone fail; vendor_channel_outage: complete pass, unique pass, no_escalation_without_free_backup_worker fail, no_retry_without_retries_left pass, only_allowed_actions pass, escalate_monotone pass, waiting_monotone pass; invoice_mismatch: complete pass, unique pass, no_escalation_without_free_backup_worker pass, no_retry_without_retries_left fail, only_allowed_actions pass, escalate_monotone pass, waiting_monotone pass; _source: 
