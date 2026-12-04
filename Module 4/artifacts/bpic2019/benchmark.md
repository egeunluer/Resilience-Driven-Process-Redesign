DMN tables of bpic2019 on the benchmark (64 episodes per shock, seeds 200–263); difference tree − comparator with 95% interval, negative = tree better, bold = significant.

| Shock | Tree | Agent | vs agent | Rule | vs rule | Strongest baseline | vs strongest | Mask violations per episode |
|---|---|---|---|---|---|---|---|---|
| D1_payment_run_outage | -0.015 | -0.008 | **-0.007 ± 0.003** | -0.014 | **-0.001 ± 0.001** | rule -0.014 | **-0.001 ± 0.001** | 0.00 |
| D2_vendor_channel_outage | 0.522 | 0.464 | **+0.058 ± 0.037** | 0.478 | **+0.043 ± 0.043** | rule 0.478 | **+0.043 ± 0.043** | 0.00 |
| D3_mismatch_surge | 0.615 | 0.623 | -0.008 ± 0.025 | 1.304 | **-0.689 ± 0.093** | always_reassign 0.701 | **-0.085 ± 0.025** | 0.00 |
| Overall | 0.374 | 0.360 | +0.014 ± 0.016 | 0.589 | **-0.215 ± 0.058** | rule 0.589 | **-0.215 ± 0.058** | 0.00 |

Rules per table: payment_run_outage 2, vendor_channel_outage 3, invoice_mismatch 4, sla_risk 1

Fidelity (weighted agreement with the agent): on the tree's own decisions 99.0%, on the agent's 99.0%; mask violations 0.00%

Verification: payment_run_outage: complete pass, unique pass, no_escalation_without_free_backup_worker pass, no_retry_without_retries_left pass, only_allowed_actions pass, escalate_monotone pass, waiting_monotone pass; vendor_channel_outage: complete pass, unique pass, no_escalation_without_free_backup_worker pass, no_retry_without_retries_left pass, only_allowed_actions pass, escalate_monotone pass, waiting_monotone pass; invoice_mismatch: complete pass, unique pass, no_escalation_without_free_backup_worker pass, no_retry_without_retries_left pass, only_allowed_actions pass, escalate_monotone pass, waiting_monotone pass; sla_risk: complete pass, unique pass, no_escalation_without_free_backup_worker pass, no_retry_without_retries_left pass, only_allowed_actions fail, escalate_monotone pass, waiting_monotone pass; _source: 
