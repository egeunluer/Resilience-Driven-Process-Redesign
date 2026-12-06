DMN tables of bpic2017 on the benchmark (64 episodes per shock, seeds 200–263); difference tree − comparator with 95% interval, negative = tree better, bold = significant.

| Shock | Tree | Agent | vs agent | Rule | vs rule | Strongest baseline | vs strongest | Mask violations per episode |
|---|---|---|---|---|---|---|---|---|
| D1_offer_outage | 0.251 | 0.248 | +0.003 ± 0.005 | 0.255 | -0.004 ± 0.012 | always_substitute 0.251 | +0.000 ± 0.013 | 0.00 |
| D2_telephony_outage | 0.830 | 0.813 | **+0.017 ± 0.013** | 0.976 | **-0.145 ± 0.033** | rule 0.976 | **-0.145 ± 0.033** | 0.00 |
| D3_documents_surge | -0.124 | -0.102 | -0.021 ± 0.026 | -0.093 | -0.031 ± 0.055 | rule -0.093 | -0.031 ± 0.055 | 0.00 |
| Overall | 0.319 | 0.319 | -0.000 ± 0.010 | 0.379 | **-0.060 ± 0.023** | rule 0.379 | **-0.060 ± 0.023** | 0.00 |

Rules per table: offer_dispatch_outage 16, telephony_outage 16, documents_missing 16

Fidelity (weighted agreement with the agent): on the tree's own decisions 98.7%, on the agent's 98.8%; mask violations 0.00%

Verification: offer_dispatch_outage: complete pass, unique pass, no_escalation_without_free_backup_worker pass, no_retry_without_retries_left pass, only_allowed_actions pass, escalate_monotone fail, waiting_monotone fail; telephony_outage: complete pass, unique pass, no_escalation_without_free_backup_worker pass, no_retry_without_retries_left pass, only_allowed_actions pass, escalate_monotone pass, waiting_monotone pass; documents_missing: complete pass, unique pass, no_escalation_without_free_backup_worker pass, no_retry_without_retries_left fail, only_allowed_actions pass, escalate_monotone fail, waiting_monotone pass; _source: 
