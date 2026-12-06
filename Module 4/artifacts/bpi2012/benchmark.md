DMN tables of bpi2012 on the benchmark (64 episodes per shock, seeds 200–263); difference tree − comparator with 95% interval, negative = tree better, bold = significant.

| Shock | Tree | Agent | vs agent | Rule | vs rule | Strongest baseline | vs strongest | Mask violations per episode |
|---|---|---|---|---|---|---|---|---|
| D1_offer_outage | 0.307 | 0.324 | -0.017 ± 0.067 | 0.372 | -0.065 ± 0.099 | always_substitute 0.346 | -0.038 ± 0.083 | 0.00 |
| D2_telephony_outage | 0.403 | 0.471 | -0.068 ± 0.111 | 0.497 | -0.094 ± 0.195 | rule 0.497 | -0.094 ± 0.195 | 0.00 |
| D3_documents_surge | 0.867 | 0.867 | +0.000 ± 0.000 | 0.054 | **+0.813 ± 0.202** | rule 0.054 | **+0.813 ± 0.202** | 0.00 |
| Overall | 0.526 | 0.554 | -0.028 ± 0.043 | 0.308 | **+0.218 ± 0.115** | rule 0.308 | **+0.218 ± 0.115** | 0.00 |

Rules per table: offer_dispatch_outage 16, telephony_outage 16, documents_missing 2

Fidelity (weighted agreement with the agent): on the tree's own decisions 98.6%, on the agent's 99.0%; mask violations 0.00%

Verification: offer_dispatch_outage: complete pass, unique pass, no_escalation_without_free_backup_worker pass, no_retry_without_retries_left pass, only_allowed_actions pass, escalate_monotone fail, waiting_monotone pass; telephony_outage: complete pass, unique pass, no_escalation_without_free_backup_worker pass, no_retry_without_retries_left pass, only_allowed_actions pass, escalate_monotone pass, waiting_monotone pass; documents_missing: complete pass, unique pass, no_escalation_without_free_backup_worker pass, no_retry_without_retries_left fail, only_allowed_actions pass, escalate_monotone pass, waiting_monotone pass; _source: 
