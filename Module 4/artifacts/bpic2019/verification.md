| Table | complete | unique | no_escalation_without_free_backup_worker | no_retry_without_retries_left | only_allowed_actions | escalate_monotone | waiting_monotone | robustness ε median / p10 | slack change that flips (h, median) |
|---|---|---|---|---|---|---|---|---|---|
| payment_run_outage | pass | pass | pass | pass | pass | pass | pass | 0.372 / 0.259 | – |
| vendor_channel_outage | pass | pass | pass | pass | pass | pass | pass | 0.580 / 0.250 | – |
| invoice_mismatch | pass | pass | pass | pass | pass | pass | pass | 0.623 / 0.233 | – |
| sla_risk | pass | pass | pass | pass | fail | pass | pass | – / – | – |

**sla_risk, only_allowed_actions: counterexample** `{"cases": [{"rule": 0, "action": "substitute", "cause": "invoice_mismatch"}]}`
