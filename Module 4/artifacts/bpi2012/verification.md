| Table | complete | unique | no_escalation_without_free_backup_worker | no_retry_without_retries_left | only_allowed_actions | escalate_monotone | waiting_monotone | robustness ε median / p10 | slack change that flips (h, median) |
|---|---|---|---|---|---|---|---|---|---|
| offer_dispatch_outage | pass | pass | pass | pass | pass | fail | pass | 0.250 / 0.057 | 58.012 |
| telephony_outage | pass | pass | pass | pass | pass | pass | pass | 0.030 / 0.011 | – |
| documents_missing | pass | pass | pass | fail | pass | pass | pass | 0.250 / 0.250 | – |

**offer_dispatch_outage, escalate_monotone: counterexample** `{"higher_slack": {"hours_since_onset": 42.1474, "hour_of_day": 0.0, "free_backup_workers": 2.0, "on_track_pct": 70.0, "on_track_pct_rolling": 84.2752, "arrivals_24h": 0.0, "slack_pct_of_deadline": 43.8609}, "lower_slack_value": 43.3609, "rules": [6, 5], "observed_decisions_in_rules": {"6": 2, "5": 3}}`

**documents_missing, no_retry_without_retries_left: counterexample** `{"input": {"free_backup_workers": 0.0}, "rules": [0], "note": "the table does not test the input, so the retry rules apply at 0 too", "observed_decisions_in_rules": {"0": 1662}}`
