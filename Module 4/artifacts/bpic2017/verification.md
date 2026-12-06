| Table | complete | unique | no_escalation_without_free_backup_worker | no_retry_without_retries_left | only_allowed_actions | escalate_monotone | waiting_monotone | robustness ε median / p10 | slack change that flips (h, median) |
|---|---|---|---|---|---|---|---|---|---|
| offer_dispatch_outage | pass | pass | pass | pass | pass | fail | fail | 0.158 / 0.036 | 100.369 |
| telephony_outage | pass | pass | pass | pass | pass | pass | pass | 0.171 / 0.023 | 60.934 |
| documents_missing | pass | pass | pass | fail | pass | fail | pass | 0.250 / 0.127 | 221.315 |

**offer_dispatch_outage, escalate_monotone: counterexample** `{"higher_slack": {"hours_since_onset": 0.0, "free_backup_workers": 1.5, "hit_cases_slack_2_7d_pct": 81.8172, "on_track_pct": 70.0, "on_track_pct_rolling": 91.8018, "slack_pct_of_deadline": -35.762, "case_age_days": 13.297}, "lower_slack_value": -54.2972, "rules": [14, 4], "observed_decisions_in_rules": {"14": 43, "4": 0}}`

**offer_dispatch_outage, waiting_monotone: counterexample** `{"higher_slack": {"hours_since_onset": 0.0, "free_backup_workers": 1.5, "hit_cases_slack_2_7d_pct": 81.8172, "on_track_pct": 70.0, "on_track_pct_rolling": 91.8018, "slack_pct_of_deadline": -35.762, "case_age_days": 13.297}, "lower_slack_value": -54.2972, "rules": [14, 4], "observed_decisions_in_rules": {"14": 43, "4": 0}}`

**documents_missing, no_retry_without_retries_left: counterexample** `{"input": {"hours_since_onset": 69.1154, "free_backup_workers": 0.0, "slack_pct_of_deadline": 30.1578, "case_age_days": 19.1522, "stage_visit": 3.0, "offers": 3.0}, "rules": [5], "note": "the table does not test the input, so the retry rules apply at 0 too", "observed_decisions_in_rules": {"5": 572}}`

**documents_missing, escalate_monotone: counterexample** `{"higher_slack": {"hours_since_onset": 69.1154, "free_backup_workers": 1.0, "slack_pct_of_deadline": 41.242, "case_age_days": 19.1522, "stage_visit": 0.0, "offers": 3.0}, "lower_slack_value": 29.6578, "rules": [13, 3], "observed_decisions_in_rules": {"13": 13, "3": 59}}`
