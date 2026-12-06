| Table | complete | unique | no_escalation_without_free_backup_worker | no_retry_without_retries_left | only_allowed_actions | escalate_monotone | waiting_monotone | robustness ε median / p10 | slack change that flips (h, median) |
|---|---|---|---|---|---|---|---|---|---|
| payment_run_outage | pass | pass | fail | pass | pass | pass | fail | 0.336 / 0.131 | 1390.308 |
| vendor_channel_outage | pass | pass | fail | pass | pass | pass | pass | 0.342 / 0.184 | 543.504 |
| invoice_mismatch | pass | pass | pass | fail | pass | pass | pass | 0.402 / 0.124 | 469.740 |

**payment_run_outage, no_escalation_without_free_backup_worker: counterexample** `{"input": {"hours_since_onset": 94.5667, "hour_of_day": 0.0, "decisions_waiting": 0.0, "cases_hit": 0.0, "on_track_pct_rolling": 87.7895, "open_cases": 0.0, "work_items_queued": 0.0, "stage": "order", "slack_pct_of_deadline": 0.0, "case_age_days": 0.0, "days_to_external_deadline": 0.0}, "rules": [2], "note": "the table does not test the input, so the escalate rules apply at 0 too", "observed_decisions_in_rules": {"2": 2}}`

**payment_run_outage, waiting_monotone: counterexample** `{"higher_slack": {"hours_since_onset": 21.7875, "hour_of_day": 0.0, "decisions_waiting": 0.0, "cases_hit": 151.0, "on_track_pct_rolling": 70.0, "open_cases": 0.0, "work_items_queued": 113.0, "stage": "payment_block", "slack_pct_of_deadline": 38.7173, "case_age_days": 0.0, "days_to_external_deadline": 17.4516}, "lower_slack_value": 38.2173, "rules": [14, 13], "observed_decisions_in_rules": {"14": 18, "13": 18}}`

**vendor_channel_outage, no_escalation_without_free_backup_worker: counterexample** `{"input": {"hours_since_onset": 0.0, "free_backup_workers": 0.0, "cases_hit": 0.0, "on_track_pct": 70.0, "slack_pct_of_deadline": 0.0, "case_age_days": 0.0, "days_to_external_deadline": 18.0299}, "rules": [13], "note": "", "observed_decisions_in_rules": {"13": 2}}`

**invoice_mismatch, no_retry_without_retries_left: counterexample** `{"input": {"hours_since_onset": 64.9226, "hour_of_day": 0.0, "free_backup_workers": 1.5, "on_track_pct": 70.0, "slack_pct_of_deadline": 0.0, "case_age_days": 51.034, "days_to_external_deadline": 16.3779}, "rules": [13], "note": "the table does not test the input, so the retry rules apply at 0 too", "observed_decisions_in_rules": {"13": 20}}`
