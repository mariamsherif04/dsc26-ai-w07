# Drift report

`nour.drift.drift_report` on `data/reference.csv` vs `data/current.csv` (3,000 rows each, threshold 0.2):

| column | PSI | missing (ref) | missing (current) | drifted |
|---|---|---|---|---|
| weeks_of_cover | 1.217 | 0.0% | 0.0% | yes |
| supplier_lead_time_days | 3.317 | 0.0% | 0.0% | yes |
| orders_last_4w | 0.004 | 0.0% | 0.0% | no |
| supplier_fill_rate | 3.715 | 3.1% | 15.7% | yes (PSI and missing-rate jump) |
| therapeutic_class | 0.002 | 0.0% | 0.0% | no |

Drifted columns: `supplier_fill_rate`, `supplier_lead_time_days`, `weeks_of_cover`.

Dr. Mona, the supplier side moved sharply while demand did not: median lead time went from 14 to 26 days, the average fill rate dropped from 0.92 to 0.74, and stock cover fell from about 8 to 5 weeks, whereas orders (about 100 per 4 weeks) and the mix of therapeutic classes are unchanged. This looks like a supply shock, meaning suppliers are delivering later and less than they promise, so branches are running down their stock even though pharmacists are ordering as usual. The fill rate also went missing in 15.7% of rows (up from 3.1%), which suggests suppliers or the feed are no longer reporting it reliably, so those rows deserve a data-quality check too. The model was trained on the "before" month, so it is now seeing lead times and fill rates it has rarely met, and its scores should be treated with caution until it is retrained on post-shock data. Until then the service should keep logging fallback rate and latency, route requests outside the training ranges to the transparent rule-based fallback, and raise an alert whenever this drift report flags a column so someone reviews it.