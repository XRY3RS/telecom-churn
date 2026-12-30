# Experiment notes

Dates are from the runs that produced the saved artifact. Seed 42 everywhere, 80/20 stratified split.

## Dec 24 - data sanity
- UCI file has double spaces in half the headers (`Call  Failure`, `Subscription  Length`). Normalise with a whitespace regex in `clean()`.
- 300 exact duplicate rows out of 3150. Dropping them leaves 2850 (446 churners, 15.6%). First run with duplicates left in had suspiciously clean train/test agreement; not worth the risk in a demo.
- No missing values. `Churn` is already 0/1.

## Dec 25 - first pass
- Logistic regression on scaled + one-hot features: acc 0.9070, AUC 0.9313. Decent, but recall on churners is poor (F1 0.6294) because of the 5.4:1 imbalance.
- Added SMOTE. First tried it on the full dataframe before splitting and got ~0.97 - that was leakage, undone immediately. Moved SMOTE into `imblearn.pipeline.Pipeline` between the preprocessor and estimator so CV folds resample only their own training data.
- Plain XGBoost got AUC 0.9805; with SMOTE 0.9778 on this particular split. SMOTE is not automatically better for AUC here, but it stabilises recall on the minority class, so kept it in the final pipeline.

## Dec 27 - feature engineering
Row-wise ratios only (nothing that could peek at the label):
- `failure_rate` = Call Failure / (Frequency of use + 1)
- `usage_per_call` = Seconds of Use / (Frequency of use + 1)
- `events_per_month` = (Frequency of use + Frequency of SMS) / (Subscription Length + 1)
- `value_per_month` = Customer Value / (Subscription Length + 1)

Random forest jumped to 0.9596 / 0.9868. XGBoost tuned on 3-fold CV (324 combinations, ~38s) landed at 0.9614 accuracy, 0.9874 AUC, 0.8817 F1 with max_depth=4, 500 trees, lr=0.05, subsample=0.8, colsample_bytree=0.8.

## Dec 28 - operating point
- Default 0.5 cutoff: 15 false positives, 7 false negatives on the 570-row holdout.
- Losing a subscriber is more expensive than one unnecessary retention offer, so picked the cutoff on 5-fold out-of-fold predictions with `cost = FP + 2*FN` -> 0.34. On holdout that gives 83/89 churners caught (recall 0.9326) for 18 false alarms, accuracy 0.9579.
- Did not tune the cutoff on the holdout itself.

## Dec 29 - sanity check on "too good to be true"
`Complains` and `Status` carry a lot of signal in this dataset (83.0% churn for complainers, 47.3% for suspended lines). Retrained without both columns: acc 0.9228, AUC 0.9591. So the model is not just memorising those two flags, but they do explain a chunk of the headline number. If this were deployed for real, I'd want to confirm complaints are logged *before* the churn event, otherwise that column is not available at inference time.
