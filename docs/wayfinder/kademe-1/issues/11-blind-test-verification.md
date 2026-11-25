# Run single-shot blind TEST verification and final v1 vs v2 comparison report

Type: task
Status: open
Blocked by: 09, 10

## Question

Waiting on [Train and audit production v2 HistGradientBoosting and 6D K-Means artifacts](09-train-v2-production-models.md) and [Implement v2 adaptive TutorEngine, SQLite migration, Variant B UI, and tests](10-implement-v2-engine-and-ui.md).

Execute the one-time blind evaluation on `data/prepared/slam200/test_exercises.jsonl` only after all v2 models, `TutorEngine`, UI, and automated tests are finalized:

- Evaluate frozen `v1 LR12` vs. frozen `v2 HistGradientBoosting` on blind `TEST` (continuing learner history sequentially across `TRAIN + DEV -> TEST`, matching midterm protocol) for log-loss, Brier score, ROC-AUC, ECE-10, and learner-clustered paired bootstrap 95% CIs,
- Verify runtime `6D` cluster stability / confidence progression on `DEV` and blind `TEST` without re-tuning any hyperparameters or selection decisions,
- Save a concise verification report summarizing Kademe 1 cold-start, `DEV`, blind `TEST`, and end-to-end test results on local branch `kademe-1`.
