# Run single-shot blind TEST verification on slam_es_en_500 and finalize Kademe 1 report

Type: task
Status: open
Blocked by: 11, 13

## Question

Waiting on [Train and benchmark 7 supervised models and 7 unsupervised methods on slam_es_en_500](11-train-7-supervised-and-7-unsupervised.md) and [Implement 4-modality EN->ES Adaptive ITS engine, Variant B English UI, demo time-warp, and tests](13-implement-multimodal-its-engine-and-ui.md).

Execute the single-shot blind `TEST` verification only after all models, multimodal modules, engine logic, English UI, and automated tests are frozen and green:

- Evaluate all 7 frozen supervised models (`LR12` baseline through `HistGradientBoosting`) once on blind `data/prepared/slam_es_en_500/test_exercises.jsonl` (continuing sequentially across `TRAIN + DEV -> TEST`) with imbalance-aware metrics (`Log-Loss`, `ROC-AUC`, `PR-AUC`, `Error Recall/F1`, `Balanced Accuracy`, `ECE-10`) and learner-clustered 2,000-draw paired bootstrap 95% confidence intervals.
- Audit frozen `unsupervised_v2` 6D cluster stability and `Profile Confidence` behavior on `DEV` and blind `TEST` without modifying hyperparameters or selection rules.
- Update the Requirements Traceability Matrix (`RTM`) in `docs/requirements_v2.md` with observed test & metric evidence and publish a clear bilingual/English verification report summarizing all Kademe 1 milestones on local branch `kademe-1`.
