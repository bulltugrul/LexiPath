# Run single-shot blind TEST verification on slam_es_en_500 and finalize Kademe 1 report

Type: task
Status: resolved
Blocked by: 11, 13

## Question

Waiting on [Train and benchmark 7 supervised models and 7 unsupervised methods on slam_es_en_500](11-train-7-supervised-and-7-unsupervised.md) and [Implement 4-modality EN->ES Adaptive ITS engine, Variant B English UI, demo time-warp, and tests](13-implement-multimodal-its-engine-and-ui.md).

Execute the single-shot blind `TEST` verification only after all models, multimodal modules, engine logic, English UI, and automated tests are frozen and green:

- Evaluate all 7 frozen supervised models (`LR12` baseline through `HistGradientBoosting`) once on blind `data/prepared/slam_es_en_500/test_exercises.jsonl` (continuing sequentially across `TRAIN + DEV -> TEST`) with imbalance-aware metrics (`Log-Loss`, `ROC-AUC`, `PR-AUC`, `Error Recall/F1`, `Balanced Accuracy`, `ECE-10`) and learner-clustered 2,000-draw paired bootstrap 95% confidence intervals.
- Audit frozen `unsupervised_v2` 6D cluster stability and `Profile Confidence` behavior on `DEV` and blind `TEST` without modifying hyperparameters or selection rules.
- Update the Requirements Traceability Matrix (`RTM`) in `docs/requirements_v2.md` with observed test & metric evidence and publish a clear bilingual/English verification report summarizing all Kademe 1 milestones on local branch `kademe-1`.

## Answer

Completed on `2026-11-28` via single-shot execution of [`src/evaluate_blind_test_v2.py`](../../../../src/evaluate_blind_test_v2.py) (`single_shot: true`, `no_retraining_after_test: true`, `zero_overlap_verified: true`) with frozen v1 and v2 `.joblib` SHA-256 digests unchanged:

- **Blind `TEST` (`43,130` targets, `498` learners, `19.69%` error rate) — [`outputs/v2_models/blind_test_verification_v2.json`](../../../../outputs/v2_models/blind_test_verification_v2.json)**:
  - **`hist_gbdt`** outperformed `v1_lr12` (`Log-Loss = 0.40597` vs `0.41919`, `2,000`-draw learner-clustered paired bootstrap 95% CI `[0.01138, 0.01514]`; `ROC-AUC = 0.7832` vs `0.7636`; `PR-AUC(Error) = 0.5173` vs `0.4829`; `Error F1@0.5 = 0.3722` vs `0.3038`; `Balanced Acc = 0.6131` vs `0.5860`; `ECE-10 = 0.00321`).
  - All `7` frozen supervised models were evaluated side-by-side (`v1_lr12`, `das3h_lr`, `extended_hlr`, `decision_tree`, `random_forest`, `mlp`, `hist_gbdt`).
- **Frozen 6D Unsupervised Audit (`TRAIN_end -> DEV_end -> TEST_end`, `500` learners)**:
  - Mean `Profile Confidence` increased monotonically `0.7981 -> 0.8108 -> 0.8214` (median `0.8401`); scaled `Silhouette` remained `0.2461 -> 0.2342 -> 0.2311` with `81.0%` (`TRAIN -> DEV`) and `83.0%` (`DEV -> TEST`) exact group retention.
- **Reports & Verification**: Published [`docs/kademe_1_final_report.md`](../../../kademe_1_final_report.md), updated [`docs/requirements_v2.md`](../../../requirements_v2.md) RTM (`MLR-02..05` **`Verified (T11, T14 Blind TEST)`**), kept `read_slam_exercises('test')` guarded by default (`PermissionError`), and verified all repository tests pass (`73/73`).
