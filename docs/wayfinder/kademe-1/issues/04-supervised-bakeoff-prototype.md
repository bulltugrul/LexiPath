# Run controlled bake-off prototype (DAS3H-LR vs Extended HLR vs HistGradientBoosting)

Type: prototype
Status: resolved
Blocked by: 02, 03

## Question

Waiting on [Lock temporal feature schema and GroupKFold + DEV evaluation protocol](02-temporal-feature-and-eval-protocol.md) and [Specify Extended Half-Life Regression (HLR) parameterization and objective](03-extended-hlr-specification.md).

Run a controlled bake-off on `TRAIN` → cold-start `GroupKFold` (first 30 targets) and temporal `DEV` (with `TEST` strictly unopened) comparing:
- v1 `LR12` baseline,
- `DAS3H-LR` (`is_unseen`, `prev_correct × log(1 + Δt)`, multi-time-window features),
- `Extended HLR` ($p = p_0 \cdot 2^{-\Delta t / h}$),
- `HistGradientBoosting` (out-of-fold word difficulty + `Δt=NaN` + `monotonic_cst=-1`).

Evaluate log-loss, Brier score, ECE, ROC-AUC, and inference latency; inspect synthetic forgetting curves $P(\text{correct} \mid \Delta t)$ on the 48 catalog words across $\Delta t \in [0, 14\text{ days}]$ to select the v2 winner, determine whether post-hoc calibration is needed, and unblock [Design cluster-driven round composition and continuous P(correct | Δt) word-selection policy](06-adaptive-policy-design.md).

## Answer

Controlled bake-off verdict confirmed by the user (unblocking [Design cluster-driven round composition and continuous P(correct | Δt) word-selection policy](06-adaptive-policy-design.md)):

- **Selected v2 supervised model**: `hist_gbdt` (`HistGradientBoostingClassifier` with `learning_rate=0.03`, `max_leaf_nodes=15`, `min_samples_leaf=100`, `l2_regularization=5.0`, `n_iter=300`, `monotonic_cst={'dt_word_days': -1, 'dt_wf_days': -1}` and `0` elsewhere, native `NaN` + unconstrained `is_unseen_*`, `m=10` hierarchical OOF `Reference Difficulty`, native `pd.Categorical` `format`).
- **Empirical Evidence (`test_exercises.jsonl` strictly unopened)**:
  - **Cold-start `strict30` (`6,000` OOF targets)**: `log_loss = 0.3352` (vs. `v1_lr12` `0.3569`, `das3h_lr` `0.3548`, `extended_hlr` `0.3558`), `ECE-10 = 0.0082`, `Brier = 0.0978`, `ROC-AUC = 0.7245`. Learner-clustered 2,000-draw paired bootstrap 95% CIs vs. every competitor stay strictly above `0` (`v1_lr12 - hist_gbdt = +0.0217 [0.0165, 0.0267]`, `das3h_lr - hist_gbdt = +0.0196 [0.0143, 0.0252]`, `extended_hlr - hist_gbdt = +0.0206 [0.0153, 0.0261]`). Secondary `cover30_full_ex` (`0.3388`) and full `TRAIN` OOF (`0.3663`) confirm the identical ranking.
  - **Temporal `DEV` (`23,583` targets)**: `log_loss = 0.39289` (well below the `0.4034` guardrail; `v1_lr12 - hist_gbdt = +0.0075 [0.0046, 0.0102]`), `ECE-10 = 0.0050`, `ROC-AUC = 0.7857`, `error_recall@0.5 = 26.22%` (`1,147/4,375` vs. `916` for `v1_lr12`).
  - **Inference latency**: `5.53 ms` median (`6.92 ms` p95) for a 48-candidate batch (`5.67 ms` single row).
- **Post-hoc calibration verdict**: Not required (`strict30 ECE-10 = 0.0082 <= 0.020`, `DEV ECE-10 = 0.0050 <= 0.015`).
- **Accepted caveats carried to Ticket 06**: Tiny `+0.00168` max upward wiggle at `1d -> 3d` caused by unconstrained `das3h_*_1d` window drop (acceptable in practice), and a flatter forgetting tail beyond `1d` on hard words — to be complemented by forgetting-urgency weighting in [Design cluster-driven round composition and continuous P(correct | Δt) word-selection policy](06-adaptive-policy-design.md).
- **Prototype artifacts**: [`prototype_supervised_bakeoff.py`](../../../../src/prototype_supervised_bakeoff.py), [`comparison.json`](../../../../outputs/prototype_supervised_bakeoff/comparison.json), [`forgetting_curves_48words.json`](../../../../outputs/prototype_supervised_bakeoff/forgetting_curves_48words.json), [`bakeoff_comparison.png`](../../../../outputs/prototype_supervised_bakeoff/bakeoff_comparison.png), [`forgetting_curves.png`](../../../../outputs/prototype_supervised_bakeoff/forgetting_curves.png).
