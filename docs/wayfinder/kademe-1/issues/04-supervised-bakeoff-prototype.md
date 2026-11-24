# Run controlled bake-off prototype (DAS3H-LR vs Extended HLR vs HistGradientBoosting)

Type: prototype
Status: open
Blocked by: 02, 03

## Question

Waiting on [Lock temporal feature schema and GroupKFold + DEV evaluation protocol](02-temporal-feature-and-eval-protocol.md) and [Specify Extended Half-Life Regression (HLR) parameterization and objective](03-extended-hlr-specification.md).

Run a controlled bake-off on `TRAIN` → cold-start `GroupKFold` (first 30 targets) and temporal `DEV` (with `TEST` strictly unopened) comparing:
- v1 `LR12` baseline,
- `DAS3H-LR` (`is_unseen`, `prev_correct × log(1 + Δt)`, multi-time-window features),
- `Extended HLR` ($p = p_0 \cdot 2^{-\Delta t / h}$),
- `HistGradientBoosting` (out-of-fold word difficulty + `Δt=NaN` + `monotonic_cst=-1`).

Evaluate log-loss, Brier score, ECE, ROC-AUC, and inference latency; inspect synthetic forgetting curves $P(\text{correct} \mid \Delta t)$ on the 48 catalog words across $\Delta t \in [0, 14\text{ days}]$ to select the v2 winner, determine whether post-hoc calibration is needed, and unblock [Design cluster-driven round composition and continuous P(correct | Δt) word-selection policy](06-adaptive-policy-design.md).
