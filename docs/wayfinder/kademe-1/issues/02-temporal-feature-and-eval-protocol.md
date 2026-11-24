# Lock temporal feature schema and GroupKFold + DEV evaluation protocol

Type: grilling
Status: open
Blocked by: 01

## Question

Waiting on [Audit DAS3H, Extended HLR, HistGradientBoosting API, and slam200 temporal & cold-start distributions](01-model-and-data-audit.md).

Settle the exact leakage-free feature contract shared between offline `slam200` training and live `tutor_engine.py` inference, and lock the evaluation protocol before launching [Specify Extended Half-Life Regression (HLR) parameterization and objective](03-extended-hlr-specification.md) and [Run controlled bake-off prototype (DAS3H-LR vs Extended HLR vs HistGradientBoosting)](04-supervised-bakeoff-prototype.md):

- Exact DAS3H time-window boundaries, `is_unseen`, `prev_correct × log(1 + Δt)` interaction terms, and streak features (word/format-level vs. overall),
- Exact out-of-fold word-difficulty computation for `HistGradientBoosting` (leakage prevention inside `GroupKFold` and temporal `DEV`, plus unseen-word fallback),
- Exact cold-start `GroupKFold` definition (first 30 targets per held-out learner, fold count/seed, ECE bin scheme) and exact temporal `DEV` non-regression guardrail relative to v1 `LR12`.
