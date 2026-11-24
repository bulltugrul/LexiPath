# Audit DAS3H, Extended HLR, HistGradientBoosting API, and slam200 temporal & cold-start distributions

Type: research
Status: open
Blocked by: none

## Question

Gather primary-source and empirical facts needed to unblock [Lock temporal feature schema and GroupKFold + DEV evaluation protocol](02-temporal-feature-and-eval-protocol.md), [Specify Extended Half-Life Regression (HLR) parameterization and objective](03-extended-hlr-specification.md), and [Define 6-dimensional behavioral profile, shrinkage priors, confidence metric, and multi-snapshot K-Means](05-six-dim-profile-and-clustering.md):

1. **Primary-source DAS3H multi-time-window formulation**: Verify Choffin et al. (EDM 2019) exact time-window boundaries and `log(1 + count)` encoding across correct/total attempt windows.
2. **Primary-source Half-Life Regression formulation & loss**: Verify Settles & Meeder (ACL 2016) equation, dual loss objective (recall error + $\alpha$ half-life term), half-life bounds, and optimization considerations for the extended $p = p_0(x_{\text{static}}) \cdot 2^{-\Delta t / h(x_{\text{memory}})}$ variant.
3. **Exact `scikit-learn 1.9.1` `HistGradientBoostingClassifier` API in `.venv`**: Inspect `monotonic_cst` signature/constraints, native `NaN` handling paired with monotonic constraints, and categorical/numeric feature support in the installed environment.
4. **Empirical `slam200` `TRAIN` & `DEV` audit** (*STRICTLY excluding `test_exercises.jsonl`*):
   - `is_unseen` rates across `TRAIN`, `DEV`, and cold-start slices,
   - `Δt` distribution across candidate DAS3H time windows (`1h`, `1d`, `1w`, `1m`, `all`),
   - `GroupKFold(n_splits=5)` first-30-target `Cold-Start Slice` row counts, positive rates, and `is_unseen` rates,
   - Per-learner exercise count distribution and multi-snapshot coverage at checkpoints (`12, 36, 100, end`), plus preliminary missingness check for the planned 6 behavioral dimensions,
   - `TRAIN` frequency and difficulty spread of the 48 catalog words.
