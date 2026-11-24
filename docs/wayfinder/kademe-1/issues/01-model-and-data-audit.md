# Audit DAS3H, Extended HLR, HistGradientBoosting API, and slam200 temporal & cold-start distributions

Type: research
Status: resolved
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

## Answer

Primary-source and empirical findings are captured in [`kademe-1-model-and-data-audit.md`](../../../research/kademe-1-model-and-data-audit.md) (strictly excluding `test_exercises.jsonl`). Key facts for downstream tickets:

1. **DAS3H (Choffin et al., EDM 2019)**: Canonical cumulative time windows are `{1/24, 1, 7, 30, +∞}` days using `log(1 + wins)` and `log(1 + attempts)`, without learner ID parameters for unseen-learner generalization. On `slam200`, max `Δt` is `24.734d` (`TRAIN`) / `27.433d` (`DEV`), leaving `> 30d` empty and making `[0, 30d]` identical to `[0, +∞)`.
2. **HLR (Settles & Meeder, ACL 2016) & Extended HLR**: Canonical bounds are `p ∈ [0.0001, 0.9999]`, `h ∈ [15/(24·60), 274]` days (`15m`–`9mo`). Because `is_unseen_word == 1` has 12–16 pp lower accuracy than seen `Δt == 0` (`75.08%` vs `89.74%` in `TRAIN`), $x_{\text{static}}$ must explicitly include `is_unseen` / `is_unseen_wf`; binary `slam200` labels and `54.96%` `Δt == 0` rows make pure BCE (`α = 0`) cleaner than Settles & Meeder's auxiliary `α(h - ĥ)²` term.
3. **`HistGradientBoostingClassifier` (`sklearn 1.9.1`)**: Supports `monotonic_cst={'dt': -1, ...}` + native `NaN` (routes `NaN` right with `num_threshold = np.inf`, forcing `p(NaN) <= p(seen)` unless paired with unconstrained `is_unseen`), supports `format` as `pd.Categorical` (while `word_key` has `1,370 > max_bins=255`, confirming OOF word-difficulty encoding), and scores 48 candidates in `2.52 ms`.
4. **Empirical `slam200` `TRAIN` & `DEV` Audit**:
   - Stratifying by `prev_correct` resolves the `Δt == 0` Simpson's paradox and shows strictly monotonic decay (`prev=0` decays ~2× faster than `prev=1`), empirically validating `prev_correct × log(1 + Δt)`.
   - `GroupKFold(n_splits=5)` creates exact `40`-learner folds (`1,200` strict `[:30]` targets/fold; `64.15%` `is_unseen_word`; only `0–2` OOF unseen words/fold). Note that `[:30]` cuts a multi-token exercise mid-sentence for `62.5%` of learners vs. full-exercise cover (`30–38` targets/learner).
   - At early checkpoint `cp = 12`, `dt_word > 1h` is missing for `60.5%` of learners (`Δt > 0` is `99.5%` covered), and unbounded OLS slope shrinks `6.4×` from `cp = 12` to `end` — motivating bounded repeat delta (`later - first`) + empirical-Bayes shrinkage in [Define 6-dimensional behavioral profile, shrinkage priors, confidence metric, and multi-snapshot K-Means](05-six-dim-profile-and-clustering.md).
   - All `48 / 48` catalog words appear in `TRAIN` (`13`–`660` occurrences; accuracy `0.4122`–`0.9762`; `18` words `< 0.80`).
