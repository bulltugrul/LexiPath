# Lock temporal feature schema and GroupKFold + DEV evaluation protocol

Type: grilling
Status: resolved
Blocked by: 01

## Question

Waiting on [Audit DAS3H, Extended HLR, HistGradientBoosting API, and slam200 temporal & cold-start distributions](01-model-and-data-audit.md).

Settle the exact leakage-free feature contract shared between offline `slam200` training and live `tutor_engine.py` inference, and lock the evaluation protocol before launching [Specify Extended Half-Life Regression (HLR) parameterization and objective](03-extended-hlr-specification.md) and [Run controlled bake-off prototype (DAS3H-LR vs Extended HLR vs HistGradientBoosting)](04-supervised-bakeoff-prototype.md):

- Exact DAS3H time-window boundaries, `is_unseen`, `prev_correct × log(1 + Δt)` interaction terms, and streak features (word/format-level vs. overall),
- Exact out-of-fold word-difficulty computation for `HistGradientBoosting` (leakage prevention inside `GroupKFold` and temporal `DEV`, plus unseen-word fallback),
- Exact cold-start `GroupKFold` definition (first 30 targets per held-out learner, fold count/seed, ECE bin scheme) and exact temporal `DEV` non-regression guardrail relative to v1 `LR12`.

## Answer

Locked the shared causal temporal feature schema and evaluation protocol (unblocking [Specify Extended Half-Life Regression (HLR) parameterization and objective](03-extended-hlr-specification.md) and [Run controlled bake-off prototype (DAS3H-LR vs Extended HLR vs HistGradientBoosting)](04-supervised-bakeoff-prototype.md)):

1. **DAS3H Cumulative Time Windows (16 features)**:
   - Use **4 non-disjoint cumulative `Forgetting Window` intervals**: `{1/24, 1, 7, +∞}` days (`1h`, `1d`, `7d`, `all`), dropping `30d` because `slam200` max `Elapsed Interval` (`27.433d`) makes `30d` identical to `+∞`.
   - Encode both `log(1 + wins)` and `log(1 + attempts)` at both `word_key` (`Target Word`) and `(word_key, format)` (`Target Word × Practice Format`) levels (`4 × 2 × 2 = 16` features), strictly from prior completed exercises.

2. **Shared Causal Temporal Core (added on top of v1 `LR12`'s 12 base features)**:
   - Unseen flags: `is_unseen_word`, `is_unseen_wf` (`0/1`).
   - `Elapsed Interval`: `dt_word_days`, `dt_wf_days` (`NaN` when unseen for `HistGradientBoosting`; imputed as `0.0` alongside `log1p_dt_word`, `log1p_dt_wf` for linear/HLR models).
   - Three-state last-outcome flags (on `word_key`): `prev_word_correct` (`0/1`) and `prev_word_wrong` (`0/1`), both `0` when unseen.
   - Dual forgetting interactions: `prev_correct_x_log1p_dt_word` and `prev_wrong_x_log1p_dt_word`.
   - Streak & session recency: `log1p_word_correct_streak` (consecutive prior corrects on `word_key`), `log1p_dt_last_exercise` (days since learner's previous completed exercise), and `is_first_exercise` (`0/1`).

3. **`HistGradientBoosting` OOF `Reference Difficulty` & Monotonicity**:
   - Compute hierarchical empirical-Bayes smoothing (`m = 10`) using an inner 5-fold learner-grouped OOF loop inside training folds (and full training split for validation/DEV/runtime):
     - `oof_word_acc_smoothed = (word_correct + 10 * global_rate) / (word_count + 10)`
     - `oof_wf_acc_smoothed = (wf_correct + 10 * oof_word_acc_smoothed) / (wf_count + 10)` (falling back to `global_rate` when `word_count == 0`)
     - `log1p_oof_word_count`
   - Pass `format` as native `pd.Categorical`; enforce `monotonic_cst = {'dt_word_days': -1, 'dt_wf_days': -1}` and `0` on all remaining features (explicitly keeping `is_unseen_word: 0`, `is_unseen_wf: 0`, `format: 0`).

4. **Cold-Start `GroupKFold` Protocol**:
   - Deterministic `GroupKFold(n_splits=5)` grouped by sorted `learner_id` (`160` train learners / `40` held-out learners per fold).
   - Train each candidate model on all `TRAIN` targets of the `160` training learners; run primary cold-start evaluation on the strict first `30` targets (`Cold-Start Slice` / `strict30`, equal weight per learner, `6,000` combined OOF targets), while logging `cover30_full_ex` (`6,218` full-exercise cover targets) as a secondary diagnostic check.

5. **Winner Selection, Temporal `DEV` Guardrail, & Calibration Trigger**:
   - **Primary selection metric**: lowest combined 5-fold OOF `strict30` `log_loss`, verified via 2,000-draw learner-clustered paired bootstrap 95% CI.
   - **Tie-breaker** (if `strict30` `log_loss` gap is within `0.002` or 95% CI spans `0`): lower `strict30` `ECE-10` (`calibration_gap_equal_width_10`), then lower temporal `DEV` `log_loss`.
   - **Temporal `DEV` non-regression guardrail**: winner must maintain `DEV log_loss <= 0.4034` (`v1 LR12 0.400383 + 0.003`).
   - **Post-hoc calibration trigger**: open calibration follow-up only if winner exceeds `strict30 ECE-10 > 0.020` or `DEV ECE-10 > 0.015`.
