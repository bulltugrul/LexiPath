# Specify Extended Half-Life Regression (HLR) parameterization and objective

Type: grilling
Status: resolved
Blocked by: 01, 02

## Question

Waiting on [Audit DAS3H, Extended HLR, HistGradientBoosting API, and slam200 temporal & cold-start distributions](01-model-and-data-audit.md) and [Lock temporal feature schema and GroupKFold + DEV evaluation protocol](02-temporal-feature-and-eval-protocol.md).

Settle the exact mathematical parameterization, loss function, and numerical bounds for Extended Half-Life Regression ($p = p_0(x_{\text{static}}) \cdot 2^{-\Delta t / h(x_{\text{memory}})}$) before building [Run controlled bake-off prototype (DAS3H-LR vs Extended HLR vs HistGradientBoosting)](04-supervised-bakeoff-prototype.md):

- Feature split between the static baseline probability $p_0 = \sigma(w_0 \cdot x_{\text{static}})$ and the `Memory Half-Life` $h = 2^{w_h \cdot x_{\text{memory}}}$,
- Half-life clipping bounds $[h_{\min}, h_{\max}]$ and clean handling of `is_unseen = 1` / $\Delta t = 0$,
- Loss objective (pure log-loss + L2 regularization vs. Settles & Meeder dual loss with $\alpha$ half-life term) and optimizer settings.

## Answer

Locked the exact mathematical parameterization, loss function, bounds, and optimization scheme for **Extended Half-Life Regression** (unblocking [Run controlled bake-off prototype (DAS3H-LR vs Extended HLR vs HistGradientBoosting)](04-supervised-bakeoff-prototype.md)):

1. **Decay Interval & Feature Split ($x_{\text{static}}$ vs. $x_{\text{memory}}$)**:
   - Model equation:
     $$p = p_0(x_{\text{static}}) \cdot 2^{-\Delta t / h(x_{\text{memory}})}, \qquad \Delta t = \text{dt\_word\_days}\;\; (\text{0.0 when }\text{is\_unseen\_word} = 1)$$
   - **$x_{\text{static}}$** ($p_0 = \sigma(\theta_0^\top x_{\text{static}})$): one-hot `target_word` + one-hot `format` + `is_unseen_word` + `is_unseen_wf` + v1 `LR12` numeric history features + 3-state last-outcome flags (`prev_word_correct`, `prev_word_wrong`) + `log1p_word_correct_streak` + `log1p_dt_last_exercise` + `is_first_exercise` (numeric columns standardized inside the training fold only).
   - **$x_{\text{memory}}$** (compact `Memory Half-Life` predictor; omits sparse 1,370-way word one-hots so rare words do not overfit $h$): bias + `format` + `log1p(prior_word_correct)` + `log1p(prior_word_wrong)` + `log1p(prior_wf_correct)` + `log1p(prior_wf_wrong)` + `prev_word_correct` + `prev_word_wrong` + `log1p_word_correct_streak` + `prior_accuracy_smoothed` + `oof_word_acc_smoothed` (`Reference Difficulty` computed leakage-free via inner OOF inside training folds per [Lock temporal feature schema and GroupKFold + DEV evaluation protocol](02-temporal-feature-and-eval-protocol.md)).

2. **Loss Objective & Separate L2 Regularization**:
   - Pure binary cross-entropy ($\alpha = 0$; dropping Settles & Meeder's auxiliary $(h_{\text{obs}} - \hat{h})^2$ penalty because `slam200` targets are strictly binary and `54.96%` of `TRAIN` rows have $\Delta t = 0$) plus separate L2 penalties on non-bias weights only:
     $$\mathcal{L}(\theta_0, \theta_h) = -\frac{1}{N}\sum_{i=1}^N \big[y_i \log p_i + (1 - y_i)\log(1 - p_i)\big] + \frac{\lambda_0}{2N}\|\theta_{0,\text{non-bias}}\|_2^2 + \frac{\lambda_h}{2N}\|\theta_{h,\text{non-bias}}\|_2^2$$

3. **Half-Life Bounds, Smooth Bounding, & Numerical Safety**:
   - Bounds follow Settles & Meeder (ACL 2016): $[h_{\min}, h_{\max}] = [15/(24 \times 60),\; 274.0]$ days ($\approx [0.010417,\; 274.0]$ days).
   - Smooth log-space sigmoid bounding (avoiding zero-gradient hard-clip stalls in `L-BFGS-B`):
     $$\log_2 h = \log_2 h_{\min} + (\log_2 h_{\max} - \log_2 h_{\min}) \cdot \sigma(\theta_h^\top x_{\text{memory}})$$
   - Whenever `is_unseen_word == 1` or $\Delta t = 0$, $2^{-\Delta t / h} = 1 \implies p = p_0$ cleanly.
   - Clamp predicted $p \in [10^{-7}, 1 - 10^{-7}]$ (preserving strict `(0 < p) & (p < 1)` compatibility with `compare_dev_baselines.py`).

4. **Optimization, Warm-Start, & Bounded Inner-CV Tuning**:
   - Warm-start $\theta_0$ from an L2 `LogisticRegression` fit on $x_{\text{static}}$; initialize $\theta_h$ non-bias weights to `0` and $\theta_h$ bias to the sigmoid-inverse corresponding to neutral initial half-life $h \approx 7.0$ days.
   - Jointly optimize $(\theta_0, \theta_h)$ using exact analytical gradients via `scipy.optimize.minimize(..., method='L-BFGS-B', options={'maxiter': 300, 'ftol': 1e-9})`.
   - Select $(\lambda_0, \lambda_h)$ strictly inside training folds via inner learner-grouped CV over a small fixed grid (e.g. $\lambda_0 \in \{0.1, 1.0, 10.0\}$, $\lambda_h \in \{0.1, 1.0, 10.0\}$), never touching `DEV` or `TEST`.
