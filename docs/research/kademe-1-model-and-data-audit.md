# Kademe 1 Model and Data Audit (DAS3H, Extended HLR, HistGradientBoosting, and `slam200`)

Research report for [Audit DAS3H, Extended HLR, HistGradientBoosting API, and slam200 temporal & cold-start distributions](../wayfinder/kademe-1/issues/01-model-and-data-audit.md).  
Domain terminology follows [`GLOSSARY.md`](../../GLOSSARY.md).

**Unblocked downstream tickets:**
- [Lock temporal feature schema and GroupKFold + DEV evaluation protocol](../wayfinder/kademe-1/issues/02-temporal-feature-and-eval-protocol.md)
- [Specify Extended Half-Life Regression (HLR) parameterization and objective](../wayfinder/kademe-1/issues/03-extended-hlr-specification.md)
- [Define 6-dimensional behavioral profile, shrinkage priors, confidence metric, and multi-snapshot K-Means](../wayfinder/kademe-1/issues/05-six-dim-profile-and-clustering.md)

> **Data Scope & Blindness Guardrail:** Every empirical metric in this audit was computed strictly from `data/prepared/slam200/train_exercises.jsonl`, `data/prepared/slam200/dev_exercises.jsonl`, `data/prototype/catalog.json`, and DEV-only outputs (`outputs/dev_feature_experiments/comparison.json`). `test_exercises.jsonl` and `outputs/logistic_first_run/metrics.json` were **not** opened or read.

---

## Executive Summary of Key Findings & Risks

1. **Zero `> 30d` Observations in `slam200` (`TRAIN` & `DEV`)**: Maximum `Elapsed Interval` (`Δt`) for `word_key` is `24.734` days in `TRAIN` and `27.425` days in `DEV` (`27.433` days for `(word_key, format)`). Consequently, the canonical DAS3H `[0, 30d]` and `[0, +∞)` cumulative windows produce **identical** counts on `slam200` (`105,385` non-zero `word_key` rows in `TRAIN`; `17,983` in `DEV`).
2. **Quantized `days` Creates Mass at `Δt == 0` and Simpson's Paradox**: `days` in `slam200` is rounded to `0.001` days (`86.4` seconds), so `35.05%` of seen `TRAIN` `word_key` observations (`36,933 / 105,385`) and `31.95%` of seen `DEV` observations (`5,745 / 17,983`) have `Δt == 0.0`. Unstratified `(0, 1h]` accuracy appears slightly *higher* than `Δt == 0` (`90.07%` vs `89.74%` in `TRAIN`; `89.18%` vs `87.24%` in `DEV`) only because `Δt == 0` contains more immediate post-error retries (`prev_correct == 0` is `14.23%` at `Δt == 0` vs `10.67%` in `(0, 1h]` in `TRAIN`). Once stratified by `prev_correct`, accuracy decreases **strictly monotonically** across all five `Δt` windows in both `TRAIN` and `DEV` (with ~`2×` steeper decay after an error than after a success).
3. **`is_unseen` Accuracy Inversion vs. `Δt = 0`**: Unseen `Target Word` attempts (`is_unseen_word == 1`) have much lower accuracy (`75.08%` in `TRAIN`, `69.36%` in `DEV`) than recently seen attempts (`89.74%` at `Δt == 0` in `TRAIN`, `87.24%` in `DEV`). Therefore:
   - **Extended HLR** ($p = p_0(x_{\text{static}}) \cdot 2^{-\Delta t / h(x_{\text{memory}})}$) cannot treat `is_unseen = 1` purely as $\Delta t = 0$ unless `is_unseen` (and `is_unseen_wf`) are included in $x_{\text{static}}$.
   - **`HistGradientBoostingClassifier` (`sklearn 1.9.1`)** supports `NaN` with `monotonic_cst=-1`, routing `NaN` right (`num_threshold=np.inf`) when `p(NaN) <= p(seen)`. However, when an unseen case has *higher* probability than a seen case (e.g., easy unseen word vs. forgotten seen word), `monotonic_cst=-1` on `Δt` alone forces `p(NaN) == p(0)` unless an unconstrained `is_unseen` feature (`monotonic_cst=0`) is explicitly included.
4. **`GroupKFold(n_splits=5)` Cleanly Balances Learners, While `[:30]` Cuts Mid-Exercise for 62.5% of Learners**: Every one of the `200` `TRAIN` learners has `>= 45` exercises (`>= 128` targets), so `GroupKFold(n_splits=5)` produces exact `40`-learner validation folds (`30,347–30,424` full validation targets/fold). Strict first-30-target slicing (`strict30`, `1,200` targets/fold) splits a multi-token exercise mid-sentence for `125 / 200` learners (`62.5%`), whereas full-exercise cover (`cover30_full_ex`) yields `30–38` targets/learner (`6,218` total). Both have virtually identical `is_unseen_word` (`64.15%` vs `63.87%`) and positive rates (`87.52%` vs `87.33%`), and tiny OOF unseen-word rates (`0–2` targets per fold).
5. **Early Checkpoint Missingness & Scale Drift in the Planned 6D `Behavioral Profile`**: At exercise `12`, `60.5%` of `TRAIN` learners (`121 / 200`) have **zero** `dt_word > 1h` observations (`91.0%` have zero `dt_word > 1d`), `44.5%` have only a single `>1h` session, `8.5%` have zero `listen` exercises, and only `16.0%` (`32 / 200`) satisfy v1's `>= 6 text & >= 6 listen` criterion. Moreover, an unbounded linear slope against occurrence index shrinks `6.4×` between exercise `12` (`mean = 0.0189`) and `end` (`mean = 0.0029`), motivating a bounded repeat-improvement delta (`later_acc - first_acc`) plus empirical-Bayes shrinkage and `Profile Confidence`.

---

## 1. Primary-Source DAS3H Multi-Time-Window Formulation

**Primary Sources:**
- Choffin, B., Popineau, F., Bourda, Y., & Vie, J.-J. (EDM 2019). *"DAS3H: Modeling Student Learning and Forgetting for Optimally Scheduling Distributed Practice of Skills"*, [`arXiv:1905.06873`](https://arxiv.org/abs/1905.06873).
- Official reference implementation: [`github.com/BenoitChoffin/das3h`](https://github.com/BenoitChoffin/das3h) (built on Knowledge Tracing Machines / `ktm`).

### 1.1 Exact Time-Window Boundaries & Cumulative Structure

Following Lindsey et al. (2014), DAS3H represents elapsed time in **days** (seconds divided by `86,400` in `encode.py` / `prepare_data.py`) using **5 expanding, non-disjoint (cumulative)** time windows back from the current attempt timestamp $t$:
$$\mathcal{W} = \left\{ \frac{1}{24},\; 1,\; 7,\; 30,\; +\infty \right\} \text{ days}$$
corresponding to **1 hour** (`3,600 s`), **1 day** (`86,400 s`), **1 week** (`604,800 s`), **1 month** (`2,592,000 s`), and **all prior history** (`+∞`). Because windows are **non-disjoint**, a prior attempt at elapsed time $\Delta t = 0.5\text{ days}$ (`12h`) is counted inside the `1d`, `7d`, `30d`, and `+∞` windows simultaneously.

### 1.2 Exact Prediction Equation ($d = 0$ Logistic Regression) & Count Encoding

When the factorization machine embedding dimension is set to $d = 0$, pairwise interaction terms vanish and DAS3H reduces to L2-regularized logistic regression (`sklearn.linear_model.LogisticRegression`). For student $s$ attempting item $j$ at time $t$ with associated Knowledge Components $\text{KC}(j)$:

$$P(Y_{s,j,t} = 1) = \sigma\!\left(\mu + \beta_j + \alpha_s + \sum_{k \in \text{KC}(j)} \left(\beta_k + h_\theta(\text{history}_{s,k})\right)\right)$$

where $\sigma(z) = (1 + e^{-z})^{-1}$, $\mu$ is the global intercept, $\beta_j$ is item easiness bias, $\alpha_s$ is student ability bias, $\beta_k$ is skill easiness bias, and the temporal history module is:

$$h_\theta(t_{s,j,1:l}, y_{s,j,1:l-1}) = \sum_{k \in \text{KC}(j)} \sum_{w=0}^{W-1} \left( \theta_{k,2w+1}\,\log(1 + c_{s,k,w}) - \theta_{k,2w+2}\,\log(1 + a_{s,k,w}) \right)$$

- $c_{s,k,w}$: cumulative count of **prior correct attempts** (*wins*) by student $s$ on skill $k$ within time window $w \in \mathcal{W}$.
- $a_{s,k,w}$: cumulative count of **total prior attempts** by student $s$ on skill $k$ within time window $w \in \mathcal{W}$.
- $\varphi(x) = \log(1 + x)$ induces diminishing returns (power law of practice) and maps zero prior attempts cleanly to $\log(1 + 0) = 0$.
- **Wins + Attempts vs. Wins + Fails Equivalence:** Choffin et al. (`arXiv:1905.06873`) explicitly note that because $a_{s,k,w} = c_{s,k,w} + f_{s,k,w}$, encoding $(\log(1+c), \log(1+a))$ vs. $(\log(1+c), \log(1+f))$ spans the same feature information in cumulative count ablation, though $\log(1+c)$ and $\log(1+a)$ are not linearly identical after the nonlinear $\log(1+\cdot)$ transform; the primary `encode.py --wins --attempts --tw_kc` configuration uses `(c, a)`.

### 1.3 Adaptation Constraints for LexiPath / `slam200`

1. **No Learner ID Parameters ($\alpha_s$):** Unlike `das3h.py` on transductive user splits, LexiPath must generalize to previously unseen learners (evaluated via `GroupKFold` and live app users). All learner ability/history must come purely from causal history summaries (e.g., `prior_accuracy_smoothed`, `prior_format_accuracy_smoothed`, `prior_recent_accuracy_smoothed`) rather than one-hot `learner_id` weights.
2. **Skill / Item Mapping (`Q-matrix`):** In `slam200` and `tutor_engine.py`, each target has a `target_word` (`word_key`) and `Practice Format` (`reverse_translate` or `listen`), without external multi-KC Q-matrices. Time-window counters therefore naturally track learner-word (`word_key`), learner-word-format (`(word_key, format)`), and/or learner-overall levels, while `target_word` and `format` (plus interactions) carry the item/skill bias terms $\beta_j, \beta_k$.
3. **Empty `(30d, +∞)` Window on `slam200`:** Because no `slam200` `TRAIN` or `DEV` observation exceeds `27.433` days of elapsed interval (Section 4.3), the `30d` and `+∞` cumulative counters are **exact duplicates** during offline training/DEV validation—meaning either the `30d` window is redundant with `+∞` (and creates exact multicollinearity without L2 regularization) or should be omitted/documented explicitly in Ticket 02.

---

## 2. Primary-Source Half-Life Regression (Settles & Meeder, ACL 2016) & Extended HLR

**Primary Sources:**
- Settles, B., & Meeder, B. (ACL 2016). *"A Trainable Spaced Repetition Model for Language Learning"*, Proceedings of ACL 2016 ([`aclanthology.org/P16-1174`](https://aclanthology.org/P16-1174)).
- Official implementation: [`github.com/duolingo/halflife-regression`](https://github.com/duolingo/halflife-regression) (`experiment.py`).

### 2.1 Core HLR Equations, Loss Function, and Constants

Settles & Meeder model `Recall Probability` $p$ after `Elapsed Interval` $\Delta$ (in **days**) via an exponential forgetting curve parameterized by a log-linear `Memory Half-Life` $h$:

$$\hat{p} = 2^{-\Delta / \hat{h}}, \qquad \hat{h} = h_\Theta(x) = 2^{\Theta \cdot x}$$

The primary paper's training objective combines recall squared error, an auxiliary half-life target penalty weighted by $\alpha$, and L2 weight decay weighted by $\lambda$:

$$\ell(\langle p, \Delta, x \rangle; \Theta) = (p - \hat{p})^2 + \alpha\,(h - \hat{h})^2 + \lambda \|\Theta\|_2^2$$

where the empirical target half-life is inverted from observed recall $p$ and lag $\Delta$:

$$h = -\frac{\Delta}{\log_2(p)}$$

Verified primary constants and hyperparameters from Settles & Meeder (ACL 2016) and `duolingo/halflife-regression`:
- **Tuned hyperparameters (Duolingo 1M tuning slice):** $\lambda = 0.1$, $\alpha = 0.01$, learning rate $\eta = 0.001$.
- **Probability clipping bounds:** $p \in [0.0001,\, 0.9999]$ to keep $\log_2(p)$ finite and bounded away from $0$ and $-\infty$.
- **Half-life bounds:** $h \in \left[\frac{15}{24 \times 60},\; 274\right]\text{ days} \approx [0.010417\text{ d},\; 274.0\text{ d}]$ (**15 minutes** to **9 months**) to prevent degenerate zero or unbounded half-life extrapolations.

### 2.2 Numerical & Modeling Implications for Extended HLR ($p = p_0(x_{\text{static}}) \cdot 2^{-\Delta t / h(x_{\text{memory}})}$)

1. **Handling `is_unseen = 1` and $\Delta t = 0$:**
   - Under $p = p_0(x_{\text{static}}) \cdot 2^{-\Delta t / h}$, whenever $\Delta t = 0$ (which happens both on `is_unseen = 1` if $\Delta t$ is imputed as `0` AND on `24.30%` of `TRAIN` targets that occur within the same `0.001`-day timestamp bucket as the prior attempt), $2^{-\Delta t / h} = 1$, so $p = p_0(x_{\text{static}})$ **with zero gradient contribution to $\Theta_h$**.
   - Crucially, `slam200` empirical accuracy on `is_unseen_word = 1` (`75.08%` in `TRAIN`, `69.36%` in `DEV`) is **12–16 pp lower** than on seen `Δt = 0` (`89.74%` in `TRAIN`, `87.24%` in `DEV`). Therefore, $x_{\text{static}}$ **must** explicitly include `is_unseen_word` / `is_unseen_wf` (and prior word/learner history) so $p_0$ represents the immediate post-encoding baseline when seen (`Δt=0`) and shifts downward when unseen (`is_unseen=1`), without corrupting $h(x_{\text{memory}})$.
2. **Why the Original $\alpha (h - \hat{h})^2$ Term and Squared Error Require Modification on `slam200`:**
   - In Settles & Meeder's dataset, $p = \text{session\_correct} / \text{session\_seen}$ had multi-trial proportions; in `slam200`, every target label is strictly **binary** $y \in \{0, 1\}$.
   - On binary $y$ clipped to $[0.0001, 0.9999]$, $h_{\text{obs}} = -\Delta t / \log_2(p)$ evaluates to $0.07525\,\Delta t$ when $y=0$ and $6931.1\,\Delta t$ when $y=1$ (hitting `MAX_HALF_LIFE` whenever $\Delta t > 0.04\text{ d}$ and $y=1$), AND collapses to $h_{\text{obs}} = 0$ for every $\Delta t = 0$ row (`54.96%` of `TRAIN` rows including unseen!). Thus applying $\alpha(h_{\text{obs}} - \hat{h})^2$ naively on binary `slam200` would pull $\hat{h}$ toward extreme clipping boundaries (`0` vs `274`) rather than true recall decay.
   - Furthermore, the primary evaluation metric in LexiPath is **log-loss** (binary cross-entropy). Optimizing BCE directly (with $\alpha = 0$ or masking any auxiliary term cleanly) aligns with proper probability calibration, whereas MSE alone (`(y - p)^2`) under-weights miscalibrated extremes.
3. **Numerical Stability Guardrails for Ticket 03:**
   - Bound the log-half-life linear predictor $z_h = \Theta_h \cdot x_{\text{memory}}$ (or clip $\hat{h} = \text{clip}(2^{z_h}, h_{\min}, h_{\max})$) before dividing $\Delta t / \hat{h}$ to prevent `exp`/`pow` overflow or division by zero.
   - Ensure $\Delta t = \max(0, \Delta t)$ (`0.0` when `is_unseen = 1`), guaranteeing $2^{-\Delta t / \hat{h}} \in (0, 1]$ and $p \in (0, 1)$ whenever $p_0 = \sigma(\Theta_0 \cdot x_{\text{static}}) \in (0, 1)$.
   - Compute BCE stably in log-space or clip $p \in [10^{-7}, 1 - 10^{-7}]$ (note `compare_dev_baselines.py` asserts `np.isfinite(p).all() and ((p > 0) & (p < 1)).all()`).

---

## 3. Exact `scikit-learn 1.9.1` `HistGradientBoostingClassifier` API Audit

Inspected directly in `.venv` (`sklearn.__version__ == '1.9.1'`, source files [`gradient_boosting.py`](file:///c:/Users/unalm/OneDrive/Belgeler/ChatGPT/data_mining_project/.venv/Lib/site-packages/sklearn/ensemble/_hist_gradient_boosting/gradient_boosting.py) and [`grower.py`](file:///c:/Users/unalm/OneDrive/Belgeler/ChatGPT/data_mining_project/.venv/Lib/site-packages/sklearn/ensemble/_hist_gradient_boosting/grower.py)).

### 3.1 Verified Constructor Signature & Key Defaults

```python
HistGradientBoostingClassifier(
    loss='log_loss', *, learning_rate=0.1, max_iter=100,
    max_leaf_nodes=31, max_depth=None, min_samples_leaf=20,
    l2_regularization=0.0, max_features=1.0, max_bins=255,
    categorical_features='from_dtype', monotonic_cst=None,
    interaction_cst=None, warm_start=False, early_stopping='auto',
    scoring='loss', validation_fraction=0.1, n_iter_no_change=10,
    tol=1e-07, verbose=0, random_state=None, class_weight=None
)
```

### 3.2 Categorical Feature Support & `monotonic_cst` Rules

- **`categorical_features='from_dtype'` (default since sklearn 1.6):** Automatically treats pandas/polars columns with `Categorical` or `Enum` dtype as categorical (`is_categorical_` boolean mask). Passing raw string/`object` columns raises `ValueError: could not convert string to float`.
- **Cardinalities:** Each categorical feature must have `<= max_bins` (`<= 255`) unique categories. Note that `slam200` `TRAIN` has `1,370` unique `word_key` values—so `format` (`2` values) can be passed natively as a `pd.Categorical`, whereas `target_word` (`1,370` values `> 255`) **cannot** be passed as a raw native categorical column to `HistGradientBoostingClassifier` (confirming why Ticket 02 plans out-of-fold word difficulty encoding instead of raw `target_word`!).
- **`monotonic_cst`:** Accepts either an `array-like` of `{-1, 0, 1}` of shape `(n_features,)` OR a `dict` mapping `feature_names_in_` strings to `{-1, 0, 1}` (verified in `_check_monotonic_cst`). Enforces monotonicity on $P(y = 1 \mid x)$ for binary classification.
- **Categorical + Monotonic Prohibition:** `grower.py` lines 307–310 explicitly raise `ValueError("Categorical features cannot have monotonic constraints.")` if any feature has both `is_categorical == 1` and `monotonic_cst != 0`. Setting `monotonic_cst={'dt_word': -1, 'format': 0}` (or omitting `'format'` in a dict) works cleanly.

### 3.3 Native `NaN` Handling Paired with `monotonic_cst = -1`

From `grower.py` lines 546–595 and 778–782, plus empirical verification on synthetic data (`n=2000`, `40%` `NaN`):

- One extra bin (`missing_values_bin_idx = n_bins - 1`, `max_bins + 1` total) is always reserved for `NaN`.
- When a tree splits on `bin_idx == n_bins_non_missing[feature_idx] - 1` (a *"split on nans"*), `num_threshold = np.inf`: all non-`NaN` samples go **left**, and all `NaN` samples go **right**.
- Under `monotonic_cst = -1` (`MonotonicConstraint.NEG`, `grower.py` lines 590–592), the **left** child is bounded `[mid, upper]` and the **right** child is bounded `[lower, mid]`. Thus, a split isolating `NaN` on the right constrains `NaN` predictions to be `<=` non-`NaN` predictions.
- **Empirical Behavior Test (`p(dt) = 0.8 - 0.06 * dt` for `dt in [0, 10]`):**
  - When `p_true(NaN) = 0.10` (`< p(seen)`): `p_pred([NaN, 0, 5, 10]) = [0.1102, 0.7360, 0.4360, 0.0765]` — `NaN` separates cleanly below `dt=0`.
  - When `p_true(NaN) = 0.50` (between `p(0)` and `p(10)`): `p_pred([NaN, 0, 5, 10]) = [0.5129, 0.8764, 0.5090, 0.2168]` — splits `NaN` cleanly using `missing_go_to_left` on inner thresholds.
  - When `p_true(NaN) = 0.95` (`> p(0)`): **Without** `is_unseen`, `p_pred([NaN, 0, 5, 10]) = [0.9546, 0.9546, 0.5289, 0.2180]` — `NaN` gets merged with `dt=0` (`missing_go_to_left=True`) because `monotonic_cst=-1` blocks splitting `NaN` *above* `dt=0`. **With** an unconstrained `is_unseen` column (`monotonic_cst=[-1, 0]`), predictions decouple cleanly: `[0.9494, 0.8095, 0.4775, 0.1515]`.
- **Recommendation:** Always pair `NaN`-valued `dt_word` / `dt_wf` with explicit unconstrained `is_unseen` / `is_unseen_wf` features (`monotonic_cst=0`) so unseen items are never forced into `p(unseen) <= p(dt=0)` or blended with `dt=0` when word difficulty varies.

### 3.4 Inference Latency in `.venv`

Measured over `100` calls on a fitted `50`-tree `HistGradientBoostingClassifier` (`3` features, `Categorical` + `float`):
- **`48`-row candidate batch (`predict_proba`):** **`2.523 ms`** per batch (well under real-time interactive round budget).
- **Single-row (`1`-row `predict_proba`):** **`2.437 ms`** per call (batching all candidates in one `predict_proba` call incurs virtually zero marginal overhead over 1 row).

---

## 4. Empirical `slam200` `TRAIN` & `DEV` Audit

All checks below ran strictly on `data/prepared/slam200/train_exercises.jsonl`, `data/prepared/slam200/dev_exercises.jsonl`, and `data/prototype/catalog.json` via `.venv\Scripts\python.exe`.

### 4.1 Overall `TRAIN` & `DEV` Counts, Positive Rates, and Chronology

| Split | Learners | Exercises | Targets | Correct (`correct == 1`) | Positive Rate | Tokens/Exercise (min / med / mean / max) |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| `TRAIN` | 200 | 44,174 | 151,967 | 127,002 | **0.835721** (83.57%) | 1 / 4 / 3.44 / 14 |
| `DEV` | 200 | 6,537 | 23,583 | 19,208 | **0.814485** (81.45%) | 1 / 4 / 3.61 / 14 |

**Format breakdown:**
- `TRAIN`: `reverse_translate` = `26,230` exercises, `93,378` targets, `79,110` correct (**`0.847202`**); `listen` = `17,944` exercises, `58,589` targets, `47,892` correct (**`0.817423`**).
- `DEV`: `reverse_translate` = `3,800` exercises, `13,965` targets, `11,648` correct (**`0.834085`**); `listen` = `2,737` exercises, `9,618` targets, `7,560` correct (**`0.786026`**).
- **Chronology & intra-exercise duplicates:** Non-decreasing `(days, source_order)` holds for 100% of learners in `TRAIN` and `DEV`, and `max(TRAIN days) <= min(DEV days)` holds for all 200 learners. The same `word_key` appears more than once inside a single exercise in `1,359` `TRAIN` exercises (`1,420` extra tokens) and `145` `DEV` exercises (`154` extra tokens); under `src/features.py` causality, all tokens in an exercise observe pre-exercise history only.
- **Global vocabulary:** `TRAIN` contains `1,370` unique `word_key` types. In `DEV`, only `87 / 23,583` targets (`0.3689%`) are globally unseen in `TRAIN`.
- **Reference DEV baseline (`LR12`, `outputs/dev_feature_experiments/comparison.json`):** `format_and_recent` achieves DEV `log_loss = 0.400383`, `roc_auc = 0.775803`, `brier_score = 0.124902`, `accuracy_at_0_5 = 0.828945`, `calibration_gap_equal_width_10 = 0.005422` (vs. `original` `LR6`: `log_loss = 0.416280`, `roc_auc = 0.752190`).

### 4.2 `is_unseen` Rates (`word_key` and `(word_key, format)`) Across `TRAIN`, `DEV`, and Cold-Start Slices

Using exact causal exercise-level history (with `DEV` continuing sequentially from `TRAIN` history as in [`src/compare_dev_baselines.py`](file:///c:/Users/unalm/OneDrive/Belgeler/ChatGPT/data_mining_project/src/compare_dev_baselines.py)):

| Slice | Targets | `is_unseen_word` Count / Rate | Unseen Word Acc vs. Seen Word Acc | `is_unseen_wf` Count / Rate | Unseen WF Acc vs. Seen WF Acc |
| :--- | ---: | :---: | :---: | :---: | :---: |
| `TRAIN` (all) | 151,967 | 46,582 (**30.65%**) | 75.08% vs. 87.33% | 60,392 (**39.74%**) | 76.84% vs. 88.01% |
| `DEV` (from `TRAIN` hist) | 23,583 | 5,600 (**23.75%**) | 69.36% vs. 85.21% | 7,283 (**30.88%**) | 71.28% vs. 85.99% |
| `TRAIN` Cold-Start (`strict30` across 5 folds) | 6,000 | 3,849 (**64.15%**) | 85.14% vs. 91.77% | 4,431 (**73.85%**) | — |

Notice that in `Cold-Start Slice` (`strict30`), **64.15%** of targets are unseen at the `word_key` level and **73.85%** are unseen at `(word_key, format)`—more than double the `TRAIN`/`DEV` overall unseen rates—yet accuracy is higher (`87.52%` overall; `85.14%` unseen vs `91.77%` seen) because early Duolingo lessons test high-frequency introductory vocabulary.

### 4.3 Empirical `Elapsed Interval` (`Δt`) Distribution Across DAS3H Time Windows

Among seen attempts (`is_unseen == 0`), `dt_word` (`days - last_day_word`) and `dt_wf` (`days - last_day_wf`) fall across the candidate DAS3H intervals as follows:

#### `TRAIN` (`151,967` total targets; `105,385` seen `word_key`, `91,575` seen `(word_key, format)`)

| `Δt` Window | `dt_word` Count | % of Seen | % of All | `dt_word` Pos. Rate | `dt_wf` Count | % of Seen | % of All | `dt_wf` Pos. Rate |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `is_unseen == 1` (`NaN`) | 46,582 | — | 30.65% | 0.7508 | 60,392 | — | 39.74% | 0.7684 |
| `[0]` (`Δt == 0`) | 36,933 | 35.05% | 24.30% | 0.8974 | 18,326 | 20.01% | 12.06% | 0.9016 |
| `(0, 1/24]` (`(0, 1h]`) | 27,643 | 26.23% | 18.19% | 0.9007 | 27,565 | 30.10% | 18.14% | 0.9117 |
| `(1/24, 1]` (`(1h, 1d]`) | 18,234 | 17.30% | 12.00% | 0.8614 | 20,180 | 22.04% | 13.28% | 0.8772 |
| `(1, 7]` (`(1d, 7d]`) | 19,342 | 18.35% | 12.73% | 0.8128 | 21,848 | 23.86% | 14.38% | 0.8368 |
| `(7, 30]` (`(7d, 30d]`) | 3,233 | 3.07% | 2.13% | 0.7915 | 3,656 | 3.99% | 2.41% | 0.8096 |
| `> 30d` | **0** | **0.00%** | **0.00%** | — | **0** | **0.00%** | **0.00%** | — |

- Seen `dt_word` percentiles (`TRAIN`): `min = 0.0`, `p25 = 0.0`, `median = 0.008d` (~11.5 min), `p75 = 0.843d`, `p90 = 3.004d`, `p99 = 11.089d`, `max = 24.734d`, `mean = 0.927d`.
- Seen `dt_wf` percentiles (`TRAIN`): `min = 0.0`, `p25 = 0.003d`, `median = 0.040d` (~57.6 min), `p75 = 1.141d`, `p90 = 3.863d`, `p99 = 12.013d`, `max = 24.734d`, `mean = 1.204d`.
- Cumulative non-zero coverage (`TRAIN`, % of all `151,967` rows): `word` `<=1h`: `42.49%`, `<=1d`: `54.49%`, `<=7d`: `67.22%`, `<=30d`: **`69.35%`**, `all`: **`69.35%`** (exact match); `word+format` `<=1h`: `30.20%`, `<=1d`: `43.48%`, `<=7d`: `57.85%`, `<=30d`: **`60.26%`**, `all`: **`60.26%`**.

#### `DEV` (`23,583` total targets continuing from `TRAIN` history; `17,983` seen `word_key`, `16,300` seen `(word_key, format)`)

| `Δt` Window | `dt_word` Count | % of Seen | % of All | `dt_word` Pos. Rate | `dt_wf` Count | % of Seen | % of All | `dt_wf` Pos. Rate |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `is_unseen == 1` (`NaN`) | 5,600 | — | 23.75% | 0.6936 | 7,283 | — | 30.88% | 0.7128 |
| `[0]` (`Δt == 0`) | 5,745 | 31.95% | 24.36% | 0.8724 | 2,950 | 18.10% | 12.51% | 0.8763 |
| `(0, 1/24]` (`(0, 1h]`) | 4,021 | 22.36% | 17.05% | 0.8918 | 3,969 | 24.35% | 16.83% | 0.9065 |
| `(1/24, 1]` (`(1h, 1d]`) | 2,684 | 14.93% | 11.38% | 0.8614 | 3,046 | 18.69% | 12.92% | 0.8759 |
| `(1, 7]` (`(1d, 7d]`) | 4,222 | 23.48% | 17.90% | 0.8039 | 4,754 | 29.17% | 20.16% | 0.8216 |
| `(7, 30]` (`(7d, 30d]`) | 1,311 | 7.29% | 5.56% | 0.7780 | 1,581 | 9.70% | 6.70% | 0.7970 |
| `> 30d` | **0** | **0.00%** | **0.00%** | — | **0** | **0.00%** | **0.00%** | — |

- Seen `dt_word` percentiles (`DEV`): `min = 0.0`, `p25 = 0.0`, `median = 0.017d`, `p75 = 1.745d`, `p90 = 5.355d`, `p99 = 15.523d`, `max = 27.425d`, `mean = 1.627d`.
- Seen `dt_wf` percentiles (`DEV`): `min = 0.0`, `p25 = 0.005d`, `median = 0.268d`, `p75 = 2.594d`, `p90 = 6.910d`, `p99 = 16.141d`, `max = 27.433d`, `mean = 2.105d`.

#### Stratification by `prev_correct` (Resolving the `Δt == 0` Simpson's Paradox)

| Previous Word Outcome (`prev_correct`) | `[0]` (`Δt == 0`) | `(0, 1h]` | `(1h, 1d]` | `(1d, 7d]` | `(7d, 30d]` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`TRAIN` `prev = 1`** | **0.9253** (`n=31,676`) | **0.9215** (`n=24,694`) | **0.8872** (`n=15,802`) | **0.8575** (`n=15,930`) | **0.8415** (`n=2,638`) |
| **`TRAIN` `prev = 0`** | **0.7293** (`n=5,257`) | **0.7260** (`n=2,949`) | **0.6941** (`n=2,432`) | **0.6040** (`n=3,412`) | **0.5697** (`n=595`) |
| **`DEV` `prev = 1`** | **0.9008** (`n=4,799`) | **0.9128** (`n=3,557`) | **0.8846** (`n=2,288`) | **0.8491** (`n=3,393`) | **0.8192** (`n=1,062`) |
| **`DEV` `prev = 0`** | **0.7283** (`n=946`) | **0.7306** (`n=464`) | **0.7273** (`n=396`) | **0.6188** (`n=829`) | **0.6024** (`n=249`) |

This confirms empirically why `prev_correct` and the `prev_correct × log(1 + Δt)` interaction term belong in the temporal feature contract (Ticket 02): errors decay faster (`-16.0 pp` from `0` to `7–30d` in `TRAIN`) than successes (`-8.4 pp`), and immediate retries (`Δt == 0`) have higher prior-error density (`14.23%` in `TRAIN`, `16.47%` in `DEV`).

---

### 4.4 `GroupKFold(n_splits=5)` Over the 200 `TRAIN` Learners & Cold-Start Slice Boundary Audit

- **Minimum learner length in `TRAIN`:** `min = 45` exercises / `128` targets (`0` learners have `< 30` targets).
- **Mid-exercise boundary check at target 30:** For **`125 / 200` (`62.5%`)** learners, the 30th target token falls strictly inside a multi-token exercise (not the last token of that exercise). Note that under causal pre-exercise features (`exercise_rows`), all tokens within an exercise share identical prior history, so truncating at `[:30]` causes zero label leakage, though it splits `62.5%` of final cold-start exercises.

#### Fold-by-Fold Metrics (`GroupKFold(n_splits=5)` on `learner_id`)

| Fold | Train Learners / Targets | Val Learners / Full Targets | Full Val OOF Unseen Words | Strict `[:30]` Targets (`eval`) | `strict30` Pos. Rate | `strict30` `is_unseen_word` / `is_unseen_wf` | `strict30` `dt_word > 0` / `dt_word == 0` (seen) | `strict30` `dt_wf > 0` | `strict30` OOF Unseen Words (`<5` / `<20` OOF freq) | `cover30_full_ex` Targets / Pos. Rate | `le30_full_ex` Targets / Pos. Rate |
| :---: | :---: | :---: | :---: | ---: | :---: | :---: | :---: | ---: | :---: | :---: | :---: |
| **0** | 160 / 121,543 | 40 / 30,424 | 36 (0.12%) | 1,200 | 0.8783 | 63.42% / 73.00% | 222 / 217 | 198 | **0** (4 / 5) | 1,248 / 0.8750 | 1,161 / 0.8768 |
| **1** | 160 / 121,565 | 40 / 30,402 | 32 (0.11%) | 1,200 | 0.8742 | 64.58% / 75.50% | 229 / 196 | 203 | **0** (5 / 5) | 1,250 / 0.8688 | 1,159 / 0.8740 |
| **2** | 160 / 121,590 | 40 / 30,377 | 174 (0.57%) | 1,200 | 0.8725 | 65.08% / 73.92% | 240 / 179 | 218 | **0** (2 / 4) | 1,250 / 0.8736 | 1,152 / 0.8715 |
| **3** | 160 / 121,620 | 40 / 30,347 | 102 (0.34%) | 1,200 | 0.8733 | 64.92% / 74.08% | 212 / 209 | 196 | **0** (2 / 7) | 1,232 / 0.8726 | 1,149 / 0.8712 |
| **4** | 160 / 121,550 | 40 / 30,417 | 25 (0.08%) | 1,200 | 0.8775 | 62.75% / 72.75% | 228 / 219 | 220 | **2** (4 / 6) | 1,238 / 0.8764 | 1,157 / 0.8773 |

- **Total Cold-Start Targets across 5 folds:** `strict30 = 6,000` (`1,200/fold`); `cover30_full_ex = 6,218` (`mean = 31.09`, `min = 30`, `median = 31`, `max = 38` per learner); `le30_full_ex = 5,778` (`mean = 28.89`, `min = 22`, `median = 29`, `max = 30` per learner).
- **Out-of-fold word frequency distribution in `strict30`:** Across folds `0–4`, median OOF `TRAIN` count of cold-start eval tokens is `1,163–1,498` (`p5 = 142–165`, `p25 = 313–327`, `max = 9,047–9,143`). Only `2` out of `6,000` cold-start tokens (`0.033%`) are globally unseen in their OOF training folds (both in Fold 4), and `<= 7` tokens per fold have `< 20` OOF occurrences. Thus OOF smoothed word-difficulty encoding will have near-total coverage with minimal unseen-word fallback activation (`< 0.6%` even on full validation folds).

---

### 4.5 Per-Learner Exercise Counts, Checkpoint Coverage, & Preliminary 6D Behavioral Profile Audit

#### Per-Learner Sequence Length Distribution (`200` learners)

| Metric | Min | p5 | p10 | p25 | Median | p75 | p90 | p99 | Max | `>= 12` | `>= 36` | `>= 100` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `TRAIN` Exercises / Learner | 45 | 78.9 | 96.0 | 123.0 | 183.0 | 287.0 | 396.8 | 636.4 | 836 | **200** | **200** | **176** |
| `TRAIN` Targets / Learner | 128 | 247.0 | 311.4 | 402.5 | 636.5 | 960.8 | 1,422.3 | 2,343.2 | 2,968 | 200 | 200 | 200 |
| `DEV` Exercises / Learner | 4 | 12.0 | 14.0 | 20.0 | 28.5 | 39.0 | 57.1 | 102.1 | 141 | — | — | — |

The `24` learners with `< 100` `TRAIN` exercises have `45–98` exercises (median `81.5`), meaning capping `exs[:100]` at `cp = 100` covers all `200` learners (with `176` strictly at `100` exercises and `24` at `45–98`). Inter-exercise gaps (`n = 43,974`) have `median = 0.0` days, `p75 = 0.004d` (~5.8 min), `p90 = 0.013d` (~18.7 min), `p99 = 1.105d`, `max = 17.399d`.

#### Preliminary 6D Behavioral Profile Coverage & Spread at Checkpoints `[12, 36, 100, end]` (`n = 200` learners)

Preliminary candidate formulas evaluated across each learner's prefix `exs[:cp]` (all tokens in prefix):
1. **Text accuracy**: accuracy on `reverse_translate` tokens.
2. **Listen accuracy**: accuracy on `listen` tokens.
3. **Repeat improvement**: (A) `repeat_delta = mean(acc on occ >= 2) - mean(acc on occ == 1)` for words seen `>= 2` times; (B) `repeat_slope` = OLS slope of `correct` vs. `occurrence_idx` across repeated words.
4. **Temporal retention resistance**: accuracy on seen word attempts with `Δt > 0`, `Δt > 1h (1/24d)`, or `Δt > 1d`.
5. **Hard-word performance**: accuracy on words with pooled `TRAIN` accuracy `< 0.80` (`cnt >= 5`, `527` words; note `q25` token-weighted cutoff is `0.7980`, producing nearly identical values).
6. **Recent session stability**: (A) `1 - std(per-exercise accuracy over last 10 exercises)` (`>= 2` exercises); (B) `1 - std(per-session accuracy over up to 10 gap>1h sessions)` (`>= 2` sessions).

| Candidate Dimension | `cp = 12` (`cov`, `mean ± std`, `[p25, p75]`) | `cp = 36` (`cov`, `mean ± std`, `[p25, p75]`) | `cp = 100` (`cov`, `mean ± std`, `[p25, p75]`) | `cp = end` (`cov`, `mean ± std`, `[p25, p75]`) |
| :--- | :---: | :---: | :---: | :---: |
| **v1 both-format `>=6` baseline** | `32 / 200` (`16.0%`) | `185 / 200` (`92.5%`) | `196 / 200` (`98.0%`) | `200 / 200` (`100%`) |
| **1. Text accuracy** | `199` \| `0.852 ± 0.136` \| `[0.781, 0.945]` | `200` \| `0.868 ± 0.073` \| `[0.827, 0.919]` | `200` \| `0.857 ± 0.067` \| `[0.816, 0.903]` | `200` \| `0.845 ± 0.069` \| `[0.806, 0.900]` |
| **2. Listen accuracy** | `183` \| `0.890 ± 0.151` \| `[0.857, 1.000]` | `197` \| `0.884 ± 0.130` \| `[0.831, 0.974]` | `200` \| `0.854 ± 0.136` \| `[0.812, 0.941]` | `200` \| `0.823 ± 0.142` \| `[0.773, 0.917]` |
| **3a. Repeat delta (`occ>=2 - occ=1`)** | `200` \| `0.036 ± 0.153` \| `[-0.022, 0.101]` | `200` \| `0.050 ± 0.097` \| `[-0.007, 0.098]` | `200` \| `0.074 ± 0.073` \| `[0.025, 0.109]` | `200` \| `0.094 ± 0.073` \| `[0.047, 0.132]` |
| **3b. Repeat OLS slope (unbounded idx)** | `200` \| `0.019 ± 0.084` \| `[-0.008, 0.059]` | `200` \| `0.010 ± 0.017` \| `[0.001, 0.019]` | `200` \| `0.005 ± 0.005` \| `[0.002, 0.007]` | `200` \| `0.003 ± 0.003` \| `[0.001, 0.005]` |
| **4a. Temporal retention (`Δt > 0`)** | `199` \| `0.913 ± 0.159` \| `[0.845, 1.000]` | `200` \| `0.909 ± 0.083` \| `[0.867, 0.970]` | `200` \| `0.893 ± 0.067` \| `[0.854, 0.942]` | `200` \| `0.872 ± 0.072` \| `[0.831, 0.923]` |
| **4b. Temporal retention (`Δt > 1h`)** | **`79`** \| `0.865 ± 0.278` \| `[0.873, 1.000]` | `189` \| `0.901 ± 0.116` \| `[0.833, 1.000]` | `200` \| `0.874 ± 0.083` \| `[0.829, 0.929]` | `200` \| `0.849 ± 0.085` \| `[0.805, 0.905]` |
| **4c. Temporal retention (`Δt > 1d`)** | **`18`** \| `0.824 ± 0.326` \| `[0.750, 1.000]` | **`105`** \| `0.890 ± 0.198` \| `[0.833, 1.000]` | `182` \| `0.846 ± 0.161` \| `[0.800, 0.937]` | `197` \| `0.826 ± 0.110` \| `[0.770, 0.897]` |
| **5. Hard-word acc (`TRAIN < 0.80`)** | `200` \| `0.701 ± 0.302` \| `[0.500, 1.000]` | `200` \| `0.708 ± 0.159` \| `[0.614, 0.833]` | `200` \| `0.695 ± 0.139` \| `[0.602, 0.804]` | `200` \| `0.676 ± 0.136` \| `[0.585, 0.773]` |
| **6a. Stability (`1 - std`, last 10 ex)** | `200` \| `0.803 ± 0.119` \| `[0.696, 0.900]` | `200` \| `0.817 ± 0.096` \| `[0.753, 0.876]` | `200` \| `0.799 ± 0.097` \| `[0.735, 0.860]` | `200` \| `0.789 ± 0.089` \| `[0.721, 0.840]` |
| **6b. Stability (`1 - std`, gap>1h sess)** | **`111`** \| `0.901 ± 0.108` \| `[0.873, 0.975]` | `179` \| `0.912 ± 0.075` \| `[0.889, 0.961]` | `199` \| `0.910 ± 0.051` \| `[0.891, 0.946]` | `200` \| `0.899 ± 0.055` \| `[0.875, 0.935]` |

**Key Design Warnings for Ticket 05:**
- Using `Δt > 1h` (or `> 1d`) for *temporal retention resistance* causes `60.5%` (or `91.0%`) missingness at `cp = 12` (whereas `Δt > 0` has `99.5%` coverage at `cp = 12` and `100%` at `cp >= 36`); with empirical-Bayes shrinkage toward the `TRAIN` population mean, learners lacking `Δt > 1h` fall back gracefully toward prior mean with low `Profile Confidence` rather than returning `NaN`.
- Using raw OLS slope (`3b`) creates severe scale contraction across checkpoints (`std = 0.084` at `cp=12` vs `0.003` at `cp=end`), which will distort multi-snapshot `StandardScaler` + K-Means! Using bounded `repeat_delta` (`3a`, `later - first`) or fixed-window/log-compressed repetition avoids multi-snapshot scale collapse.
- In live [`tutor_engine.py`](file:///c:/Users/unalm/OneDrive/Belgeler/ChatGPT/data_mining_project/src/tutor_engine.py), each `Attempt` has `1` target token (`0` or `1`), whereas `slam200` exercises average `3.44` tokens. For *recent session stability* (`6`), computing stability over a grouped block (e.g., rolling window of `W` exercises vs. grouping live attempts by `session_id` and `slam200` exercises into 6-attempt blocks or gap-based sessions) must be aligned identically between `slam200` and `tutor_engine.py` in Ticket 05!

---

### 4.6 Coverage of All 48 Catalog Words (`data/prototype/catalog.json`) in `slam200/train_exercises.jsonl`

All **48 / 48** catalog words appear in `slam200` `TRAIN` (`0` missing words). `18` of the `48` catalog words have overall `TRAIN` accuracy `< 0.80` (`14` have `< 0.75`), confirming strong alignment with the hard-word difficulty slice (`coffee` `0.4122`, `bathroom` `0.5000`, `chicken` `0.5143`, `potato` `0.6184`, `elephant` `0.6220`).

| Metric Across 48 Words | Min | p10 | p25 | Median | Mean | p75 | p90 | Max |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Total `TRAIN` Count | 13 (`bag`) | 27.7 | 40.5 | 134.5 | 172.25 | 233.3 | 425.6 | 660 (`water`) |
| Overall `TRAIN` Accuracy | 0.4122 (`coffee`) | 0.6269 | 0.7348 | 0.8323 | 0.8024 | 0.8802 | 0.9330 | 0.9762 (`door`) |
| `reverse_translate` Count | 6 (`bag`) | 14.4 | 27.0 | 71.0 | 102.88 | 144.0 | 244.9 | 360 (`water`) |
| `reverse_translate` Accuracy | 0.4545 (`bathroom`) | 0.6314 | 0.7829 | 0.8719 | 0.8293 | 0.9298 | 0.9574 | 1.0000 (`key`) |
| `listen` Count | 5 (`milk`) | 7.0 | 12.5 | 28.0 | 69.38 | 83.8 | 206.1 | 334 (`coffee`) |
| `listen` Accuracy | 0.3333 (`turtle`) | 0.5269 | 0.6208 | 0.7508 | 0.7260 | 0.8487 | 0.9092 | 1.0000 (`door`, `bag`) |

#### Complete 48-Word `TRAIN` Coverage Table

| Word (`word_key`) | Topic | Total Count | Correct | Overall Acc | Distinct Learners | `reverse_translate` Count / Acc | `listen` Count / Acc |
| :--- | :--- | ---: | ---: | :---: | ---: | :---: | :---: |
| `cat` | `animals` | 425 | 392 | 0.9224 | 179 | 193 / 0.9378 | 232 / 0.9095 |
| `dog` | `animals` | 180 | 167 | 0.9278 | 91 | 67 / 0.9851 | 113 / 0.8938 |
| `bird` | `animals` | 78 | 65 | 0.8333 | 59 | 69 / 0.8551 | 9 / 0.6667 |
| `horse` | `animals` | 433 | 356 | 0.8222 | 165 | 341 / 0.8387 | 92 / 0.7609 |
| `fish` | `animals` | 199 | 161 | 0.8090 | 129 | 174 / 0.8046 | 25 / 0.8400 |
| `rabbit` | `animals` | 34 | 25 | 0.7353 | 16 | 15 / 0.8000 | 19 / 0.6842 |
| `cow` | `animals` | 28 | 24 | 0.8571 | 16 | 15 / 0.9333 | 13 / 0.7692 |
| `elephant` | `animals` | 127 | 79 | 0.6220 | 86 | 82 / 0.6341 | 45 / 0.6000 |
| `tiger` | `animals` | 26 | 24 | 0.9231 | 14 | 15 / 0.9333 | 11 / 0.9091 |
| `pig` | `animals` | 27 | 22 | 0.8148 | 14 | 13 / 0.9231 | 14 / 0.7143 |
| `chicken` | `animals` | 70 | 36 | 0.5143 | 52 | 30 / 0.4667 | 40 / 0.5500 |
| `turtle` | `animals` | 142 | 103 | 0.7254 | 86 | 136 / 0.7426 | 6 / 0.3333 |
| `spider` | `animals` | 33 | 29 | 0.8788 | 26 | 27 / 0.9259 | 6 / 0.6667 |
| `animal` | `animals` | 80 | 70 | 0.8750 | 58 | 61 / 0.9508 | 19 / 0.6316 |
| `apple` | `food` | 268 | 230 | 0.8582 | 145 | 97 / 0.8969 | 171 / 0.8363 |
| `bread` | `food` | 295 | 218 | 0.7390 | 133 | 275 / 0.7455 | 20 / 0.6500 |
| `water` | `food` | 660 | 556 | 0.8424 | 188 | 360 / 0.8667 | 300 / 0.8133 |
| `milk` | `food` | 108 | 102 | 0.9444 | 82 | 103 / 0.9515 | 5 / 0.8000 |
| `rice` | `food` | 243 | 202 | 0.8313 | 143 | 162 / 0.8765 | 81 / 0.7407 |
| `orange` | `food` | 144 | 126 | 0.8750 | 87 | 71 / 0.9155 | 73 / 0.8356 |
| `cheese` | `food` | 196 | 141 | 0.7194 | 96 | 122 / 0.7869 | 74 / 0.6081 |
| `coffee` | `food` | 427 | 176 | 0.4122 | 181 | 93 / 0.4731 | 334 / 0.3952 |
| `banana` | `food` | 376 | 354 | 0.9415 | 177 | 181 / 0.9558 | 195 / 0.9282 |
| `tomato` | `food` | 77 | 58 | 0.7532 | 56 | 71 / 0.7746 | 6 / 0.5000 |
| `potato` | `food` | 76 | 47 | 0.6184 | 68 | 12 / 0.7500 | 64 / 0.5938 |
| `salt` | `food` | 157 | 137 | 0.8726 | 103 | 140 / 0.8929 | 17 / 0.7059 |
| `sugar` | `food` | 287 | 255 | 0.8885 | 158 | 122 / 0.8689 | 165 / 0.9030 |
| `juice` | `food` | 85 | 67 | 0.7882 | 68 | 78 / 0.8077 | 7 / 0.5714 |
| `cake` | `food` | 104 | 92 | 0.8846 | 55 | 64 / 0.8750 | 40 / 0.9000 |
| `lemon` | `food` | 39 | 26 | 0.6667 | 32 | 18 / 0.5556 | 21 / 0.7619 |
| `book` | `daily` | 172 | 163 | 0.9477 | 97 | 119 / 0.9496 | 53 / 0.9434 |
| `car` | `daily` | 33 | 26 | 0.7879 | 13 | 20 / 0.8500 | 13 / 0.6923 |
| `house` | `daily` | 184 | 152 | 0.8261 | 96 | 56 / 0.9286 | 128 / 0.7813 |
| `table` | `daily` | 609 | 566 | 0.9294 | 180 | 346 / 0.9653 | 263 / 0.8821 |
| `room` | `daily` | 192 | 159 | 0.8281 | 103 | 128 / 0.9141 | 64 / 0.6563 |
| `coat` | `daily` | 41 | 29 | 0.7073 | 32 | 28 / 0.7857 | 13 / 0.5385 |
| `door` | `daily` | 42 | 41 | 0.9762 | 20 | 27 / 0.9630 | 15 / 1.0000 |
| `shirt` | `daily` | 333 | 280 | 0.8408 | 123 | 280 / 0.8893 | 53 / 0.5849 |
| `computer` | `daily` | 472 | 426 | 0.9025 | 172 | 232 / 0.9612 | 240 / 0.8458 |
| `shoe` | `daily` | 62 | 39 | 0.6290 | 39 | 48 / 0.6875 | 14 / 0.4286 |
| `hat` | `daily` | 193 | 168 | 0.8705 | 121 | 162 / 0.8827 | 31 / 0.8065 |
| `skirt` | `daily` | 35 | 25 | 0.7143 | 22 | 27 / 0.8148 | 8 / 0.3750 |
| `dress` | `daily` | 230 | 176 | 0.7652 | 107 | 156 / 0.8205 | 74 / 0.6486 |
| `bag` | `daily` | 13 | 11 | 0.8462 | 8 | 6 / 0.6667 | 7 / 1.0000 |
| `pen` | `daily` | 167 | 144 | 0.8623 | 106 | 53 / 0.9245 | 114 / 0.8333 |
| `key` | `daily` | 21 | 20 | 0.9524 | 9 | 13 / 1.0000 | 8 / 0.8750 |
| `kitchen` | `daily` | 15 | 11 | 0.7333 | 11 | 8 / 0.6250 | 7 / 0.8571 |
| `bathroom` | `daily` | 30 | 15 | 0.5000 | 24 | 22 / 0.4545 | 8 / 0.6250 |

---

## Sources & Verification References

1. Choffin, B., Popineau, F., Bourda, Y., & Vie, J.-J. (2019). *DAS3H: Modeling Student Learning and Forgetting for Optimally Scheduling Distributed Practice of Skills*. EDM 2019 / [`arXiv:1905.06873`](https://arxiv.org/abs/1905.06873) and [`github.com/BenoitChoffin/das3h`](https://github.com/BenoitChoffin/das3h).
2. Settles, B., & Meeder, B. (2016). *A Trainable Spaced Repetition Model for Language Learning*. ACL 2016 / [`aclanthology.org/P16-1174`](https://aclanthology.org/P16-1174) and [`github.com/duolingo/halflife-regression`](https://github.com/duolingo/halflife-regression).
3. Local `scikit-learn 1.9.1` installation: [`gradient_boosting.py`](file:///c:/Users/unalm/OneDrive/Belgeler/ChatGPT/data_mining_project/.venv/Lib/site-packages/sklearn/ensemble/_hist_gradient_boosting/gradient_boosting.py) and [`grower.py`](file:///c:/Users/unalm/OneDrive/Belgeler/ChatGPT/data_mining_project/.venv/Lib/site-packages/sklearn/ensemble/_hist_gradient_boosting/grower.py).
4. Local `slam200` `TRAIN`/`DEV` datasets, catalog, and DEV-only outputs: [`train_exercises.jsonl`](file:///c:/Users/unalm/OneDrive/Belgeler/ChatGPT/data_mining_project/data/prepared/slam200/train_exercises.jsonl), [`dev_exercises.jsonl`](file:///c:/Users/unalm/OneDrive/Belgeler/ChatGPT/data_mining_project/data/prepared/slam200/dev_exercises.jsonl), [`catalog.json`](file:///c:/Users/unalm/OneDrive/Belgeler/ChatGPT/data_mining_project/data/prototype/catalog.json), [`features.py`](file:///c:/Users/unalm/OneDrive/Belgeler/ChatGPT/data_mining_project/src/features.py), [`experimental_features.py`](file:///c:/Users/unalm/OneDrive/Belgeler/ChatGPT/data_mining_project/src/experimental_features.py), [`profiles.py`](file:///c:/Users/unalm/OneDrive/Belgeler/ChatGPT/data_mining_project/src/profiles.py), [`compare_dev_baselines.py`](file:///c:/Users/unalm/OneDrive/Belgeler/ChatGPT/data_mining_project/src/compare_dev_baselines.py), [`comparison.json`](file:///c:/Users/unalm/OneDrive/Belgeler/ChatGPT/data_mining_project/outputs/dev_feature_experiments/comparison.json).
