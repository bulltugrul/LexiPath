# Define 6-dimensional behavioral profile, shrinkage priors, confidence metric, and multi-snapshot K-Means

Type: grilling
Status: resolved
Blocked by: 01

## Question

Waiting on [Audit DAS3H, Extended HLR, HistGradientBoosting API, and slam200 temporal & cold-start distributions](01-model-and-data-audit.md).

Lock the exact 6-dimensional `Behavioral Profile` definition and multi-snapshot clustering setup to unblock [Design cluster-driven round composition and continuous P(correct | Δt) word-selection policy](06-adaptive-policy-design.md) and [Specify LexiPath v2 explainable UI for Δt context, 6D profile, and adaptive policy rationale](07-explainable-ui-v2-design.md):

- Exact mathematical formulas for all 6 behavioral dimensions (*text accuracy, listen accuracy, repeat improvement slope, temporal retention resistance, hard-word performance, recent session stability*) identically computable on `slam200` and live `tutor_engine.py`,
- Empirical-Bayes shrinkage formula toward `TRAIN` population means (prior weights $m_j$) and bounded `Profile Confidence` formula in $[0, 1]$,
- Multi-snapshot checkpoints per learner (e.g. exercises `12, 36, 100, end`), candidate $k$ selection rule, and seed/bootstrap stability (ARI) criteria.

## Answer

Locked on `2026-11-25` (user approval `1-5 evet`) based on empirical `TRAIN`-only verification (`data/prepared/slam200/train_exercises.jsonl`, zero `DEV`/`TEST` access):

### Q1 — `slam200` ↔ Live `tutor_engine.py` Unit Parity (`1 exercise = 1 Attempt`)
- Project every `slam200` exercise through [`select_target(tokens)`](file:///c:/Users/unalm/OneDrive/Belgeler/ChatGPT/data_mining_project/src/profiles.py#L12-L17) (the first alphabetic noun/PROPN or fallback alphabetic token, matching v1 [`profiles.py`](file:///c:/Users/unalm/OneDrive/Belgeler/ChatGPT/data_mining_project/src/profiles.py)) across all 6 behavioral dimensions so `slam200` histories and live single-target `Attempt` streams in [`tutor_engine.py`](file:///c:/Users/unalm/OneDrive/Belgeler/ChatGPT/data_mining_project/src/tutor_engine.py) are strictly 1-to-1 isomorphic (`1 exercise = 1 Attempt`).
- Prevents artificial variance shrinkage caused by averaging `~3.44` tokens/exercise on `slam200` vs. `1` target/Attempt at runtime in `StandardScaler` space.

### Q2 — 6 `Behavioral Profile` Mathematical Formulas
Identically computed on completed target history in both `slam200` and live `tutor_engine.py`:
1. **`text_accuracy`**: Accuracy over the learner's last `30` completed `reverse_translate` targets ($n_{\text{text}} \le 30$, rolling window so the profile evolves as learners improve).
2. **`listen_accuracy`**: Accuracy over the learner's last `30` completed `listen` targets ($n_{\text{listen}} \le 30$, rolling window).
3. **`repeat_improvement`**: Paired delta across all target words seen $\ge 2$ times in full completed history:
   $$\text{mean}(\text{correct} \mid \text{occ} \ge 2) - \text{mean}(\text{correct} \mid \text{occ} = 1)$$
   with count $n_{\text{rep}} = \#\{\text{repeat attempts with } \text{occ} \ge 2\}$ (avoids the `27×` OLS slope scale collapse observed across checkpoints).
4. **`temporal_retention`**: Time-weighted recall accuracy over all previously seen target attempts with $\Delta t > 0$:
   $$x_{\text{ret}} = \frac{\sum w_i \cdot c_i}{\sum w_i}, \qquad w_i = \frac{\log(1 + \Delta t_{i,\text{hours}})}{\log(1 + 24)}$$
   (`1 day = 1.0`, `1 hour ≈ 0.215`, `5 min ≈ 0.025`; effective observation weight $n_{\text{ret}} = \sum w_i$), eliminating hard `1h` discontinuities while down-weighting rapid within-round retries.
5. **`hard_word_accuracy`**: Accuracy across full completed history on words whose `TRAIN` shrunk `Reference Difficulty` ($m = 10$) is $< 0.80$ (`736` words in `TRAIN`, covering `18/48` catalog words including `coffee`, `bathroom`, `chicken`, `potato`, `elephant`; unseen words default to non-hard; $n_{\text{hard}} = \#\{\text{hard-word attempts}\}$).
6. **`session_stability`**: Bessel-corrected block stability over the last `36` completed attempts partitioned into consecutive `6`-attempt blocks (`Practice Round` length; requires $B \ge 2$ full blocks):
   $$x_{\text{stab}} = \max\!\left(0.0,\; 1.0 - 2.0 \cdot \text{std}(\text{block\_accs},\; \text{ddof}=1)\right)$$
   with effective count $n_{\text{stab}} = B - 1$ (`1` immediately after the 12-question `Diagnostic Session`, rising up to `5` at $\ge 36$ attempts; `ddof=1` removes small-sample bias between `B=2` and `B=6`).

### Q3 — Empirical-Bayes Shrinkage & `Profile Confidence`
- **Population priors ($\mu_j$)**: Computed solely from `TRAIN` full-history (`cp=end`) observation-weighted means and persisted in the clustering artifact (empirical single-target `TRAIN` values $\approx$ `text=0.812`, `listen=0.790`, `repeat_improvement=+0.083`, `temporal_retention=0.830`, `hard_word_accuracy=0.680`, `session_stability=0.690`).
- **Shrunk profile coordinate**:
  $$\tilde{x}_j = \frac{n_j \cdot x_j + m_j \cdot \mu_j}{n_j + m_j} \qquad (n_j = 0 \implies \tilde{x}_j = \mu_j,\; \text{zero NaNs})$$
- **Prior weights ($m_j$)**: $m_j = 6$ for the first 5 dimensions (`text_accuracy`, `listen_accuracy`, `repeat_improvement`, `temporal_retention`, `hard_word_accuracy`) and $m_{\text{stab}} = 3$ for `session_stability` (matching at most `5` block pairs).
- **Bounded confidence indicator**:
  $$\text{profile\_confidence} = \frac{1}{6}\sum_{j=1}^{6} \frac{n_j}{n_j + m_j} \in [0, 1]$$
  yielding smooth progression (`~0.25` immediately after a live 12-question diagnostic, `~0.42` after 1 practice round, `~0.60` after 4 rounds, `~0.78` at `100` attempts, and `~0.83` at sequence end).

### Q4 — Multi-Snapshot Checkpoints (`TRAIN` Only)
- Deduplicated per-learner checkpoints on `TRAIN`: `[12, 36, 100 (only if len(exercises) > 100), end]`, producing **`773` snapshots** across the `200` learners (`200 @ 12`, `200 @ 36`, `173 @ 100`, `200 @ end`) without double-counting the `27` learners having $\le 100$ exercises.

### Q5 — K-Means Selection, Validity Gates, & ARI Stability
- **Candidate set & preprocessing**: `k ∈ {3, 4, 5, 6}` with `StandardScaler` fit strictly on `TRAIN` snapshots + `KMeans(init='k-means++', n_init=20, random_state=42)` (no `DEV`/`TEST` access).
- **Mandatory validity & stability gates**:
  1. Smallest cluster size $\ge 5\%$ of snapshots ($\ge 39$ snapshots),
  2. Zero `ConvergenceWarning` and `actual_clusters == k`,
  3. **Seed stability**: Mean pairwise Adjusted Rand Index $\text{seed\_ARI} \ge 0.85$ across `20` distinct `random_state` seeds,
  4. **Learner-grouped bootstrap stability**: Mean $\text{bootstrap\_ARI} \ge 0.70$ across `50` learner-level bootstrap resamples of the `200` `TRAIN` learners (refitting `StandardScaler` + `KMeans` per bootstrap sample and predicting across all `773` snapshots).
- **Selection rule**: Highest mean `silhouette_score` (in `StandardScaler` space) among candidates passing all 4 gates; smaller `k` on an exact tie.
- **Presentation ordering**: Deterministic `display_group` `1..k` sorted ascending by overall centroid performance across `(text_accuracy, listen_accuracy, hard_word_accuracy)`, saving cluster centers in both scaled and original 6D units as `Provisional Group` assignments (never permanent CEFR or fixed ability labels).
