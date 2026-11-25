# Design cluster-driven round composition and continuous P(correct | Δt) word-selection policy

Type: grilling
Status: resolved
Blocked by: 04, 05

## Question

Waiting on [Run controlled bake-off prototype (DAS3H-LR vs Extended HLR vs HistGradientBoosting)](04-supervised-bakeoff-prototype.md) and [Define 6-dimensional behavioral profile, shrinkage priors, confidence metric, and multi-snapshot K-Means](05-six-dim-profile-and-clustering.md).

Design the `Adaptive Policy` replacing rigid `if/else` scheduling (`3+3`, `4+2`, `min p / max p`, `last-2 cooldown`) to unblock [Specify LexiPath v2 explainable UI for Δt context, 6D profile, and adaptive policy rationale](07-explainable-ui-v2-design.md):

- How the assigned 6D `Provisional Group` centroid and `Profile Confidence` compute dynamic `reverse_translate`/`listen` and review/new composition in a `Practice Round` (smoothly blending from balanced defaults at low confidence to centroid-weighted `softmax` allocation at higher confidence),
- Exact continuous word-scoring objective over `Recall Probability` $P(\text{correct} \mid \Delta t)$ targeting the `Learning Zone` ($p^* \approx 0.65$–$0.75$) and forgetting urgency with minimal UX repeat protection,
- Edge cases: single-topic pool exhaustion, repeated errors within one round, and `visual_review_queue` integration.

## Answer

Locked on `2026-11-25` (user approval `1-5 evet`) based on `TRAIN`-only clustering verification (`k = 4` passing all Ticket 05 gates with `seed_ARI = 0.975`, `boot_ARI = 0.773`, `silhouette = 0.201`) and Ticket 04 48-word `hist_gbdt` forgetting curves (zero `TEST` access):

### Q1 — Effective Profile Blend & Dynamic `text` / `listen` Allocation
- **Policy vector**: Blend the learner's assigned `Provisional Group` centroid $c_{\text{group}}$ and shrunk 6D `Behavioral Profile` $\tilde{x}$ weighted by `Profile Confidence` ($\text{conf} \in [0, 1]$):
  $$v = (1 - 0.5 \cdot \text{conf}) \cdot c_{\text{group}} + (0.5 \cdot \text{conf}) \cdot \tilde{x}$$
- **Format split (`reverse_translate` vs. `listen`)**: Weight weaker modality via `softmax` / logistic contrast ($\beta_{\text{fmt}} = 6.0$), shrunk smoothly toward balanced `0.5` when confidence is low:
  $$p_{\text{text,raw}} = \sigma\!\big(6.0 \cdot (v_{\text{listen}} - v_{\text{text}})\big), \qquad p_{\text{text}} = (1 - \text{conf}) \cdot 0.5 + \text{conf} \cdot p_{\text{text,raw}}$$
  $$n_{\text{text}} = \text{clamp}\!\big(\text{round}(6 \cdot p_{\text{text}}),\; 1,\; 5\big), \qquad n_{\text{listen}} = 6 - n_{\text{text}}$$
  guaranteeing at least `1` question in each modality while shifting dynamically (e.g., `3T/3L` at low confidence, `2T/4L` for listening-weak `G1`, `4T/2L` for text-weak individuals).

### Q2 — Population-Prior-Centered Dynamic `review` / `new` Allocation
- **Readiness index**: $\text{ready}(v) = 0.45\,v_{\text{ret}} + 0.35\,v_{\text{hard}} + 0.20\,v_{\text{stab}}$, centered on the `TRAIN` population prior $\text{ready}(\mu) \approx 0.750$ (avoiding arbitrary fixed cutoffs), plus positive repeat-gain lift for learners who benefit strongly from repetition:
  $$s_{\text{rev}} = \big(\text{ready}(\mu) - \text{ready}(v)\big) + 0.35 \cdot \max\!\big(0.0,\; v_{\text{rep}} - \mu_{\text{rep}}\big)$$
  $$p_{\text{rev,raw}} = \sigma(12.0 \cdot s_{\text{rev}}), \qquad p_{\text{rev}} = (1 - \text{conf}) \cdot 0.5 + \text{conf} \cdot p_{\text{rev,raw}}$$
  $$n_{\text{review}} = \text{clamp}\!\big(\text{round}(6 \cdot p_{\text{rev}}),\; 1,\; 5\big), \qquad n_{\text{new}} = 6 - n_{\text{review}}$$
  replacing v1's rigid `4+2` rule (`3R/3N` post-diagnostic, shifting up to `4R/2N` for `G1`/`G2` and `2R/4N` for high-readiness `G4`).

### Q3 — Continuous Word-Selection Objective (`Learning Zone` + Forgetting Urgency)
Target `Learning Zone` center $p^* = 0.70$, with deterministic ascending alphabetical `word_id` tie-breaking:
- **New words (`new`, `is_unseen == 1`)** — symmetric `Learning Zone`:
  $$U_{\text{new}}(p) = \exp\!\left(-\frac{(p - 0.70)^2}{2 \cdot 0.20^2}\right)$$
- **Review words (`review`, `is_unseen == 0`)** — asymmetric `Learning Zone` + repair need + forgetting urgency (compensating for `hist_gbdt`'s flatter post-1-day tail identified in [Run controlled bake-off prototype (DAS3H-LR vs Extended HLR vs HistGradientBoosting)](04-supervised-bakeoff-prototype.md)):
  $$U_{\text{rev}}(p, \Delta t) = 0.55 \cdot \exp\!\left(-\frac{(p - 0.70)^2}{2 \cdot \sigma(p)^2}\right) + 0.25 \cdot (1 - p) + 0.20 \cdot \min\!\left(1.0,\; \frac{\log(1 + \Delta t_{\text{days}})}{\log(1 + 14.0)}\right)$$
  where $\sigma(p) = 0.14$ for $p > 0.70$ (rapidly down-weighting mastered words) and $\sigma(p) = 0.45$ for $p \le 0.70$ (protecting missed or difficult words).

### Q4 — Two-Stage Round Timing, Slot Interleaving, & Minimal UX Repeat Protection
- **Two-stage execution**: Compute and persist the 6-slot `(format, category)` round plan once at `Practice Round` start (`start_session`), evenly interleaving formats and categories (e.g., `4L/2T` → `[L, T, L, L, T, L]`) so the UI can explain the upcoming round structure; select each actual candidate word just-in-time at `prepare_question` using live completed attempts and current elapsed $\Delta t$.
- **Minimal UX guards**: Remove v1's rigid `last-2` cooldown; enforce (1) a minimal `last-1` non-repeat guard (`word_id != last_attempt['word_id']`, relaxed only if the eligible topic pool has `1` word), (2) intra-round word diversity (`word_counts == 0` preferred, relaxing to `< 2` only when depleted), and (3) `wrong_counts < 2` per word per round to avoid frustration loops.

### Q5 — Edge Cases: Single-Topic Pool Exhaustion & `visual_review_queue`
- **Pool exhaustion (`animals`: `14`, `food`: `16`, `daily`: `18`)**: If the planned category (`new` or `review`) has zero eligible words in the learner's selected topics, automatically fall back to the opposite category and surface an explicit `fallback` rationale in the UI.
- **`visual_review_queue` integration**: Replace v1's hard `if due: pool = due` override with a strong additive **`+0.35` priority bonus** on $U_{\text{rev}}(p, \Delta t)$ for queued review words, preserving continuous `U_rev` ranking across multiple queued visual words and keeping `last-1` / `wrong_counts < 2` UX protections intact (popping the word and tagging `after_visual_review = True` once answered).
