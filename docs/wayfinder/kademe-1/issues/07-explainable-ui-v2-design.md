# Specify LexiPath v2 explainable UI for Δt context, 6D profile, and adaptive policy rationale

Type: prototype
Status: resolved
Blocked by: 05, 06

## Question

Waiting on [Define 6-dimensional behavioral profile, shrinkage priors, confidence metric, and multi-snapshot K-Means](05-six-dim-profile-and-clustering.md) and [Design cluster-driven round composition and continuous P(correct | Δt) word-selection policy](06-adaptive-policy-design.md).

Produce a concrete UI prototype/spec for updating the main 48-word frontend without overwhelming the learner:

- Question card: compact `Recall Probability` $P(\text{correct} \mid \Delta t)$ + `Elapsed Interval` $\Delta t$ (or unseen indicator) + collapsible pre-answer feature trace,
- Summary screen: 6-dimensional `Behavioral Profile` visual, `Profile Confidence` indicator, nearest `Provisional Group` reference, and plain-Turkish rationale explaining the next `Practice Round`'s dynamically chosen text/listen and review/new mix.

## Answer

Locked on `2026-11-25` after inspecting the 3-variant interactive HTML prototype — user explicitly selected **Variant B (`Radar Analitik`)** (*"doğrudan B yi alalım"*):

- **Primary source pointer**: All 3 structurally distinct throwaway variants (`VariantA` calm strip + horizontal bars, `VariantB` Learning Zone SVG gauge + 6-axis radar & policy decomposition, `VariantC` minimal focus + on-demand XAI drawer + 3-tab summary) are archived locally on branch `prototype/ui-v2` at `web/prototype_ui_v2.html` (commit `707657b`).

### Variant B (`Radar Analitik`) Production Specification
1. **Question Card (`Soru Kartı`)**:
   - **Header badges**: Modality (`Metin` / `Dinleme`), slot category (`Tekrar` / `Yeni kelime`), and conditional `Görsel tekrardan geldi · +0,35 öncelik` badge when promoted from `visual_review_queue`.
   - **In-card Learning Zone SVG mini-gauge**: `0%–100%` horizontal track with highlighted `%60–80` target band, dashed `p* = 70%` center line, and live marker at `P(correct | Δt)`, paired with headline `Recall Probability`, human-readable `Elapsed Interval` (`Δt` + previous word outcome, or `İlk kez görülüyor`), and continuous selection score (`U_new` / `U_rev`).
   - **Collapsible 2-column pre-answer trace (`<details>`)**: Left column displays `Kelime & Δt`, `Reference Difficulty`, and selection utility; right column displays DAS3H cumulative windows (`1 saat / 1 gün / 7 gün / tümü`) and `(word, format)` history.
   - **Right sidebar**: Live **6-slot round progress tracker** (`1..6` with `✓ / ● / ○` state + `n_text M / n_listen D · n_review T / n_new Y` header) above observed modality stats, compact `Provisional Group` + `Profile Confidence` badge, and selected topics.
   - **Diagnostic isolation**: During a `Diagnostic Session`, `question.prediction` remains `null` (pre-answer probability hidden, matching v1 baseline policy).

2. **Summary Screen (`Tur Özeti`)**:
   - **Top hero panel**: Round score, completion copy, primary next-round CTA, and JSON export link.
   - **Two-column analytical grid**:
     - **Left panel (6D Radar + `Profile Confidence`)**: Inline 6-axis SVG Radar Chart overlaying the learner's Empirical-Bayes shrunk 6D `Behavioral Profile` (teal fill/stroke) over their assigned `Provisional Group` centroid (dashed amber stroke) — mapping `repeat_improvement` onto radial `[0.05, 0.95]` via `0.5 + 1.4 * rep` with exact percentage/point labels — paired with a circular SVG **`Profile Confidence` ring** (`%0–100`) and non-permanent group disclaimer.
     - **Right panel (`Adaptive Policy` Decomposition)**: Visual proportion bars for `Metin` vs. `Dinleme` and `Tekrar` vs. `Yeni Kelime`, the interleaved 6-slot preview strip (`1..6`), plain-Turkish policy rationale citing the driving 6D dimensions and confidence level, and primary `"Sıradaki 6 soruluk tura geç"` action.
   - **Below the grid**: Preserve cumulative accuracy SVG chart, recent answers, topic/format evidence table, and conditional visual-review card.

3. **System Explanation View (`Nasıl çalışır?`)**:
   - Update explanation cards to describe the v2 **`HistGradientBoosting`** model (DAS3H temporal windows + out-of-fold `Reference Difficulty` + monotonic `Δt`) and **`6D multi-snapshot K-Means`** (Empirical-Bayes shrinkage + `Profile Confidence` + dynamic `Adaptive Policy`), removing outdated v1 `LR12` / `son 6+6` text.
