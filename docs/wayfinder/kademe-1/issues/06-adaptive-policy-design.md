# Design cluster-driven round composition and continuous P(correct | Δt) word-selection policy

Type: grilling
Status: open
Blocked by: 04, 05

## Question

Waiting on [Run controlled bake-off prototype (DAS3H-LR vs Extended HLR vs HistGradientBoosting)](04-supervised-bakeoff-prototype.md) and [Define 6-dimensional behavioral profile, shrinkage priors, confidence metric, and multi-snapshot K-Means](05-six-dim-profile-and-clustering.md).

Design the `Adaptive Policy` replacing rigid `if/else` scheduling (`3+3`, `4+2`, `min p / max p`, `last-2 cooldown`) to unblock [Specify LexiPath v2 explainable UI for Δt context, 6D profile, and adaptive policy rationale](07-explainable-ui-v2-design.md):

- How the assigned 6D `Provisional Group` centroid and `Profile Confidence` compute dynamic `reverse_translate`/`listen` and review/new composition in a `Practice Round` (smoothly blending from balanced defaults at low confidence to centroid-weighted `softmax` allocation at higher confidence),
- Exact continuous word-scoring objective over `Recall Probability` $P(\text{correct} \mid \Delta t)$ targeting the `Learning Zone` ($p^* \approx 0.65$–$0.75$) and forgetting urgency with minimal UX repeat protection,
- Edge cases: single-topic pool exhaustion, repeated errors within one round, and `visual_review_queue` integration.
