# Define 6-dimensional behavioral profile, shrinkage priors, confidence metric, and multi-snapshot K-Means

Type: grilling
Status: open
Blocked by: 01

## Question

Waiting on [Audit DAS3H, Extended HLR, HistGradientBoosting API, and slam200 temporal & cold-start distributions](01-model-and-data-audit.md).

Lock the exact 6-dimensional `Behavioral Profile` definition and multi-snapshot clustering setup to unblock [Design cluster-driven round composition and continuous P(correct | Δt) word-selection policy](06-adaptive-policy-design.md) and [Specify LexiPath v2 explainable UI for Δt context, 6D profile, and adaptive policy rationale](07-explainable-ui-v2-design.md):

- Exact mathematical formulas for all 6 behavioral dimensions (*text accuracy, listen accuracy, repeat improvement slope, temporal retention resistance, hard-word performance, recent session stability*) identically computable on `slam200` and live `tutor_engine.py`,
- Empirical-Bayes shrinkage formula toward `TRAIN` population means (prior weights $m_j$) and bounded `Profile Confidence` formula in $[0, 1]$,
- Multi-snapshot checkpoints per learner (e.g. exercises `12, 36, 100, end`), candidate $k$ selection rule, and seed/bootstrap stability (ARI) criteria.
