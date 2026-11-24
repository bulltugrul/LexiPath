# Specify LexiPath v2 explainable UI for Δt context, 6D profile, and adaptive policy rationale

Type: prototype
Status: open
Blocked by: 05, 06

## Question

Waiting on [Define 6-dimensional behavioral profile, shrinkage priors, confidence metric, and multi-snapshot K-Means](05-six-dim-profile-and-clustering.md) and [Design cluster-driven round composition and continuous P(correct | Δt) word-selection policy](06-adaptive-policy-design.md).

Produce a concrete UI prototype/spec for updating the main 48-word frontend without overwhelming the learner:

- Question card: compact `Recall Probability` $P(\text{correct} \mid \Delta t)$ + `Elapsed Interval` $\Delta t$ (or unseen indicator) + collapsible pre-answer feature trace,
- Summary screen: 6-dimensional `Behavioral Profile` visual, `Profile Confidence` indicator, nearest `Provisional Group` reference, and plain-Turkish rationale explaining the next `Practice Round`'s dynamically chosen text/listen and review/new mix.
