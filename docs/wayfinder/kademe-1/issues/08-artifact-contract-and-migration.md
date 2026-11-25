# Lock v2 model artifact layout, Variant B API schema, and legacy SQLite migration

Type: grilling
Status: open
Blocked by: 04, 05, 06, 07

## Question

Waiting on [Run controlled bake-off prototype (DAS3H-LR vs Extended HLR vs HistGradientBoosting)](04-supervised-bakeoff-prototype.md), [Define 6-dimensional behavioral profile, shrinkage priors, confidence metric, and multi-snapshot K-Means](05-six-dim-profile-and-clustering.md), [Design cluster-driven round composition and continuous P(correct | Δt) word-selection policy](06-adaptive-policy-design.md), and [Specify LexiPath v2 explainable UI for Δt context, 6D profile, and adaptive policy rationale](07-explainable-ui-v2-design.md).

Finalize the engineering contract before implementing v2 training, runtime engine, and UI:

- **Model artifact & schema contract**: Exact directory/file layout (e.g., `outputs/v2_models/`), `HistGradientBoosting` + OOF `Reference Difficulty` lookup + 6D multi-snapshot `K-Means` bundle serialization, provenance/SHA-256 audit metadata, and `MODEL_VERSION` identifier, without disturbing frozen v1 `.joblib` files or `src/pilot.py`.
- **Runtime API payload schema (`TutorEngine.payload()`)**: Exact JSON structure returned to Variant B (`Radar Analitik`) UI for `question.prediction` (`p_correct`, `dt_days`, `prev_outcome`, `utility_score`, `das3h_trace`), `session.round_plan` (6-slot interleaving + counts + rationale), `progress.profile` (`raw`, `shrunk`, `counts`, `confidence`, `group`), and backward compatibility on `/api/health` + `/api/system`.
- **Legacy v1 SQLite learner migration**: Exact `upgrade_state()` / `prepare_question()` / `progress()` behavior for existing v1 learners stored in `PROTOTYPE_students.sqlite3` (completed v1 attempts vs. unfinished pending questions vs. completed sessions lacking v2 `round_plan`).
