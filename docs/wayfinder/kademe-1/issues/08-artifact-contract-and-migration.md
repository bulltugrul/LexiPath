# Lock v2 model artifact layout, Variant B API schema, and legacy SQLite migration

Type: grilling
Status: resolved
Blocked by: 04, 05, 06, 07

## Question

Waiting on [Run controlled bake-off prototype (DAS3H-LR vs Extended HLR vs HistGradientBoosting)](04-supervised-bakeoff-prototype.md), [Define 6-dimensional behavioral profile, shrinkage priors, confidence metric, and multi-snapshot K-Means](05-six-dim-profile-and-clustering.md), [Design cluster-driven round composition and continuous P(correct | Δt) word-selection policy](06-adaptive-policy-design.md), and [Specify LexiPath v2 explainable UI for Δt context, 6D profile, and adaptive policy rationale](07-explainable-ui-v2-design.md).

Finalize the engineering contract before implementing v2 training, runtime engine, and UI:

- **Model artifact & schema contract**: Exact directory/file layout (e.g., `outputs/v2_models/`), `HistGradientBoosting` + OOF `Reference Difficulty` lookup + 6D multi-snapshot `K-Means` bundle serialization, provenance/SHA-256 audit metadata, and `MODEL_VERSION` identifier, without disturbing frozen v1 `.joblib` files or `src/pilot.py`.
- **Runtime API payload schema (`TutorEngine.payload()`)**: Exact JSON structure returned to Variant B (`Radar Analitik`) UI for `question.prediction` (`p_correct`, `dt_days`, `prev_outcome`, `utility_score`, `das3h_trace`), `session.round_plan` (6-slot interleaving + counts + rationale), `progress.profile` (`raw`, `shrunk`, `counts`, `confidence`, `group`), and backward compatibility on `/api/health` + `/api/system`.
- **Legacy v1 SQLite learner migration**: Exact `upgrade_state()` / `prepare_question()` / `progress()` behavior for existing v1 learners stored in `PROTOTYPE_students.sqlite3` (completed v1 attempts vs. unfinished pending questions vs. completed sessions lacking v2 `round_plan`).

## Answer

Locked on `2026-11-28` (user approval `1-4 evet`):

### Q1 — v2 Model Artifact Layout & Version IDs (`outputs/v2_models/`)
- Frozen v1 artifacts (`outputs/dev_feature_experiments/format_and_recent_model.joblib`, `outputs/kmeans_first_run/kmeans_model.joblib`) and [`src/pilot.py`](../../../../src/pilot.py) remain untouched.
- All production v2 artifacts live under `outputs/v2_models/`:
  - `outputs/v2_models/supervised_v2.joblib`: Fitted `HistGradientBoostingClassifier` + ordered `feature_names` + `m=10` hierarchical `Reference Difficulty` lookup (`global_rate`, `word_stats`, `wf_stats`) + `MODEL_VERSION = 'histgbdt-das3h-v2'`.
  - `outputs/v2_models/kmeans_6d_v2.joblib`: Fitted `StandardScaler` + `KMeans (k=4)` pipeline + `TRAIN` population priors `μ_j` + prior weights `m_j = (6, 6, 6, 6, 6, 3)` + `hard_words` set (`TRAIN` shrunk difficulty `< 0.80`) + deterministic ordered group metadata (`display_group 1..4`, scaled & original 6D centers, Turkish title/description) + `PROFILE_MODEL_VERSION = 'kmeans6d-v2'`.
  - `outputs/v2_models/training_audit_v2.json`: `TRAIN` SHA-256 digest, `sklearn` version, cold-start `GroupKFold strict30` & `DEV` verification metrics (`DEV log_loss <= 0.4034`), `k ∈ {3..6}` silhouette / `seed_ARI` / `boot_ARI` table, `test_opened: false`, and SHA-256 immutability verification for the frozen v1 `.joblib` files.

### Q2 — `TutorEngine` ↔ `src/pilot.py` Isolation & Test Strategy
- [`TutorEngine`](../../../../src/tutor_engine.py) executes 100% **v2** (`HistGradientBoosting` + 6D `K-Means` + `Adaptive Policy`) on all 48-word main-app states (`'session' in state`), while preserving a narrow read-only v1 2D profile compatibility bridge inside `progress()` strictly when called with a Pilot state (`'records' in state and 'session' not in state`).
- [`src/pilot.py`](../../../../src/pilot.py) stays unmodified (**zero lines changed**) and all 3 pilot test suites (`test_pilot.py`, `test_pilot_common_control.py`, `test_pilot_evidence.py`) continue passing as-is.
- Slot `0` of a newly created `Practice Round` is guaranteed to be a `review` slot whenever `visual_review_queue` is non-empty so [`test_catalog_visual.py`](../../../../src/test_catalog_visual.py) remains green; [`test_tutor12_integration.py`](../../../../src/test_tutor12_integration.py) is updated for the v2 runtime contract + v1→v2 SQLite migration alongside dedicated unit tests for v2 features, 6D profiles, and adaptive policy.

### Q3 — Variant B (`Radar Analitik`) `TutorEngine.payload()` & `/api/health` JSON Schema
- `model` & `/api/health`: `version: 'histgbdt-das3h-v2'`, `profile_version: 'kmeans6d-v2'`, `raw_features`, `models: ['hist_gradient_boosting', 'kmeans_6d']`.
- `question.prediction` *(populated in practice rounds, `null` in diagnostic rounds)*: `p_correct`, `model_version`, `dt_days`, `dt_label` (plain Turkish, e.g. `"3 gün önce"` / `"İlk kez görülüyor"`), `prev_outcome` (`1 | 0 | null`), `ref_difficulty`, `utility` (`total`, `learning_zone`, `repair_need`, `urgency_bonus`, `visual_bonus`), `das3h_trace` (`w1h`, `w1d`, `w7d`, `wall`, `wfall`), and preserved `history` (`general`, `word`, `format`, `word_format`, `recent`).
- `session.round_plan` *(populated in practice rounds, `null` in diagnostic rounds)*: `text`, `listen`, `review`, `new`, `slots` (`1..6` each with `position`, `format`, `category`, `state: 'done'|'now'|'todo'`), and plain-Turkish `rationale`.
- `progress.profile` & `progress.next_round_preview`: `version`, `status: 'provisional'`, `confidence` (`0..1`), 6D `raw`, `shrunk`, `counts`, `priors`, `group` (`number`, `title`, `description`, `reference_snapshots`, `reference_center`), plus live-computed `next_round_preview` for the Variant B summary screen.

### Q4 — Legacy v1 SQLite Migration Policy (`upgrade_state()`)
1. **Immutable history**: Completed `attempts` and prior `feedback.p_correct_before` / `model_version` fields are never altered; v2 history extractors recompute DAS3H and 6D profiles losslessly from stored `day`, `word_id`, `format`, and `correct` fields.
2. **Legacy pending question (`session.pending`)**: Keeps the same `word_id` and `format`, rotates question `id` (stale submissions return HTTP `400`), recomputes prediction with v2 `HistGradientBoosting`, and sets a one-time `model_update_notice`.
3. **Active legacy practice session (`slots` missing)**: Remaining round slots are synthesized cleanly via `Adaptive Policy`; finished legacy sessions are not retroactively fabricated (`next_round_preview` and subsequent `start_session` run full v2).
