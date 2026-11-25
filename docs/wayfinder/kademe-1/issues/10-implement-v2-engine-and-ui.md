# Implement v2 adaptive TutorEngine, SQLite migration, Variant B UI, and tests

Type: task
Status: open
Blocked by: 08, 09

## Question

Waiting on [Lock v2 model artifact layout, Variant B API schema, and legacy SQLite migration](08-artifact-contract-and-migration.md) and [Train and audit production v2 HistGradientBoosting and 6D K-Means artifacts](09-train-v2-production-models.md).

Integrate the frozen v2 models, `Adaptive Policy`, SQLite migration, and Variant B explainable UI into the 48-word main application (while keeping `src/pilot.py`, v1 `.joblib` models, and midterm PDFs untouched):

- Update `src/tutor_engine.py`, `src/learning_evidence.py`, and `src/app_server.py` with v2 `HistGradientBoosting` scoring, `Adaptive Policy` round planning & continuous `U_new` / `U_rev(p, Δt)` word selection, `+0.35` `visual_review_queue` priority, and v1 SQLite `upgrade_state` compatibility,
- Update `web/static/app.js`, `web/static/style.css`, and `web/index.html` to implement the selected Variant B (`Radar Analitik`) question card, 6-axis SVG radar + `Profile Confidence` ring + policy decomposition summary, and updated `/how` explanation cards,
- Run full unit and Flask integration tests (existing + new v2 policy, profile, migration, and API schema tests).
