# Implement 4-modality EN->ES Adaptive ITS engine, Variant B English UI, demo time-warp, and tests

Type: task
Status: open
Blocked by: 10, 11, 12

## Question

Waiting on [Build 100-word Spanish audio, illustrations, CV visual embeddings, and offline speech scoring](10-multimodal-assets-audio-vision.md), [Train and benchmark 7 supervised models and 7 unsupervised methods on slam_es_en_500](11-train-7-supervised-and-7-unsupervised.md), and [Generate high-resolution SVG and PNG architecture, requirements, and ML comparison diagrams](12-generate-v2-architecture-and-ml-diagrams.md).

Integrate all multimodal ML models, pedagogical safeguards, and the English **Variant B (`Radar Analitik`)** UI into the main 100-word Spanish application while keeping [`src/pilot.py`](../../../../src/pilot.py) and frozen v1 `.joblib` files untouched:

- Implement `src/adaptive_policy.py` handling 4-modality round composition (`text`, `listen`, `speak`, `visual`), continuous `U_new` / `U_rev(p, Δt)` scoring, CV smart `Visual Distractor` selection, first-encounter `Introduction Card` micro-teaching flow, accent-tolerant + Levenshtein typo guidance, `+0.35` priority queue, and isolated `Time Simulation` demo state.
- Upgrade `src/tutor_engine.py`, `src/learning_evidence.py`, `src/app_server.py`, and `src/tutor_store.py` (including microphone upload scoring endpoint, `100`-word Spanish media routes, demo time-warp routes, v2 diagram routes, `/api/health` & `/api/system`, lossless legacy v1 SQLite compatibility, and Pilot isolation bridge).
- Implement full English **Variant B (`Radar Analitik`)** frontend (`web/index.html`, `web/static/app.js`, `web/static/style.css`): remove `/pilot` link from main topbar, add 6-topic onboarding, Introduction Card, in-card Learning Zone SVG gauge + `Δt` + Extended HLR `Memory Half-Life` + 2-column DAS3H trace, browser microphone recording + `Pronunciation Score` breakdown, visual discrimination cards, 6-axis SVG Radar + `Profile Confidence` ring + GMM soft-cluster pills + 2D PCA position + Isolation Forest outlier flag + dynamic policy bars, isolated Demo Time-Warp bar, and embedded `"How It Works"` 5-diagram viewer.
- Run comprehensive unit and Flask integration tests (existing pilot/visual suites untouched and green + full new v2 multimodal/API/UI-payload/migration checks).
