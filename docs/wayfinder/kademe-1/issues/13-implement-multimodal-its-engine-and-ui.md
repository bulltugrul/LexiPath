# Implement 4-modality EN->ES Adaptive ITS engine, Variant B English UI, demo time-warp, and tests

Type: task
Status: resolved
Blocked by: 10, 11, 12

## Question

Waiting on [Build 100-word Spanish audio, illustrations, CV visual embeddings, and offline speech scoring](10-multimodal-assets-audio-vision.md), [Train and benchmark 7 supervised models and 7 unsupervised methods on slam_es_en_500](11-train-7-supervised-and-7-unsupervised.md), and [Generate high-resolution SVG and PNG architecture, requirements, and ML comparison diagrams](12-generate-v2-architecture-and-ml-diagrams.md).

Integrate all multimodal ML models, pedagogical safeguards, and the English **Variant B (`Radar Analitik`)** UI into the main 100-word Spanish application while keeping [`src/pilot.py`](../../../../src/pilot.py) and frozen v1 `.joblib` files untouched:

- Implement `src/adaptive_policy.py` handling 4-modality round composition (`text`, `listen`, `speak`, `visual`), continuous `U_new` / `U_rev(p, Δt)` scoring, CV smart `Visual Distractor` selection, first-encounter `Introduction Card` micro-teaching flow, accent-tolerant + Levenshtein typo guidance, `+0.35` priority queue, and isolated `Time Simulation` demo state.
- Upgrade `src/tutor_engine.py`, `src/learning_evidence.py`, `src/app_server.py`, and `src/tutor_store.py` (including microphone upload scoring endpoint, `100`-word Spanish media routes, demo time-warp routes, v2 diagram routes, `/api/health` & `/api/system`, lossless legacy v1 SQLite compatibility, and Pilot isolation bridge).
- Implement full English **Variant B (`Radar Analitik`)** frontend (`web/index.html`, `web/static/app.js`, `web/static/style.css`): remove `/pilot` link from main topbar, add 6-topic onboarding, Introduction Card, in-card Learning Zone SVG gauge + `Δt` + Extended HLR `Memory Half-Life` + 2-column DAS3H trace, browser microphone recording + `Pronunciation Score` breakdown, visual discrimination cards, 6-axis SVG Radar + `Profile Confidence` ring + GMM soft-cluster pills + 2D PCA position + Isolation Forest outlier flag + dynamic policy bars, isolated Demo Time-Warp bar, and embedded `"How It Works"` 5-diagram viewer.
- Run comprehensive unit and Flask integration tests (existing pilot/visual suites untouched and green + full new v2 multimodal/API/UI-payload/migration checks).

## Answer

Completed on `2026-11-28` while preserving `src/pilot.py`, all `src/test_pilot*.py` files (`29/29` passing), and frozen v1 `.joblib` / Midterm artifacts bit-for-bit untouched:

- **[`src/adaptive_policy.py`](../../../../src/adaptive_policy.py)**: Implemented 4-modality round composition (`text`, `listen`, `speak`, `visual`), confidence-blended softmax `review/new` and `text/listen` split, continuous `U_new(p*=0.70)` and asymmetric `U_rev(p, dt)` + `ExtendedHLR` urgency + `+0.35` `visual_review_queue` bonus, CV Cosine k-NN `pick_visual_distractors`, and non-punitive Spanish diacritic-folding + `Levenshtein <= 1` typo grading (`evaluate_spanish_text_answer`).
- **[`src/tutor_engine.py`](../../../../src/tutor_engine.py) & [`src/learning_evidence.py`](../../../../src/learning_evidence.py)**: Upgraded main tutor runtime to `histgbdt-das3h-v2` + `Extended HLR` half-life explainer + 6D `K-Means/GMM/PCA/Isolation Forest` + `Introduction Card` micro-teaching (`stage == 'intro'`), offline `SpeechScorer` (`answer_speech`), CV k-NN visual prompts, isolated `Demo Time Simulation` (`warp_time`), lossless v1->v2 SQLite `upgrade_state`, and strict `_is_pilot_state` Pilot isolation bridge.
- **[`src/app_server.py`](../../../../src/app_server.py) & Variant B English Frontend (`web/index.html`, `web/static/app.js`, `web/static/style.css`)**: Added `/visual-es/<key>.svg`, `/api/learners/<id>/intro-done`, `/speak` (6 MB mic upload), `/demo-time`, and `/v2-diagrams/<filename>`; removed `/pilot` link from main topbar; implemented English **Variant B (`Radar Analitik`)** UI with Learning Zone SVG gauge, collapsible DAS3H trace, mic recorder + Pronunciation Score breakdown, 6-axis SVG Radar + Confidence ring + GMM soft pills, Demo Time-Warp toolbar, and embedded 5-diagram `"How It Works"` gallery.
- **Verification**: `node --check web/static/app.js` passed; full repository test suite (`src/test_*.py`, including [`src/test_v2_multimodal_its.py`](../../../../src/test_v2_multimodal_its.py), [`src/test_tutor12_integration.py`](../../../../src/test_tutor12_integration.py), [`src/test_catalog_visual.py`](../../../../src/test_catalog_visual.py), [`src/test_learning_evidence.py`](../../../../src/test_learning_evidence.py), and all `29` untouched Pilot tests) passed **`71/71` (`Ran 71 tests in 13.744s ... OK`)**.
