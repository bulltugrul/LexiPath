# LexiPath v2 (Kademe 1) — Wayfinder Map

Label: wayfinder:map

## Destination

Freeze the delivered Midterm state locally under git tag `v1-midterm` and build **LexiPath v2 (Kademe 1)** as a complete, zero-contradiction **English-to-Spanish (`EN -> ES`)** multimodal Intelligent Tutoring System (`100` everyday Spanish target words across `6` topics, full English Variant B UI) grounded in `500` real learners from Duolingo SLAM (`slam_es_en_500`): formal numbered requirements (`FR/NFR/MLR`) with traceability matrix, a **7-algorithm supervised** bake-off (`LR12`, `DAS3H-LR`, `Extended HLR`, `DecisionTree`, `RandomForest`, `MLP`, monotonic `HistGradientBoosting`) evaluated on cold-start `GroupKFold` and imbalance-aware metrics, a **7-method unsupervised** pipeline (`K-Means`, `GMM`, `Agglomerative Ward`, `HDBSCAN/DBSCAN`, `Spectral`, `PCA`, `Isolation Forest`) over 6D shrinkage behavioral profiles, offline `faster-whisper` + `MFCC-DTW` speaking/pronunciation grading, CV visual-embedding hard-negative distractors, micro-teaching `Introduction Card`s, isolated `Time Simulation` demo mode, 5 architecture/ML diagrams, and single-shot blind `TEST` verification.

## Notes

- **Domain & Glossary**: Single-context domain model in [`GLOSSARY.md`](../../../GLOSSARY.md). Update inline when domain terms sharpen; record ADRs in `docs/adr/` only when hard-to-reverse + surprising + genuine trade-off.
- **Execution override**: This map carries full implementation through working multimodal models, engine, English Variant B UI, automated tests, diagrams, and blind `TEST` report on local branch `kademe-1`.
- **Standing constraints**:
  - **No `git push`** until explicitly requested by the user.
  - Keep `output/submission/LexiPath_Midterm.zip`, frozen v1 `output/pdf/*.pdf` midterm deliverables, `src/pilot.py`, and frozen v1 `.joblib` models untouched (remove `/pilot` navigation link from the main v2 UI header while keeping `/pilot` route and tests isolated).
  - Keep `data/prepared/slam200/test_exercises.jsonl` and `data/prepared/slam_es_en_500/test_exercises.jsonl` strictly unopened until Ticket 14 single-shot blind verification.
- **Tracker conventions**: Local markdown tracker under `docs/wayfinder/kademe-1/issues/NN-<slug>.md` with `Type:` (`research`/`prototype`/`grilling`/`task`), `Status:` (`open`/`claimed`/`resolved`), `Blocked by:`, `## Question`, and `## Answer` on resolution. Always refer to tickets by title (wrapped as a link), never bare numbers.
- **Skills to consult**: `wayfinder`, `grilling`, `domain-modeling`, `research`, `prototype`.

## Decisions so far

<!-- One line per resolved ticket: - [Ticket Title](issues/NN-slug.md): one-line gist -->
- [Audit DAS3H, Extended HLR, HistGradientBoosting API, and slam200 temporal & cold-start distributions](issues/01-model-and-data-audit.md): Verified DAS3H `{1/24, 1, 7, 30, +∞}` windows (`30d == +∞` on `slam200`), HLR `is_unseen`/BCE constraints, `sklearn 1.9.1` `NaN`+`monotonic_cst=-1` behavior, `GroupKFold` cold-start counts (`40` learners/fold, `1,200` `[:30]` rows, `<0.2%` OOF unseen words), `48/48` catalog coverage, and early-checkpoint shrinkage needs for 6D profiles.
- [Lock temporal feature schema and GroupKFold + DEV evaluation protocol](issues/02-temporal-feature-and-eval-protocol.md): Locked 4 cumulative DAS3H windows ({1h, 1d, 7d, all} at word & word-format levels), 3-state prev-outcome × log(1+Δt) temporal core, m=10 hierarchical OOF word difficulty with monotonic Δt=-1 for HistGradientBoosting, 5-fold GroupKFold strict30 primary metric (DEV guardrail <=0.4034, ECE-10 calibration trigger).
- [Specify Extended Half-Life Regression (HLR) parameterization and objective](issues/03-extended-hlr-specification.md): Locked p = p_0(x_static) * 2^(-dt_word/h(x_memory)) with compact OOF-difficulty memory vector, pure BCE + non-bias L2 (alpha=0), smooth log-space sigmoid half-life bounds [15m, 274d], logistic warm-start + h≈7d init + analytical-gradient L-BFGS-B.
- [Run controlled bake-off prototype (DAS3H-LR vs Extended HLR vs HistGradientBoosting)](issues/04-supervised-bakeoff-prototype.md): Selected HistGradientBoosting (no post-hoc calibration needed): strict30 log_loss 0.3352 (ECE-10 0.0082), DEV log_loss 0.3929 (ECE-10 0.0050, AUC 0.7857, +231 caught errors), 5.53 ms/48-word batch; post-1d forgetting-tail urgency deferred to adaptive policy.
- [Define 6-dimensional behavioral profile, shrinkage priors, confidence metric, and multi-snapshot K-Means](issues/05-six-dim-profile-and-clustering.md): Locked 1-target/exercise parity, 6 behavioral formulas (rolling 30 text/listen, paired repeat delta, log-hour-weighted retention, TRAIN<0.80 hard-word acc, 6-block ddof=1 stability), Empirical-Bayes shrinkage (m=6, m_stab=3) + profile_confidence, 773 deduplicated TRAIN snapshots ([12, 36, 100*, end]), and k∈{3..6} K-Means with >=5% size, seed ARI>=0.85, learner-bootstrap ARI>=0.70, and highest-silhouette selection.
- [Design cluster-driven round composition and continuous P(correct | Δt) word-selection policy](issues/06-adaptive-policy-design.md): Locked confidence-weighted centroid+profile blend for dynamic softmax text/listen (β=6) and TRAIN-prior-centered review/new (β=12, clamped 1..5) round slots, symmetric Learning Zone U_new (p*=0.70) and asymmetric U_rev (σ=0.14/0.45 + repair need + log1p(Δt)/log1p(14) urgency), evenly interleaved start-of-round slots with live per-question scoring, last-1 UX + wrong<2 guards, pool-exhaustion fallback, and +0.35 visual_review_queue bonus.
- [Specify LexiPath v2 explainable UI for Δt context, 6D profile, and adaptive policy rationale](issues/07-explainable-ui-v2-design.md): Selected Variant B (Radar Analitik; 3-variant prototype archived on local branch `prototype/ui-v2`): in-card Learning Zone SVG gauge + Δt + 2-col DAS3H trace + 6-slot sidebar tracker, and 2-col summary with 6-axis SVG radar + Profile Confidence ring alongside Adaptive Policy ratio bars & plain-Turkish rationale.
- [Lock v2 model artifact layout, Variant B API schema, and legacy SQLite migration](issues/08-artifact-contract-and-migration.md): Locked `outputs/v2_models/` bundle (`supervised_v2.joblib`, `kmeans_6d_v2.joblib`, `training_audit_v2.json`), `histgbdt-das3h-v2` / `kmeans6d-v2` IDs, zero-edit Pilot isolation bridge in `TutorEngine.progress()`, Variant B payload/health JSON schema, and lossless v1 SQLite `upgrade_state()` migration.
- [Write formal requirements, acquire Duolingo SLAM es_en (500 learners), and build 100-word catalog](issues/09-requirements-and-es-en-dataset.md): Authored `docs/requirements_v2.md` (`12` FR + `6` NFR + `8` MLR + RTM), verified `data_es_en.tar.gz` (`MD5 3c0bc0019ef772050482c570e0626447`), built `slam_es_en_500` (`500` learners: `273,308` TRAIN / `42,711` DEV / `43,130` sealed TEST), and curated `100`-word `6`-topic `catalog_es_en_100.json` (`100/100` TRAIN verified, `min=16`, `med=231`).
- [Build 100-word Spanish audio, illustrations, CV visual embeddings, and offline speech scoring](issues/10-multimodal-assets-audio-vision.md): Generated `100/100` 16kHz Spanish WAVs (`es-ES-ElviraNeural`), `100/100` text-free SVG visuals, `359`-dim CV descriptors + Cosine k-NN `vision_embeddings_100.joblib`, and offline `faster-whisper tiny` + `MFCC-DTW` `SpeechScorer` (`4/4` unit tests passing).
- [Train and benchmark 7 supervised models and 7 unsupervised methods on slam_es_en_500](issues/11-train-7-supervised-and-7-unsupervised.md): Trained & benchmarked 7 supervised (`hist_gbdt` winner: `strict30 log_loss=0.36439`, `DEV log_loss=0.40259`, `5.83 ms` batch-100, `0` Δt monotonicity violations) and 7 unsupervised methods on `1,901` `TRAIN` snapshots (`K-Means k=3`, `seed_ARI=0.9721`, `boot_ARI=0.7896`), keeping `test_opened=false` and frozen v1 SHA-256 unchanged (`7/7` tests passing).
- [Generate high-resolution SVG and PNG architecture, requirements, and ML comparison diagrams](issues/12-generate-v2-architecture-and-ml-diagrams.md): Rendered and visually verified all 5 SVG+220DPI PNG diagrams + `diagrams_manifest.json` (`1/1` test passing, `MLR-08` verified).
- [Implement 4-modality EN->ES Adaptive ITS engine, Variant B English UI, demo time-warp, and tests](issues/13-implement-multimodal-its-engine-and-ui.md): Integrated `adaptive_policy.py`, 4-modality `TutorEngine` v2, Whisper/DTW & CV Flask routes, Variant B English SPA, isolated Time Simulation, and Pilot isolation (`71/71` repository tests passing, `src/pilot.py` untouched).

## Execution roadmap

Remaining open multimodal `EN -> ES` execution sequence:

- [Run single-shot blind TEST verification on slam_es_en_500 and finalize Kademe 1 report](issues/14-blind-test-verification-and-final-report.md) (`task`)

## Out of scope

- Deep learning / sequential knowledge tracing (`GRU`, `LSTM`, `Transformer`, `PLKT`, `PyTorch`) — belongs to Kademe 2.
- Custom user photo-upload object recognition and open-ended sentence/conversational grammar grading — belongs to future extensions beyond this 100-word ITS.
- Rewriting or migrating the 4-word `/pilot` module (`src/pilot.py`) or modifying frozen Midterm PDFs / ZIP archive.
- Synthesizing fake learner interaction histories as model training/benchmark data (all supervised and unsupervised ML benchmarks train and evaluate strictly on real Duolingo SLAM traces).
- Pushing commits, tags, or branches to GitHub (held locally per user instruction).
