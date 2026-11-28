# LexiPath v2 (Kademe 1) — Wayfinder Map

Label: wayfinder:map

## Destination

Freeze the delivered Midterm state locally under git tag `v1-midterm` and build **LexiPath v2 (Kademe 1)** centered on the 48-word main application (`tutor_engine.py`): a temporal forgetting supervised model selected from a controlled bake-off (`DAS3H-LR` vs. extended `HLR` vs. monotonic `HistGradientBoosting`) prioritized on cold-start `GroupKFold` (first 30 targets) and temporal `DEV`, a 6-dimensional shrinkage + `profile_confidence` multi-snapshot K-Means profile, a cluster-driven dynamic round-composition and continuous `P(correct | Δt)` word-selection policy replacing rigid `if/else` rules, updated explainable UI, and single-shot `TEST` verification.

## Notes

- **Domain & Glossary**: Single-context domain model in [`GLOSSARY.md`](../../../GLOSSARY.md). Update inline when domain terms sharpen; record ADRs in `docs/adr/` only when hard-to-reverse + surprising + genuine trade-off.
- **Execution override**: Unlike plan-only Wayfinder maps, this effort carries execution into the map once design decisions settle — ending in working v2 models, engine, UI, passing tests, and final `TEST` report on local branch `kademe-1`.
- **Standing constraints**:
  - **No `git push`** until explicitly requested by the user.
  - Keep `output/submission/LexiPath_Midterm.zip`, `output/pdf/*.pdf`, `src/pilot.py`, and frozen v1 `.joblib` models untouched.
  - Keep `data/prepared/slam200/test_exercises.jsonl` strictly unopened until the final single-shot verification step after the v2 winner is locked.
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

## Not yet specified

All design decisions (`01`–`08`) are settled. Remaining Kademe 1 execution work:

- [Train and audit production v2 HistGradientBoosting and 6D K-Means artifacts](issues/09-train-v2-production-models.md) (`task`)
- [Implement v2 adaptive TutorEngine, SQLite migration, Variant B UI, and tests](issues/10-implement-v2-engine-and-ui.md) (`task`)
- [Run single-shot blind TEST verification and final v1 vs v2 comparison report](issues/11-blind-test-verification.md) (`task`)

## Out of scope

- Deep learning / sequential knowledge tracing (`GRU`, `LSTM`, `Transformer`, `PLKT`, `PyTorch`) — belongs to Kademe 2.
- Speech recognition / pronunciation scoring (`Whisper`, `Wav2Vec2`) and embedding-based free-text grading — belongs to Kademe 3.
- Rewriting or migrating the 4-word `/pilot` application (`src/pilot.py`) to v2 models.
- Acquiring new external datasets or expanding beyond `data/prepared/slam200` and the existing 48-word catalog.
- Pushing commits, tags, or branches to GitHub (held locally per user instruction).
