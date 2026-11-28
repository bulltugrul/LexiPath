# Train and benchmark 7 supervised models and 7 unsupervised methods on slam_es_en_500

Type: task
Status: resolved
Blocked by: 09

## Question

Waiting on [Write formal requirements, acquire Duolingo SLAM es_en (500 learners), and build 100-word catalog](09-requirements-and-es-en-dataset.md).

Implement reusable production ML modules and run full 7-algorithm Supervised and 7-method Unsupervised benchmarks strictly on `slam_es_en_500` `TRAIN` and `DEV` (with `test_exercises.jsonl` untouched):

- Implement reusable `src/temporal_features.py` (DAS3H `{1h, 1d, 7d, all}` windows, 3-state prev-outcome × `log(1+Δt)`, `m=10` hierarchical OOF `Reference Difficulty`, native `pd.Categorical` format) and `src/profiles_v2.py` (6D `Behavioral Profile`, Empirical-Bayes shrinkage, `Profile Confidence`, 1-target/exercise `select_target` parity).
- Benchmark **7 supervised algorithms** (`LR12`, `DAS3H-LR`, `Extended HLR`, `DecisionTreeClassifier`, `RandomForestClassifier`, `MLPClassifier`, `HistGradientBoostingClassifier` with monotonic `Δt=-1`) on 5-fold learner `GroupKFold` (`strict30` cold-start) + temporal `DEV`, reporting class-imbalance-aware metrics (`Log-Loss`, `ROC-AUC`, `PR-AUC`, `Error Recall/F1`, `Balanced Accuracy`, `ECE-10`); serialize winning `HistGradientBoosting` + `Extended HLR` memory half-life explainer into `outputs/v2_models/supervised_v2.joblib`.
- Benchmark **7 unsupervised methods** (`K-Means`, `GMM`, `Agglomerative Ward`, `HDBSCAN`/`DBSCAN`, `Spectral Clustering`, `PCA`, `Isolation Forest`) on deduplicated `TRAIN` 6D snapshots (`[12, 36, 100*, end]`) with Silhouette, Davies-Bouldin, Calinski-Harabasz, seed/bootstrap ARI stability, and pairwise cross-method ARI matrix; serialize production `K-Means + GMM + PCA + Isolation Forest` bundle into `outputs/v2_models/unsupervised_v2.joblib` and provenance report `outputs/v2_models/training_audit_v2.json` (`test_opened: false`), plus unit tests.

## Answer

Completed on `2026-11-28` strictly on `slam_es_en_500` `TRAIN` (`273,308` targets, error rate `18.57%`) and temporal `DEV` (`42,711` targets, error rate `19.81%`) with `test_opened: false`, frozen v1 `.joblib` SHA-256 digests unchanged (`frozen_v1_unchanged: true`), and `ExtendedHLR` gradient error `4.29e-8`:

1. **Reusable ML modules**:
   - [`src/temporal_features.py`](../../../../src/temporal_features.py): causal DAS3H (`1h`, `1d`, `7d`, `all`), `ReferenceDifficultyLookup` (`m = 10` OOF), analytical-gradient `ExtendedHLR` (`predict_components`), native `pd.Categorical` `format` + `monotonic_cst = -1` on `(dt_word_days, dt_wf_days, log1p_dt_last_exercise)`, blind `test` split guard raising `PermissionError`, imbalance-aware evaluator (`PR-AUC(error)`, `Error Recall`, `Error F1`, `Balanced Accuracy`, `MCC`), and 2,000-draw learner-clustered paired bootstrap CIs.
   - [`src/profiles_v2.py`](../../../../src/profiles_v2.py): exact Ticket 05 6D formulas (`select_target` 1-target/exercise parity), Empirical-Bayes shrinkage (`m = (6, 6, 6, 6, 6, 3)`), `Profile Confidence`, `[12, 36, 100*, end]` snapshot extractor, and live `score_unsupervised_profile`.
2. **7 Supervised models (`src/train_v2_benchmarks.py` -> `outputs/v2_models/supervised_benchmark_v2.json`)**:
   - **`hist_gbdt`** won on both 5-fold `GroupKFold strict30` (`log_loss = 0.36439`, `ROC-AUC = 0.7568`, `PR-AUC(err) = 0.4455`, `ECE-10 = 0.00929`) and temporal `DEV` (`log_loss = 0.40259`, `ROC-AUC = 0.7915`, `PR-AUC(err) = 0.5249`, `Error Recall@0.5 = 0.2671`, `Error F1 = 0.3788`, `Balanced Acc = 0.6159`, `ECE-10 = 0.00438`).
   - Outperformed `v1_lr12` (`strict30 log_loss = 0.38765`, `DEV log_loss = 0.41621`) with paired bootstrap 95% CIs `[0.02022, 0.02627]` (`strict30`) and `[0.01175, 0.01545]` (`DEV`), `5.83 ms` median (`6.65 ms` p95) latency per 100-word candidate batch (`< 50 ms`), and `0` ceteris-paribus `Δt` monotonicity violations (`0` full-causal violations on `ExtendedHLR`).
   - Serialized production `HistGradientBoostingClassifier` + `ExtendedHLR` half-life explainer + `ReferenceDifficultyLookup` in [`outputs/v2_models/supervised_v2.joblib`](../../../../outputs/v2_models/supervised_v2.joblib) (plus forgetting curves across all 100 words in `forgetting_curves_100words.json`).
3. **7 Unsupervised methods (`outputs/v2_models/unsupervised_benchmark_v2.json`)**:
   - Extracted `1,901` deduplicated `TRAIN` 6D snapshots (`12: 500`, `36: 498`, `100: 403`, `end: 500`), identifying `989` TRAIN hard words (`46/100` catalog words).
   - **`K-Means` (`k = 3`)** passed all 4 stability gates (`min_share >= 5%`, `0` warnings, `seed_ARI = 0.9721`, `bootstrap_ARI = 0.7896`) with highest Silhouette (`0.2332` vs `0.1942` for `k = 4`; `k = 5, 6` failed stability gates).
   - Benchmarked alongside `GMM` (`BIC`-optimal at `k = 5`, Hungarian-aligned `k = 3` for live soft posteriors), `Agglomerative Ward` (`silhouette = 0.2215`, `ARI vs K-Means = 0.502`), `HDBSCAN` (`min_cluster_size=25`, `2` core clusters, `31.25%` noise, `0.2455` non-noise silhouette), `Spectral Clustering` (`0.1014` silhouette, `0.288` ARI), `PCA` (`PC1+PC2 = 66.92%` variance), and `Isolation Forest` (`5.0%` outlier calibration).
4. **Verification**: `7/7` tests passed in [`src/test_v2_models.py`](../../../../src/test_v2_models.py) (`Ran 7 tests in 0.464s ... OK`), and [`outputs/v2_models/training_audit_v2.json`](../../../../outputs/v2_models/training_audit_v2.json) confirmed all audit gates.
