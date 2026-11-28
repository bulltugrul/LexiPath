# Train and benchmark 7 supervised models and 7 unsupervised methods on slam_es_en_500

Type: task
Status: open
Blocked by: 09

## Question

Waiting on [Write formal requirements, acquire Duolingo SLAM es_en (500 learners), and build 100-word catalog](09-requirements-and-es-en-dataset.md).

Implement reusable production ML modules and run full 7-algorithm Supervised and 7-method Unsupervised benchmarks strictly on `slam_es_en_500` `TRAIN` and `DEV` (with `test_exercises.jsonl` untouched):

- Implement reusable `src/temporal_features.py` (DAS3H `{1h, 1d, 7d, all}` windows, 3-state prev-outcome × `log(1+Δt)`, `m=10` hierarchical OOF `Reference Difficulty`, native `pd.Categorical` format) and `src/profiles_v2.py` (6D `Behavioral Profile`, Empirical-Bayes shrinkage, `Profile Confidence`, 1-target/exercise `select_target` parity).
- Benchmark **7 supervised algorithms** (`LR12`, `DAS3H-LR`, `Extended HLR`, `DecisionTreeClassifier`, `RandomForestClassifier`, `MLPClassifier`, `HistGradientBoostingClassifier` with monotonic `Δt=-1`) on 5-fold learner `GroupKFold` (`strict30` cold-start) + temporal `DEV`, reporting class-imbalance-aware metrics (`Log-Loss`, `ROC-AUC`, `PR-AUC`, `Error Recall/F1`, `Balanced Accuracy`, `ECE-10`); serialize winning `HistGradientBoosting` + `Extended HLR` memory half-life explainer into `outputs/v2_models/supervised_v2.joblib`.
- Benchmark **7 unsupervised methods** (`K-Means`, `GMM`, `Agglomerative Ward`, `HDBSCAN`/`DBSCAN`, `Spectral Clustering`, `PCA`, `Isolation Forest`) on deduplicated `TRAIN` 6D snapshots (`[12, 36, 100*, end]`) with Silhouette, Davies-Bouldin, Calinski-Harabasz, seed/bootstrap ARI stability, and pairwise cross-method ARI matrix; serialize production `K-Means + GMM + PCA + Isolation Forest` bundle into `outputs/v2_models/unsupervised_v2.joblib` and provenance report `outputs/v2_models/training_audit_v2.json` (`test_opened: false`), plus unit tests.
