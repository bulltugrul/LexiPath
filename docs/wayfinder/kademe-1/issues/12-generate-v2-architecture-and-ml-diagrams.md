# Generate high-resolution SVG and PNG architecture, requirements, and ML comparison diagrams

Type: task
Status: resolved
Blocked by: 10, 11

## Question

Waiting on [Build 100-word Spanish audio, illustrations, CV visual embeddings, and offline speech scoring](10-multimodal-assets-audio-vision.md) and [Train and benchmark 7 supervised models and 7 unsupervised methods on slam_es_en_500](11-train-7-supervised-and-7-unsupervised.md).

Generate publication-ready SVG and PNG diagrams in `outputs/v2_diagrams/` (used both in reports/presentations and inside the interactive `"How It Works"` web view):

1. System Architecture & Requirements Traceability Diagram (`FR/NFR/MLR` → `slam_es_en_500` → 7 Supervised + 7 Unsupervised + Whisper/MFCC-DTW + CV Embeddings → `Adaptive Policy` → English Variant B UI),
2. 7 Supervised Models Benchmark & 100-Word Forgetting Curves (`strict30` cold-start, `DEV`, imbalance metrics, monotonic decay curves),
3. 7 Unsupervised Methods 2D PCA Projection Comparison Grid (`K-Means`, `GMM`, `Agglomerative Ward`, `HDBSCAN`/`DBSCAN`, `Spectral`, `Isolation Forest`),
4. Ward Hierarchical Dendrogram + `K-Means` Silhouette/ARI + `GMM` BIC + `PCA` Explained Variance Selection Curves,
5. Cross-Algorithm Agreement (ARI) Heatmap + 100-Word CV Visual Embedding Similarity Map.

## Answer

Completed on `2026-11-28` via [`src/render_v2_diagrams.py`](../../../../src/render_v2_diagrams.py) strictly from verified Ticket 10–11 v2 artifacts (`test_opened: false`, `frozen_v1_unchanged: true`):

- Generated `5` high-resolution `.svg` + `220`-DPI `.png` pairs plus [`outputs/v2_diagrams/diagrams_manifest.json`](../../../../outputs/v2_diagrams/diagrams_manifest.json):
  1. `01_system_architecture_and_requirements.{svg,png}` (`31,850 B` SVG / `705,758 B` PNG) — `FR/NFR/MLR` → `slam_es_en_500` → Multimodal extractors → 7×7 ML engine → `Adaptive Policy` → Variant B English UI & SQLite.
  2. `02_supervised_7_benchmark_and_forgetting.{svg,png}` (`84,411 B` SVG / `526,614 B` PNG) — `strict30` vs `DEV` Log-Loss, imbalance-aware `DEV` metrics (`ROC-AUC`, `PR-AUC Error`, `Error F1`, `Balanced Acc`), `ECE-10` vs latency (`50 ms` `NFR-02` limit), and `0 -> 14d` monotonic forgetting curves.
  3. `03_unsupervised_7_methods_pca_grid.{svg,png}` (`1,960,687 B` SVG / `1,873,007 B` PNG) — 2×3 2D PCA comparison across `1,901` snapshots (`K-Means k=3`, `GMM`, `Ward`, `HDBSCAN`, `Spectral`, `Isolation Forest` + `PCA` 6D loadings biplot).
  4. `04_ward_dendrogram_and_selection_curves.{svg,png}` (`76,681 B` SVG / `510,649 B` PNG) — Agglomerative Ward dendrogram (`lastp=30`), `K-Means` `Silhouette`/`ARI` selection gates, `GMM` `BIC`/`AIC`, and `PCA` scree/cumulative variance (`66.9%` at 2D).
  5. `05_ari_heatmap_and_visual_similarity_map.{svg,png}` (`65,086 B` SVG / `365,898 B` PNG) — `5×5` pairwise `ARI` heatmap and `100`-word `359-D` CV visual similarity PCA map colored by `6` topics with Cosine k-NN distractor edges.
- Visually inspected all 5 `.png` renders and verified [`src/test_v2_diagrams.py`](../../../../src/test_v2_diagrams.py) (`Ran 1 test in 0.029s ... OK`).
