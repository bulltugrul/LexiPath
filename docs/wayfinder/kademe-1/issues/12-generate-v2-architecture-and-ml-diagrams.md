# Generate high-resolution SVG and PNG architecture, requirements, and ML comparison diagrams

Type: task
Status: open
Blocked by: 10, 11

## Question

Waiting on [Build 100-word Spanish audio, illustrations, CV visual embeddings, and offline speech scoring](10-multimodal-assets-audio-vision.md) and [Train and benchmark 7 supervised models and 7 unsupervised methods on slam_es_en_500](11-train-7-supervised-and-7-unsupervised.md).

Generate publication-ready SVG and PNG diagrams in `outputs/v2_diagrams/` (used both in reports/presentations and inside the interactive `"How It Works"` web view):

1. System Architecture & Requirements Traceability Diagram (`FR/NFR/MLR` → `slam_es_en_500` → 7 Supervised + 7 Unsupervised + Whisper/MFCC-DTW + CV Embeddings → `Adaptive Policy` → English Variant B UI),
2. 7 Supervised Models Benchmark & 100-Word Forgetting Curves (`strict30` cold-start, `DEV`, imbalance metrics, monotonic decay curves),
3. 7 Unsupervised Methods 2D PCA Projection Comparison Grid (`K-Means`, `GMM`, `Agglomerative Ward`, `HDBSCAN`/`DBSCAN`, `Spectral`, `Isolation Forest`),
4. Ward Hierarchical Dendrogram + `K-Means` Silhouette/ARI + `GMM` BIC + `PCA` Explained Variance Selection Curves,
5. Cross-Algorithm Agreement (ARI) Heatmap + 100-Word CV Visual Embedding Similarity Map.
