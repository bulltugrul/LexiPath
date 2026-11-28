# LexiPath Kademe 2 Report — Multi-Task ML, Apriori Data Mining & Model Provenance (`kademe-2`)

**Branch**: `kademe-2` (branched cleanly from verified Kademe 1 checkpoint `058e5c1`)  
**Goal**: Expand the supervised and data-mining core beyond single-task binary accuracy (`LR12`/`HistGBDT`) into multiple live, mutually distinct predictive and pattern-mining tasks running end-to-end inside the `EN -> ES` ITS, while transparently distinguishing models trained from scratch on `slam_es_en_500` from the external pre-trained ASR perception backbone (`faster-whisper`).

---

## 1. Model Provenance Clarification (Course Integrity)

| Category | Active Component | Provenance |
| :--- | :--- | :--- |
| **Trained From Scratch (`slam_es_en_500` Supervised)** | `HistGradientBoostingClassifier` (`dt=-1`), `Extended HLR`, `MLP`, `RandomForest` (4-model committee) | Trained strictly on `273,308` real Duolingo SLAM `TRAIN` targets |
| **Trained From Scratch (`slam_es_en_500` Supervised Regressors)** | `HistGradientBoostingRegressor` (Cognitive Load RT), `ElasticNet` (Linguistic Word Difficulty) | Trained strictly on `93,458` real Duolingo response times & `785` word accuracies |
| **Mined / Fit From Scratch (`slam_es_en_500` + Local Visuals)** | `K-Means (k=3)`, `GMM`, `PCA`, `Isolation Forest`, `Apriori Co-Error Rules`, `359-D CV k-NN`, `MFCC-DTW` | Extracted/fit purely from local `TRAIN` trajectories and `100` local assets |
| **External Pre-trained Perception Backbone** | `faster-whisper tiny` (`language="es"`) | External zero-shot Spanish speech-to-text perception engine combined with our `MFCC-DTW` scorer |

---

## 2. Kademe 2 Multi-Task ML & Data Mining Results (`DEV` + Single-Shot Blind `TEST`)

### A. Cognitive Load / Expected Response-Time Regression (`MLR-09`)
Predicts causal pre-answer `log(1 + elapsed_seconds)` across valid response times (`0 < rt <= 300s`):
- **`DEV` (`13,642` exercises)**: Winner **`hist_gbdt_reg`** (`RMSE_log = 0.6095`, `MAE = 7.49s`, **`Spearman ρ = 0.4114`**) vs `Ridge` (`ρ = 0.2228`), `DecisionTreeRegressor` (`ρ = 0.2869`), `RandomForestRegressor` (`ρ = 0.3672`).
- **Blind `TEST` (`13,681` exercises)**: `RMSE_log = 0.6359`, `MAE = 8.01s`, **`Spearman ρ = 0.3677`**.
- **Runtime UX**: Surfaces `Est. Think Time: ~X.Xs (low/moderate/high)` badge on the Question Card and adds `+0.10 * hesitation_score` to Review urgency.

### B. Cold-Start Linguistic Word Difficulty Regression (`MLR-10`)
Trained across `785` `slam_es_en_500` `TRAIN` words (`wc >= 15`) using `9` intrinsic Spanish orthographic/phonotactic features:
- **5-Fold Word CV**: Winner **`elastic_net`** (`MAE = 0.0892`, `RMSE = 0.1182`, **`Spearman ρ = 0.3645`**).
- **Runtime UX**: Provides grounded difficulty priors for brand-new unseen Spanish words lacking historical Duolingo observations (`+ Ref / Ling Prior` trace).

### C. Apriori Co-Error Association Rule Mining (`MLR-11`)
Mined over `500` real `TRAIN` learner mistake baskets across the `100` Spanish catalog words (`min_count = 15`, `min_confidence = 0.30`, `min_lift = 1.35`):
- **Discovered Rules**: **`566` directional strong rules** (top rules: `conejo -> perro` `Lift = 3.67x, Conf = 42.6%`; `pollo -> arroz` `Lift = 3.34x, Conf = 66.1%`).
- **Blind `TEST` Generalization**: Targets triggered by a learner's prior `TRAIN/DEV` mistakes suffered **`20.06%`** blind `TEST` error rate vs `16.88%` on untriggered targets (**`1.189×` empirical risk ratio**).
- **Runtime UX**: Proactively boosts co-error candidates (`min(0.12, 0.03 * lift)`) and displays explicit `Apriori Co-Error Link` banners.

### D. Live 4-Model Ensemble Committee & Epistemic Uncertainty (`MLR-12`)
Runs **all 4 diverse trained supervised families** (`HistGBDT`, `MLP`, `RandomForest`, `Extended HLR`) together in real time (`24.7 ms` median / `27.1 ms` p95 per `100` words, safely `< 50 ms` `NFR-02`):
- **Blind `TEST` Calibration (`43,130` targets)**: Error rate climbs strictly with model disagreement `epistemic_std` (`Q1 = 6.85%` -> `Q2 = 11.45%` -> `Q3 = 17.61%` -> `Q4 = 24.24%` -> **`Q5 = 38.31%`**, `Spearman ρ = 0.2772`), driving active epistemic probing (`uncertainty_bonus = min(0.15, 1.5 * std)`).

---

## 3. Verification & Isolation Summary
- Re-rendered `01_system_architecture_and_requirements.{svg,png}` and added **`06_kademe2_multitask_ml_and_apriori.{svg,png}`**.
- All frozen v1, Kademe 1, and Kademe 2 `.joblib` SHA-256 checksums verified unchanged across single-shot blind `TEST` (`frozen_unchanged: true`, `no_retraining_after_test: true`).
- `src/pilot.py` and all `29` legacy Pilot tests untouched and passing alongside new Kademe 2 tests (`test_kademe2.py`, `node --check web/static/app.js`).
