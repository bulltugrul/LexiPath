# Write formal requirements, acquire Duolingo SLAM es_en (500 learners), and build 100-word catalog

Type: task
Status: resolved
Blocked by: 08

## Question

Waiting on [Lock v2 model artifact layout, Variant B API schema, and legacy SQLite migration](08-artifact-contract-and-migration.md).

Establish explicit formal system requirements and the zero-contradiction English-to-Spanish (`EN -> ES`) dataset & 100-word catalog foundation:

- Author `docs/requirements_v2.md` defining numbered Functional Requirements (`FR-01`..`FR-12`), Non-Functional Requirements (`NFR-01`..`NFR-06`), Data & ML Requirements (`MLR-01`..`MLR-08`), and an initial Requirements Traceability Matrix (`RTM`) linking every requirement to models, code modules, UI elements, and automated tests.
- Acquire the official Harvard Dataverse Duolingo SLAM Spanish-for-English-speakers archive (`data_es_en.tar.gz`, DOI `10.7910/DVN/8SWHNO`) into `data/raw/slam/` and verify integrity (`download_verification_es_en.json`).
- Build a leak-free, learner-preserving 500-learner prepared dataset `data/prepared/slam_es_en_500/` (`train_exercises.jsonl`, `dev_exercises.jsonl`, `test_exercises.jsonl`), keeping `test_exercises.jsonl` strictly unopened after creation.
- Curate `data/v2/catalog_es_en_100.json` containing `100` everyday concrete Spanish `Target Word`s grouped across `6` `Topic`s, verifying `100/100` real occurrence coverage in `slam_es_en_500/train_exercises.jsonl`.

## Answer

Completed on `2026-11-28`:

1. **Formal Requirements & Traceability (`docs/requirements_v2.md`)**: Authored `12` Functional (`FR-01`..`FR-12`), `6` Non-Functional (`NFR-01`..`NFR-06`), and `8` Data & ML (`MLR-01`..`MLR-08`) requirements plus full Requirements Traceability Matrix (`RTM`) covering 7 supervised algorithms, 7 unsupervised methods, speech/vision ML pipelines, 5 diagrams, and blind `TEST` governance.
2. **Official `data_es_en.tar.gz` Acquired & Verified ([`src/download_slam_es_en.py`](../../../../src/download_slam_es_en.py))**:
   - Downloaded byte-for-byte archive (`35,067,817` bytes) matched against official Harvard Dataverse `DOI: 10.7910/DVN/8SWHNO` metadata (`file_id = 3357630`, **`md5 = 3c0bc0019ef772050482c570e0626447`**, `md5MatchesOfficial: true`, saved in [`download_verification_es_en.json`](../../../../data/raw/slam/download_verification_es_en.json)).
3. **500-Learner Prepared Dataset `slam_es_en_500` ([`src/prepare_slam_es_en_500.py`](../../../../src/prepare_slam_es_en_500.py))**:
   - Deterministic `SEED = 42` sampling of `500` out of `2,643` official `TRAIN` learners (`0` chronology violations, `0` exercise ID overlap across splits, `test` accuracy/errors withheld in [`preparation_report.json`](../../../../data/prepared/slam_es_en_500/preparation_report.json)):
   - **`TRAIN`**: `500` learners, `97,542` exercises (`35,757 reverse_translate`, `61,785 listen`), `273,308` targets (`81.43%` positive rate, `50,759` errors).
   - **`DEV`**: `499` learners, `13,791` exercises (`5,385 reverse_translate`, `8,406 listen`), `42,711` targets (`80.19%` positive rate, `8,459` errors).
   - **`TEST`**: `498` learners, `13,806` exercises (`5,496 reverse_translate`, `8,310 listen`), `43,130` targets (`labels_verified: true`, performance sealed until Ticket 14).
4. **100-Word, 6-Topic `EN -> ES` Catalog ([`src/build_catalog_es_en_100.py`](../../../../src/build_catalog_es_en_100.py), [`catalog_es_en_100.json`](../../../../data/v2/catalog_es_en_100.json))**:
   - `100` unique Spanish target words across `6` topics (`animals`: `18`, `food`: `18`, `home`: `16`, `clothing`: `16`, `people`: `16`, `travel_objects`: `16`).
   - `100/100` verified present in `slam_es_en_500` `TRAIN` (`min = 16`, `median = 231`, `max = 2,175`, with both `reverse_translate >= 5` and `listen >= 3` for every word).
