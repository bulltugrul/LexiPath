# Write formal requirements, acquire Duolingo SLAM es_en (500 learners), and build 100-word catalog

Type: task
Status: open
Blocked by: 08

## Question

Waiting on [Lock v2 model artifact layout, Variant B API schema, and legacy SQLite migration](08-artifact-contract-and-migration.md).

Establish explicit formal system requirements and the zero-contradiction English-to-Spanish (`EN -> ES`) dataset & 100-word catalog foundation:

- Author `docs/requirements_v2.md` defining numbered Functional Requirements (`FR-01`..`FR-12`), Non-Functional Requirements (`NFR-01`..`NFR-06`), Data & ML Requirements (`MLR-01`..`MLR-08`), and an initial Requirements Traceability Matrix (`RTM`) linking every requirement to models, code modules, UI elements, and automated tests.
- Acquire the official Harvard Dataverse Duolingo SLAM Spanish-for-English-speakers archive (`data_es_en.tar.gz`, DOI `10.7910/DVN/8SWHNO`) into `data/raw/slam/` and verify integrity (`download_verification_es_en.json`).
- Build a leak-free, learner-preserving 500-learner prepared dataset `data/prepared/slam_es_en_500/` (`train_exercises.jsonl`, `dev_exercises.jsonl`, `test_exercises.jsonl`), keeping `test_exercises.jsonl` strictly unopened after creation.
- Curate `data/v2/catalog_es_en_100.json` containing `100` everyday concrete Spanish `Target Word`s grouped across `6` `Topic`s, verifying `100/100` real occurrence coverage in `slam_es_en_500/train_exercises.jsonl`.
