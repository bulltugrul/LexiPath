# Train and audit production v2 HistGradientBoosting and 6D K-Means artifacts

Type: task
Status: open
Blocked by: 08

## Question

Waiting on [Lock v2 model artifact layout, Variant B API schema, and legacy SQLite migration](08-artifact-contract-and-migration.md).

Implement reusable production feature/profiling modules and train the frozen LexiPath v2 models strictly on `data/prepared/slam200/train_exercises.jsonl` (verifying guardrails on `DEV`; keeping `test_exercises.jsonl` strictly unopened):

- Reusable v2 temporal feature extractor (`src/`) shared identically between training/evaluation and `tutor_engine.py`,
- Reusable 6-dimensional `Behavioral Profile` + Empirical-Bayes shrinkage + `Profile Confidence` module (`src/`) matching Ticket 05 parity (`select_target`, `1 exercise = 1 Attempt`),
- Training and audit script producing `HistGradientBoosting` + `Reference Difficulty` lookup + `k=4` multi-snapshot `K-Means` artifacts (`seed_ARI >= 0.85`, `boot_ARI >= 0.70`, `DEV log_loss <= 0.4034`), plus deterministic unit tests covering causality, monotonicity, shrinkage, and artifact reload parity.
