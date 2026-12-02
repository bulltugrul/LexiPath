"""Train and evaluate the onboarding interest classifier (supervised, multi-label).

Usage:  python src/train_interest_model.py

Writes:
  outputs/v2_models/interest_model_v2.joblib  (TF-IDF + One-vs-Rest Logistic Regression)
  outputs/v2_models/interest_model_v2.json    (5-fold CV metrics vs a catalog-keyword baseline)
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

import joblib
import numpy as np
from sklearn.metrics import f1_score, hamming_loss, precision_score, recall_score
from sklearn.model_selection import KFold

from interest_model import (
    DATASET_PATH,
    DETECT_THRESHOLD,
    INTEREST_MODEL_VERSION,
    MODEL_PATH,
    REPORT_PATH,
    HOLDOUT_PATH,
    build_pipeline,
    build_topic_lexicon,
    catalog_keywords,
    keyword_baseline_predict,
    load_dataset,
)

SEED = 42
N_FOLDS = 5
C_GRID = [1.0, 2.0, 4.0, 8.0]


def scores(y_true: np.ndarray, y_pred: np.ndarray, topics: list[str]) -> dict:
    return {
        'micro_f1': round(float(f1_score(y_true, y_pred, average='micro', zero_division=0)), 4),
        'macro_f1': round(float(f1_score(y_true, y_pred, average='macro', zero_division=0)), 4),
        'micro_precision': round(float(precision_score(y_true, y_pred, average='micro', zero_division=0)), 4),
        'micro_recall': round(float(recall_score(y_true, y_pred, average='micro', zero_division=0)), 4),
        'subset_accuracy': round(float(np.mean(np.all(y_true == y_pred, axis=1))), 4),
        'hamming_loss': round(float(hamming_loss(y_true, y_pred)), 4),
        'per_topic_f1': {
            t: round(float(f1_score(y_true[:, j], y_pred[:, j], zero_division=0)), 4)
            for j, t in enumerate(topics)
        },
    }


def cv_predict(texts: list[str], y: np.ndarray, c: float, lexicon_weight: float = 1.0) -> np.ndarray:
    """Out-of-fold probabilities for every utterance."""
    proba = np.zeros(y.shape, dtype=float)
    arr = np.array(texts, dtype=object)
    lexicon = build_topic_lexicon()
    for train_idx, test_idx in KFold(N_FOLDS, shuffle=True, random_state=SEED).split(arr):
        model = build_pipeline(c, lexicon_weight, lexicon).fit(list(arr[train_idx]), y[train_idx])
        proba[test_idx] = model.predict_proba(list(arr[test_idx]))
    return proba


def main() -> None:
    texts, topics, y = load_dataset()

    grid = {}
    for c in C_GRID:
        oof = cv_predict(texts, y, c)
        grid[c] = {'proba': oof, 'micro_f1': f1_score(y, (oof >= DETECT_THRESHOLD).astype(int), average='micro')}
    best_c = max(grid, key=lambda c: grid[c]['micro_f1'])
    oof = grid[best_c]['proba']
    model_scores = scores(y, (oof >= DETECT_THRESHOLD).astype(int), topics)

    # Ablation: same model without the lexicon block (pure TF-IDF), best C chosen the same way.
    ablation = {}
    for c in C_GRID:
        p = cv_predict(texts, y, c, lexicon_weight=0.0)
        ablation[c] = scores(y, (p >= DETECT_THRESHOLD).astype(int), topics)
    abl_c = max(ablation, key=lambda c: ablation[c]['micro_f1'])

    baseline_pred = keyword_baseline_predict(texts, topics, catalog_keywords())
    baseline_scores = scores(y, baseline_pred, topics)

    final = build_pipeline(best_c).fit(texts, y)

    # Held-out set written after the design was fixed; evaluated once with the final model.
    h_texts, h_topics, h_y = load_dataset(HOLDOUT_PATH)
    assert h_topics == topics
    holdout_scores = scores(h_y, (final.predict_proba(h_texts) >= DETECT_THRESHOLD).astype(int), topics)
    holdout_baseline = scores(h_y, keyword_baseline_predict(h_texts, topics, catalog_keywords()), topics)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {'pipeline': final, 'topics': topics, 'threshold': DETECT_THRESHOLD, 'version': INTEREST_MODEL_VERSION, 'C': best_c},
        MODEL_PATH,
        compress=3,
    )

    report = {
        'task': 'Supervised multi-label interest classification of onboarding chat utterances (text or Whisper transcript)',
        'model_version': INTEREST_MODEL_VERSION,
        'created_utc': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
        'dataset': {
            'path': str(DATASET_PATH.relative_to(DATASET_PATH.parents[2])).replace('\\', '/'),
            'n_utterances': len(texts),
            'label_counts': {t: int(y[:, j].sum()) for j, t in enumerate(topics)},
            'no_topic_utterances': int((y.sum(axis=1) == 0).sum()),
            'multi_topic_utterances': int((y.sum(axis=1) > 1).sum()),
            'provenance': 'Hand-written by the project team (AI-assisted); not collected from real learners.',
        },
        'input_attributes': ['text (free English sentence)'],
        'features': 'TF-IDF word 1-2 grams + TF-IDF char_wb 2-5 grams + 6 topic-lexicon counts (FeatureUnion)',
        'lexicon_note': 'Lexicon = catalog English glosses + a short hand-written topic word list in interest_model.TOPIC_LEXICON_EXTRA; part of it was written after looking at CV errors, so the CV score is optimistic. The holdout score is the fairer estimate.',
        'model': 'OneVsRestClassifier(LogisticRegression(class_weight=balanced))',
        'output_structure': {'probabilities': {t: 'float [0,1]' for t in topics}, 'detected': 'list[topic_id] with p >= threshold'},
        'threshold': DETECT_THRESHOLD,
        'cv': {'scheme': f'{N_FOLDS}-fold shuffled KFold, seed {SEED}', 'C_grid_micro_f1': {str(c): round(float(v['micro_f1']), 4) for c, v in grid.items()}, 'selected_C': best_c},
        'model_oof_scores': model_scores,
        'ablation_no_lexicon': {'selected_C': abl_c, 'scores': ablation[abl_c]},
        'keyword_baseline_scores': baseline_scores,
        'holdout': {
            'path': str(HOLDOUT_PATH.relative_to(HOLDOUT_PATH.parents[2])).replace('\\', '/'),
            'n_utterances': len(h_texts),
            'model_scores': holdout_scores,
            'keyword_baseline_scores': holdout_baseline,
        },
        'baseline_description': 'Predict a topic when the utterance contains an English gloss of one of its catalog words (no ML).',
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    summary = {
        'selected_C': best_c,
        'cv_micro_f1': model_scores['micro_f1'],
        'cv_no_lexicon_micro_f1': ablation[abl_c]['micro_f1'],
        'cv_keyword_baseline_micro_f1': baseline_scores['micro_f1'],
        'holdout_micro_f1': holdout_scores['micro_f1'],
        'holdout_macro_f1': holdout_scores['macro_f1'],
        'holdout_keyword_baseline_micro_f1': holdout_baseline['micro_f1'],
    }
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
