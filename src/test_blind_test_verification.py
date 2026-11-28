"""Verify Ticket 14 single-shot blind TEST provenance, frozen artifact immutability, and gates."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import unittest

from temporal_features import DEFAULT_DATASET_DIR, read_slam_exercises

ROOT = Path(__file__).resolve().parents[1]
BLIND_PATH = ROOT / 'outputs/v2_models/blind_test_verification_v2.json'
AUDIT_PATH = ROOT / 'outputs/v2_models/training_audit_v2.json'


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(65536), b''):
            h.update(chunk)
    return h.hexdigest()


class TestBlindTestVerificationV2(unittest.TestCase):
    def test_blind_test_remains_guarded_by_default(self):
        with self.assertRaises(PermissionError):
            next(read_slam_exercises('test', dataset_dir=DEFAULT_DATASET_DIR))

    def test_blind_verification_report_and_frozen_digests(self):
        self.assertTrue(BLIND_PATH.exists(), f'Missing {BLIND_PATH}')
        blind = json.loads(BLIND_PATH.read_text(encoding='utf-8'))
        audit = json.loads(AUDIT_PATH.read_text(encoding='utf-8'))

        self.assertTrue(blind['protocol']['single_shot'])
        self.assertTrue(blind['protocol']['no_retraining_after_test'])
        self.assertTrue(blind['protocol']['zero_overlap_verified'])
        self.assertEqual(len(blind['model_order']), 7)

        verdict = blind['verdict']
        self.assertTrue(verdict['frozen_v1_unchanged'])
        self.assertTrue(verdict['frozen_v2_unchanged'])
        self.assertTrue(verdict['hist_gbdt_beats_v1_lr12_log_loss'])
        self.assertTrue(verdict['hist_gbdt_vs_v1_lr12_ci95_positive'])
        self.assertTrue(verdict['hist_gbdt_beats_v1_lr12_roc_auc'])
        self.assertTrue(verdict['hist_gbdt_beats_v1_lr12_pr_auc_error'])

        # Cross-check SHA-256 digests on disk match both Ticket 11 training audit & Ticket 14 report
        self.assertEqual(
            blind['frozen_artifacts_sha256']['v2_supervised_joblib'],
            audit['v2_artifacts_sha256']['supervised_v2.joblib'],
        )
        self.assertEqual(
            _sha256(ROOT / 'outputs/v2_models/supervised_v2.joblib'),
            blind['frozen_artifacts_sha256']['v2_supervised_joblib'],
        )
        self.assertEqual(
            _sha256(ROOT / 'outputs/v2_models/unsupervised_v2.joblib'),
            blind['frozen_artifacts_sha256']['v2_unsupervised_joblib'],
        )

        # Verify 6D clusters remain non-degenerate across DEV_end and TEST_end
        for sp in ('train_end', 'dev_end', 'test_end'):
            summary = blind['unsupervised_split_audit']['split_summaries'][sp]
            self.assertEqual(sum(summary['group_counts'].values()), 500)
            self.assertTrue(all(cnt > 0 for cnt in summary['group_counts'].values()))
            self.assertGreater(summary['confidence_mean'], 0.70)


if __name__ == '__main__':
    unittest.main()
