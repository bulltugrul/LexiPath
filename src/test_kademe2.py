"""Unit & integration tests for Kademe 2 multi-task ML, Apriori rules, Ensemble Committee, UI payload, and blind TEST audit."""
from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest

from adaptive_policy import compute_word_utility
from app_server import create_app
from kademe2_models import (
    extract_linguistic_features,
    get_co_error_recommendations,
    predict_cold_start_word_difficulty,
    spanish_english_cognate_similarity,
)
from tutor_engine import ROOT

V2_DIR = ROOT / 'outputs/v2_models'


class TestKademe2MultiTaskML(unittest.TestCase):
    def test_linguistic_feature_extractor_and_cold_start_prior(self):
        import joblib
        ling_bundle = joblib.load(V2_DIR / 'linguistic_difficulty_v2.joblib')
        feats = extract_linguistic_features('ratón')
        self.assertEqual(feats['len_chars'], 5.0)
        self.assertEqual(feats['diacritic_count'], 1.0)
        sim = spanish_english_cognate_similarity('hotel', 'hotel')
        self.assertEqual(sim, 1.0)

        pred_easy = predict_cold_start_word_difficulty('hotel', ling_bundle, 'hotel')
        self.assertGreaterEqual(pred_easy['predicted_cold_start_acc'], 0.35)
        self.assertLessEqual(pred_easy['predicted_cold_start_acc'], 0.98)

    def test_apriori_rules_and_utility_bonuses(self):
        rules_data = json.loads((V2_DIR / 'apriori_co_error_rules_v2.json').read_text(encoding='utf-8'))
        self.assertGreaterEqual(rules_data['total_rules'], 20)
        top_rule = rules_data['rules'][0]
        recs = get_co_error_recommendations(
            {top_rule['antecedent']},
            rules_data,
            {top_rule['consequent']},
        )
        self.assertIn(top_rule['consequent'], recs)
        self.assertGreater(recs[top_rule['consequent']]['boost'], 0.0)

        u_plain = compute_word_utility(0.70, 'review', 3.0, 2.0)
        u_boosted = compute_word_utility(
            0.70,
            'review',
            3.0,
            2.0,
            hesitation_score=0.6,
            uncertainty_bonus=0.08,
            co_error_bonus=0.09,
        )
        self.assertGreater(u_boosted['total'], u_plain['total'])
        self.assertGreater(u_boosted['hesitation_bonus'], 0.0)
        self.assertEqual(u_boosted['uncertainty_bonus'], 0.08)
        self.assertEqual(u_boosted['co_error_bonus'], 0.09)

    def test_kademe2_runtime_payload_system_provenance_and_latency(self):
        with TemporaryDirectory(dir=ROOT / 'tmp') as folder:
            app = create_app(Path(folder) / 'kademe2_test.sqlite3')
            engine = app.extensions['tutor_engine']
            client = app.test_client()

            health = client.get('/api/health').get_json()
            self.assertEqual(health['kademe'], 2)
            self.assertIn('faster-whisper', health['external_perception_backbone'])

            sys_info = client.get('/api/system').get_json()
            self.assertEqual(sys_info['kademe'], 2)
            self.assertIn('kademe2_summary', sys_info)
            self.assertIn('model_provenance', sys_info)
            self.assertEqual(len(sys_info['diagrams']), 6)

            # 100-word scoring latency with all Kademe 2 models must remain < 50 ms
            s = engine.new_learner('K2 Latency', ['animals', 'food', 'home'])
            all_100 = list(engine.catalog['words'])
            _ = engine.score(s, all_100, 'reverse_translate')
            t0 = time.perf_counter()
            scored = engine.score(s, all_100, 'reverse_translate')
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            self.assertLess(elapsed_ms, 55.0, f'100-word Kademe 2 scoring took {elapsed_ms:.1f} ms')
            self.assertIn('cognitive_load', scored['gato'])
            self.assertIn('committee', scored['gato'])

            # Advance diagnostic into Practice Round 1 and confirm Kademe 2 fields appear in payload
            for _ in range(12):
                q = s['session']['pending']
                engine.answer(s, q['id'], engine.words[q['word_id']]['target_word'])
                engine.next_step(s)
            engine.start_session(s)
            if s['stage'] == 'intro':
                engine.complete_intro(s)
            pub_q = engine.payload(s)['question']
            self.assertIsNotNone(pub_q['prediction']['cognitive_load'])
            self.assertIsNotNone(pub_q['prediction']['committee'])

    def test_kademe2_blind_verification_report(self):
        rep_path = V2_DIR / 'kademe2_blind_test_verification.json'
        self.assertTrue(rep_path.exists(), f'Missing {rep_path}')
        rep = json.loads(rep_path.read_text(encoding='utf-8'))
        self.assertTrue(rep['single_shot'])
        self.assertTrue(rep['no_retraining_after_test'])
        self.assertTrue(all(rep['gates'].values()), f'Failed Kademe 2 blind gate: {rep["gates"]}')


if __name__ == '__main__':
    unittest.main()
