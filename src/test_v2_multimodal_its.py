"""End-to-end tests for Ticket 13: Adaptive Policy, 4 modalities (incl. Whisper/DTW audio upload),
Introduction Cards, Accent/Typo coaching, Demo Time-Warp, Variant B UI payload, and /v2-diagrams routes.
"""
from __future__ import annotations

import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from adaptive_policy import (
    LISTEN,
    SPEAK,
    TEXT,
    VISUAL,
    compute_round_plan,
    compute_word_utility,
    evaluate_spanish_text_answer,
)
from app_server import create_app
from tutor_engine import ROOT


class TestAdaptivePolicyAndMultimodalITS(unittest.TestCase):
    def test_spanish_accent_and_levenshtein_typo_grading(self):
        word = {'target_word': 'ratón', 'article': 'el'}
        exact = evaluate_spanish_text_answer('ratón', word)
        self.assertEqual(exact['correct'], 1)
        self.assertEqual(exact['match_kind'], 'exact')

        accent = evaluate_spanish_text_answer('raton', word)
        self.assertEqual(accent['correct'], 1)
        self.assertEqual(accent['match_kind'], 'accent_hint')
        self.assertIn('accent', accent['hint'].lower())

        typo = evaluate_spanish_text_answer('ratoz', word)
        self.assertEqual(typo['correct'], 0)
        self.assertEqual(typo['match_kind'], 'close_typo')
        self.assertIn('1 letter', typo['hint'])

    def test_round_plan_confidence_blend_and_4_modalities(self):
        priors = {
            'text_accuracy': 0.80,
            'listen_accuracy': 0.78,
            'repeat_improvement': 0.08,
            'temporal_retention': 0.82,
            'hard_word_accuracy': 0.70,
            'session_stability': 0.75,
        }
        profile = {
            'confidence': 0.80,
            'shrunk': {
                'text_accuracy': 0.90,
                'listen_accuracy': 0.55,
                'repeat_improvement': 0.12,
                'temporal_retention': 0.65,
                'hard_word_accuracy': 0.55,
                'session_stability': 0.70,
            },
            'group': {'center_original': priors, 'title': 'Early Foundation', 'number': 1},
        }
        plan = compute_round_plan(profile, priors, has_visual_queue=True)
        self.assertEqual(len(plan['slots']), 6)
        self.assertEqual(plan['speak'], 1)
        self.assertEqual(plan['visual'], 1)
        self.assertGreaterEqual(plan['listen'], plan['text'])
        self.assertEqual(plan['slots'][0]['category'], 'review')
        self.assertIn('Provisional Group', plan['rationale'])

        # Utility checks
        u_new = compute_word_utility(0.70, 'new', None)
        u_rev_hard = compute_word_utility(0.65, 'review', 7.0, 2.0, in_visual_queue=True)
        self.assertAlmostEqual(u_new['learning_zone'], 1.0, places=5)
        self.assertGreater(u_rev_hard['total'], 0.85)

    def test_full_4_modality_flow_with_real_wav_speech_and_time_warp(self):
        with TemporaryDirectory(dir=ROOT / 'tmp') as folder:
            app = create_app(Path(folder) / 'multimodal_v2.sqlite3')
            engine = app.extensions['tutor_engine']
            client = app.test_client()

            # Check health, system, and diagrams endpoints
            health = client.get('/api/health').get_json()
            self.assertEqual(health['words'], 100)
            self.assertEqual(health['topics'], 6)
            self.assertEqual(set(health['modalities']), {TEXT, LISTEN, SPEAK, VISUAL})

            sys_info = client.get('/api/system').get_json()
            self.assertEqual(len(sys_info['diagrams']), 5)
            first_svg = sys_info['diagrams'][0]['svg_url']
            self.assertEqual(client.get(first_svg).status_code, 200)

            # Check main page removes /pilot link
            html = client.get('/').data.decode('utf-8')
            self.assertNotIn('href="/pilot"', html)

            # Create EN->ES learner & complete 12-question baseline
            resp = client.post('/api/learners', json={'name': 'Elena', 'topics': ['animals', 'food']}).get_json()
            lid = resp['learner']['id']
            for _ in range(12):
                q = resp['question']
                self.assertIsNone(q['prediction'])
                wid = app.extensions['tutor_store'].get(lid)['session']['pending']['word_id']
                target = engine.words[wid]['target_word']
                resp = client.post(
                    f'/api/learners/{lid}/answer',
                    json={'question_id': q['id'], 'answer': target},
                ).get_json()
                resp = client.post(f'/api/learners/{lid}/next').get_json()

            self.assertEqual(resp['stage'], 'summary')
            self.assertTrue(resp['diagnostic_complete'])
            self.assertEqual(len(resp['progress']['profile']['soft_groups']), 3)

            # Start Practice Round 1 -> test all 6 slots across all 4 modalities + Intro + Time-Warp
            resp = client.post(f'/api/learners/{lid}/round').get_json()
            seen_modalities = set()
            intro_seen = False

            for slot_idx in range(6):
                if resp['stage'] == 'intro':
                    intro_seen = True
                    intro = resp['intro_card']
                    self.assertTrue(intro['spanish'])
                    self.assertTrue(intro['english'])
                    resp = client.post(
                        f'/api/learners/{lid}/intro-done',
                        json={'question_id': intro['question_id']},
                    ).get_json()

                q = resp['question']
                self.assertEqual(resp['stage'], 'question')
                self.assertIsNotNone(q['prediction'])
                seen_modalities.add(q['mode'])

                if slot_idx == 0:
                    # Verify isolated Demo Time-Warp increases dt_days & reduces recall for unseen/review without touching attempts
                    n_before = len(app.extensions['tutor_store'].get(lid)['attempts'])
                    warped = client.post(f'/api/learners/{lid}/demo-time', json={'delta_days': 7.0}).get_json()
                    self.assertEqual(warped['learner']['demo_time_offset_days'], 7.0)
                    self.assertEqual(len(app.extensions['tutor_store'].get(lid)['attempts']), n_before)
                    if warped['question']['prediction']['dt_days'] is not None:
                        self.assertGreaterEqual(warped['question']['prediction']['dt_days'], 7.0)
                    resp = client.post(f'/api/learners/{lid}/demo-time', json={'reset': True}).get_json()
                    self.assertEqual(resp['learner']['demo_time_offset_days'], 0.0)
                    q = resp['question']

                wid = app.extensions['tutor_store'].get(lid)['session']['pending']['word_id']
                target = engine.words[wid]['target_word']

                if q['mode'] == VISUAL:
                    # Visual question has 4 CV distractor cards
                    self.assertEqual(len(q['visual_options']), 4)
                    raw_opts = app.extensions['tutor_store'].get(lid)['session']['pending']['visual_options']
                    match_opt = next(o for o in raw_opts if o['word_id'] == wid)
                    resp = client.post(
                        f'/api/learners/{lid}/answer',
                        json={'question_id': q['id'], 'answer': match_opt['option_key']},
                    ).get_json()
                    self.assertEqual(resp['feedback']['correct'], 1)
                elif q['mode'] == SPEAK:
                    # Upload the real Spanish reference .wav to offline SpeechScorer endpoint
                    wav_bytes = (ROOT / 'web/static/audio_es' / f'{wid}.wav').read_bytes()
                    resp = client.post(
                        f'/api/learners/{lid}/speak',
                        data={'question_id': q['id'], 'audio': (io.BytesIO(wav_bytes), f'{wid}.wav')},
                        content_type='multipart/form-data',
                    ).get_json()
                    self.assertIn('pronunciation', resp['feedback'])
                    self.assertGreater(resp['feedback']['pronunciation']['pronunciation_score'], 0.70)
                else:
                    resp = client.post(
                        f'/api/learners/{lid}/answer',
                        json={'question_id': q['id'], 'answer': target},
                    ).get_json()
                    self.assertEqual(resp['feedback']['correct'], 1)

                resp = client.post(f'/api/learners/{lid}/next').get_json()

            self.assertEqual(resp['stage'], 'summary')
            self.assertEqual(seen_modalities, {TEXT, LISTEN, SPEAK, VISUAL})
            self.assertTrue(intro_seen, 'Expected at least one new-word Introduction Card in Practice Round 1')


if __name__ == '__main__':
    unittest.main()
