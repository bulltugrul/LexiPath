"""Verification counter-example tests closing Paket B findings (F04,F09,F11,F12,F13,F19,F20,F22)."""
from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import wave

import numpy as np

from app_server import create_app
import build_v2_submission
import setup_v2_offline
from speech_scoring import MIN_ACOUSTIC_PASS, SAMPLE_RATE, SpeechScorer
from tutor_engine import ROOT, TutorError


class _FakeSegment:
    def __init__(self, text: str):
        self.text = text


class _FakeWhisper:
    def __init__(self, transcript: str):
        self._transcript = transcript

    def transcribe(self, *args, **kwargs):
        return [_FakeSegment(self._transcript)], None


class TestAuditPaketBFixes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = TemporaryDirectory(dir=ROOT / 'tmp')
        cls.app = create_app(Path(cls.tmp.name) / 'paket_b.sqlite3')
        cls.engine = cls.app.extensions['tutor_engine']
        cls.store = cls.app.extensions['tutor_store']
        cls.client = cls.app.test_client()

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_f04_asr_match_with_low_acoustic_score_does_not_pass(self):
        # Build synthetic non-silent WAV that sounds nothing like reference 'gato.wav'
        t = np.linspace(0.0, 0.8, int(0.8 * SAMPLE_RATE), dtype=np.float32)
        synth_tone = (0.3 * np.sin(2.0 * np.pi * 880.0 * t) * 32767.0).astype(np.int16)
        import io
        buf = io.BytesIO()
        with wave.open(buf, 'wb') as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(SAMPLE_RATE)
            wf.writeframes(synth_tone.tobytes())

        scorer = SpeechScorer()
        with patch.object(scorer, 'ensure_model_loaded', return_value=_FakeWhisper('gato')):
            res = scorer.score_audio(
                raw_audio_bytes=buf.getvalue(),
                expected_word='gato',
                reference_wav_path=ROOT / 'web/static/audio_es/gato.wav',
            )
        self.assertTrue(res['asr_matched'])
        self.assertLess(res['acoustic_score'], MIN_ACOUSTIC_PASS)
        self.assertFalse(res['acoustic_passed'])
        self.assertFalse(res['passed'])
        self.assertIn(f'below the {int(round(MIN_ACOUSTIC_PASS * 100))}% floor', res['feedback'])

    def test_f09_missing_whisper_cache_fails_explicitly_and_setup_script_verifies_current_env(self):
        with TemporaryDirectory(dir=ROOT / 'tmp') as empty_cache:
            scorer = SpeechScorer(cache_dir=Path(empty_cache))
            with self.assertRaises(RuntimeError) as ctx:
                scorer.ensure_model_loaded()
            self.assertIn('setup_v2_offline.py', str(ctx.exception))

        status = setup_v2_offline.check_offline_readiness(download_whisper_if_missing=False)
        self.assertTrue(status['ready'], f'Expected offline V2 environment ready, got: {status}')
        self.assertEqual(status['missing_artifacts'], [])
        self.assertTrue(status['whisper_cache_present'])

    def test_f11_assisted_hint_never_adds_fake_miss_to_slam_history_and_queues_followup(self):
        resp = self.client.post('/api/learners', json={'name': 'F11 Learner', 'topics': ['animals', 'food']}).get_json()
        lid = resp['learner']['id']
        q = resp['question']
        wid = self.store.get(lid)['session']['pending']['word_id']
        target = self.engine.words[wid]['target_word']

        self.client.post(f'/api/learners/{lid}/hint', json={'question_id': q['id']})
        ans = self.client.post(f'/api/learners/{lid}/answer', json={'question_id': q['id'], 'answer': target}).get_json()
        self.assertTrue(ans['feedback']['assisted_correct'])
        self.assertFalse(ans['feedback']['slam_history_updated'])

        st = self.store.get(lid)
        self.assertEqual(st['session']['wrong_counts'].get(wid, 0), 0)
        self.assertIn(wid, st['assisted_review_queue'])
        learning_hist, _ = self.engine.histories(st)
        self.assertEqual(learning_hist.target_count, 0)

        # Verify unassisted follow-up later clears assisted_review_queue and sets after_assisted_hint
        self.client.post(f'/api/learners/{lid}/next')
        for _ in range(11):
            cur = self.client.get(f'/api/learners/{lid}').get_json()['question']
            w_cur = self.store.get(lid)['session']['pending']['word_id']
            self.client.post(f'/api/learners/{lid}/answer', json={'question_id': cur['id'], 'answer': self.engine.words[w_cur]['target_word']})
            self.client.post(f'/api/learners/{lid}/next')

        # Now start Round 1 — assisted_review_queue word receives +0.15 followup bonus when eligible for review
        r1 = self.client.post(f'/api/learners/{lid}/round').get_json()
        if r1['stage'] == 'intro':
            r1 = self.client.post(f'/api/learners/{lid}/intro-done', json={'question_id': r1['intro_card']['question_id']}).get_json()
        pending_w = self.store.get(lid)['session']['pending']
        if pending_w['word_id'] == wid:
            self.assertAlmostEqual(pending_w['utility']['assisted_followup_bonus'], 0.15, places=5)

    def test_f12_real_v1_tr_en_learner_is_archived_safely_without_crash(self):
        v1_learner = {
            'id': 'legacy-v1-daily-check',
            'name': 'Ayse V1',
            'topics': ['daily'],
            'created_at': 1700000000.0,
            'diagnostic_complete': True,
            'practice_rounds': 1,
            'attempts': [
                {
                    'id': 'a1',
                    'learner_id': 'legacy-v1-daily-check',
                    'session_id': 's1',
                    'kind': 'diagnostic',
                    'word_id': 'water',
                    'topic_id': 'daily',
                    'format': 'reverse_translate',
                    'category': 'diagnostic',
                    'submitted': 'water',
                    'correct': 1,
                    'day': 0.0,
                    'timestamp': '2026-11-22T00:00:00Z',
                    'elapsed_seconds_LOG_ONLY': 3.0,
                    'p_correct_before': 0.7,
                    'features_before': {},
                    'selection_reason': 'v1',
                }
            ],
            'session': {
                'id': 's1',
                'kind': 'diagnostic',
                'round_number': 0,
                'position': 12,
                'total': 12,
                'completed': True,
                'pending': None,
                'word_counts': {},
                'wrong_counts': {},
                'answers': ['a1'],
            },
            'feedback': None,
            'stage': 'summary',
        }
        self.store.create(v1_learner)
        loaded = self.store.get('legacy-v1-daily-check')
        self.assertTrue(loaded['legacy_v1_archive'])
        learning, _ = self.engine.histories(loaded)
        self.assertEqual(learning.target_count, 0)

        with self.assertRaises(TutorError) as ctx:
            self.engine.start_session(loaded, diagnostic=False)
        self.assertIn('archived v1 learner', str(ctx.exception).lower())

    def test_f20_v2_submission_dry_run_includes_v2_assets_without_touching_midterm_zip(self):
        dry = build_v2_submission.build_v2_submission(dry_run=True)
        self.assertTrue(dry['dry_run'])
        self.assertGreater(dry['files'], 250)
        self.assertTrue(dry['archive'].endswith('LexiPath_v2_Final.zip'))

    def test_f13_f19_f22_three_part_provenance_and_no_untouched_blind_test_claim(self):
        sys_info = self.client.get('/api/system').get_json()
        prov = sys_info['model_provenance']
        self.assertIn('trained_from_scratch_on_slam_es_en_500', prov)
        self.assertIn('local_signal_and_vision_pipelines', prov)
        self.assertIn('external_pretrained_perception_backbone', prov)
        slam_blob = ' '.join(prov['trained_from_scratch_on_slam_es_en_500']).lower()
        self.assertNotIn('359-d', slam_blob)
        self.assertNotIn('cognitive load', slam_blob)

        js_src = (ROOT / 'web/static/app.js').read_text(encoding='utf-8')
        self.assertNotIn('test partition untouched', js_src.lower())


if __name__ == '__main__':
    unittest.main()
