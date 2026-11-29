"""Tests for calibrated real-human Speech scoring, responsive Demo Time Simulation (up to +60d), and Paket C audit."""
from __future__ import annotations

import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import wave

import numpy as np

from app_server import create_app
from speech_scoring import MIN_ACOUSTIC_PASS, SAMPLE_RATE, SpeechScorer, decode_audio_bytes
from tutor_engine import ROOT

AUDIT_C_PATH = ROOT / 'outputs/v2_models/paket_c_methodology_audit.json'


class _FakeSeg:
    def __init__(self, text: str):
        self.text = text


class _FakeWhisper:
    def __init__(self, text: str):
        self._text = text

    def transcribe(self, *args, **kwargs):
        return [_FakeSeg(self._text)], None


class TestSpeechCalibrationDemoWarpAndPaketC(unittest.TestCase):
    def test_calibrated_speech_accepts_human_like_shifted_noisy_gato_and_rejects_pure_tone(self):
        ref_path = ROOT / 'web/static/audio_es/gato.wav'
        sig = decode_audio_bytes(ref_path.read_bytes())
        # Simulate real speaker pace shift (1.18x) + mild room noise
        x_old = np.linspace(0.0, 1.0, len(sig))
        new_len = int(len(sig) * 1.18)
        rng = np.random.default_rng(42)
        shifted = np.interp(np.linspace(0.0, 1.0, new_len), x_old, sig).astype(np.float32) + rng.normal(
            0.0, 0.015, new_len
        ).astype(np.float32)
        pcm = np.clip(shifted * 32767.0, -32768, 32767).astype(np.int16)

        buf = io.BytesIO()
        with wave.open(buf, 'wb') as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(SAMPLE_RATE)
            wf.writeframes(pcm.tobytes())

        scorer = SpeechScorer()
        # With ASR recognizing close/exact Spanish word, calibrated acoustic curve must pass
        with patch.object(scorer, 'ensure_model_loaded', return_value=_FakeWhisper('gato')):
            res = scorer.score_audio(buf.getvalue(), expected_word='gato', reference_wav_path=ref_path)
        self.assertGreaterEqual(res['acoustic_score'], MIN_ACOUSTIC_PASS)
        self.assertTrue(res['passed'])

        # Pure 880 Hz non-speech sine wave still fails acoustic floor even if ASR stubbed
        t = np.linspace(0.0, 0.8, int(0.8 * SAMPLE_RATE), dtype=np.float32)
        sine_pcm = (0.3 * np.sin(2.0 * np.pi * 880.0 * t) * 32767.0).astype(np.int16)
        buf2 = io.BytesIO()
        with wave.open(buf2, 'wb') as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(SAMPLE_RATE)
            wf.writeframes(sine_pcm.tobytes())
        with patch.object(scorer, 'ensure_model_loaded', return_value=_FakeWhisper('gato')):
            res_sine = scorer.score_audio(buf2.getvalue(), expected_word='gato', reference_wav_path=ref_path)
        self.assertLess(res_sine['acoustic_score'], MIN_ACOUSTIC_PASS)
        self.assertFalse(res_sine['passed'])

    def test_demo_sandbox_multiple_warps_update_utility_hlr_and_reason_beyond_14d(self):
        with TemporaryDirectory(dir=ROOT / 'tmp') as folder:
            app = create_app(Path(folder) / 'warp_check.sqlite3')
            eng = app.extensions['tutor_engine']
            store = app.extensions['tutor_store']
            c = app.test_client()

            r = c.post('/api/learners', json={'name': 'Warp Responsiveness', 'topics': ['animals', 'food']}).get_json()
            lid = r['learner']['id']
            for i in range(12):
                q = r['question']
                wid = store.get(lid)['session']['pending']['word_id']
                r = c.post(
                    f'/api/learners/{lid}/answer',
                    json={'question_id': q['id'], 'answer': 'wrong' if i % 3 == 0 else eng.words[wid]['target_word']},
                ).get_json()
                r = c.post(f'/api/learners/{lid}/next').get_json()

            r = c.post(f'/api/learners/{lid}/round').get_json()
            if r['stage'] == 'intro':
                r = c.post(f'/api/learners/{lid}/intro-done', json={'question_id': r['intro_card']['question_id']}).get_json()
            self.assertEqual(r['question']['category'], 'review')

            hlrs, utils, reasons, probs, tails = [], [], [], [], []
            for delta in (0.0416667, 1.0, 14.0, 14.0):
                w = c.post(f'/api/learners/{lid}/demo-time', json={'delta_days': delta}).get_json()
                p = w['question']['prediction']
                hlrs.append(p['committee']['p_hlr'])
                utils.append(p['utility']['total'])
                reasons.append(p['reason'])
                probs.append(p['p_correct'])
                tails.append(p['hlr_tail_extrapolated'])

            # For dt <= 7d, raw HistGBDT is untouched (no tail extrapolation)
            self.assertFalse(tails[0])
            self.assertFalse(tails[1])
            # Beyond 7d tree horizon (+15d, +29d), HLR tail decay engages and continues decaying
            self.assertTrue(tails[2])
            self.assertTrue(tails[3])
            self.assertGreater(probs[2], probs[3])

            # Extended HLR decays strictly across every click (+1h -> +1d -> +15d -> +29d)
            for a, b in zip(hlrs, hlrs[1:]):
                self.assertGreater(a, b)
            # Utility climbs strictly even past +14d (+15d -> +29d)
            for a, b in zip(utils, utils[1:]):
                self.assertLess(a, b)
            # Dynamic reason text updates across warps
            self.assertNotEqual(reasons[0], reasons[2])

            # Multi-month and ~1-year simulation (+90d -> +250d) avoids 7d tree plateau
            w_90 = c.post(f'/api/learners/{lid}/demo-time', json={'delta_days': 90.0}).get_json()['question']['prediction']
            w_365 = c.post(f'/api/learners/{lid}/demo-time', json={'delta_days': 250.0}).get_json()['question']['prediction']
            self.assertTrue(w_90['hlr_tail_extrapolated'])
            self.assertTrue(w_365['hlr_tail_extrapolated'])
            self.assertGreater(probs[3], w_90['p_correct'])
            self.assertGreater(w_90['p_correct'], w_365['p_correct'])
            self.assertLess(w_365['p_correct'], 0.25)

    def test_paket_c_methodology_audit_report_valid(self):
        self.assertTrue(AUDIT_C_PATH.exists(), f'Missing {AUDIT_C_PATH}')
        audit = json.loads(AUDIT_C_PATH.read_text(encoding='utf-8'))
        f23 = audit['f23_fold_local_rt_cv']
        self.assertTrue(f23['zero_heldout_leakage_asserted'])
        self.assertEqual(f23['train_valid_exercises'], 93458)
        self.assertGreater(f23['corrected_fold_local_cv']['hist_gbdt_reg']['spearman_r'], 0.40)

        f21 = audit['f21_policy_ablation']
        self.assertEqual(f21['variants']['full_v2_policy']['total_topics_tested'], 6)
        self.assertGreaterEqual(f21['variants']['full_v2_policy']['top1_flips_vs_baseline'], 1)


if __name__ == '__main__':
    unittest.main()
