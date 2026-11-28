"""Verification tests for Ticket 10: 100 Spanish WAVs, 100 visuals, CV embeddings, and offline Whisper+MFCC speech scoring."""
import json
from pathlib import Path
import struct
import unittest
import wave
import xml.etree.ElementTree as ET

import joblib
import numpy as np

from speech_scoring import SpeechScorer, normalize_spanish_text
from vision_embeddings import select_visual_distractors

ROOT = Path(__file__).resolve().parents[1]
CATALOG = json.loads((ROOT / 'data/v2/catalog_es_en_100.json').read_text(encoding='utf-8'))


def _silent_wav_bytes(duration_sec: float = 0.5, sr: int = 16000) -> bytes:
    import io
    buf = io.BytesIO()
    with wave.open(buf, 'wb') as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(b'\x00\x00' * int(duration_sec * sr))
    return buf.getvalue()


class MultimodalAssetTests(unittest.TestCase):
    def test_100_spanish_wav_recordings_are_valid_16khz_mono(self):
        words = CATALOG['words']
        self.assertEqual(len(words), 100)
        for entry in words:
            wav_path = ROOT / 'web/static/audio_es' / f"{entry['id']}.wav"
            self.assertTrue(wav_path.exists(), f'Missing audio: {wav_path}')
            with wave.open(str(wav_path), 'rb') as wf:
                self.assertEqual(wf.getframerate(), 16000)
                self.assertEqual(wf.getnchannels(), 1)
                self.assertEqual(wf.getsampwidth(), 2)
                n_frames = wf.getnframes()
                self.assertGreaterEqual(n_frames / 16000.0, 0.20, f'Too short: {wav_path}')
                arr = np.frombuffer(wf.readframes(n_frames), dtype=np.int16).astype(np.float32)
                rms = float(np.sqrt(np.mean(arr ** 2)))
                self.assertGreater(rms, 50.0, f'Silent audio: {wav_path}')

    def test_100_spanish_visuals_are_valid_xml_with_zero_leaked_words(self):
        words = CATALOG['words']
        forbidden = {normalize_spanish_text(w['target_word']) for w in words} | {normalize_spanish_text(w['english']) for w in words}
        for entry in words:
            svg_path = ROOT / 'web/static/visual_es' / f"{entry['id']}.svg"
            self.assertTrue(svg_path.exists(), f'Missing visual: {svg_path}')
            raw = svg_path.read_text(encoding='utf-8')
            root = ET.fromstring(raw)
            for elem in root.iter():
                if elem.tag.endswith('text') and elem.text:
                    self.assertNotIn(normalize_spanish_text(elem.text), forbidden)

    def test_vision_embeddings_unit_norms_and_distractor_selection(self):
        bundle = joblib.load(ROOT / 'outputs/v2_models/vision_embeddings_100.joblib')
        self.assertEqual(len(bundle['word_ids']), 100)
        emb = bundle['embeddings']
        self.assertEqual(emb.shape, (100, 359))
        norms = np.linalg.norm(emb, axis=1)
        self.assertTrue(np.allclose(norms, 1.0, atol=1e-4))
        for wid in ('gato', 'cafe', 'camisa', 'doctor', 'avion'):
            hard = select_visual_distractors(bundle, wid, k=3, difficulty='hard')
            easy = select_visual_distractors(bundle, wid, k=3, difficulty='easy')
            self.assertEqual(len(hard), 3)
            self.assertEqual(len(easy), 3)
            self.assertEqual(len(set(hard)), 3)
            self.assertNotIn(wid, hard)
            self.assertNotIn(wid, easy)

    def test_offline_whisper_and_mfcc_dtw_speech_scorer(self):
        scorer = SpeechScorer()
        self.assertTrue(scorer._has_local_cache(), 'Whisper local cache must exist for offline tests')
        scorer.ensure_model_loaded(local_files_only=True)

        for wid, expected in [('gato', 'gato'), ('manzana', 'manzana'), ('agua', 'agua'), ('telefono', 'teléfono'), ('cafe', 'café'), ('doctor', 'doctor')]:
            wav_path = ROOT / 'web/static/audio_es' / f'{wid}.wav'
            res = scorer.score_audio(wav_path.read_bytes(), expected, reference_wav_path=wav_path)
            self.assertTrue(res['passed'], f'Expected pass for {wid}: {res}')
            self.assertGreaterEqual(res['acoustic_score'], 0.99)
            self.assertGreaterEqual(res['transcript_score'], 0.65)
            self.assertGreaterEqual(res['pronunciation_score'], 0.80)

        mismatch = scorer.score_audio(
            (ROOT / 'web/static/audio_es/gato.wav').read_bytes(),
            'elefante',
            reference_wav_path=ROOT / 'web/static/audio_es/elefante.wav',
        )
        self.assertFalse(mismatch['passed'])
        self.assertLess(mismatch['transcript_score'], 0.55)

        silence = scorer.score_audio(_silent_wav_bytes(), 'gato')
        self.assertFalse(silence['passed'])
        self.assertEqual(silence['pronunciation_score'], 0.0)


if __name__ == '__main__':
    unittest.main()
