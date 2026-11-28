"""Verify 100-word EN->ES catalog audio, opaque SVG URLs, CV distractors, and visual review queue."""
import copy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import wave

from adaptive_policy import TEXT, pick_visual_distractors
from app_server import create_app
from tutor_engine import ROOT, TutorEngine


class CatalogVisualChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = TutorEngine()

    def test_catalog_100_spanish_audio_and_svg_assets(self):
        self.assertEqual(len(self.engine.words), 100)
        self.assertEqual(len(self.engine.topics), 6)
        for wid in self.engine.words:
            with wave.open(str(ROOT / 'web/static/audio_es' / f'{wid}.wav')) as audio:
                self.assertGreater(audio.getnframes(), 0)
            self.assertTrue((ROOT / 'web/static/visual_es' / f'{wid}.svg').exists())

    def test_cv_visual_images_served_through_opaque_http_payload_urls(self):
        with TemporaryDirectory(dir=ROOT / 'tmp') as folder:
            app = create_app(Path(folder) / 'isolated.sqlite3')
            e = app.extensions['tutor_engine']
            client = app.test_client()
            state = e.new_learner('Visual tester', ['animals', 'food', 'home'])

            sample_words = ['gato', 'agua', 'casa', 'camisa', 'doctor', 'avion']
            for wid in sample_words:
                with self.subTest(word=wid):
                    opts = pick_visual_distractors(wid, e.vision_bundle, k=3)
                    state['visual_task'] = {
                        'id': 'synthetic-' + wid,
                        'word_id': wid,
                        'options': [o['word_id'] for o in opts],
                        'similarities': {o['word_id']: o['cosine_similarity'] for o in opts},
                    }
                    payload = e.payload(state)['visual']
                    path = payload['image']
                    self.assertNotIn(wid, path)
                    self.assertEqual(len(payload['options']), 4)
                    with client.get(path) as response:
                        self.assertEqual(response.status_code, 200)
                        self.assertEqual(response.mimetype, 'image/svg+xml')
                        self.assertIn(b'<svg', response.data)

            self.assertEqual(client.get('/visual-es/unknown.svg').status_code, 404)

    def test_diagnostic_hidden_visual_followup_adds_priority_bonus(self):
        e = self.engine
        s = e.new_learner('Visual Flow', ['animals'])
        first_word = s['session']['pending']['word_id']
        for i in range(12):
            self.assertIsNone(e.payload(s)['question']['prediction'])
            q = s['session']['pending']
            w = q['word_id']
            e.answer(s, q['id'], 'wrong_answer_xyz' if w == first_word else e.words[w]['target_word'])
            self.assertIsNone(e.payload(s)['feedback']['p_correct_before'])
            e.next_step(s)

        before = copy.deepcopy(s['attempts'])
        profile_before = e.progress(s)['profile']
        e.prepare_visual(s)
        self.assertEqual(s['visual_task']['word_id'], first_word)
        task = s['visual_task']
        e.answer_visual(s, task['id'], first_word)

        self.assertEqual(s['attempts'], before)
        self.assertEqual(e.progress(s)['profile']['shrunk'], profile_before['shrunk'])
        self.assertIn(first_word, s['visual_review_queue'])

        e.start_session(s)
        pending = s['session']['pending']
        self.assertEqual(pending['category'], 'review')
        self.assertEqual(pending['word_id'], first_word)
        self.assertGreater(pending['utility']['visual_bonus'], 0.0)
        if s['stage'] == 'intro':
            e.complete_intro(s, pending['id'])
        e.answer(s, pending['id'], e.words[first_word]['target_word'])
        self.assertEqual(len(s['attempts']), 13)
        self.assertTrue(s['attempts'][-1]['after_visual_review'])


if __name__ == '__main__':
    unittest.main()
