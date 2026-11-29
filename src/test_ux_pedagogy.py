"""Tests for visual Spanish-cue UX, opt-in progressive hints, 'I don't know', and speak retry-until-passed."""
from __future__ import annotations

import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from adaptive_policy import LISTEN, SPEAK, TEXT, VISUAL
from app_server import create_app
from tutor_engine import ROOT, TutorError


class TestUXPedagogyUpgrades(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = TemporaryDirectory(dir=ROOT / 'tmp')
        cls.app = create_app(Path(cls.tmp.name) / 'ux_pedagogy.sqlite3')
        cls.engine = cls.app.extensions['tutor_engine']
        cls.store = cls.app.extensions['tutor_store']
        cls.client = cls.app.test_client()

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def _finish_diagnostic(self, name='Tester', topics=('animals', 'food', 'home')):
        resp = self.client.post('/api/learners', json={'name': name, 'topics': list(topics)}).get_json()
        lid = resp['learner']['id']
        for _ in range(12):
            q = resp['question']
            wid = self.store.get(lid)['session']['pending']['word_id']
            target = self.engine.words[wid]['target_word']
            resp = self.client.post(
                f'/api/learners/{lid}/answer',
                json={'question_id': q['id'], 'answer': 'wrong_xyz' if _ % 4 == 0 else target},
            ).get_json()
            resp = self.client.post(f'/api/learners/{lid}/next').get_json()
        return lid, resp

    def test_hints_never_leak_early_and_dont_know_works_on_text_and_listen(self):
        resp = self.client.post('/api/learners', json={'name': 'Hint Learner', 'topics': ['animals', 'food']}).get_json()
        lid = resp['learner']['id']

        # Slot 0 is reverse_translate: no pre-opened letter hint
        q = resp['question']
        self.assertEqual(q['mode'], TEXT)
        self.assertIsNone(q['letter_hint'])
        self.assertEqual(q['hint']['level'], 0)
        self.assertEqual(q['hint']['max_level'], 2)
        self.assertEqual(q['hint']['items'], [])

        # Request Level 1 + Level 2 hints via HTTP
        h1 = self.client.post(f'/api/learners/{lid}/hint', json={'question_id': q['id']}).get_json()
        self.assertEqual(h1['question']['hint']['level'], 1)
        self.assertEqual(len(h1['question']['hint']['items']), 1)

        h2 = self.client.post(f'/api/learners/{lid}/hint', json={'question_id': q['id']}).get_json()
        self.assertEqual(h2['question']['hint']['level'], 2)
        self.assertEqual(len(h2['question']['hint']['items']), 2)

        # Answering correctly AFTER hints logs separate assisted practice (does not pollute SLAM miss count)
        wid = self.store.get(lid)['session']['pending']['word_id']
        ans = self.client.post(
            f'/api/learners/{lid}/answer',
            json={'question_id': q['id'], 'answer': self.engine.words[wid]['target_word']},
        ).get_json()
        self.assertEqual(ans['feedback']['correct'], 0)
        self.assertEqual(ans['feedback']['raw_correct'], 1)
        self.assertTrue(ans['feedback']['hint_used'])
        self.assertTrue(ans['feedback']['assisted_correct'])
        self.assertFalse(ans['feedback']['slam_history_updated'])
        self.assertEqual(ans['feedback']['outcome_kind'], 'assisted_hint')
        self.assertEqual(ans['feedback']['history_update']['after']['general']['count'], 0)
        st_after = self.store.get(lid)
        self.assertIn(wid, st_after['assisted_review_queue'])
        self.assertEqual(st_after['session']['wrong_counts'].get(wid, 0), 0)

        # Next prompt (listen): test progressive hints + "I don't know"
        nxt = self.client.post(f'/api/learners/{lid}/next').get_json()
        q2 = nxt['question']
        self.assertEqual(q2['mode'], LISTEN)
        h_listen = self.client.post(f'/api/learners/{lid}/hint', json={'question_id': q2['id']}).get_json()
        self.assertEqual(h_listen['question']['hint']['level'], 1)

        dk = self.client.post(
            f'/api/learners/{lid}/answer',
            json={'question_id': q2['id'], 'dont_know': True},
        ).get_json()
        self.assertEqual(dk['feedback']['correct'], 0)
        self.assertEqual(dk['feedback']['outcome_kind'], 'dont_know')
        self.assertEqual(dk['feedback']['submitted'], "[I don't know]")

    def test_visual_uses_spanish_cue_no_english_and_50_50_hint_and_speak_retry(self):
        lid, summary = self._finish_diagnostic(name='Multimodal Check')
        self.assertEqual(summary['stage'], 'summary')

        # Check post-round visual task uses Spanish cue + audio (no English before answering)
        vis_res = self.client.post(f'/api/learners/{lid}/visual').get_json()
        vis = vis_res['visual']
        st = self.store.get(lid)
        vis_word = self.engine.words[st['visual_task']['word_id']]
        expected_es = f"{vis_word.get('article', '')} {vis_word['target_word']}".strip()
        self.assertEqual(vis['prompt'], expected_es)
        self.assertTrue(vis['audio'])

        # Start Practice Round 1 and exercise Visual + Speak cards
        resp = self.client.post(f'/api/learners/{lid}/round').get_json()
        saw_visual = False
        saw_speak = False

        for _ in range(6):
            if resp['stage'] == 'intro':
                resp = self.client.post(
                    f'/api/learners/{lid}/intro-done',
                    json={'question_id': resp['intro_card']['question_id']},
                ).get_json()

            q = resp['question']
            wid = self.store.get(lid)['session']['pending']['word_id']
            word_obj = self.engine.words[wid]

            if q['mode'] == VISUAL:
                saw_visual = True
                spanish_cue = f"{word_obj.get('article', '')} {word_obj['target_word']}".strip()
                self.assertEqual(q['prompt'], spanish_cue)
                self.assertNotEqual(q['prompt'], word_obj['english'])
                self.assertTrue(q['audio'])

                # Level 1 hint eliminates 2 wrong options, keeping target intact
                h1 = self.client.post(f'/api/learners/{lid}/hint', json={'question_id': q['id']}).get_json()
                opts = h1['question']['visual_options']
                eliminated = [o for o in opts if o['eliminated']]
                self.assertEqual(len(eliminated), 2)
                raw_opts = self.store.get(lid)['session']['pending']['visual_options']
                target_key = next(o['option_key'] for o in raw_opts if o['word_id'] == wid)
                self.assertNotIn(target_key, [o['option_key'] for o in eliminated])

                # Eliminated option cannot be submitted
                with self.assertRaises(TutorError):
                    self.engine.answer(self.store.get(lid), q['id'], eliminated[0]['option_key'])

                # "I don't know" works cleanly on Visual too
                resp = self.client.post(
                    f'/api/learners/{lid}/answer',
                    json={'question_id': q['id'], 'dont_know': True},
                ).get_json()
                self.assertEqual(resp['feedback']['outcome_kind'], 'dont_know')

            elif q['mode'] == SPEAK:
                saw_speak = True
                # Pick a completely different word's .wav so Whisper/DTW fails deterministically
                wrong_wid = 'perro' if wid != 'perro' else 'agua'
                wrong_wav = (ROOT / 'web/static/audio_es' / f'{wrong_wid}.wav').read_bytes()

                # Try 1 (fail): stays on stage='question', tries=1, can_skip=False
                r1 = self.client.post(
                    f'/api/learners/{lid}/speak',
                    data={'question_id': q['id'], 'audio': (io.BytesIO(wrong_wav), f'{wrong_wid}.wav')},
                    content_type='multipart/form-data',
                ).get_json()
                self.assertEqual(r1['stage'], 'question')
                self.assertEqual(r1['question']['speak_state']['tries'], 1)
                self.assertFalse(r1['question']['speak_state']['can_skip'])

                # Try 2 (fail): stays on stage='question', tries=2, can_skip=True
                r2 = self.client.post(
                    f'/api/learners/{lid}/speak',
                    data={'question_id': q['id'], 'audio': (io.BytesIO(wrong_wav), f'{wrong_wid}.wav')},
                    content_type='multipart/form-data',
                ).get_json()
                self.assertEqual(r2['stage'], 'question')
                self.assertEqual(r2['question']['speak_state']['tries'], 2)
                self.assertTrue(r2['question']['speak_state']['can_skip'])

                # Try 3 (pass with correct wav): advances to feedback with honest ML 0 and passed_on_retry=True
                right_wav = (ROOT / 'web/static/audio_es' / f'{wid}.wav').read_bytes()
                resp = self.client.post(
                    f'/api/learners/{lid}/speak',
                    data={'question_id': q['id'], 'audio': (io.BytesIO(right_wav), f'{wid}.wav')},
                    content_type='multipart/form-data',
                ).get_json()
                self.assertEqual(resp['stage'], 'feedback')
                self.assertTrue(resp['feedback']['passed_on_retry'])
                self.assertEqual(resp['feedback']['speak_tries'], 3)
                self.assertEqual(resp['feedback']['correct'], 0)
                self.assertEqual(resp['feedback']['outcome_kind'], 'speak_passed_on_retry')
            else:
                resp = self.client.post(
                    f'/api/learners/{lid}/answer',
                    json={'question_id': q['id'], 'answer': word_obj['target_word']},
                ).get_json()

            resp = self.client.post(f'/api/learners/{lid}/next').get_json()

        self.assertTrue(saw_visual)
        self.assertTrue(saw_speak)
        self.assertEqual(resp['stage'], 'summary')

    def test_speak_skip_after_two_failed_tries(self):
        # Verify "Move on (after 2 tries)" cleanly skips speak prompt after 2 failed attempts
        lid, _ = self._finish_diagnostic(name='Speak Skip Check')
        resp = self.client.post(f'/api/learners/{lid}/round').get_json()
        for _ in range(6):
            if resp['stage'] == 'intro':
                resp = self.client.post(
                    f'/api/learners/{lid}/intro-done',
                    json={'question_id': resp['intro_card']['question_id']},
                ).get_json()
            q = resp['question']
            wid = self.store.get(lid)['session']['pending']['word_id']
            if q['mode'] == SPEAK:
                wrong_wid = 'casa' if wid != 'casa' else 'gato'
                wrong_wav = (ROOT / 'web/static/audio_es' / f'{wrong_wid}.wav').read_bytes()
                for _try in range(2):
                    self.client.post(
                        f'/api/learners/{lid}/speak',
                        data={'question_id': q['id'], 'audio': (io.BytesIO(wrong_wav), f'{wrong_wid}.wav')},
                        content_type='multipart/form-data',
                    )
                skipped = self.client.post(
                    f'/api/learners/{lid}/answer',
                    json={'question_id': q['id'], 'skip_speak': True},
                ).get_json()
                self.assertEqual(skipped['stage'], 'feedback')
                self.assertEqual(skipped['feedback']['outcome_kind'], 'speak_skipped')
                self.assertEqual(skipped['feedback']['correct'], 0)
                self.assertEqual(skipped['feedback']['speak_tries'], 2)
                return
            resp = self.client.post(
                f'/api/learners/{lid}/answer',
                json={'question_id': q['id'], 'dont_know': True},
            ).get_json()
            resp = self.client.post(f'/api/learners/{lid}/next').get_json()
        self.fail('Expected a SPEAK slot in Practice Round 1')


if __name__ == '__main__':
    unittest.main()
