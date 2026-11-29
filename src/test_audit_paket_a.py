"""Verification counter-example tests closing all 10 Paket A audit findings (F01,F02,F03,F06,F07,F08,F10,F16,F18,F24)."""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch
import wave

import numpy as np

from adaptive_policy import LISTEN, SPEAK, TEXT, VISUAL, build_diagnostic_plan, evaluate_spanish_text_answer
from app_server import create_app
import launch_tutor
from speech_scoring import MAX_AUDIO_SECONDS, SAMPLE_RATE, decode_audio_bytes
from tutor_engine import ROOT


class TestAuditPaketAFixes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = TemporaryDirectory(dir=ROOT / 'tmp')
        cls.app = create_app(Path(cls.tmp.name) / 'paket_a.sqlite3')
        cls.engine = cls.app.extensions['tutor_engine']
        cls.store = cls.app.extensions['tutor_store']
        cls.client = cls.app.test_client()

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def _finish_diag(self, name='PaketA Learner', topics=('animals', 'food', 'home')):
        resp = self.client.post('/api/learners', json={'name': name, 'topics': list(topics)}).get_json()
        lid = resp['learner']['id']
        for i in range(12):
            q = resp['question']
            wid = self.store.get(lid)['session']['pending']['word_id']
            target = self.engine.words[wid]['target_word']
            resp = self.client.post(
                f'/api/learners/{lid}/answer',
                json={'question_id': q['id'], 'answer': 'wrong_xyz' if i % 4 == 0 else target},
            ).get_json()
            resp = self.client.post(f'/api/learners/{lid}/next').get_json()
        return lid, resp

    def test_f01_canonical_word_key_matches_100_catalog_words_including_21_accented(self):
        word_stats = self.engine.difficulty_lookup.word_stats
        for w in self.engine.catalog['words']:
            ck = self.engine.canonical_word_key(w)
            self.assertIn(ck, word_stats, f'Canonical key missing from SLAM lookup for {w["id"]}')

        # Spot-check accented words raton->ratón, pinguino->pingüino against SLAM lookup directly
        state = self.engine.new_learner('Accent Check', ['animals'])
        for wid, expected_key in [('raton', 'ratón'), ('pinguino', 'pingüino')]:
            sc = self.engine.score(state, [self.engine.words[wid]], TEXT)[wid]
            self.assertEqual(sc['canonical_word_key'], expected_key)
            wa, _, _ = self.engine.difficulty_lookup.transform([expected_key], [TEXT])
            self.assertAlmostEqual(sc['ref_difficulty'], float(wa[0]), places=6)

    def test_f02_non_slam_visual_and_speak_do_not_pollute_slam_histories(self):
        lid, _ = self._finish_diag('Signal Separation')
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
            mode = q['mode']
            if mode in (TEXT, LISTEN):
                self.assertEqual(q['prediction']['prediction_scope'], 'canonical_slam')
            else:
                self.assertEqual(q['prediction']['prediction_scope'], 'transfer_proxy')

            if mode == VISUAL:
                saw_visual = True
                pre_learning, pre_prof = self.engine.histories(self.store.get(lid))
                pre_targets = pre_learning.target_count
                pre_text = list(pre_prof.recent_text)
                pre_listen = list(pre_prof.recent_listen)

                # Answer visual correctly
                raw_opts = self.store.get(lid)['session']['pending']['visual_options']
                wid = self.store.get(lid)['session']['pending']['word_id']
                target_opt = next(o for o in raw_opts if o['word_id'] == wid)
                resp = self.client.post(
                    f'/api/learners/{lid}/answer',
                    json={'question_id': q['id'], 'answer': target_opt['option_key']},
                ).get_json()
                self.assertFalse(resp['feedback']['slam_history_updated'])

                post_learning, post_prof = self.engine.histories(self.store.get(lid))
                self.assertEqual(post_learning.target_count, pre_targets)
                self.assertEqual(list(post_prof.recent_text), pre_text)
                self.assertEqual(list(post_prof.recent_listen), pre_listen)

            elif mode == SPEAK:
                saw_speak = True
                pre_learning, pre_prof = self.engine.histories(self.store.get(lid))
                pre_targets = pre_learning.target_count
                pre_listen = list(pre_prof.recent_listen)

                wid = self.store.get(lid)['session']['pending']['word_id']
                wav_bytes = (ROOT / 'web/static/audio_es' / f'{wid}.wav').read_bytes()
                resp = self.client.post(
                    f'/api/learners/{lid}/speak',
                    data={'question_id': q['id'], 'audio': (io.BytesIO(wav_bytes), f'{wid}.wav')},
                    content_type='multipart/form-data',
                ).get_json()
                self.assertEqual(resp['stage'], 'feedback')
                self.assertFalse(resp['feedback']['slam_history_updated'])

                post_learning, post_prof = self.engine.histories(self.store.get(lid))
                self.assertEqual(post_learning.target_count, pre_targets)
                self.assertEqual(list(post_prof.recent_listen), pre_listen)
            else:
                wid = self.store.get(lid)['session']['pending']['word_id']
                resp = self.client.post(
                    f'/api/learners/{lid}/answer',
                    json={'question_id': q['id'], 'answer': self.engine.words[wid]['target_word']},
                ).get_json()
            resp = self.client.post(f'/api/learners/{lid}/next').get_json()

        self.assertTrue(saw_visual and saw_speak)

    def test_f03_typed_fallback_never_counts_as_speak_pass(self):
        lid, _ = self._finish_diag('Speak Fallback')
        resp = self.client.post(f'/api/learners/{lid}/round').get_json()
        for _ in range(6):
            if resp['stage'] == 'intro':
                resp = self.client.post(
                    f'/api/learners/{lid}/intro-done',
                    json={'question_id': resp['intro_card']['question_id']},
                ).get_json()
            q = resp['question']
            wid = self.store.get(lid)['session']['pending']['word_id']
            target = self.engine.words[wid]['target_word']
            if q['mode'] == SPEAK:
                fb = self.client.post(
                    f'/api/learners/{lid}/answer',
                    json={'question_id': q['id'], 'answer': target},
                ).get_json()
                self.assertEqual(fb['feedback']['outcome_kind'], 'speak_typed_fallback')
                self.assertEqual(fb['feedback']['format'], 'speak_typed_fallback')
                self.assertEqual(fb['feedback']['correct'], 0)
                self.assertTrue(fb['feedback']['typed_fallback_matched'])
                self.assertFalse(fb['feedback']['speak_eventually_passed'])
                self.assertIsNone(fb['feedback']['pronunciation'])
                self.assertEqual(fb['progress']['modes']['speak']['count'], 0)
                return
            resp = self.client.post(f'/api/learners/{lid}/answer', json={'question_id': q['id'], 'dont_know': True}).get_json()
            resp = self.client.post(f'/api/learners/{lid}/next').get_json()
        self.fail('Expected SPEAK prompt')

    def test_f06_demo_sandbox_never_mutates_real_learner_and_resets_cleanly(self):
        lid, _ = self._finish_diag('Demo Isolation')
        self.client.post(f'/api/learners/{lid}/round').get_json()

        before_state = self.store.get(lid)
        before_hash = hashlib.sha256(json.dumps(before_state, sort_keys=True).encode('utf-8')).hexdigest()

        warped = self.client.post(f'/api/learners/{lid}/demo-time', json={'delta_days': 14.0}).get_json()
        self.assertTrue(warped['learner']['demo_sandbox_active'])
        self.assertEqual(warped['learner']['demo_time_offset_days'], 14.0)

        if warped['stage'] == 'intro':
            warped = self.client.post(
                f'/api/learners/{lid}/intro-done',
                json={'question_id': warped['intro_card']['question_id']},
            ).get_json()
        self.client.post(
            f'/api/learners/{lid}/answer',
            json={'question_id': warped['question']['id'], 'dont_know': True},
        ).get_json()

        # Real SQLite learner must be bit-for-bit untouched
        mid_state = self.store.get(lid)
        mid_hash = hashlib.sha256(json.dumps(mid_state, sort_keys=True).encode('utf-8')).hexdigest()
        self.assertEqual(mid_hash, before_hash)

        # Reset exits sandbox cleanly and restores real clock (< 1 day)
        reset_res = self.client.post(f'/api/learners/{lid}/demo-time', json={'reset': True}).get_json()
        self.assertFalse(reset_res['learner']['demo_sandbox_active'])
        self.assertEqual(reset_res['learner']['demo_time_offset_days'], 0.0)
        real_now_state = self.store.get(lid)
        self.assertLess(self.engine.effective_day(real_now_state), 1.0)
        self.assertTrue(all(not a.get('time_simulated') for a in real_now_state['attempts']))

    def test_f07_visual_options_omit_cosine_similarity_before_answer(self):
        lid, _ = self._finish_diag('Visual Leak Guard')
        vis_pre = self.client.post(f'/api/learners/{lid}/visual').get_json()['visual']
        for opt in vis_pre['options']:
            self.assertNotIn('cosine_similarity', opt)

        ans_vis = self.client.post(
            f'/api/learners/{lid}/visual-answer',
            json={'task_id': vis_pre['id'], 'choice': vis_pre['options'][0]['id']},
        ).get_json()['visual']
        for opt in ans_vis['options']:
            self.assertIn('cosine_similarity', opt)

        resp = self.client.post(f'/api/learners/{lid}/round').get_json()
        for _ in range(6):
            if resp['stage'] == 'intro':
                resp = self.client.post(
                    f'/api/learners/{lid}/intro-done',
                    json={'question_id': resp['intro_card']['question_id']},
                ).get_json()
            q = resp['question']
            if q['mode'] == VISUAL:
                for opt in q['visual_options']:
                    self.assertNotIn('cosine_similarity', opt)
                return
            resp = self.client.post(f'/api/learners/{lid}/answer', json={'question_id': q['id'], 'dont_know': True}).get_json()
            resp = self.client.post(f'/api/learners/{lid}/next').get_json()
        self.fail('Expected VISUAL prompt')

    def test_f08_launch_tutor_accepts_live_v2_health_payload(self):
        health_bytes = self.client.get('/api/health').data

        class _FakeResp:
            def __init__(self, raw):
                self._raw = raw

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                return self._raw

        with patch.object(launch_tutor, 'urlopen', return_value=_FakeResp(health_bytes)):
            self.assertTrue(launch_tutor.ready())

    def test_f10_diagnostic_plan_cross_balances_topic_and_format(self):
        all_topics = [t['id'] for t in self.engine.catalog['topics']]
        plan6 = build_diagnostic_plan(self.engine.catalog, all_topics)
        self.assertEqual(len(plan6), 12)
        by_topic = {}
        for item in plan6:
            tid = self.engine.words[item['word_id']]['topic_id']
            by_topic.setdefault(tid, []).append(item['format'])
        for tid in all_topics:
            self.assertEqual(sorted(by_topic[tid]), sorted([TEXT, LISTEN]))

    def test_f16_intro_reading_time_excluded_from_question_rt(self):
        lid, _ = self._finish_diag('Intro Timer')
        resp = self.client.post(f'/api/learners/{lid}/round').get_json()
        # Advance until we hit an intro card
        for _ in range(6):
            if resp['stage'] == 'intro':
                st = self.store.get(lid)
                st['session']['pending']['intro_started_at'] = time.time() - 60.0
                # Persist modified timestamp back via store.change
                self.store.change(lid, lambda s: s['session']['pending'].update({'intro_started_at': time.time() - 60.0}))
                q_res = self.client.post(
                    f'/api/learners/{lid}/intro-done',
                    json={'question_id': resp['intro_card']['question_id']},
                ).get_json()
                ans_res = self.client.post(
                    f'/api/learners/{lid}/answer',
                    json={'question_id': q_res['question']['id'], 'dont_know': True},
                ).get_json()
                att = self.store.get(lid)['attempts'][-1]
                self.assertLess(att['elapsed_seconds_LOG_ONLY'], 5.0)
                self.assertGreaterEqual(att['intro_duration_sec'], 55.0)
                return
            resp = self.client.post(f'/api/learners/{lid}/answer', json={'question_id': resp['question']['id'], 'dont_know': True}).get_json()
            resp = self.client.post(f'/api/learners/{lid}/next').get_json()
        self.fail('Expected an intro card on Practice Round 1')

    def test_f18_article_mismatch_and_semantic_accent_pairs(self):
        g_art = evaluate_spanish_text_answer('el mesa', {'target_word': 'mesa', 'article': 'la'})
        self.assertEqual(g_art['correct'], 0)
        self.assertEqual(g_art['match_kind'], 'article_mismatch')

        g_pair = evaluate_spanish_text_answer('papá', {'target_word': 'papa', 'article': 'la'})
        self.assertEqual(g_pair['correct'], 0)
        self.assertEqual(g_pair['match_kind'], 'accent_meaning_mismatch')

        g_ok = evaluate_spanish_text_answer('raton', {'target_word': 'ratón', 'article': 'el'})
        self.assertEqual(g_ok['correct'], 1)
        self.assertEqual(g_ok['match_kind'], 'accent_hint')

    def test_f24_audio_duration_guard_and_lock_free_speech_scoring(self):
        buf = io.BytesIO()
        n_frames = int((MAX_AUDIO_SECONDS + 2.0) * SAMPLE_RATE)
        samples = (np.zeros(n_frames, dtype=np.int16)).tobytes()
        with wave.open(buf, 'wb') as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(SAMPLE_RATE)
            wf.writeframes(samples)
        with self.assertRaises(ValueError):
            decode_audio_bytes(buf.getvalue())

        # Verify score_speech_bytes executes BEFORE store.change lock is entered
        lid, _ = self._finish_diag('Lock Order')
        resp = self.client.post(f'/api/learners/{lid}/round').get_json()
        for _ in range(6):
            if resp['stage'] == 'intro':
                resp = self.client.post(
                    f'/api/learners/{lid}/intro-done',
                    json={'question_id': resp['intro_card']['question_id']},
                ).get_json()
            q = resp['question']
            if q['mode'] == SPEAK:
                wid = self.store.get(lid)['session']['pending']['word_id']
                wav_bytes = (ROOT / 'web/static/audio_es' / f'{wid}.wav').read_bytes()
                call_order = []
                orig_score = self.engine.score_speech_bytes
                orig_change = self.store.change

                def wrapped_score(*args, **kwargs):
                    call_order.append('score_speech_bytes')
                    return orig_score(*args, **kwargs)

                def wrapped_change(target_id, action):
                    call_order.append('store.change')
                    return orig_change(target_id, action)

                with patch.object(self.engine, 'score_speech_bytes', side_effect=wrapped_score), patch.object(
                    self.store, 'change', side_effect=wrapped_change
                ):
                    r = self.client.post(
                        f'/api/learners/{lid}/speak',
                        data={'question_id': q['id'], 'audio': (io.BytesIO(wav_bytes), f'{wid}.wav')},
                        content_type='multipart/form-data',
                    )
                    self.assertEqual(r.status_code, 200)
                self.assertLess(call_order.index('score_speech_bytes'), call_order.index('store.change'))
                return
            resp = self.client.post(f'/api/learners/{lid}/answer', json={'question_id': q['id'], 'dont_know': True}).get_json()
            resp = self.client.post(f'/api/learners/{lid}/next').get_json()
        self.fail('Expected SPEAK prompt')


if __name__ == '__main__':
    unittest.main()
