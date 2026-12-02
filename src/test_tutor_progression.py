"""Tutor progression tests: error diagnosis, word mastery map, welcome back and topic progression."""
from __future__ import annotations
from pathlib import Path as _Path

# Tests create temporary stores under <repo>/tmp; make sure it exists on a fresh clone.
(_Path(__file__).resolve().parents[1] / 'tmp').mkdir(exist_ok=True)

import random
from tempfile import TemporaryDirectory
import unittest

from app_server import create_app
from tutor_engine import ROOT, TutorEngine, TutorError


def play(engine: TutorEngine, state: dict, steps: int, accuracy: float = 0.9, seed: int = 0) -> None:
    rnd = random.Random(seed)
    for _ in range(steps):
        if state['stage'] == 'intro':
            engine.complete_intro(state)
        elif state['stage'] == 'feedback':
            engine.next_step(state)
        elif state['session']['completed']:
            engine.start_session(state)
        else:
            p = state['session']['pending']
            w = engine.words[p['word_id']]
            if p['format'] in ('reverse_translate', 'listen'):
                engine.answer(state, p['id'], w['target_word'] if rnd.random() < accuracy else 'xx')
            else:
                engine.answer(state, p['id'], None, dont_know=True)


class TestErrorDiagnosis(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = TutorEngine()

    def _text_question(self, state):
        while state['session']['pending']['format'] != 'reverse_translate':
            p = state['session']['pending']
            self.engine.answer(state, p['id'], self.engine.words[p['word_id']]['target_word'])
            self.engine.next_step(state)
            if state['stage'] == 'intro':
                self.engine.complete_intro(state)
        return state['session']['pending']

    def test_confused_catalog_word_is_explained_and_queued(self):
        e = self.engine
        state = e.new_learner('Mix', ['animals', 'food'])
        p = self._text_question(state)
        target = e.words[p['word_id']]
        other = next(w for w in e.catalog['words'] if w['id'] != target['id'] and w['topic_id'] == target['topic_id'])
        e.answer(state, p['id'], f"el {other['target_word']}")
        hint = state['feedback']['spelling_hint']
        self.assertEqual(hint['match_kind'], 'confused_word')
        self.assertIn(other.get('english', ''), hint['text'])
        self.assertIn(other['id'], state['assisted_review_queue'])
        self.assertEqual(state['confusions'][-1], {**state['confusions'][-1], 'expected': target['id'], 'given': other['id']})
        self.assertEqual(state['attempts'][-1]['correct'], 0)

    def test_english_answer_is_recognised(self):
        e = self.engine
        state = e.new_learner('Eng', ['animals'])
        p = self._text_question(state)
        target = e.words[p['word_id']]
        e.answer(state, p['id'], target['english'])
        self.assertEqual(state['feedback']['spelling_hint']['match_kind'], 'english_answer')

    def test_plain_wrong_answer_keeps_default_grade(self):
        e = self.engine
        state = e.new_learner('Wrong', ['animals'])
        p = self._text_question(state)
        e.answer(state, p['id'], 'zzzzqq')
        self.assertIsNone(state['feedback']['spelling_hint'])


class TestMasteryAndProgression(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = TutorEngine()
        cls.state = cls.engine.new_learner('Prog', ['animals', 'food'], [{'text': 'I love fashion and clothes'}])
        play(cls.engine, cls.state, 600)

    def test_new_learner_has_only_new_words(self):
        state = self.engine.new_learner('Fresh', ['home'])
        m = self.engine.word_mastery(state)
        self.assertEqual(m['counts']['new'], 16)
        self.assertEqual(m['counts']['mastered'], 0)
        self.assertIsNone(self.engine.welcome_back(state, m))
        self.assertIsNone(self.engine.topic_suggestion(state, m))

    def test_mastery_counts_cover_all_topic_words(self):
        m = self.engine.word_mastery(self.state)
        self.assertEqual(sum(m['counts'].values()), 36)
        self.assertGreater(m['counts']['mastered'], 0)
        for w in m['words']:
            if w['status'] == 'mastered':
                self.assertGreaterEqual(w['half_life_days'], 7.0)
                self.assertGreaterEqual(w['p_now'], 0.70)
            if w['status'] == 'new':
                self.assertEqual(w['attempts'], 0)

    def test_time_away_creates_due_words_and_welcome_back(self):
        import copy
        e = self.engine
        state = copy.deepcopy(self.state)
        before = e.word_mastery(state)
        self.assertIsNone(e.welcome_back(state, before))
        e.warp_time(state, 30)
        after = e.word_mastery(state)
        wb = e.welcome_back(state, after)
        self.assertGreaterEqual(wb['days_away'], 30)
        self.assertGreater(after['counts']['due'], before['counts']['due'])
        self.assertLessEqual(after['counts']['mastered'], before['counts']['mastered'])
        self.assertEqual(wb['due_count'], after['counts']['due'])
        ps = [d['p_now'] for d in wb['due_words']]
        self.assertEqual(ps, sorted(ps))

    def test_topic_suggestion_follows_interest_and_can_be_added(self):
        import copy
        e = self.engine
        state = copy.deepcopy(self.state)
        m = e.word_mastery(state)
        self.assertTrue(any(t['mastered_share'] >= 0.5 for t in m['topics'].values()))
        sug = e.topic_suggestion(state, m)
        self.assertEqual(sug['topic'], 'clothing')  # learner said they love fashion
        e.add_topic(state, 'clothing')
        self.assertIn('clothing', state['topics'])
        self.assertEqual(e.word_mastery(state)['topics']['clothing']['new'], 16)
        with self.assertRaises(TutorError):
            e.add_topic(state, 'clothing')
        with self.assertRaises(TutorError):
            e.add_topic(state, 'space')

    def test_api_payload_and_add_topic_route(self):
        with TemporaryDirectory(dir=ROOT / 'tmp') as tmp:
            app = create_app(_Path(tmp) / 'prog.sqlite3')
            client = app.test_client()
            res = client.post('/api/learners', json={'name': 'Api', 'topics': ['animals']}).get_json()
            self.assertIn('mastery', res)
            self.assertIsNone(res['welcome_back'])
            lid = res['learner']['id']
            ok = client.post(f'/api/learners/{lid}/topics', json={'add': 'food'})
            self.assertEqual(ok.status_code, 200)
            self.assertEqual(ok.get_json()['learner']['topics'], ['animals', 'food'])
            self.assertEqual(client.post(f'/api/learners/{lid}/topics', json={'add': 5}).status_code, 400)


if __name__ == '__main__':
    unittest.main()
