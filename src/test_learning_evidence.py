import unittest

from learning_evidence import attempt_summary, pattern_guidance


class EvidenceSummaryChecks(unittest.TestCase):
    def test_guidance_uses_own_pattern_and_does_not_invent_a_difference(self):
        self.assertEqual(pattern_guidance({'group': None})['basis'], 'insufficient_history')
        center = {'text_accuracy': 0.9, 'listen_accuracy': 0.5}
        p = {
            'group': {'number': 2, 'reference_center': center},
            'confidence': 0.65,
            'shrunk': {
                'text_accuracy': 0.82,
                'listen_accuracy': 0.48,
                'temporal_retention': 0.75,
                'hard_word_accuracy': 0.70,
                'session_stability': 0.80,
            },
        }
        g1 = pattern_guidance(p)
        self.assertEqual(g1['basis'], 'eb_shrunk_6d_and_nearest_centroid')
        self.assertEqual(g1['weakest_dimension'], 'listen_accuracy')
        self.assertIn('Listening recall', g1['text'])

        p['shrunk']['temporal_retention'] = 0.35
        g2 = pattern_guidance(p)
        self.assertEqual(g2['weakest_dimension'], 'temporal_retention')

    def test_topic_phase_and_rounds_are_kept_separate(self):
        rows = [
            {'word_id': 'cat', 'topic_id': 'animals', 'format': 'listen', 'correct': v, 'kind': kind, 'session_id': session, 'timestamp': str(i)}
            for i, (v, kind, session) in enumerate([(1, 'diagnostic', 's1'), (0, 'practice', 's2'), (0, 'practice', 's3'), (1, 'practice', 's3')])
        ]
        result = attempt_summary(rows, {}, {'animals': {'title': 'Animals'}})
        self.assertEqual(len(result['areas']), 2)
        practice = next(a for a in result['areas'] if a['phase'] == 'practice')
        self.assertEqual((practice['correct'], practice['count'], practice['words'], practice['rounds']), (1, 3, 1, 2))
        self.assertEqual(result['repeated_words'][0]['last_three'], [0, 0, 1])


if __name__ == '__main__':
    unittest.main()
