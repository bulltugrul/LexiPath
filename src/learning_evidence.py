"""Evidence summaries and non-clinical coaching guidance separated from raw model probabilities."""
from collections import defaultdict


def pattern_guidance(profile):
    """Support both legacy 2D Pilot profiles and v2 6D Empirical-Bayes learner profiles."""
    if not profile.get('group'):
        return {
            'basis': 'insufficient_history',
            'text': 'Complete at least 6 Text and 6 Listening items to unlock pattern coaching.',
        }

    # Legacy Pilot 2D branch (must remain intact for src/pilot.py)
    features = profile.get('features') or {}
    if 'text_target_accuracy' in features:
        center = profile['group']['reference_center']
        text, listen = features['text_target_accuracy'], features['listen_target_accuracy']
        if text > listen:
            advice = 'Bu kayıtlarda dinleyerek yazma daha düşük. Ses kaydını dinleyip kelimeyi yardımsız yazma çalışmasına ek zaman ayırmayı düşün.'
        elif listen > text:
            advice = 'Bu kayıtlarda metinden yazma daha düşük. Anlamdan kelimeyi yardımsız yazmayı ayrıca çalışmayı düşün.'
        else:
            advice = 'Bu kayıtlarda iki biçimin oranı aynı. Biçim önceliği vermeden yanlış yaptığın kelimeleri hedefle.'
        return {
            'basis': 'observed_last_six_and_nearest_source_center',
            'text': advice,
            'observed': features,
            'reference_center': center,
            'note': 'Öneri bir açıklama kuralıdır. Her biçimde yalnız 6 cevap var; bir cevap oranı 16,7 puan değiştirir. Grubun öğretim etkisi ölçülmedi.',
        }

    # v2 6D Behavioral Profile branch
    shrunk = profile.get('shrunk') or {}
    conf = float(profile.get('confidence', 0.0))
    group = profile['group']
    center = group.get('reference_center') or group.get('center_original') or {}

    candidates = [
        ('text_accuracy', 'Written Spanish recall', 'Focus extra attention on spelling without audio cues.'),
        ('listen_accuracy', 'Listening recall', 'Replay native Spanish audio before typing to link sound and spelling.'),
        ('temporal_retention', 'Delayed retention', 'Use the Review queue after time gaps to strengthen long-term recall.'),
        ('hard_word_accuracy', 'Challenging vocabulary', 'Revisit missed or complex words via Introduction Cards and Visual matching.'),
        ('session_stability', 'Round-to-round consistency', 'Maintain steady pacing across 6-question rounds.'),
    ]
    weakest_key, weakest_label, action_tip = min(
        candidates,
        key=lambda item: float(shrunk.get(item[0], 0.5)),
    )
    return {
        'basis': 'eb_shrunk_6d_and_nearest_centroid',
        'weakest_dimension': weakest_key,
        'weakest_label': weakest_label,
        'text': f"{weakest_label} ({shrunk.get(weakest_key, 0.5)*100:.0f}%) is currently your biggest growth lever. {action_tip}",
        'observed': shrunk,
        'reference_center': center,
        'note': (
            f"Adaptive guidance from Profile Confidence {conf*100:.0f}% and Provisional Group {group.get('number')}. "
            'These are adaptive study hints, not a clinical proficiency diagnosis or CEFR certification.'
        ),
    }


def attempt_summary(attempts, words, topics):
    buckets = defaultdict(list)
    rounds = defaultdict(list)
    word_rows = defaultdict(list)
    for a in attempts:
        phase = 'diagnostic' if a.get('kind') == 'diagnostic' else 'practice'
        key = (a['topic_id'], a['format'], phase)
        buckets[key].append(a)
        rounds[(a.get('session_id', 'unknown'), phase, a['format'])].append(a)
        if phase == 'practice':
            word_rows[(a['word_id'], a['format'])].append(a)

    def values(rows):
        return {
            'correct': sum(r['correct'] for r in rows),
            'count': len(rows),
            'rate': sum(r['correct'] for r in rows) / len(rows),
            'words': len({r['word_id'] for r in rows}),
            'rounds': len({r.get('session_id', 'unknown') for r in rows}),
            'first_at': rows[0]['timestamp'],
            'last_at': rows[-1]['timestamp'],
        }

    areas = [
        dict(
            topic_id=t,
            topic=(topics[t]['title'] if t in topics else t),
            format=m,
            phase=p,
            **values(rows),
        )
        for (t, m, p), rows in sorted(buckets.items())
    ]
    timeline = [dict(round_id=s, phase=p, format=m, **values(rows)) for (s, p, m), rows in rounds.items()]
    repeated = []
    for (w, m), rows in word_rows.items():
        if len(rows) < 3 or len({r.get('session_id') for r in rows}) < 2:
            continue
        last = rows[-3:]
        wrong = sum(not r['correct'] for r in last)
        if wrong >= 2 or wrong == 0:
            word_meta = words[w] if w in words else {'target_word': w}
            repeated.append({
                'word': word_meta.get('target_word', w),
                'format': m,
                'last_three': [r['correct'] for r in last],
                'rounds': len({r.get('session_id') for r in rows}),
                'label': (
                    'Priority review: >=2 misses in last 3 attempts'
                    if wrong >= 2
                    else 'Strong recent streak: 3/3 recent prompts correct'
                ),
            })
    return {
        'areas': areas,
        'timeline': timeline,
        'repeated_words': repeated,
        'interpretation': (
            'Rates reflect observed accuracy on attempted items across topics and modalities '
            'and serve as learning progress evidence rather than formal certification.'
        ),
    }


def pilot_evidence(outcomes, records, words, topics):
    buckets = defaultdict(list)
    for o in outcomes:
        buckets[(words[o['word']]['topic_id'], o['skill'])].append(o)
    areas = []
    for (topic, skill), rows in sorted(buckets.items()):
        item = {'topic': topics[topic]['title'], 'skill': skill, 'target_words': len(rows)}
        for stage in ['measurement', 'independent', 'delayed', 'extra_check']:
            observed = [r[stage] for r in rows if r[stage] is not None]
            item[stage] = {
                'correct': sum(observed),
                'count': len(observed),
                'rate': sum(observed) / len(observed) if observed else None,
            }
        item['retained'] = sum(r['decision'] == 'retained' for r in rows)
        item['reteach'] = sum(r['decision'] == 'reteach' for r in rows)
        item['paused'] = sum(r['paused'] for r in rows)
        areas.append(item)
    timeline = defaultdict(list)
    for r in records:
        if 'correct' in r and r['skill'] in ['writing', 'recognition', 'listening', 'listen_write']:
            timeline[(r['cycle'], r['stage'], r['skill'])].append(r)
    return {
        'areas': areas,
        'remembered': [o['word'] + ' / ' + o['skill'] for o in outcomes if o['decision'] == 'retained'],
        'needs_support': [o['word'] + ' / ' + o['skill'] for o in outcomes if o['decision'] in ['reteach', 'paused']],
        'needs_check': [o['word'] + ' / ' + o['skill'] for o in outcomes if o['decision'] == 'extra_required'],
        'timeline': [
            {
                'cycle': c,
                'stage': s,
                'skill': k,
                'correct': sum(r['correct'] for r in rows),
                'count': len(rows),
                'first_at': rows[0]['at'],
                'last_at': rows[-1]['at'],
            }
            for (c, s, k), rows in timeline.items()
        ],
        'interpretation': 'Yardımsız kontrol başarısı ve gecikmeli hatırlama ayrı ölçülür. Her konu yalnız gösterilen kelimelerle temsil edilir; tek kelimeden bütün konuya genelleme yapılmaz.',
    }
