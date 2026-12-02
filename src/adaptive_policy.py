"""Adaptive multimodal policy for EN->ES Intelligent Tutoring System (v2).

Implements:
- 4-modality dispatch (reverse_translate, listen, speak, visual),
- Confidence-blended softmax allocation over cluster centroids & 6D profiles,
- Continuous Learning Zone (p*=0.70) U_new / asymmetric U_rev(p, dt) + forgetting urgency,
- +0.35 CV visual_review_queue priority bonus & minimal UX guards,
- Spanish diacritic-folding & Levenshtein<=1 non-punitive spelling coaching,
- CV Cosine k-NN Visual Distractor selection & plain-English dt formatting.
"""
from __future__ import annotations

import math
import uuid

from speech_scoring import levenshtein_distance, normalize_spanish_text, strip_spanish_article

TEXT = 'reverse_translate'
LISTEN = 'listen'
SPEAK = 'speak'
VISUAL = 'visual'
ALL_MODALITIES = (TEXT, LISTEN, SPEAK, VISUAL)


_SPANISH_ARTICLES_SET = {'el', 'la', 'los', 'las', 'un', 'una', 'unos', 'unas'}
_ARTICLE_GROUPS = {
    'el': 'masc_sg',
    'un': 'masc_sg',
    'la': 'fem_sg',
    'una': 'fem_sg',
    'los': 'masc_pl',
    'unos': 'masc_pl',
    'las': 'fem_pl',
    'unas': 'fem_pl',
}
_SEMANTIC_ACCENT_PAIRS = {
    'papa': 'papá',
    'papá': 'papa',
}


def evaluate_spanish_text_answer(submitted: str, word: dict) -> dict:
    """Grade typed Spanish answer with article validation, minimal-pair protection, accent folding, and typo coaching."""
    raw_sub = submitted.strip().lower().strip('.,!?;:"\'¡¿ ')
    target_word = str(word['target_word']).strip()
    article = str(word.get('article') or '').strip()
    raw_target = target_word.lower()
    raw_with_article = f'{article} {raw_target}'.strip().lower() if article else raw_target

    if raw_sub == raw_target or (article and raw_sub == raw_with_article):
        return {
            'correct': 1,
            'match_kind': 'exact',
            'hint': None,
        }

    tokens = raw_sub.split()
    typed_art = tokens[0] if (len(tokens) >= 2 and tokens[0] in _SPANISH_ARTICLES_SET) else None
    raw_stem = ' '.join(tokens[1:]) if typed_art else raw_sub
    norm_stem = normalize_spanish_text(raw_stem)
    norm_sub_full = normalize_spanish_text(submitted)
    norm_target = normalize_spanish_text(target_word)

    # Reject conflicting gender/number Spanish article (e.g., "el mesa" for "la mesa")
    if typed_art and article and norm_stem == norm_target:
        exp_grp = _ARTICLE_GROUPS.get(article.lower())
        got_grp = _ARTICLE_GROUPS.get(typed_art)
        if exp_grp and got_grp and exp_grp != got_grp:
            return {
                'correct': 0,
                'match_kind': 'article_mismatch',
                'hint': f'Wrong Spanish article ("{typed_art}"). Expected "{article} {target_word}".',
            }

    # Protect semantic minimal pairs where an accent changes lexical meaning (e.g., papa vs papá)
    paired_other = _SEMANTIC_ACCENT_PAIRS.get(raw_target)
    if paired_other and raw_stem == paired_other:
        return {
            'correct': 0,
            'match_kind': 'accent_meaning_mismatch',
            'hint': f'Accent changes meaning: "{raw_stem}" is a different word from "{target_word}".',
        }

    if norm_stem == norm_target or norm_sub_full == norm_target:
        differs_in_diacritics = raw_stem != raw_target
        return {
            'correct': 1,
            'match_kind': 'accent_hint' if differs_in_diacritics else 'exact',
            'hint': f'Accepted! Notice the exact Spanish accent spelling: "{target_word}".' if differs_in_diacritics else None,
        }

    if len(norm_target) >= 4 and (
        levenshtein_distance(norm_stem, norm_target) == 1
        or levenshtein_distance(norm_sub_full, norm_target) == 1
    ):
        return {
            'correct': 0,
            'match_kind': 'close_typo',
            'hint': f'Very close spelling (off by 1 letter). Expected "{target_word}".',
        }

    return {
        'correct': 0,
        'match_kind': 'incorrect',
        'hint': None,
    }


def format_dt_label(dt_days: float | None) -> str:
    """Convert elapsed time in days to human-readable English context."""
    if dt_days is None:
        return 'First encounter'
    dt = max(0.0, float(dt_days))
    mins = dt * 1440.0
    if mins < 1.0:
        return 'Just now'
    if mins < 60.0:
        return f'{int(round(mins))} min ago'
    hours = dt * 24.0
    if hours < 24.0:
        return f'{hours:.1f} hours ago'
    return f'{dt:.1f} days ago'


def format_half_life_label(half_life_days: float | None) -> str:
    """Format Extended HLR predicted half-life h in plain English."""
    if half_life_days is None:
        return 'Baseline'
    h = max(0.0, float(half_life_days))
    hours = h * 24.0
    if hours < 1.0:
        return f'{int(round(h * 1440.0))} min'
    if hours < 36.0:
        return f'{hours:.1f} hours'
    return f'{h:.1f} days'


def build_diagnostic_plan(catalog: dict, selected_topics: list[str]) -> list[dict]:
    """Build deterministic 12-question baseline cross-balanced across selected topics and Text/Listen formats."""
    by_topic = {
        tid: [w for w in catalog['words'] if w['topic_id'] == tid]
        for tid in selected_topics
    }
    plan = []
    cursors = {tid: 0 for tid in selected_topics}
    topic_fmt_counts = {tid: {TEXT: 0, LISTEN: 0} for tid in selected_topics}
    global_fmt_counts = {TEXT: 0, LISTEN: 0}
    t_idx = 0
    while len(plan) < 12:
        tid = selected_topics[t_idx % len(selected_topics)]
        words_in_topic = by_topic[tid]
        pos = cursors[tid]
        if pos < len(words_in_topic):
            t_cnt = topic_fmt_counts[tid]
            if t_cnt[TEXT] != t_cnt[LISTEN]:
                mode = TEXT if t_cnt[TEXT] < t_cnt[LISTEN] else LISTEN
            else:
                mode = TEXT if global_fmt_counts[TEXT] <= global_fmt_counts[LISTEN] else LISTEN
            plan.append({'word_id': words_in_topic[pos]['id'], 'format': mode})
            cursors[tid] += 1
            topic_fmt_counts[tid][mode] += 1
            global_fmt_counts[mode] += 1
        t_idx += 1
        if t_idx > 120:
            break
    return plan


def _sigmoid(x: float) -> float:
    x_c = max(-20.0, min(20.0, float(x)))
    return 1.0 / (1.0 + math.exp(-x_c))


def _interleave(count_a: int, label_a: str, count_b: int, label_b: str) -> list[str]:
    total = count_a + count_b
    out = []
    rem_a, rem_b = count_a, count_b
    acc_a, acc_b = 0, 0
    for _ in range(total):
        acc_a += count_a
        acc_b += count_b
        if rem_a > 0 and (rem_b == 0 or acc_a >= acc_b):
            out.append(label_a)
            rem_a -= 1
            acc_a -= total
        else:
            out.append(label_b)
            rem_b -= 1
            acc_b -= total
    return out


def _modality_score(v: dict, priors: dict) -> float:
    """Listening strength minus Writing strength, each measured against the population prior.

    Positive -> listening is relatively stronger, so Writing needs more practice.
    Centering on the priors removes the built-in difficulty gap between the two
    SLAM exercise types (listening items are easier on average).
    """
    return (
        (float(v['listen_accuracy']) - float(priors['listen_accuracy']))
        - (float(v['text_accuracy']) - float(priors['text_accuracy']))
    )


def _review_score(v: dict, priors: dict) -> tuple[float, float, float]:
    """Review need: readiness gap below the population prior + extra benefit from repetition."""
    ready_v = 0.45 * v['temporal_retention'] + 0.35 * v['hard_word_accuracy'] + 0.20 * v['session_stability']
    ready_mu = (
        0.45 * float(priors['temporal_retention'])
        + 0.35 * float(priors['hard_word_accuracy'])
        + 0.20 * float(priors['session_stability'])
    )
    score = (ready_mu - ready_v) + 0.35 * max(0.0, v['repeat_improvement'] - float(priors['repeat_improvement']))
    return score, ready_v, ready_mu


PLAN_GAIN = 12.0


def compute_round_plan(profile: dict, priors: dict, has_visual_queue: bool = False) -> dict:
    """Compute the 6-slot multimodal Practice Round with one group/learner blending rule.

    Both decisions (Writing vs Listening, Review vs New) use the same principle:
        p = (1 - confidence) * p_from_group_center + confidence * p_from_own_profile
    With little evidence the learner's K-Means group decides; as answers
    accumulate the learner's own profile takes over.
    """
    conf = max(0.0, min(1.0, float(profile.get('confidence', 0.0))))
    shrunk = profile['shrunk']
    group_info = profile.get('group') or {}
    c_group = group_info.get('center_original') or priors
    own = {dim: float(shrunk[dim]) for dim in priors}
    grp = {dim: float(c_group[dim]) for dim in priors}
    w_group = 1.0 - conf

    # Writing vs Listening across the 4 core slots (+ 1 Speak + 1 Visual = 6 total)
    p_text_group = _sigmoid(PLAN_GAIN * _modality_score(grp, priors))
    p_text_own = _sigmoid(PLAN_GAIN * _modality_score(own, priors))
    p_text = w_group * p_text_group + conf * p_text_own
    n_text = max(1, min(3, int(round(4.0 * p_text))))
    n_listen = 4 - n_text
    n_speak = 1
    n_visual = 1

    # Review vs New across all 6 slots
    s_rev_group, ready_group, ready_mu = _review_score(grp, priors)
    s_rev_own, ready_own, _ = _review_score(own, priors)
    p_rev = w_group * _sigmoid(PLAN_GAIN * s_rev_group) + conf * _sigmoid(PLAN_GAIN * s_rev_own)
    n_review = max(1, min(5, int(round(6.0 * p_rev))))
    n_new = 6 - n_review

    # Values used only for the explanation text (same blend as the decisions)
    v = {dim: w_group * grp[dim] + conf * own[dim] for dim in priors}
    ready_v = w_group * ready_group + conf * ready_own

    # Interleave core Text & Listen formats into indices [0, 1, 3, 5]; place Speak at 2 and Visual at 4
    core_formats = _interleave(n_text, TEXT, n_listen, LISTEN)
    formats = [core_formats[0], core_formats[1], SPEAK, core_formats[2], VISUAL, core_formats[3]]

    if has_visual_queue:
        tail_cats = _interleave(max(0, n_review - 1), 'review', n_new, 'new')
        categories = ['review'] + tail_cats
    else:
        categories = _interleave(n_review, 'review', n_new, 'new')

    slots = [
        {
            'position': idx + 1,
            'format': fmt,
            'category': cat,
            'state': 'now' if idx == 0 else 'todo',
        }
        for idx, (fmt, cat) in enumerate(zip(formats, categories))
    ]

    mod_driver = (
        f"Listening ({v['listen_accuracy']*100:.0f}% vs typical {float(priors['listen_accuracy'])*100:.0f}%) trails "
        f"Writing ({v['text_accuracy']*100:.0f}% vs typical {float(priors['text_accuracy'])*100:.0f}%), adding extra Listening focus"
        if n_listen > n_text
        else (
            f"Writing ({v['text_accuracy']*100:.0f}% vs typical {float(priors['text_accuracy'])*100:.0f}%) trails "
            f"Listening ({v['listen_accuracy']*100:.0f}% vs typical {float(priors['listen_accuracy'])*100:.0f}%), adding extra Writing focus"
            if n_text > n_listen
            else 'Writing and Listening are balanced'
        )
    )
    rev_driver = (
        f'readiness ({ready_v*100:.0f}% vs {ready_mu*100:.0f}% prior) prioritizes Review reinforcement'
        if n_review > n_new
        else (
            f'strong retention readiness ({ready_v*100:.0f}%) unlocks extra New Spanish words'
            if n_new > n_review
            else f'balanced {n_review} Review / {n_new} New pacing'
        )
    )
    rationale = (
        f"Profile Confidence {conf*100:.0f}% (Provisional Group: {group_info.get('title', 'Unassigned')}; "
        f"plan weight {w_group*100:.0f}% group / {conf*100:.0f}% your own answers): "
        f"{mod_driver}; {rev_driver}. Includes 1 Speak and 1 Visual card."
    )

    return {
        'text': n_text,
        'listen': n_listen,
        'speak': n_speak,
        'visual': n_visual,
        'review': n_review,
        'new': n_new,
        'p_text': round(p_text, 4),
        'p_review': round(p_rev, 4),
        'group_weight': round(w_group, 4),
        'p_text_group': round(p_text_group, 4),
        'p_text_own': round(p_text_own, 4),
        'p_review_group': round(_sigmoid(PLAN_GAIN * s_rev_group), 4),
        'p_review_own': round(_sigmoid(PLAN_GAIN * s_rev_own), 4),
        'confidence': round(conf, 4),
        'readiness': round(ready_v, 4),
        'readiness_prior': round(ready_mu, 4),
        'slots': slots,
        'rationale': rationale,
    }


def compute_word_utility(
    p_correct: float,
    category: str,
    dt_days: float | None,
    half_life_days: float | None = None,
    in_visual_queue: bool = False,
    hesitation_score: float = 0.0,
    uncertainty_bonus: float = 0.0,
    co_error_bonus: float = 0.0,
) -> dict:
    """Compute Learning Zone utility U_new(p*=0.70) or asymmetric U_rev(p, dt) + Kademe 2 multi-task signals."""
    p = max(1e-6, min(1.0 - 1e-6, float(p_correct)))
    unc_b = max(0.0, float(uncertainty_bonus))
    coe_b = max(0.0, float(co_error_bonus))
    if category == 'new':
        lz = math.exp(-((p - 0.70) ** 2) / (2.0 * (0.20 ** 2)))
        total_new = lz + 0.5 * unc_b + 0.5 * coe_b
        return {
            'total': float(total_new),
            'learning_zone': float(lz),
            'repair_need': 0.0,
            'urgency_bonus': 0.0,
            'visual_bonus': 0.0,
            'hesitation_bonus': 0.0,
            'uncertainty_bonus': float(0.5 * unc_b),
            'co_error_bonus': float(0.5 * coe_b),
        }

    sigma = 0.14 if p > 0.70 else 0.45
    lz = math.exp(-((p - 0.70) ** 2) / (2.0 * (sigma ** 2)))
    repair = 1.0 - p
    dt = max(0.0, float(dt_days)) if dt_days is not None else 0.0
    # Combine elapsed time urgency (up to 60d log horizon) with Extended HLR decay urgency
    dt_urg = min(1.0, math.log1p(dt) / math.log1p(60.0))
    if half_life_days is not None and half_life_days > 0:
        hl_urg = min(1.0, dt / max(0.1, float(half_life_days) * 2.0))
        urgency = max(dt_urg, 0.5 * dt_urg + 0.5 * hl_urg)
    else:
        urgency = dt_urg

    visual_bonus = 0.35 if in_visual_queue else 0.0
    hesitation_bonus = 0.10 * max(0.0, min(1.0, float(hesitation_score)))
    total = 0.55 * lz + 0.25 * repair + 0.20 * urgency + visual_bonus + hesitation_bonus + unc_b + coe_b
    return {
        'total': float(total),
        'learning_zone': float(lz),
        'repair_need': float(repair),
        'urgency_bonus': float(urgency),
        'visual_bonus': float(visual_bonus),
        'hesitation_bonus': float(hesitation_bonus),
        'uncertainty_bonus': float(unc_b),
        'co_error_bonus': float(coe_b),
    }


def pick_visual_distractors(
    word_id: str,
    vision_bundle: dict,
    allowed_word_ids: set[str] | None = None,
    k: int = 3,
) -> list[dict]:
    """Select top-k hard-negative Cosine k-NN neighbors for a target visual card."""
    nb_entry = vision_bundle['neighbors'].get(word_id, {})
    chosen = []
    seen = {word_id}

    for tier in ('same_topic', 'global'):
        for item in nb_entry.get(tier, []):
            cand_id = item['word_id']
            if cand_id in seen:
                continue
            if allowed_word_ids is not None and cand_id not in allowed_word_ids:
                continue
            chosen.append({
                'word_id': cand_id,
                'cosine_similarity': float(item['cosine_similarity']),
                'source': tier,
            })
            seen.add(cand_id)
            if len(chosen) >= k:
                break
        if len(chosen) >= k:
            break

    # Fallback across all topic neighbors ignoring topic filter if selected topic has <4 words
    if len(chosen) < k:
        for item in nb_entry.get('global', []):
            cand_id = item['word_id']
            if cand_id in seen:
                continue
            chosen.append({
                'word_id': cand_id,
                'cosine_similarity': float(item['cosine_similarity']),
                'source': 'global_fallback',
            })
            seen.add(cand_id)
            if len(chosen) >= k:
                break

    options = [{'word_id': word_id, 'cosine_similarity': 1.0, 'source': 'target'}] + chosen[:k]
    options.sort(key=lambda item: uuid.uuid5(uuid.NAMESPACE_DNS, f'{word_id}:{item["word_id"]}').hex)
    return options
