"""Throwaway prototype (Ticket 04): controlled bake-off comparing v1 LR12, DAS3H-LR,
Extended HLR, and monotonic HistGradientBoosting on slam200 cold-start GroupKFold and DEV.

STRICTLY NEVER opens test_exercises.jsonl or modifies v1 / midterm artifacts.
"""
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
import json
import math
import os
import time
import warnings

import numpy as np
import pandas as pd
from scipy import optimize, sparse
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from compare_dev_baselines import calibration_bins, evaluate, read_exercises
from experimental_features import (
    FORMAT_FEATURES,
    RECENT_FEATURES,
    ExperimentalHistory,
    experimental_features_before_answer,
    observe_experimental_exercise,
)
from features import CATEGORICAL_FEATURES, FEATURES, NUMERIC_FEATURES

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/prototype_supervised_bakeoff'
CATALOG_PATH = ROOT / 'data/prototype/catalog.json'

WINDOWS = (('1h', 1.0 / 24.0), ('1d', 1.0), ('7d', 7.0), ('all', math.inf))
EPS = 1e-7
LN2 = math.log(2.0)
H_MIN = 15.0 / (24.0 * 60.0)  # 15 minutes in days
H_MAX = 274.0                 # ~9 months in days
LOG2_H_MIN = math.log2(H_MIN)
LOG2_H_MAX = math.log2(H_MAX)
H_RANGE = LOG2_H_MAX - LOG2_H_MIN

V1_LR12_COLS = FEATURES + FORMAT_FEATURES + RECENT_FEATURES
V1_LR12_NUM = NUMERIC_FEATURES + FORMAT_FEATURES + RECENT_FEATURES

DAS3H_WIN_COLS = [
    f'das3h_{lvl}_{stat}_{w}'
    for lvl in ('w', 'wf')
    for w, _ in WINDOWS
    for stat in ('wins', 'att')
]

TEMPORAL_SHARED_NUM = [
    'is_unseen_word',
    'is_unseen_wf',
    'log1p_dt_word',
    'log1p_dt_wf',
    'prev_word_correct',
    'prev_word_wrong',
    'prev_correct_x_log1p_dt_word',
    'prev_wrong_x_log1p_dt_word',
    'log1p_word_correct_streak',
    'log1p_dt_last_exercise',
    'is_first_exercise',
]

DAS3H_NUM_COLS = V1_LR12_NUM + TEMPORAL_SHARED_NUM + DAS3H_WIN_COLS
DAS3H_ALL_COLS = CATEGORICAL_FEATURES + DAS3H_NUM_COLS

HLR_STATIC_NUM_COLS = V1_LR12_NUM + [
    'is_unseen_word',
    'is_unseen_wf',
    'prev_word_correct',
    'prev_word_wrong',
    'log1p_word_correct_streak',
    'log1p_dt_last_exercise',
    'is_first_exercise',
]
HLR_STATIC_ALL_COLS = CATEGORICAL_FEATURES + HLR_STATIC_NUM_COLS

HLR_MEMORY_COLS = [
    'format_is_listen',
    'log1p_prior_word_correct',
    'log1p_prior_word_wrong',
    'log1p_prior_wf_correct',
    'log1p_prior_wf_wrong',
    'prev_word_correct',
    'prev_word_wrong',
    'log1p_word_correct_streak',
    'prior_accuracy_smoothed',
    'oof_word_acc_smoothed',
]

# Omit log1p_dt_* and prev_*_x_log1p_dt_word from HGB so monotonic_cst=-1 on dt_* cannot be bypassed.
HGB_NUM_COLS = (
    V1_LR12_NUM
    + [
        'dt_word_days',
        'dt_wf_days',
        'is_unseen_word',
        'is_unseen_wf',
        'prev_word_correct',
        'prev_word_wrong',
        'log1p_word_correct_streak',
        'log1p_dt_last_exercise',
        'is_first_exercise',
    ]
    + DAS3H_WIN_COLS
    + ['oof_word_acc_smoothed', 'oof_wf_acc_smoothed', 'log1p_oof_word_count']
)
HGB_ALL_COLS = ['format'] + HGB_NUM_COLS
HGB_MONOTONIC = {
    col: (-1 if col in ('dt_word_days', 'dt_wf_days') else 0)
    for col in HGB_ALL_COLS
}


@dataclass
class TemporalHistory(ExperimentalHistory):
    has_prior_exercise: bool = False
    word_events: dict = field(default_factory=lambda: defaultdict(list))
    wf_events: dict = field(default_factory=lambda: defaultdict(list))
    word_streak: dict = field(default_factory=lambda: defaultdict(int))


def _window_stats(events, total_count, total_wins, current_day):
    w1h = a1h = w1d = a1d = w7d = a7d = 0
    for ev_day, ev_cor in reversed(events):
        dt = current_day - ev_day
        if dt > 7.0 + 1e-12:
            break
        a7d += 1
        w7d += ev_cor
        if dt <= 1.0 + 1e-12:
            a1d += 1
            w1d += ev_cor
            if dt <= (1.0 / 24.0) + 1e-12:
                a1h += 1
                w1h += ev_cor
    return {
        '1h': (w1h, a1h),
        '1d': (w1d, a1d),
        '7d': (w7d, a7d),
        'all': (total_wins, total_count),
    }


def temporal_features_before_answer(history: TemporalHistory, word: str, mode: str, day: float):
    row = experimental_features_before_answer(history, word, mode)
    w_events = history.word_events.get(word, [])
    wf_events = history.wf_events.get((word, mode), [])
    w_cnt, w_cor = history.words.get(word, (0, 0))
    wf_cnt, wf_cor = history.word_formats.get((word, mode), (0, 0))

    is_unseen_word = int(w_cnt == 0)
    is_unseen_wf = int(wf_cnt == 0)

    if is_unseen_word:
        dt_word = math.nan
        log_dt_word = 0.0
        prev_cor = 0
        prev_wrg = 0
        streak = 0
    else:
        dt_word = max(0.0, day - w_events[-1][0])
        log_dt_word = math.log1p(dt_word)
        last_c = w_events[-1][1]
        prev_cor = int(last_c == 1)
        prev_wrg = int(last_c == 0)
        streak = history.word_streak.get(word, 0)

    if is_unseen_wf:
        dt_wf = math.nan
        log_dt_wf = 0.0
    else:
        dt_wf = max(0.0, day - wf_events[-1][0])
        log_dt_wf = math.log1p(dt_wf)

    is_first_ex = int(not history.has_prior_exercise)
    dt_last_ex = 0.0 if is_first_ex else max(0.0, day - history.last_day)

    row.update({
        'format_is_listen': int(mode == 'listen'),
        'is_unseen_word': is_unseen_word,
        'is_unseen_wf': is_unseen_wf,
        'dt_word_days': dt_word,
        'dt_wf_days': dt_wf,
        'log1p_dt_word': log_dt_word,
        'log1p_dt_wf': log_dt_wf,
        'prev_word_correct': prev_cor,
        'prev_word_wrong': prev_wrg,
        'prev_correct_x_log1p_dt_word': prev_cor * log_dt_word,
        'prev_wrong_x_log1p_dt_word': prev_wrg * log_dt_word,
        'log1p_word_correct_streak': math.log1p(streak),
        'log1p_dt_last_exercise': math.log1p(dt_last_ex),
        'is_first_exercise': is_first_ex,
        'log1p_prior_word_correct': math.log1p(w_cor),
        'log1p_prior_word_wrong': math.log1p(w_cnt - w_cor),
        'log1p_prior_wf_correct': math.log1p(wf_cor),
        'log1p_prior_wf_wrong': math.log1p(wf_cnt - wf_cor),
    })

    w_win = _window_stats(w_events, w_cnt, w_cor, day)
    wf_win = _window_stats(wf_events, wf_cnt, wf_cor, day)
    for w_name, _ in WINDOWS:
        ww, wa = w_win[w_name]
        row[f'das3h_w_wins_{w_name}'] = math.log1p(ww)
        row[f'das3h_w_att_{w_name}'] = math.log1p(wa)
        fw, fa = wf_win[w_name]
        row[f'das3h_wf_wins_{w_name}'] = math.log1p(fw)
        row[f'das3h_wf_att_{w_name}'] = math.log1p(fa)
    return row


def observe_temporal_exercise(exercise, history: TemporalHistory):
    observe_experimental_exercise(exercise, history)
    day = exercise['days']
    mode = exercise['source_format']
    for token in exercise['tokens']:
        word = token['word_key']
        c = token['correct']
        history.word_events[word].append((day, c))
        history.wf_events[(word, mode)].append((day, c))
        history.word_streak[word] = history.word_streak[word] + 1 if c == 1 else 0
    history.has_prior_exercise = True


def build_temporal_split(split: str, histories: dict):
    rows, labels, meta = [], [], []
    seen_exercises = set()
    learner_target_counts = defaultdict(int)
    learner_ex_counts = defaultdict(int)
    for ex in read_exercises(split):
        ex_id = ex['exercise_id']
        assert ex_id not in seen_exercises
        seen_exercises.add(ex_id)
        lid = ex['learner_id']
        if split == 'dev':
            assert lid in histories
        history = histories[lid]
        ex_idx = learner_ex_counts[lid]
        cover30 = learner_target_counts[lid] < 30
        day = ex['days']
        mode = ex['source_format']
        for tok in ex['tokens']:
            t_idx = learner_target_counts[lid]
            rows.append(temporal_features_before_answer(history, tok['word_key'], mode, day))
            labels.append(tok['correct'])
            meta.append({
                'learner_id': lid,
                'exercise_id': ex_id,
                'instance_id': tok['instance_id'],
                'learner_target_idx': t_idx,
                'learner_ex_idx': ex_idx,
                'is_strict30': t_idx < 30,
                'is_cover30': cover30,
            })
            learner_target_counts[lid] += 1
        learner_ex_counts[lid] += 1
        observe_temporal_exercise(ex, history)
    df = pd.DataFrame(rows)
    y = np.asarray(labels, dtype=np.int8)
    meta_df = pd.DataFrame(meta)
    return df, y, meta_df


def fit_word_stats(words, formats, y):
    global_rate = float(np.mean(y))
    w_stats = defaultdict(lambda: [0, 0])
    wf_stats = defaultdict(lambda: [0, 0])
    for w, f, c in zip(words, formats, y.tolist()):
        ws = w_stats[w]
        ws[0] += 1
        ws[1] += c
        wfs = wf_stats[(w, f)]
        wfs[0] += 1
        wfs[1] += c
    return {'global_rate': global_rate, 'word': dict(w_stats), 'wf': dict(wf_stats)}


def transform_word_stats(words, formats, stats, m=10.0):
    g = stats['global_rate']
    w_map = stats['word']
    wf_map = stats['wf']
    n = len(words)
    w_acc = np.empty(n, dtype=np.float64)
    wf_acc = np.empty(n, dtype=np.float64)
    w_log_cnt = np.empty(n, dtype=np.float64)
    for i, (w, f) in enumerate(zip(words, formats)):
        wc, ws = w_map.get(w, (0, 0))
        wa = (ws + m * g) / (wc + m)
        wfc, wfs = wf_map.get((w, f), (0, 0))
        wfa = (wfs + m * wa) / (wfc + m)
        w_acc[i] = wa
        wf_acc[i] = wfa
        w_log_cnt[i] = math.log1p(wc)
    return w_acc, wf_acc, w_log_cnt


def add_oof_word_difficulty(train_df, train_y, train_learners, eval_df=None, m=10.0, n_splits=5):
    words_tr = train_df['target_word'].tolist()
    fmts_tr = train_df['format'].tolist()
    n = len(train_df)
    oof_w = np.empty(n, dtype=np.float64)
    oof_wf = np.empty(n, dtype=np.float64)
    oof_cnt = np.empty(n, dtype=np.float64)
    gkf = GroupKFold(n_splits=n_splits)
    for tr_idx, va_idx in gkf.split(train_df, train_y, groups=train_learners):
        st = fit_word_stats(
            [words_tr[i] for i in tr_idx],
            [fmts_tr[i] for i in tr_idx],
            train_y[tr_idx],
        )
        wa, wfa, lc = transform_word_stats(
            [words_tr[i] for i in va_idx],
            [fmts_tr[i] for i in va_idx],
            st,
            m=m,
        )
        oof_w[va_idx] = wa
        oof_wf[va_idx] = wfa
        oof_cnt[va_idx] = lc

    tr_out = train_df.copy()
    tr_out['oof_word_acc_smoothed'] = oof_w
    tr_out['oof_wf_acc_smoothed'] = oof_wf
    tr_out['log1p_oof_word_count'] = oof_cnt

    if eval_df is None:
        return tr_out, None

    full_st = fit_word_stats(words_tr, fmts_tr, train_y)
    eva, evfa, evlc = transform_word_stats(
        eval_df['target_word'].tolist(), eval_df['format'].tolist(), full_st, m=m
    )
    ev_out = eval_df.copy()
    ev_out['oof_word_acc_smoothed'] = eva
    ev_out['oof_wf_acc_smoothed'] = evfa
    ev_out['log1p_oof_word_count'] = evlc
    return tr_out, ev_out, full_st


def _sigmoid(z):
    z = np.clip(z, -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-z))


def _logit(q):
    q = min(max(float(q), 1e-6), 1.0 - 1e-6)
    return math.log(q / (1.0 - q))


class ExtendedHLR:
    def __init__(self, lam0=1.0, lam_h=1.0, maxiter=300):
        self.lam0 = float(lam0)
        self.lam_h = float(lam_h)
        self.maxiter = int(maxiter)

    def _build_preprocessors(self):
        self.prep_static = ColumnTransformer(
            [
                ('categorical', OneHotEncoder(handle_unknown='ignore', sparse_output=True, dtype=np.float64), CATEGORICAL_FEATURES),
                ('numeric', StandardScaler(), HLR_STATIC_NUM_COLS),
            ],
            sparse_threshold=1.0,
        )
        self.scaler_mem = StandardScaler()

    @staticmethod
    def _loss_and_grad(params, X_s, X_m, dt_eff, y, lam0, lam_h):
        n, d_s = X_s.shape
        b0 = params[0]
        w0 = params[1 : 1 + d_s]
        bh = params[1 + d_s]
        wh = params[2 + d_s :]

        z0 = b0 + X_s.dot(w0)
        p0 = _sigmoid(z0)
        zm = bh + X_m.dot(wh)
        u = _sigmoid(zm)
        h = np.exp2(LOG2_H_MIN + H_RANGE * u)
        decay = np.exp(-LN2 * dt_eff / h)
        p_raw = p0 * decay
        p = np.clip(p_raw, EPS, 1.0 - EPS)

        bce = -np.mean(y * np.log(p) + (1.0 - y) * np.log1p(-p))
        reg = (lam0 / (2.0 * n)) * float(np.dot(w0, w0)) + (lam_h / (2.0 * n)) * float(np.dot(wh, wh))
        loss = float(bce + reg)

        active = ((p_raw > EPS) & (p_raw < 1.0 - EPS)).astype(np.float64)
        inv_1mp = 1.0 / np.maximum(1.0 - p, EPS)
        gz0_decay = ((p - y) * inv_1mp) * (1.0 - p0) / n
        gz0_nodecay = (p - y) / n
        gz0 = np.where(dt_eff == 0.0, gz0_nodecay, gz0_decay) * active

        gzm = (
            ((p - y) * inv_1mp)
            * ((LN2 * LN2 * H_RANGE * dt_eff) / h)
            * (u * (1.0 - u))
            / n
        ) * active

        grad_b0 = float(np.sum(gz0))
        grad_w0 = np.asarray(X_s.T.dot(gz0)).ravel() + (lam0 / n) * w0
        grad_bh = float(np.sum(gzm))
        grad_wh = (X_m.T @ gzm) + (lam_h / n) * wh

        grad = np.concatenate([[grad_b0], grad_w0, [grad_bh], grad_wh])
        return loss, grad

    def fit(self, df, y):
        self._build_preprocessors()
        X_s = sparse.csr_matrix(self.prep_static.fit_transform(df[HLR_STATIC_ALL_COLS]), dtype=np.float64)
        X_m = np.asarray(self.scaler_mem.fit_transform(df[HLR_MEMORY_COLS]), dtype=np.float64)
        dt_eff = np.where(
            df['is_unseen_word'].to_numpy() == 1,
            0.0,
            np.maximum(0.0, np.nan_to_num(df['dt_word_days'].to_numpy(dtype=np.float64), nan=0.0)),
        )
        y_f = np.asarray(y, dtype=np.float64)

        warm = LogisticRegression(C=1.0 / self.lam0, solver='lbfgs', max_iter=500, tol=1e-4, random_state=42)
        warm.fit(X_s, y)
        b0_init = float(warm.intercept_[0])
        w0_init = warm.coef_[0].astype(np.float64)

        u_init = (math.log2(7.0) - LOG2_H_MIN) / H_RANGE
        bh_init = _logit(u_init)
        wh_init = np.zeros(X_m.shape[1], dtype=np.float64)

        params_init = np.concatenate([[b0_init], w0_init, [bh_init], wh_init])
        res = optimize.minimize(
            self._loss_and_grad,
            params_init,
            args=(X_s, X_m, dt_eff, y_f, self.lam0, self.lam_h),
            method='L-BFGS-B',
            jac=True,
            options={'maxiter': self.maxiter, 'ftol': 1e-9, 'gtol': 1e-6},
        )
        d_s = X_s.shape[1]
        self.b0_ = float(res.x[0])
        self.w0_ = res.x[1 : 1 + d_s].copy()
        self.bh_ = float(res.x[1 + d_s])
        self.wh_ = res.x[2 + d_s :].copy()
        self.opt_nit_ = int(res.nit)
        self.opt_success_ = bool(res.success)
        return self

    def predict_proba(self, df):
        X_s = sparse.csr_matrix(self.prep_static.transform(df[HLR_STATIC_ALL_COLS]), dtype=np.float64)
        X_m = np.asarray(self.scaler_mem.transform(df[HLR_MEMORY_COLS]), dtype=np.float64)
        dt_eff = np.where(
            df['is_unseen_word'].to_numpy() == 1,
            0.0,
            np.maximum(0.0, np.nan_to_num(df['dt_word_days'].to_numpy(dtype=np.float64), nan=0.0)),
        )
        p0 = _sigmoid(self.b0_ + X_s.dot(self.w0_))
        u = _sigmoid(self.bh_ + X_m @ self.wh_)
        h = np.exp2(LOG2_H_MIN + H_RANGE * u)
        decay = np.exp(-LN2 * dt_eff / h)
        p = np.clip(p0 * decay, EPS, 1.0 - EPS)
        return np.column_stack([1.0 - p, p])


def verify_extended_hlr_grad():
    rng = np.random.default_rng(7)
    n, d_s, d_m = 64, 8, 5
    X_s = sparse.csr_matrix(rng.normal(size=(n, d_s)))
    X_m = rng.normal(size=(n, d_m))
    dt_eff = np.where(rng.random(n) < 0.3, 0.0, rng.exponential(scale=1.5, size=n))
    y = rng.integers(0, 2, size=n).astype(np.float64)
    params = rng.normal(scale=0.3, size=1 + d_s + 1 + d_m)
    err = optimize.check_grad(
        lambda th: ExtendedHLR._loss_and_grad(th, X_s, X_m, dt_eff, y, 1.0, 0.5)[0],
        lambda th: ExtendedHLR._loss_and_grad(th, X_s, X_m, dt_eff, y, 1.0, 0.5)[1],
        params,
    )
    grad_norm = float(np.linalg.norm(ExtendedHLR._loss_and_grad(params, X_s, X_m, dt_eff, y, 1.0, 0.5)[1]))
    rel = err / max(grad_norm, 1e-12)
    assert rel < 1e-5, f'ExtendedHLR check_grad failed: err={err}, rel={rel}'
    return {'abs_err': float(err), 'rel_err': float(rel)}


def fit_v1_lr12(train_df, train_y):
    prep = ColumnTransformer(
        [
            ('categorical', OneHotEncoder(handle_unknown='ignore', sparse_output=True), CATEGORICAL_FEATURES),
            ('numeric', StandardScaler(), V1_LR12_NUM),
        ],
        sparse_threshold=1.0,
    )
    pipe = Pipeline([
        ('preprocessing', prep),
        ('classifier', LogisticRegression(C=1.0, solver='lbfgs', max_iter=1000, tol=1e-4, random_state=42)),
    ])
    pipe.fit(train_df[V1_LR12_COLS], train_y)
    return pipe


def fit_das3h_lr(train_df, train_y, learners, is_strict30):
    grid = [0.1, 0.3, 1.0, 3.0]
    inner_gkf = GroupKFold(n_splits=3)
    best_c, best_loss = None, math.inf
    c_scores = {}
    for c_val in grid:
        oof_p = np.empty(int(is_strict30.sum()), dtype=np.float64)
        oof_y = np.empty(int(is_strict30.sum()), dtype=np.int8)
        cursor = 0
        for itr, iva in inner_gkf.split(train_df, train_y, groups=learners):
            prep = ColumnTransformer(
                [
                    ('categorical', OneHotEncoder(handle_unknown='ignore', sparse_output=True), CATEGORICAL_FEATURES),
                    ('numeric', StandardScaler(), DAS3H_NUM_COLS),
                ],
                sparse_threshold=1.0,
            )
            pipe = Pipeline([
                ('preprocessing', prep),
                ('classifier', LogisticRegression(C=c_val, solver='lbfgs', max_iter=1000, tol=1e-4, random_state=42)),
            ])
            pipe.fit(train_df.iloc[itr][DAS3H_ALL_COLS], train_y[itr])
            va_mask = iva[is_strict30[iva]]
            probs = np.clip(pipe.predict_proba(train_df.iloc[va_mask][DAS3H_ALL_COLS])[:, 1], EPS, 1.0 - EPS)
            k = len(probs)
            oof_p[cursor : cursor + k] = probs
            oof_y[cursor : cursor + k] = train_y[va_mask]
            cursor += k
        loss = evaluate(oof_y[:cursor], oof_p[:cursor])['log_loss']
        c_scores[str(c_val)] = loss
        if loss < best_loss:
            best_loss, best_c = loss, c_val

    prep = ColumnTransformer(
        [
            ('categorical', OneHotEncoder(handle_unknown='ignore', sparse_output=True), CATEGORICAL_FEATURES),
            ('numeric', StandardScaler(), DAS3H_NUM_COLS),
        ],
        sparse_threshold=1.0,
    )
    final_pipe = Pipeline([
        ('preprocessing', prep),
        ('classifier', LogisticRegression(C=best_c, solver='lbfgs', max_iter=1000, tol=1e-4, random_state=42)),
    ])
    final_pipe.fit(train_df[DAS3H_ALL_COLS], train_y)
    return final_pipe, {'best_C': best_c, 'inner_cv_strict30_log_loss': c_scores}


def _prep_hgb_df(df):
    out = df[HGB_ALL_COLS].copy()
    out['format'] = pd.Categorical(out['format'], categories=['reverse_translate', 'listen'])
    return out


def fit_extended_hlr(train_df_oof, train_y, learners, is_strict30):
    grid = [(0.3, 1.0), (1.0, 0.1), (1.0, 1.0), (1.0, 10.0), (3.0, 1.0)]
    inner_gkf = GroupKFold(n_splits=3)
    best_cfg, best_loss = None, math.inf
    cfg_scores = {}

    # Precompute inner OOF difficulty per inner split to remain strictly leakage-free.
    inner_splits = []
    for itr, iva in inner_gkf.split(train_df_oof, train_y, groups=learners):
        tr_sub = train_df_oof.iloc[itr].reset_index(drop=True)
        va_sub = train_df_oof.iloc[iva].reset_index(drop=True)
        tr_sub_oof, va_sub_oof, _ = add_oof_word_difficulty(
            tr_sub, train_y[itr], learners[itr], va_sub, m=10.0, n_splits=3
        )
        va_strict_mask = is_strict30[iva]
        inner_splits.append((tr_sub_oof, train_y[itr], va_sub_oof.loc[va_strict_mask], train_y[iva][va_strict_mask]))

    for lam0, lam_h in grid:
        ps, ys = [], []
        for tr_sub, y_tr_sub, va_sub_s, y_va_s in inner_splits:
            m = ExtendedHLR(lam0=lam0, lam_h=lam_h, maxiter=300).fit(tr_sub, y_tr_sub)
            ps.append(m.predict_proba(va_sub_s)[:, 1])
            ys.append(y_va_s)
        loss = evaluate(np.concatenate(ys), np.concatenate(ps))['log_loss']
        cfg_scores[f'{lam0}_{lam_h}'] = loss
        if loss < best_loss:
            best_loss = loss
            best_cfg = (lam0, lam_h)

    model = ExtendedHLR(lam0=best_cfg[0], lam_h=best_cfg[1], maxiter=300).fit(train_df_oof, train_y)
    return model, {'best_lam0_lam_h': list(best_cfg), 'inner_cv_strict30_log_loss': cfg_scores, 'opt_nit': model.opt_nit_, 'opt_success': model.opt_success_}


def fit_hist_gbdt(train_df_oof, train_y, learners, is_strict30):
    grid = [
        (0.05, 15, 50, 1.0),
        (0.05, 31, 50, 1.0),
        (0.05, 31, 100, 5.0),
        (0.03, 15, 100, 5.0),
    ]
    inner_gkf = GroupKFold(n_splits=3)
    inner_splits = []
    for itr, iva in inner_gkf.split(train_df_oof, train_y, groups=learners):
        tr_sub = train_df_oof.iloc[itr].reset_index(drop=True)
        va_sub = train_df_oof.iloc[iva].reset_index(drop=True)
        tr_sub_oof, va_sub_oof, _ = add_oof_word_difficulty(
            tr_sub, train_y[itr], learners[itr], va_sub, m=10.0, n_splits=3
        )
        va_strict_mask = is_strict30[iva]
        inner_splits.append((
            _prep_hgb_df(tr_sub_oof),
            train_y[itr],
            _prep_hgb_df(va_sub_oof.loc[va_strict_mask]),
            train_y[iva][va_strict_mask],
        ))

    best_cfg, best_loss = None, math.inf
    cfg_scores = {}
    for lr, max_leaf, min_leaf, l2 in grid:
        ps, ys = [], []
        for X_tr, y_tr, X_va, y_va in inner_splits:
            clf = HistGradientBoostingClassifier(
                loss='log_loss',
                learning_rate=lr,
                max_leaf_nodes=max_leaf,
                min_samples_leaf=min_leaf,
                l2_regularization=l2,
                max_iter=300,
                early_stopping=True,
                validation_fraction=0.1,
                n_iter_no_change=15,
                categorical_features='from_dtype',
                monotonic_cst=HGB_MONOTONIC,
                random_state=42,
            )
            clf.fit(X_tr, y_tr)
            ps.append(np.clip(clf.predict_proba(X_va)[:, 1], EPS, 1.0 - EPS))
            ys.append(y_va)
        loss = evaluate(np.concatenate(ys), np.concatenate(ps))['log_loss']
        cfg_scores[f'lr{lr}_leaf{max_leaf}_min{min_leaf}_l2{l2}'] = loss
        if loss < best_loss:
            best_loss = loss
            best_cfg = (lr, max_leaf, min_leaf, l2)

    final_clf = HistGradientBoostingClassifier(
        loss='log_loss',
        learning_rate=best_cfg[0],
        max_leaf_nodes=best_cfg[1],
        min_samples_leaf=best_cfg[2],
        l2_regularization=best_cfg[3],
        max_iter=300,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=15,
        categorical_features='from_dtype',
        monotonic_cst=HGB_MONOTONIC,
        random_state=42,
    )
    final_clf.fit(_prep_hgb_df(train_df_oof), train_y)
    return final_clf, {'best_params': {'learning_rate': best_cfg[0], 'max_leaf_nodes': best_cfg[1], 'min_samples_leaf': best_cfg[2], 'l2_regularization': best_cfg[3]}, 'n_iter': int(final_clf.n_iter_), 'inner_cv_strict30_log_loss': cfg_scores}


def paired_bootstrap_all(learner_ids, y, preds):
    _, inverse = np.unique(learner_ids, return_inverse=True)
    n_learners = int(inverse.max() + 1)
    counts = np.bincount(inverse)
    rng = np.random.default_rng(42)
    weights = rng.multinomial(n_learners, np.full(n_learners, 1.0 / n_learners), size=2000)
    denom = weights @ counts
    losses = {k: -(y * np.log(p) + (1.0 - y) * np.log1p(-p)) for k, p in preds.items()}
    names = list(preds.keys())
    out = {}
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            diff = losses[a] - losses[b]  # >0 means b has lower log_loss than a
            per_l = np.bincount(inverse, weights=diff)
            samples = (weights @ per_l) / denom
            out[f'{a}__minus__{b}'] = {
                'mean_diff': float(diff.mean()),
                'ci95': [float(x) for x in np.quantile(samples, [0.025, 0.975])],
            }
    return out


def predict_model(name, model, df):
    if name == 'v1_lr12':
        p = model.predict_proba(df[V1_LR12_COLS])[:, 1]
    elif name == 'das3h_lr':
        p = model.predict_proba(df[DAS3H_ALL_COLS])[:, 1]
    elif name == 'extended_hlr':
        p = model.predict_proba(df)[:, 1]
    elif name == 'hist_gbdt':
        p = model.predict_proba(_prep_hgb_df(df))[:, 1]
    else:
        raise ValueError(name)
    return np.clip(p, EPS, 1.0 - EPS)


def benchmark_latency(models, sample_48_df):
    sample_1_df = sample_48_df.iloc[[0]].copy()
    if 'format' in sample_1_df and isinstance(sample_48_df['format'].dtype, pd.CategoricalDtype):
        pass
    lat = {}
    for name, model in models.items():
        # Warmup
        _ = predict_model(name, model, sample_48_df)
        t48, t1 = [], []
        for _ in range(100):
            s = time.perf_counter()
            _ = predict_model(name, model, sample_48_df)
            t48.append((time.perf_counter() - s) * 1000.0)
            s = time.perf_counter()
            _ = predict_model(name, model, sample_1_df)
            t1.append((time.perf_counter() - s) * 1000.0)
        lat[name] = {
            'batch48_median_ms': float(np.median(t48)),
            'batch48_p95_ms': float(np.quantile(t48, 0.95)),
            'single1_median_ms': float(np.median(t1)),
        }
    return lat


def synthetic_forgetting_audit(models, full_stats, catalog_words):
    deltas = [0.0, 10.0 / 1440.0, 1.0 / 24.0, 6.0 / 24.0, 1.0, 3.0, 7.0, 14.0]

    def make_eval_df(rows):
        df = pd.DataFrame(rows)
        wa, wfa, lc = transform_word_stats(df['target_word'].tolist(), df['format'].tolist(), full_stats, m=10.0)
        df['oof_word_acc_smoothed'] = wa
        df['oof_wf_acc_smoothed'] = wfa
        df['log1p_oof_word_count'] = lc
        return df

    # 1. Cold start unseen across 48 words (text)
    h_empty = TemporalHistory()
    rows_unseen = [temporal_features_before_answer(h_empty, w, 'reverse_translate', 0.0) for w in catalog_words]
    df_unseen = make_eval_df(rows_unseen)
    unseen_res = {}
    for name, m in models.items():
        probs = predict_model(name, m, df_unseen)
        unseen_res[name] = {w: float(p) for w, p in zip(catalog_words, probs)}

    # 2. Pilot 4-correct writing overconfidence audit (cat, dog, apple, book)
    pilot_words = ['cat', 'dog', 'apple', 'book']
    h_p4 = TemporalHistory()
    for idx, pw in enumerate(pilot_words):
        observe_temporal_exercise(
            {'days': 0.001 * idx, 'source_format': 'reverse_translate', 'tokens': [{'word_key': pw, 'correct': 1}]},
            h_p4,
        )
    df_p4 = make_eval_df([temporal_features_before_answer(h_p4, pw, 'reverse_translate', 0.01) for pw in pilot_words])
    p4_res = {}
    for name, m in models.items():
        probs = predict_model(name, m, df_p4)
        p4_res[name] = {pw: float(p) for pw, p in zip(pilot_words, probs)}

    # 3. 48 words x 2 formats x 2 outcomes (after 1 correct / 1 wrong) x 8 deltas
    def build_base_moderate_history(target_w, mode, prior_c):
        h = TemporalHistory()
        # 12 baseline attempts across unrelated filler words (9/12 correct = 75%)
        filler = [w for w in catalog_words if w != target_w][:6]
        for idx, fw in enumerate(filler):
            c = 0 if idx in (1, 4) else 1
            observe_temporal_exercise({'days': 0.0, 'source_format': 'reverse_translate', 'tokens': [{'word_key': fw, 'correct': c}]}, h)
            observe_temporal_exercise({'days': 0.0, 'source_format': 'listen', 'tokens': [{'word_key': fw, 'correct': 0 if idx == 2 else 1}]}, h)
        # Target word seen at day 0.05 in this format
        observe_temporal_exercise({'days': 0.05, 'source_format': mode, 'tokens': [{'word_key': target_w, 'correct': prior_c}]}, h)
        return h

    curve_rows = []
    curve_meta = []
    for prior_c in (1, 0):
        for mode in ('reverse_translate', 'listen'):
            for w in catalog_words:
                h = build_base_moderate_history(w, mode, prior_c)
                for dt in deltas:
                    curve_rows.append(temporal_features_before_answer(h, w, mode, 0.05 + dt))
                    curve_meta.append((prior_c, mode, w, dt))
    df_curves = make_eval_df(curve_rows)
    curve_preds = {name: predict_model(name, m, df_curves) for name, m in models.items()}

    # Count non-monotonic violations across the 192 curves per model
    monotonic_stats = {}
    rep_words = ['cat', 'water', 'coffee', 'bathroom']
    rep_curves = {name: {} for name in models}
    for name, preds in curve_preds.items():
        violations = 0
        max_up = 0.0
        drop_c1, drop_c0 = [], []
        for start in range(0, len(curve_meta), len(deltas)):
            seg = preds[start : start + len(deltas)]
            prior_c, mode, w, _ = curve_meta[start]
            diffs = np.diff(seg)
            if np.any(diffs > 1e-6):
                violations += int(np.sum(diffs > 1e-6))
                max_up = max(max_up, float(np.max(diffs)))
            if mode == 'reverse_translate':
                if prior_c == 1:
                    drop_c1.append(float(seg[0] - seg[-1]))
                else:
                    drop_c0.append(float(seg[0] - seg[-1]))
                if w in rep_words:
                    rep_curves[name][f'{w}_prev{prior_c}'] = [float(x) for x in seg]
        monotonic_stats[name] = {
            'total_curves': len(curve_meta) // len(deltas),
            'upward_step_violations': violations,
            'max_upward_jump': max_up,
            'mean_0_to_14d_drop_text_prev1': float(np.mean(drop_c1)),
            'mean_0_to_14d_drop_text_prev0': float(np.mean(drop_c0)),
        }

    return {
        'deltas_days': deltas,
        'unseen_cold_start_text': unseen_res,
        'after_4_correct_pilot_words': p4_res,
        'monotonicity_and_decay_summary': monotonic_stats,
        'representative_curves_text': rep_curves,
    }


def make_plots(strict_metrics, dev_metrics, curves_data):
    cache = ROOT / 'tmp/matplotlib'
    cache.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault('MPLCONFIGDIR', str(cache))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    names = ['v1_lr12', 'das3h_lr', 'extended_hlr', 'hist_gbdt']
    labels = ['v1 LR12', 'DAS3H-LR', 'Extended HLR', 'HistGBDT']
    colors = ['#7C8B99', '#087E86', '#B87333', '#6E51A0']

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.2), constrained_layout=True)
    x = np.arange(len(names))
    w = 0.36
    for ax, metric, title in zip(
        axes,
        ['log_loss', 'calibration_gap_equal_width_10', 'roc_auc_correct_positive'],
        ['Log loss (düşük daha iyi)', 'ECE-10 kalibrasyon farkı (düşük daha iyi)', 'ROC-AUC (yüksek daha iyi)'],
    ):
        s_vals = [strict_metrics[n][metric] for n in names]
        d_vals = [dev_metrics[n][metric] for n in names]
        b1 = ax.bar(x - w / 2, s_vals, w, label='Soğuk başlangıç (strict30)', color='#187B84')
        b2 = ax.bar(x + w / 2, d_vals, w, label='Zamansal DEV', color='#93A5B8')
        ax.set_xticks(x, labels, rotation=12)
        ax.set_title(title, fontsize=11)
        ax.spines[['top', 'right']].set_visible(False)
        for bar in list(b1) + list(b2):
            v = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, v, f'{v:.4f}', ha='center', va='bottom', fontsize=8)
    axes[0].legend(fontsize=8.5)
    fig.suptitle('Kademe 1 Denetimli Model Yarışı: Soğuk Başlangıç (GroupKFold) vs. Zamansal DEV', fontsize=12.5)
    fig.savefig(OUT / 'bakeoff_comparison.png', dpi=150)
    plt.close(fig)

    deltas = curves_data['deltas_days']
    rep_words = ['cat', 'water', 'coffee', 'bathroom']
    fig, axes = plt.subplots(2, 4, figsize=(16, 7.6), sharex=True, sharey=True, constrained_layout=True)
    for r_idx, prev_c in enumerate((1, 0)):
        for c_idx, word in enumerate(rep_words):
            ax = axes[r_idx, c_idx]
            for name, label, color in zip(names, labels, colors):
                vals = curves_data['representative_curves_text'][name][f'{word}_prev{prev_c}']
                ax.plot(deltas, vals, marker='o', markersize=3.5, lw=2, color=color, label=label)
            ax.set_ylim(0.15, 1.02)
            ax.grid(alpha=0.25)
            ax.spines[['top', 'right']].set_visible(False)
            if r_idx == 0:
                ax.set_title(f'Kelime: {word}', fontsize=11)
            if c_idx == 0:
                ax.set_ylabel(f'prev_correct={prev_c}\nP(correct | Δt)', fontsize=9.5)
            if r_idx == 1:
                ax.set_xlabel('Δt (gün)', fontsize=9.5)
    axes[0, 0].legend(fontsize=8.5, loc='lower left')
    fig.suptitle('48 Kelimelik Katalogdan 4 Örnek Kelimede Unutma Eğrileri (Metin Biçimi, 0 → 14 Gün)', fontsize=12.5)
    fig.savefig(OUT / 'forgetting_curves.png', dpi=150)
    plt.close(fig)


def select_winner(strict_metrics, dev_metrics, strict_ci):
    candidates = ['v1_lr12', 'das3h_lr', 'extended_hlr', 'hist_gbdt']
    guardrail_limit = 0.400383 + 0.003  # 0.403383
    eligible = [c for c in candidates if dev_metrics[c]['log_loss'] <= guardrail_limit]
    if not eligible:
        eligible = candidates

    best_loss = min(strict_metrics[c]['log_loss'] for c in eligible)
    # Near-tie rule: within 0.002 strict30 log_loss OR paired 95% CI vs best spans 0
    best_name = min(eligible, key=lambda c: strict_metrics[c]['log_loss'])
    tied = []
    for c in eligible:
        if c == best_name:
            tied.append(c)
            continue
        gap = strict_metrics[c]['log_loss'] - best_loss
        key1 = f'{c}__minus__{best_name}'
        key2 = f'{best_name}__minus__{c}'
        ci = strict_ci.get(key1, strict_ci.get(key2))['ci95']
        spans_zero = ci[0] <= 0.0 <= ci[1]
        if gap <= 0.002 or spans_zero:
            tied.append(c)

    winner = min(
        tied,
        key=lambda c: (
            round(strict_metrics[c]['calibration_gap_equal_width_10'], 8),
            round(dev_metrics[c]['log_loss'], 8),
            round(strict_metrics[c]['log_loss'], 8),
        ),
    )
    needs_calibration = (
        strict_metrics[winner]['calibration_gap_equal_width_10'] > 0.020
        or dev_metrics[winner]['calibration_gap_equal_width_10'] > 0.015
    )
    return {
        'eligible_after_dev_guardrail': eligible,
        'dev_guardrail_limit': guardrail_limit,
        'lowest_strict30_log_loss_model': best_name,
        'near_tie_pool': tied,
        'winner': winner,
        'winner_strict30_ece10': strict_metrics[winner]['calibration_gap_equal_width_10'],
        'winner_dev_ece10': dev_metrics[winner]['calibration_gap_equal_width_10'],
        'post_hoc_calibration_triggered': bool(needs_calibration),
    }


def main():
    t_start = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    grad_check = verify_extended_hlr_grad()
    print('check_grad:', json.dumps(grad_check), flush=True)

    histories = defaultdict(TemporalHistory)
    train_df, train_y, train_meta = build_temporal_split('train', histories)
    dev_df, dev_y, dev_meta = build_temporal_split('dev', histories)
    print(f'Built datasets: TRAIN={len(train_y)} DEV={len(dev_y)} in {time.perf_counter()-t_start:.1f}s', flush=True)

    train_learners = train_meta['learner_id'].to_numpy()
    is_strict30 = train_meta['is_strict30'].to_numpy()
    is_cover30 = train_meta['is_cover30'].to_numpy()

    model_names = ['v1_lr12', 'das3h_lr', 'extended_hlr', 'hist_gbdt']
    oof_preds = {m: np.empty(len(train_y), dtype=np.float64) for m in model_names}
    fold_tuning = []

    gkf = GroupKFold(n_splits=5)
    for fold_idx, (tr_idx, va_idx) in enumerate(gkf.split(train_df, train_y, groups=train_learners)):
        f_t0 = time.perf_counter()
        tr_df = train_df.iloc[tr_idx].reset_index(drop=True)
        va_df = train_df.iloc[va_idx].reset_index(drop=True)
        y_tr = train_y[tr_idx]
        l_tr = train_learners[tr_idx]
        s30_tr = is_strict30[tr_idx]

        tr_oof, va_oof, _ = add_oof_word_difficulty(tr_df, y_tr, l_tr, va_df, m=10.0, n_splits=5)

        m_v1 = fit_v1_lr12(tr_df, y_tr)
        oof_preds['v1_lr12'][va_idx] = predict_model('v1_lr12', m_v1, va_df)

        m_das, info_das = fit_das3h_lr(tr_df, y_tr, l_tr, s30_tr)
        oof_preds['das3h_lr'][va_idx] = predict_model('das3h_lr', m_das, va_df)

        m_hlr, info_hlr = fit_extended_hlr(tr_oof, y_tr, l_tr, s30_tr)
        oof_preds['extended_hlr'][va_idx] = predict_model('extended_hlr', m_hlr, va_oof)

        m_hgb, info_hgb = fit_hist_gbdt(tr_oof, y_tr, l_tr, s30_tr)
        oof_preds['hist_gbdt'][va_idx] = predict_model('hist_gbdt', m_hgb, va_oof)

        fold_summary = {
            'fold': fold_idx,
            'elapsed_s': round(time.perf_counter() - f_t0, 2),
            'das3h_lr': info_das,
            'extended_hlr': info_hlr,
            'hist_gbdt': info_hgb,
            'strict30_log_loss': {
                name: evaluate(train_y[va_idx[is_strict30[va_idx]]], oof_preds[name][va_idx[is_strict30[va_idx]]])['log_loss']
                for name in model_names
            },
        }
        fold_tuning.append(fold_summary)
        print(f'Fold {fold_idx} done in {fold_summary["elapsed_s"]}s: {fold_summary["strict30_log_loss"]}', flush=True)

    strict_metrics = {m: evaluate(train_y[is_strict30], oof_preds[m][is_strict30]) for m in model_names}
    cover_metrics = {m: evaluate(train_y[is_cover30], oof_preds[m][is_cover30]) for m in model_names}
    full_oof_metrics = {m: evaluate(train_y, oof_preds[m]) for m in model_names}
    strict_ci = paired_bootstrap_all(train_learners[is_strict30], train_y[is_strict30], {m: oof_preds[m][is_strict30] for m in model_names})

    # Full TRAIN fits + DEV evaluation
    tr_full_oof, dev_full_oof, full_stats = add_oof_word_difficulty(train_df, train_y, train_learners, dev_df, m=10.0, n_splits=5)
    full_models = {}
    full_models['v1_lr12'] = fit_v1_lr12(train_df, train_y)
    full_models['das3h_lr'], full_das_info = fit_das3h_lr(train_df, train_y, train_learners, is_strict30)
    full_models['extended_hlr'], full_hlr_info = fit_extended_hlr(tr_full_oof, train_y, train_learners, is_strict30)
    full_models['hist_gbdt'], full_hgb_info = fit_hist_gbdt(tr_full_oof, train_y, train_learners, is_strict30)

    dev_preds = {m: predict_model(m, full_models[m], dev_full_oof) for m in model_names}
    dev_metrics = {m: evaluate(dev_y, dev_preds[m]) for m in model_names}
    assert abs(dev_metrics['v1_lr12']['log_loss'] - 0.40038282759150273) < 1e-5, dev_metrics['v1_lr12']['log_loss']
    dev_ci = paired_bootstrap_all(dev_meta['learner_id'].to_numpy(), dev_y, dev_preds)
    dev_calibration = {m: calibration_bins(dev_y, dev_preds[m]) for m in model_names}
    strict_calibration = {m: calibration_bins(train_y[is_strict30], oof_preds[m][is_strict30]) for m in model_names}

    catalog = json.loads(CATALOG_PATH.read_text(encoding='utf-8'))
    catalog_words = [w['id'] for w in catalog['words']]
    latency = benchmark_latency(full_models, dev_full_oof.iloc[:48].copy())
    curves = synthetic_forgetting_audit(full_models, full_stats, catalog_words)
    verdict = select_winner(strict_metrics, dev_metrics, strict_ci)
    make_plots(strict_metrics, dev_metrics, curves)

    comparison = {
        'protocol': {
            'test_opened': False,
            'grad_check': grad_check,
            'train_targets': int(len(train_y)),
            'strict30_targets': int(is_strict30.sum()),
            'cover30_targets': int(is_cover30.sum()),
            'dev_targets': int(len(dev_y)),
            'total_runtime_seconds': round(time.perf_counter() - t_start, 2),
        },
        'strict30_metrics': strict_metrics,
        'cover30_metrics': cover_metrics,
        'full_train_oof_metrics': full_oof_metrics,
        'dev_metrics': dev_metrics,
        'strict30_paired_bootstrap_ci95': strict_ci,
        'dev_paired_bootstrap_ci95': dev_ci,
        'strict30_calibration_bins': strict_calibration,
        'dev_calibration_bins': dev_calibration,
        'inference_latency_ms': latency,
        'fold_tuning': fold_tuning,
        'full_train_tuning': {'das3h_lr': full_das_info, 'extended_hlr': full_hlr_info, 'hist_gbdt': full_hgb_info},
        'selection_verdict': verdict,
    }
    (OUT / 'comparison.json').write_text(json.dumps(comparison, ensure_ascii=False, indent=2), encoding='utf-8')
    (OUT / 'forgetting_curves_48words.json').write_text(json.dumps(curves, ensure_ascii=False, indent=2), encoding='utf-8')
    print('VERDICT:', json.dumps(verdict, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    warnings.filterwarnings('ignore', category=UserWarning)
    main()
