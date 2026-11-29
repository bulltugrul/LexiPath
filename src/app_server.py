"""Local offline Flask application server for LexiPath v2 (EN->ES) and isolated Pilot routes."""
from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path

from flask import Flask, jsonify, request, send_from_directory

from adaptive_policy import ALL_MODALITIES
from pilot import Pilot
from temporal_features import MODEL_VERSION
from tutor_engine import ACTIVE_FEATURES, ROOT, TutorEngine, TutorError, VISUAL_WORDS
from tutor_store import LocalStore


def create_app(db_path=None):
    app = Flask(__name__, static_folder=str(ROOT / 'web/static'), static_url_path='/static')
    app.json.ensure_ascii = False
    app.config['MAX_CONTENT_LENGTH'] = 6 * 1024 * 1024  # 6 MB for microphone audio uploads
    engine = TutorEngine()
    store = LocalStore(
        db_path or os.environ.get('TUTOR_DB', ROOT / 'data/prototype/PROTOTYPE_students.sqlite3'),
        upgrade=engine.upgrade_state,
    )
    app.extensions['tutor_engine'] = engine
    app.extensions['tutor_store'] = store
    demo_sandboxes: dict[str, dict] = {}
    app.extensions['demo_sandboxes'] = demo_sandboxes
    pilot = Pilot(engine)
    pilot_store = LocalStore(store.path.with_name(store.path.stem + '_pilot.sqlite3'), upgrade=pilot.upgrade)
    app.extensions['pilot'] = pilot
    app.extensions['pilot_store'] = pilot_store

    def _get_active_state(learner_id: str) -> dict:
        if learner_id in demo_sandboxes:
            return demo_sandboxes[learner_id]
        return store.get(learner_id)

    def _change_active_state(learner_id: str, action) -> dict:
        if learner_id in demo_sandboxes:
            state = demo_sandboxes[learner_id]
            action(state)
            return state
        return store.change(learner_id, action)

    def body():
        value = request.get_json(silent=True)
        if not isinstance(value, dict):
            raise TutorError('Invalid JSON request payload.')
        return value

    @app.get('/')
    def index():
        return send_from_directory(ROOT / 'web', 'index.html')

    @app.get('/api/health')
    def health():
        return jsonify({
            'status': 'ready',
            'local_only': True,
            'kademe': 2,
            'language_pair': 'en_to_es',
            'models': [
                'hist_gradient_boosting',
                'extended_hlr',
                'mlp',
                'random_forest',
                'hist_gbdt_cognitive_load_regressor',
                'elastic_net_linguistic_difficulty',
                'apriori_co_error_rules',
                'kmeans_6d',
                'gmm',
                'pca',
                'isolation_forest',
                'cv_cosine_knn',
            ],
            'external_perception_backbone': 'faster-whisper-tiny (zero-shot Spanish ASR) + MFCC-DTW',
            'modalities': list(ALL_MODALITIES),
            'words': len(engine.words),
            'topics': len(engine.topics),
            'model_version': MODEL_VERSION,
            'logistic_version': MODEL_VERSION,
            'raw_features': len(ACTIVE_FEATURES),
            'pilot': True,
            'pilot_common_control_version': 1,
        })

    # -----------------------------------------------------------------------
    # Isolated Legacy /pilot routes (untouched for NFR-05 & existing 29 tests)
    # -----------------------------------------------------------------------

    @app.get('/pilot')
    def pilot_page():
        return send_from_directory(ROOT / 'web', 'pilot.html')

    @app.get('/pilot-image/<key>.svg')
    def pilot_image(key):
        word = engine.audio_words.get(key)
        if word not in VISUAL_WORDS:
            return jsonify({'error': 'Visual not found.'}), 404
        return send_from_directory(ROOT / 'web/static/visual', word + '.svg')

    @app.post('/api/pilot')
    def pilot_create():
        state = pilot.new(body().get('name', 'Pilot learner'))
        pilot_store.create(state)
        return jsonify(pilot.payload(state)), 201

    @app.get('/api/pilot/<pilot_id>')
    def pilot_get(pilot_id):
        return jsonify(pilot.payload(pilot_store.get(pilot_id)))

    @app.post('/api/pilot/<pilot_id>/<action>')
    def pilot_action(pilot_id, action):
        data = body()
        actions = {
            'answer': lambda s: pilot.answer(s, data.get('task_id'), data.get('answer')),
            'teach': lambda s: pilot.teach(s, data.get('task_id')),
            'delayed': pilot.delayed,
            'retry': pilot.retry,
            'extra-check': pilot.extra_check,
            'support-next': lambda s: pilot.continue_support(s, data.get('task_id')),
        }
        if action not in actions:
            raise TutorError('Invalid pilot action.')
        return jsonify(pilot.payload(pilot_store.change(pilot_id, actions[action])))

    @app.get('/api/pilot/<pilot_id>/export')
    def pilot_export(pilot_id):
        state = pilot_store.get(pilot_id)
        if state['stage'] not in ['waiting', 'complete', 'support_required']:
            raise TutorError('Export opens after control block completion.')
        response = app.response_class(json.dumps(state, ensure_ascii=False, indent=2), mimetype='application/json')
        response.headers['Content-Disposition'] = 'attachment; filename=pilot_records.json'
        return response

    # -----------------------------------------------------------------------
    # Main v2 EN->ES Catalog, Media & Learner Routes
    # -----------------------------------------------------------------------

    @app.get('/api/catalog')
    def catalog():
        return jsonify({'topics': engine.catalog['topics'], 'word_count': len(engine.words)})

    @app.get('/audio/<asset_key>.wav')
    def audio(asset_key):
        word_id = engine.audio_words.get(asset_key)
        if not word_id:
            return jsonify({'error': 'Audio asset not found.'}), 404
        if word_id in engine.v2_word_ids:
            return send_from_directory(ROOT / 'web/static/audio_es', f'{word_id}.wav')
        return send_from_directory(ROOT / 'web/static/audio', f'{word_id}.wav')

    @app.get('/visual-es/<asset_key>.svg')
    def visual_es(asset_key):
        word_id = engine.audio_words.get(asset_key)
        if word_id not in engine.v2_word_ids:
            return jsonify({'error': 'Visual illustration not found.'}), 404
        return send_from_directory(ROOT / 'web/static/visual_es', f'{word_id}.svg')

    @app.get('/api/learners')
    def learners():
        return jsonify(store.listing())

    @app.post('/api/learners')
    def create_learner():
        data = body()
        if not isinstance(data.get('topics'), list) or not all(isinstance(t, str) for t in data['topics']):
            raise TutorError('Please choose at least one topic.')
        if not isinstance(data.get('name', ''), str):
            raise TutorError('Learner name must be a text string.')
        state = engine.new_learner(data.get('name'), data['topics'])
        store.create(state)
        return jsonify(engine.payload(state)), 201

    @app.get('/api/learners/<learner_id>')
    def learner(learner_id):
        return jsonify(engine.payload(_get_active_state(learner_id)))

    @app.post('/api/learners/<learner_id>/intro-done')
    def intro_done(learner_id):
        data = request.get_json(silent=True) or {}
        state = _change_active_state(learner_id, lambda s: engine.complete_intro(s, data.get('question_id')))
        return jsonify(engine.payload(state))

    @app.post('/api/learners/<learner_id>/hint')
    def hint(learner_id):
        data = body()
        state = _change_active_state(learner_id, lambda s: engine.request_hint(s, data.get('question_id')))
        return jsonify(engine.payload(state))

    @app.post('/api/learners/<learner_id>/answer')
    def answer(learner_id):
        data = body()
        state = _change_active_state(
            learner_id,
            lambda s: engine.answer(
                s,
                data.get('question_id'),
                data.get('answer'),
                dont_know=bool(data.get('dont_know', False)),
                skip_speak=bool(data.get('skip_speak', False)),
            ),
        )
        return jsonify(engine.payload(state))

    @app.post('/api/learners/<learner_id>/speak')
    def speak_answer(learner_id):
        upload = request.files.get('audio')
        question_id = request.form.get('question_id', '').strip()
        if not upload or not question_id:
            raise TutorError('Provide both recorded audio file and question_id.')
        raw_bytes = upload.read()
        snap = _get_active_state(learner_id)
        expected_word, ref_wav = engine.validate_speech_target(snap, question_id)
        # Expensive Whisper + DTW scoring runs strictly outside SQLite write locks
        scored = engine.score_speech_bytes(raw_bytes, expected_word, ref_wav)
        state = _change_active_state(learner_id, lambda s: engine.apply_speech_result(s, question_id, scored))
        return jsonify(engine.payload(state))

    @app.post('/api/learners/<learner_id>/demo-time')
    def demo_time_warp(learner_id):
        data = body()
        if bool(data.get('reset', False)):
            demo_sandboxes.pop(learner_id, None)
            return jsonify(engine.payload(store.get(learner_id)))
        if learner_id not in demo_sandboxes:
            sandbox = copy.deepcopy(store.get(learner_id))
            sandbox['is_demo_sandbox'] = True
            demo_sandboxes[learner_id] = sandbox
        engine.warp_time(demo_sandboxes[learner_id], delta_days=data.get('delta_days'), reset=False)
        return jsonify(engine.payload(demo_sandboxes[learner_id]))

    @app.post('/api/learners/<learner_id>/next')
    def next_question(learner_id):
        return jsonify(engine.payload(_change_active_state(learner_id, engine.next_step)))

    @app.post('/api/learners/<learner_id>/round')
    def new_round(learner_id):
        state = _change_active_state(learner_id, lambda s: engine.start_session(s, diagnostic=False))
        return jsonify(engine.payload(state))

    @app.get('/api/learners/<learner_id>/export')
    def export(learner_id):
        state = store.get(learner_id)
        response = app.response_class(
            json.dumps({'lexipath_v2': True, 'learner': state}, ensure_ascii=False, indent=2),
            mimetype='application/json',
        )
        response.headers['Content-Disposition'] = 'attachment; filename=learner_export.json'
        return response

    @app.post('/api/learners/<learner_id>/visual')
    def visual(learner_id):
        state = _change_active_state(learner_id, engine.prepare_visual)
        return jsonify(engine.payload(state))

    @app.post('/api/learners/<learner_id>/visual-answer')
    def visual_answer(learner_id):
        data = body()
        state = _change_active_state(learner_id, lambda s: engine.answer_visual(s, data.get('task_id'), data.get('choice')))
        return jsonify(engine.payload(state))

    @app.get('/api/system')
    def system():
        sup_bench = json.loads((ROOT / 'outputs/v2_models/supervised_benchmark_v2.json').read_text(encoding='utf-8'))
        uns_bench = json.loads((ROOT / 'outputs/v2_models/unsupervised_benchmark_v2.json').read_text(encoding='utf-8'))
        cog_bench = json.loads((ROOT / 'outputs/v2_models/cognitive_load_benchmark_v2.json').read_text(encoding='utf-8'))
        ling_bench = json.loads((ROOT / 'outputs/v2_models/linguistic_difficulty_benchmark_v2.json').read_text(encoding='utf-8'))
        apr_data = json.loads((ROOT / 'outputs/v2_models/apriori_co_error_rules_v2.json').read_text(encoding='utf-8'))
        com_sum = json.loads((ROOT / 'outputs/v2_models/ensemble_committee_summary_v2.json').read_text(encoding='utf-8'))
        manifest = json.loads((ROOT / 'outputs/v2_diagrams/diagrams_manifest.json').read_text(encoding='utf-8'))
        audit = json.loads((ROOT / 'outputs/v2_models/training_audit_v2.json').read_text(encoding='utf-8'))
        k2_audit = json.loads((ROOT / 'outputs/v2_models/kademe2_audit.json').read_text(encoding='utf-8'))
        return jsonify({
            'kademe': 2,
            'model_version': MODEL_VERSION,
            'language_pair': 'en_to_es',
            'words': len(engine.words),
            'topics': len(engine.topics),
            'input_fields': ACTIVE_FEATURES,
            'model_provenance': {
                'trained_from_scratch_on_slam_es_en_500': [
                    'HistGradientBoostingClassifier (canonical recall P(correct | dt), monotonic ceteris-paribus dt=-1)',
                    'Extended HLR (decay half-life h)',
                    'MLP & Random Forest (active 4-model committee disagreement)',
                    'HistGradientBoostingRegressor (Exercise Response-Time Proxy regression on 93,458 SLAM RT rows)',
                    'ElasticNet Regressor (cold-start Spanish orthographic/phonotactic difficulty across 785 TRAIN words)',
                    'Apriori Co-Error Association Rules (566 directional rules mined from 500 TRAIN error baskets)',
                    'K-Means (k=3), GMM (full cov), PCA (6D), Isolation Forest (outliers) on SLAM 6D snapshots',
                ],
                'local_signal_and_vision_pipelines': [
                    '359-D HSV+HOG+RGB+Hu Visual Descriptors + Cosine k-NN (computed on 100 local Spanish SVGs, non-SLAM)',
                    '13-coeff MFCC-DTW acoustic similarity (computed against 100 local Spanish reference WAVs, non-SLAM)',
                ],
                'external_pretrained_perception_backbone': [
                    'faster-whisper tiny (external pre-trained zero-shot Spanish ASR; offline weights provisioned once via setup_v2_offline.py)',
                ],
            },
            'supervised_summary': {
                'model_order': sup_bench['model_order'],
                'display_names': sup_bench['display_names'],
                'strict30_metrics': {
                    k: {
                        'log_loss': v['log_loss'],
                        'roc_auc': v['roc_auc_correct_positive'],
                        'pr_auc_error': v['pr_auc_error'],
                        'ece10': v['calibration_gap_equal_width_10'],
                    }
                    for k, v in sup_bench['strict30_metrics'].items()
                },
                'dev_metrics': {
                    k: {
                        'log_loss': v['log_loss'],
                        'roc_auc': v['roc_auc_correct_positive'],
                        'pr_auc_error': v['pr_auc_error'],
                        'error_f1': v['error_f1_at_0_5'],
                        'ece10': v['calibration_gap_equal_width_10'],
                    }
                    for k, v in sup_bench['dev_metrics'].items()
                },
                'latency_ms': {
                    k: v['batch100_median_ms']
                    for k, v in sup_bench['inference_latency_ms'].items()
                },
            },
            'unsupervised_summary': {
                'snapshots': uns_bench['snapshot_summary']['total_snapshots'],
                'selected_k': uns_bench['selected_k'],
                'groups': [{'number': g['number'], 'title': g['title'], 'share': g['snapshot_share']} for g in uns_bench['groups']],
                'pca_cum2d': uns_bench['methods']['pca']['cumulative_variance_2d'],
            },
            'kademe2_summary': {
                'cognitive_load': {
                    'winner': cog_bench['winner'],
                    'dev_metrics': cog_bench['dev_metrics'][cog_bench['winner']],
                },
                'linguistic_difficulty': {
                    'winner': ling_bench['winner'],
                    'train_vocab_words': ling_bench['train_vocab_words'],
                    'cv5_metrics': ling_bench['cv5_metrics'][ling_bench['winner']],
                },
                'apriori': {
                    'total_rules': apr_data['total_rules'],
                    'top_rules': apr_data['rules'][:6],
                },
                'committee': {
                    'batch100_median_ms': com_sum['batch100_committee_median_ms'],
                    'spearman_std_vs_error': com_sum['spearman_std_vs_error'],
                    'dev_uncertainty_quintiles': com_sum['dev_uncertainty_quintiles'],
                },
                'gates': k2_audit['gates'],
            },
            'diagrams': [
                {
                    **d,
                    'svg_url': f"/v2-diagrams/{d['svg_file']}",
                    'png_url': f"/v2-diagrams/{d['png_file']}",
                }
                for d in manifest['diagrams']
            ],
            'audit_gates': audit['gates'],
            'frozen_v1_unchanged': audit['frozen_v1_unchanged'],
        })

    @app.get('/v2-diagrams/<path:filename>')
    def v2_diagrams(filename):
        manifest = json.loads((ROOT / 'outputs/v2_diagrams/diagrams_manifest.json').read_text(encoding='utf-8'))
        allowed = {d['svg_file'] for d in manifest['diagrams']} | {d['png_file'] for d in manifest['diagrams']}
        if filename not in allowed:
            return jsonify({'error': 'Diagram file not found.'}), 404
        return send_from_directory(ROOT / 'outputs/v2_diagrams', filename)

    @app.get('/diagrams/<path:filename>')
    def diagrams(filename):
        allowed = {'ml_blok_diyagrami.svg', 'ml_blok_diyagrami.png', 'ogrenci_akisi.svg', 'ogrenci_akisi.png', 'DIYAGRAM_ACIKLAMASI.txt'}
        if filename not in allowed:
            return jsonify({'error': 'File not found.'}), 404
        return send_from_directory(ROOT / 'outputs/diagrams', filename)

    @app.errorhandler(TutorError)
    def tutor_error(error):
        return jsonify({'error': str(error)}), 400

    @app.errorhandler(KeyError)
    def missing(error):
        return jsonify({'error': str(error).strip("'")}), 404

    return app


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, default=8765)
    args = parser.parse_args()
    create_app().run(host='127.0.0.1', port=args.port, debug=False)
