"""Evaluate the two frozen primary models on S02 without fitting or changing models."""
import os
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
os.environ.setdefault('TF_NUM_INTRAOP_THREADS', '2')
os.environ.setdefault('TF_NUM_INTEROP_THREADS', '2')
from pathlib import Path
import collections
import hashlib
import json
import shutil

import numpy as np
import tensorflow as tf
import prepare
from train import evaluate

BASE = Path(__file__).resolve().parent
RUN = BASE / 'run_refresh_v1'
RETRAIN = RUN / 'retraining'
OUT = RUN / 'S02_comparison'
RAW_ROOT = Path('<original-data-root>')
RAW = RAW_ROOT / 'recordings/development_refresh/S02'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def statistics(x):
    return np.concatenate([x.mean(1), x.std(1), np.abs(np.diff(x, axis=1)).mean(1),
                           np.ptp(x, axis=1)], axis=1).astype('f4')


def main():
    assert not OUT.exists(), 'Keep the first evaluation; do not overwrite it.'
    freeze_path = RETRAIN / 'S02_comparison_freeze.json'
    freeze = json.loads(freeze_path.read_text())
    protocol_path = BASE / 'run_v1/preprocessing_protocol.json'
    norm_path = BASE / 'run_v1/normalization.npz'
    policy = json.loads(protocol_path.read_text())
    assert policy == prepare.protocol()
    assert sha(protocol_path) == freeze['window_protocol_sha256']
    assert sha(norm_path) == freeze['channel_scaler_sha256']
    qc_path = BASE.parent / 'development_refresh/board_results/S02/verification.json'
    qc = json.loads(qc_path.read_text())
    session = json.loads((RAW / 'session.json').read_text())
    s1 = json.loads((RAW.parent / 'S01/session.json').read_text())
    assert session['collection_date'] > s1['collection_date']
    assert session['setup_sha256'] == s1['setup_sha256']
    assert session['role'] == 'new_validation_session' and session['participant'] == 'P01'
    assert not (RAW.parent / 'capture.lock').exists()
    rows = [json.loads(s) for s in (RAW / 'manifest.jsonl').read_text().splitlines() if s.strip()]
    rows = [d for d in rows if d['accepted']]
    plan_path = RAW_ROOT / 'deployment/raw_capture_refresh_v1/collection_plan.json'
    collection = json.loads(plan_path.read_text())
    assert session['plan_sha256'] == sha(plan_path)
    expected = {(d['activity'], d['repetition']) for d in collection['sessions']['S02']['trials']}
    assert len(rows) == len({(d['activity'], d['repetition']) for d in rows}) == 15
    assert {(d['activity'], d['repetition']) for d in rows} == expected
    assignments = json.loads((RUN / 'trial_splits.json').read_text())
    assert not {d['trial_id'] for d in rows} & {d['trial_id'] for d in assignments}
    assert not {d['quality']['sha256'] for d in rows} & {d['raw_sha256'] for d in assignments}
    protected = json.loads((RETRAIN / 'experiment_plan.json').read_text())['protected_files']
    protected = dict(protected)
    protected.update({str(freeze_path): sha(freeze_path), str(RAW / 'manifest.jsonl'): sha(RAW / 'manifest.jsonl'),
                      str(RAW / 'session.json'): sha(RAW / 'session.json')})
    scalers = {'original_primary': BASE / 'run_v2/statistics_normalization.npz',
               'refreshed_primary': RETRAIN / 'statistics_normalization.npz'}
    keras_paths = {'original_primary': BASE / 'run_v2/models/statistics_mlp.keras',
                   'refreshed_primary': RETRAIN / 'models/statistics_mlp_seed20261122.keras'}
    for name, spec in freeze['models'].items():
        assert sha(Path(spec['path'])) == spec['sha256']
        assert sha(scalers[name]) == spec['feature_scaler_sha256']
        protected.update({str(Path(spec['path'])): spec['sha256'],
                          str(scalers[name]): spec['feature_scaler_sha256'],
                          str(keras_paths[name]): sha(keras_paths[name])})
    assert all(sha(Path(p)) == h for p, h in protected.items())
    OUT.mkdir()
    dump(OUT / 'evaluation_plan.json', {
        'freeze_sha256': sha(freeze_path), 'source_sha256': sha(Path(__file__)),
        'dataset': 'S02 only; P01; later calendar date but about 41 minutes after S01.',
        'role': 'New validation block; not the original reserved final test.',
        'models': freeze['models'], 'fitting_performed': False,
        'model_selection': 'Both frozen primary models only. Do not compare extra seeds or tune on S02.',
        'metrics': ['Window accuracy', 'Macro F1', 'Balanced accuracy', 'All per-class recalls',
                    'All 15 trial-majority predictions', 'Both confusion matrices'],
        'protected_files': protected, 'final_test_opened': False})
    shutil.copyfile(freeze_path, OUT / 'pre_evaluation_freeze.json')
    dump(OUT / 'trial_assignments.json', [{'trial_id': d['trial_id'], 'split': 'S02_validation',
        'activity': d['activity'], 'repetition': d['repetition'], 'raw_sha256': d['quality']['sha256']} for d in rows])
    norm = np.load(norm_path)
    xs, ys, ids, starts_all, audits = [], [], [], [], []
    for d in rows:
        p = RAW / d['raw_filename']
        assert sha(p) == d['quality']['sha256']
        assert json.loads((RAW / (d['trial_id'] + '.json')).read_text()) == d
        assert d['capture_error'] is None and d['session'] == 'S02'
        assert d['recording_date'] == session['collection_date']
        assert d['source_sha256'] == policy['source_firmware_sha256']
        assert d['setup_sha256'] == session['setup_sha256']
        ts, sender, raw, phy = prepare.read_valid(p)
        assert len(ts) == d['quality']['complete_record_count']
        assert np.all(np.diff(ts) > 0) and np.all(np.diff(sender) > 0)
        w, starts, excluded, coverage = prepare.make_windows(ts, sender, raw, policy)
        assert w.ndim == 3 and w.shape[1:] == (200, 32) and np.isfinite(w).all()
        t = (ts - ts[0]) / 1e6
        long_gaps = np.flatnonzero(np.diff(t) > policy['maximum_interpolation_gap_s'])
        for start, cov in zip(starts, coverage):
            assert start >= t[0] and start + 2 <= t[-1]
            assert not any(t[i] < start + 2 and t[i + 1] > start for i in long_gaps)
            assert cov['records'] >= policy['minimum_window_records']
            assert cov['missing_sequence_fraction'] <= policy['maximum_window_missing_sequence_fraction']
        z = (w - norm['mean']) / norm['scale']
        assert z.dtype == np.float32 and np.isfinite(z).all()
        xs.append(z)
        ys.extend([policy['labels'].index(d['activity'])] * len(z))
        ids.extend([d['trial_id']] * len(z))
        starts_all.extend(starts)
        audits.append({'trial_id': d['trial_id'], 'activity': d['activity'],
            'repetition': d['repetition'], 'window_count': len(z), 'excluded_windows': excluded,
            'window_coverage': coverage, 'raw_sha256': d['quality']['sha256'], 'phy': phy})
        print('PREPARED', d['activity'], d['repetition'], len(z), 'windows;', len(excluded), 'excluded', flush=True)
    x, y = np.concatenate(xs), np.asarray(ys, dtype=np.int64)
    groups = np.asarray(ids)
    assert len(set(groups)) == 15
    np.savez_compressed(OUT / 'S02_windows.npz', X=x, y=y, trial_id=groups,
                        window_start_s=np.asarray(starts_all, dtype=np.float64))
    dump(OUT / 'window_audit.json', audits)
    feature = statistics(x)
    x.astype('<f4').tofile(OUT / 'input_windows.f32')
    results = {}
    for name, spec in freeze['models'].items():
        scale = np.load(scalers[name])
        model_input = ((feature - scale['mean']) / scale['scale']).astype('f4')
        assert np.isfinite(model_input).all()
        it = tf.lite.Interpreter(model_path=spec['path'], num_threads=1,
            experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_REF)
        it.allocate_tensors()
        inp, out = it.get_input_details()[0], it.get_output_details()[0]
        assert inp['shape'].tolist() == [1, 128] and inp['dtype'] == np.float32
        probabilities = []
        for row in model_input:
            it.set_tensor(inp['index'], row[None])
            it.invoke()
            probabilities.append(it.get_tensor(out['index'])[0].copy())
        probabilities = np.asarray(probabilities)
        assert np.isfinite(probabilities).all() and np.allclose(probabilities.sum(1), 1, atol=1e-5)
        model = tf.keras.models.load_model(keras_paths[name])
        expected_prob = model(model_input, training=False).numpy()
        error = float(np.max(np.abs(expected_prob - probabilities)))
        pred = probabilities.argmax(1)
        assert error < 1e-5 and np.array_equal(expected_prob.argmax(1), pred)
        result = evaluate(y, pred, groups)
        result.update(model_sha256=spec['sha256'], feature_scaler_sha256=sha(scalers[name]),
                      keras_tflite_max_probability_difference=error,
                      matching_keras_tflite_predictions=len(y), evaluated_windows=len(y))
        results[name] = result
        np.savez_compressed(OUT / (name + '_predictions.npz'), probabilities=probabilities,
            prediction=pred, truth=y, trial_id=groups, window_start_s=np.asarray(starts_all))
        probabilities.astype('<f4').tofile(OUT / (name + '_probabilities.f32'))
        dump(OUT / 'model_results.json', results)
        print('S02_RESULT', name, 'accuracy', result['accuracy'], 'macro_f1', result['macro_f1'],
              'trial_majority', result['trial_majority_vote']['accuracy'],
              'recalls', {label: result['per_class'][label]['recall'] for label in policy['labels']}, flush=True)
    reasons = collections.Counter(e['reason'] for a in audits for e in a['excluded_windows'])
    assert all(sha(Path(p)) == h for p, h in protected.items())
    summary = {'status': 'evaluated_two_frozen_primary_models', 'participant': 'P01',
        'trials': 15, 'usable_windows': len(y), 'excluded_windows': sum(reasons.values()),
        'exclusion_reasons': dict(reasons),
        'class_window_counts': dict(collections.Counter(policy['labels'][i] for i in y)),
        'S01_windows_collection_date': s1['collection_date'], 'S02_windows_collection_date': session['collection_date'],
        'gap_after_S01_minutes': qc['gap_after_last_S01_trial_minutes'],
        'session_separation_limitation': qc['session_separation_limitation'],
        'models': {name: {k: d[k] for k in ['accuracy', 'macro_f1', 'balanced_accuracy', 'trial_majority_vote']}
                   for name, d in results.items()},
        'S02_now_inspected': True, 'S02_used_for_training_or_tuning': False,
        'final_test_opened': False, 'models_or_scalers_changed': False, 'shared_files_changed': False,
        'deployment_changed': False, 'micro_host_check_pending': True,
        'decision': 'No promotion or upload in this comparison. The refreshed model failed the prespecified existing-development rule. Review both sessions and class recalls before any further deployment decision.',
        'limitations': ['Only P01; no new P02 validation.', 'Sessions are close together across midnight.',
            'Overlapping windows are correlated.', 'This is a saved-raw replay, not an ESP live performance measurement.',
            'S02 is now inspected. Further tuning using its results must be disclosed as development use.']}
    dump(OUT / 'comparison_summary.json', summary)
    dump(OUT / 'verification.json', {'raw_hashes_and_sidecars_match': True,
        'model_and_scaler_hashes_match_pre_evaluation_freeze': True,
        'all_protected_files_unchanged': True, 'training_S02_trial_isolation': True,
        'no_retained_window_bridges_a_long_gap': True,
        'all_keras_tflite_predictions_match_for_both_models': True,
        'S02_used_for_training_or_tuning': False, 'original_final_test_opened': False})
    print('FIXED_COMPARISON_COMPLETE', 'windows', len(y), 'excluded', sum(reasons.values()), flush=True)


if __name__ == '__main__':
    main()
