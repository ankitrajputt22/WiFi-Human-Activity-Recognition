"""Run the two predeclared local weighting experiments; keep deployment unchanged."""
import os
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
os.environ.setdefault('TF_NUM_INTRAOP_THREADS', '2')
os.environ.setdefault('TF_NUM_INTEROP_THREADS', '2')
os.environ.setdefault('OMP_NUM_THREADS', '2')
from pathlib import Path
from collections import Counter
import hashlib
import html
import json
import platform
import sys
import time
import csv

import numpy as np
import tensorflow as tf
from sklearn.preprocessing import StandardScaler
from train import features, evaluate, LABELS
from improve import stats, build as previous_build
from train_refresh import person_metrics

BASE = Path(__file__).resolve().parent
DATA = BASE / 'run_refresh_v1'
OUT = DATA / 'balanced_experiment_v1'
PLAN_PATH = DATA / 'walking_review/improvement_plan.json'
SEEDS = [20261122, 20261123, 20261124]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')


def check_hashes(hashes):
    bad = [p for p, h in hashes.items() if sha(p) != h]
    assert not bad, f'Protected inputs changed: {bad}'


def build(name, width):
    reg = tf.keras.regularizers.l2(.0001)
    inp = tf.keras.Input(shape=(width,), name='input_features')
    z = inp
    for units in [32, 16]:
        z = tf.keras.layers.Dense(units, activation='relu', kernel_regularizer=reg)(z)
        z = tf.keras.layers.Dropout(.15)(z)
    return tf.keras.Model(inp, tf.keras.layers.Dense(5, activation='softmax', name='probabilities')(z), name=name)


def score(y, pred, ids, splits):
    report = evaluate(y, pred, ids)
    report['by_collection_block'] = {}
    blocks = np.array([splits[str(t)]['recording_date'] + '_' + splits[str(t)]['participant_code'] for t in ids])
    from train import metric
    for block in sorted(set(blocks)):
        mask = blocks == block
        report['by_collection_block'][str(block)] = metric(y[mask], pred[mask])
    people = person_metrics(y, pred, ids, splits) if any(splits[str(t)]['participant_code'] == 'P02' for t in ids) else {}
    if not people:
        mask = y != 4
        people['P01'] = {'windows': int(mask.sum()), 'accuracy': float(np.mean(pred[mask] == y[mask])),
            'per_activity_recall': {l: float(np.mean(pred[mask & (y == k)] == k)) for k, l in enumerate(LABELS[:4])}}
    return {'development': report, 'participant_activity_only': {p: r for p, r in people.items() if r['windows'] > 0}}


def aggregate(items):
    return {
        'mean_accuracy': float(np.mean([r['development']['accuracy'] for r in items])),
        'mean_macro_f1': float(np.mean([r['development']['macro_f1'] for r in items])),
        'mean_minimum_class_recall': float(np.mean([min(r['development']['per_class'][l]['recall'] for l in LABELS) for r in items])),
        'mean_class_recall': {l: float(np.mean([r['development']['per_class'][l]['recall'] for r in items])) for l in LABELS},
        'mean_participant_activity_accuracy': {p: float(np.mean([r['participant_activity_only'][p]['accuracy'] for r in items])) for p in ['P01', 'P02']},
        'mean_participant_class_recall': {p: {l: float(np.mean([r['participant_activity_only'][p]['per_activity_recall'][l] for r in items])) for l in LABELS[:4]} for p in ['P01', 'P02']},
        'mean_trial_vote_accuracy': float(np.mean([r['development']['trial_majority_vote']['accuracy'] for r in items])),
        'seed_accuracies': [r['development']['accuracy'] for r in items],
        'seed_macro_f1': [r['development']['macro_f1'] for r in items],
    }


def main():
    plan = json.loads(PLAN_PATH.read_text())
    assert plan['status'] == 'prospective_local_experiment_defined_not_run'
    assert plan['seeds'] == SEEDS
    check_hashes(plan['input_files'])
    OUT.mkdir(exist_ok=True)
    (OUT / 'models').mkdir(exist_ok=True)
    frozen = json.loads((DATA / 'retraining/experiment_plan.json').read_text())['protected_files']
    protected = dict(frozen)
    for directory in [BASE / 'run_v2', DATA / 'retraining', DATA / 'S02_comparison', DATA / 'walking_review']:
        for p in directory.rglob('*'):
            if p.is_file() and p.suffix in ['.json', '.npz', '.keras', '.tflite', '.cc', '.h']:
                protected[str(p)] = sha(p)
    for p in [BASE / 'train.py', BASE / 'improve.py', BASE / 'train_refresh.py', BASE / 'train_balanced.py']:
        protected[str(p)] = sha(p)
    check_hashes(protected)
    snapshot_path = OUT / 'run_plan.json'
    snapshot = {
        'review_date_india': '2026-12-10',
        'source_plan': str(PLAN_PATH), 'source_plan_sha256': sha(PLAN_PATH),
        'candidates': plan['candidates'], 'seeds': SEEDS,
        'primary_seed': SEEDS[0],
        'training_windows': 1592, 'training_trials': 45, 'development_windows': 540,
        'maximum_epochs': 100, 'batch_size': 32, 'optimizer': 'Adam 0.0007',
        'sample_weight_rule': plan['sample_weight_rule'], 'stopping': plan['stopping'],
        'ranking': plan['ranking'], 'comparison_gate': plan['local_comparison_gate'],
        'S02_role': plan['S02_role'],
        'operator_confirmation': {'date_india': '2026-12-10', 'source': 'User reply: Yes Lets move ahead',
            'question_confirmed': 'P01 kept walking in place for the full 20 seconds in all three S02 walking trials',
            'scope': 'User confirmation; not independently observed'},
        'runtime': {'python': sys.version, 'platform': platform.platform(), 'tensorflow': tf.__version__, 'numpy': np.__version__},
        'protected_files': protected, 'final_test_accessed': False,
        'dropbox_writes': False, 'board_uploaded': False,
    }
    if snapshot_path.exists():
        previous_snapshot = json.loads(snapshot_path.read_text())
        initial_source = OUT / 'training_source_initial.py'
        previous_source_hash = previous_snapshot['protected_files'][str(Path(__file__))]
        assert sha(initial_source) == previous_source_hash
        previous_snapshot['protected_files'][str(Path(__file__))] = sha(Path(__file__))
        assert previous_snapshot == snapshot, 'Run plan or inputs changed'
        dump(OUT / 'source_revision.json', {'initial_training_source_sha256': previous_source_hash,
            'completion_source_sha256': sha(Path(__file__)),
            'reason': 'Handle participant metrics for S02, which contains P01 only; do not emit undefined P02 accuracy',
            'training_models_reused': True, 'training_settings_changed': False})
    else:
        dump(snapshot_path, snapshot)
    train = np.load(DATA / 'train.npz', allow_pickle=False)
    dev = np.load(DATA / 'development.npz', allow_pickle=False)
    splits = {d['trial_id']: d for d in json.loads((DATA / 'trial_splits.json').read_text())}
    assert train['X'].shape == (1592, 200, 32) and dev['X'].shape == (540, 200, 32)
    assert len(set(train['trial_id'])) == 45 and len(set(dev['trial_id'])) == 15
    assert set(train['trial_id']).isdisjoint(dev['trial_id'])
    assert not any('20261116' in str(t) or '_S02_' in str(t) for t in np.concatenate([train['trial_id'], dev['trial_id']]))
    for ds, role in [(train, 'train'), (dev, 'development')]:
        assert np.isfinite(ds['X']).all()
        assert all(splits[str(t)]['split'] == role and splits[str(t)]['activity_label'] == LABELS[int(y)] for t, y in zip(ds['trial_id'], ds['y']))
    cells = [(splits[str(t)]['recording_date'], splits[str(t)]['participant_code'], LABELS[int(y)]) for t, y in zip(train['trial_id'], train['y'])]
    counts = Counter(cells)
    weights = np.array([len(cells) / (len(counts) * counts[c]) for c in cells], dtype='f4')
    assert len(counts) == 20 and np.isclose(weights.mean(), 1)
    totals = []
    for c in sorted(counts):
        mask = np.array([x == c for x in cells])
        total = float(weights[mask].sum())
        assert np.isclose(total, len(cells) / len(counts))
        totals.append({'date': c[0], 'participant': c[1], 'activity': c[2], 'windows': counts[c], 'per_window_weight': float(weights[mask][0]), 'total_weight': total})
    dump(OUT / 'training_weights.json', {'cells': totals, 'mean_weight': float(weights.mean()), 'training_groups': len(counts)})
    np.savez(OUT / 'training_weights.npz', weight=weights, trial_id=train['trial_id'], y=train['y'])
    raw = {'balanced128': (stats(train['X']), stats(dev['X'])), 'balanced160': (features(train['X']), features(dev['X']))}
    assert np.array_equal(raw['balanced160'][0][:, :128], raw['balanced128'][0])
    assert np.array_equal(raw['balanced160'][1][:, :128], raw['balanced128'][1])
    synthetic = np.zeros((2, 200, 32), dtype='f4')
    grid = np.arange(200) / 100
    synthetic[0] = np.sin(2 * np.pi * 2 * grid)[:, None]
    synthetic[1] = np.sin(2 * np.pi * 10 * grid)[:, None]
    ratios = features(synthetic)[:, 128:]
    assert np.all(ratios[0] > .999) and np.all(ratios[1] < 1e-6)
    normalized = {}
    for candidate, (ft, fd) in raw.items():
        scaler = StandardScaler().fit(ft)
        mean, scale = scaler.mean_.astype('f4'), scaler.scale_.astype('f4')
        assert np.all(scale > 0)
        np.savez(OUT / f'{candidate}_normalization.npz', mean=mean, scale=scale)
        if candidate == 'balanced128':
            previous = np.load(DATA / 'retraining/statistics_normalization.npz')
            assert np.array_equal(mean, previous['mean']) and np.array_equal(scale, previous['scale'])
        normalized[candidate] = (((ft - mean) / scale).astype('f4'), ((fd - mean) / scale).astype('f4'))
        assert all(np.isfinite(a).all() for a in normalized[candidate])
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(SEEDS[0])
    original = previous_build({'name': 'statistics_mlp', 'kind': 'mlp', 'hidden': [32, 16]})
    initial = original.get_weights()
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(SEEDS[0])
    check = build('balanced128', 128)
    assert all(np.array_equal(a, b) for a, b in zip(initial, check.get_weights()))
    assert len(initial) == len(check.get_weights())
    dump(OUT / 'input_checks.json', {'input_hashes_match_plan': True, 'train_dev_trials_disjoint': True,
        'S02_not_in_training_or_development': True, 'original_final_test_not_accessed': True,
        'equal_training_group_total_weights': True, 'feature_scalers_fit_on_training_only': True,
        '128_features_and_scaler_match_refreshed_baseline': True, '160_feature_first_128_match': True,
        '2Hz_and_10Hz_synthetic_feature_checks_passed': True, '128_architecture_and_initial_weights_match_existing_builder': True})
    result_path = OUT / 'development_results.json'
    results = json.loads(result_path.read_text()) if result_path.exists() else {}
    for candidate in plan['candidates']:
        name, width = candidate['name'], candidate['input_features']
        x, xd = normalized[name]
        for seed in SEEDS:
            key = f'{name}_seed{seed}'
            if key in results:
                assert sha(OUT / 'models' / f'{key}.keras') == results[key]['model_sha256']
                continue
            tf.keras.backend.clear_session()
            tf.keras.utils.set_random_seed(seed)
            tf.config.experimental.enable_op_determinism()
            model = build(name, width)
            assert model.count_params() == candidate['parameters']
            model.compile(optimizer=tf.keras.optimizers.Adam(.0007), loss='sparse_categorical_crossentropy', metrics=['accuracy'])
            options = tf.data.Options()
            options.threading.private_threadpool_size = 2
            td = tf.data.Dataset.from_tensor_slices((x, train['y'], weights)).shuffle(len(x), seed=seed).batch(32).with_options(options)
            dd = tf.data.Dataset.from_tensor_slices((xd, dev['y'])).batch(64).with_options(options)
            class Progress(tf.keras.callbacks.Callback):
                def on_epoch_end(self, epoch, logs=None):
                    if epoch == 0 or (epoch + 1) % 20 == 0:
                        print(key, 'epoch', epoch + 1, {k: round(float(v), 4) for k, v in logs.items()}, flush=True)
            start = time.monotonic()
            history = model.fit(td, validation_data=dd, epochs=100, verbose=0, callbacks=[Progress(),
                tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=12, restore_best_weights=True),
                tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', patience=5, factor=.5, min_lr=.00005)])
            probabilities = model(xd, training=False).numpy()
            pred = probabilities.argmax(1)
            path = OUT / 'models' / f'{key}.keras'
            model.save(path)
            reloaded = tf.keras.models.load_model(path)(xd, training=False).numpy()
            assert np.array_equal(probabilities, reloaded)
            result = score(dev['y'], pred, dev['trial_id'], splits)
            result.update({'seed': seed, 'candidate': name, 'parameters': model.count_params(), 'model_sha256': sha(path),
                'epochs_run': len(history.history['loss']), 'best_epoch': int(np.argmin(history.history['val_loss']) + 1),
                'training_seconds': time.monotonic() - start, 'model_reload_exact': True,
                'training_accuracy': float(np.mean(model(x, training=False).numpy().argmax(1) == train['y'])),
                'history': {k: [float(v) for v in values] for k, values in history.history.items()}})
            results[key] = result
            np.savez_compressed(OUT / f'{key}_development_predictions.npz', probabilities=probabilities, prediction=pred, truth=dev['y'], trial_id=dev['trial_id'], window_start_s=dev['window_start_s'])
            dump(result_path, results)
            print('RUN_COMPLETE', key, json.dumps({'accuracy': result['development']['accuracy'], 'macro_f1': result['development']['macro_f1'], 'walking_recall': result['development']['per_class']['walking_in_place']['recall'], 'P02': result['participant_activity_only']['P02']['accuracy']}), flush=True)
    summary = {name: aggregate([results[f'{name}_seed{s}'] for s in SEEDS]) for name in ['balanced128', 'balanced160']}
    old = json.loads((DATA / 'retraining/baseline_recheck.json').read_text())
    refreshed = json.loads((DATA / 'retraining/development_results.json').read_text())
    summary['original128'] = aggregate([old[str(s)] for s in SEEDS])
    summary['refreshed128'] = aggregate([refreshed[f'statistics_mlp_seed{s}'] for s in SEEDS])
    ranked = sorted(['balanced128', 'balanced160'], key=lambda n: (summary[n]['mean_macro_f1'], summary[n]['mean_minimum_class_recall']), reverse=True)
    chosen = ranked[0]
    gates = {n: summary[n]['mean_macro_f1'] > summary['original128']['mean_macro_f1'] and summary[n]['mean_participant_activity_accuracy']['P02'] >= summary['original128']['mean_participant_activity_accuracy']['P02'] for n in ranked}
    freeze = {'selection_data': 'Original 540-window development set only; reused for early stopping',
        'ranking': ranked, 'selected_candidate': chosen, 'primary_seed': SEEDS[0], 'all_candidate_gate_results': gates,
        'selected_candidate_meets_gate': gates[chosen], 'summary': summary,
        'S02_predictions_computed_at_selection': False, 'selection_locked': True,
        'selected_model_sha256': results[f'{chosen}_seed{SEEDS[0]}']['model_sha256'],
        'selected_scaler_sha256': sha(OUT / f'{chosen}_normalization.npz')}
    if (OUT / 'selection_freeze.json').exists():
        assert json.loads((OUT / 'selection_freeze.json').read_text()) == freeze
    else:
        dump(OUT / 'selection_freeze.json', freeze)
    print('SELECTION_FROZEN', chosen, 'gate_passed', gates[chosen], json.dumps(summary), flush=True)
    s02 = np.load(DATA / 'S02_comparison/S02_windows.npz', allow_pickle=False)
    assert len(s02['y']) == 535 and len(set(s02['trial_id'])) == 15
    assert set(s02['trial_id']).isdisjoint(train['trial_id']) and set(s02['trial_id']).isdisjoint(dev['trial_id'])
    norm = np.load(OUT / f'{chosen}_normalization.npz')
    feature_fn = stats if chosen == 'balanced128' else features
    s02x = ((feature_fn(s02['X']) - norm['mean']) / norm['scale']).astype('f4')
    selected = tf.keras.models.load_model(OUT / 'models' / f'{chosen}_seed{SEEDS[0]}.keras')
    prob = selected(s02x, training=False).numpy()
    pred = prob.argmax(1)
    s02_splits = dict(splits)
    for tid in set(s02['trial_id']):
        s02_splits[str(tid)] = {'recording_date': '2026-11-29', 'participant_code': 'P01'}
    s02_score = score(s02['y'], pred, s02['trial_id'], s02_splits)
    np.savez_compressed(OUT / 'selected_S02_predictions.npz', probabilities=prob, prediction=pred, truth=s02['y'], trial_id=s02['trial_id'], window_start_s=s02['window_start_s'])
    dump(OUT / 'selected_S02_results.json', {'candidate': chosen, 'seed': SEEDS[0], 'status': 'Descriptive replay on inspected S02; not fresh validation', **s02_score})
    export = {'exported': False, 'reason': 'Selected candidate did not pass predeclared comparison gate'}
    if gates[chosen]:
        devx = normalized[chosen][1]
        expected = selected(devx, training=False).numpy()
        converter = tf.lite.TFLiteConverter.from_keras_model(selected)
        converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
        binary = converter.convert()
        model_path = OUT / 'models' / f'{chosen}_primary_fp32.tflite'
        model_path.write_bytes(binary)
        interpreter = tf.lite.Interpreter(model_content=binary, num_threads=1,
            experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_REF)
        interpreter.allocate_tensors()
        inp, out = interpreter.get_input_details()[0], interpreter.get_output_details()[0]
        all_errors = []
        for label, xx, target in [('development', devx, expected), ('S02_inspected_replay', s02x, prob)]:
            got = []
            for row in xx:
                interpreter.set_tensor(inp['index'], row[None])
                interpreter.invoke()
                got.append(interpreter.get_tensor(out['index'])[0].copy())
            got = np.asarray(got)
            error = float(np.max(np.abs(got - target)))
            assert error < 1e-5 and np.array_equal(got.argmax(1), target.argmax(1))
            all_errors.append({'dataset': label, 'windows': len(xx), 'maximum_probability_difference': error, 'all_predictions_match': True})
        export = {'exported': True, 'model_bytes': len(binary), 'sha256': sha(model_path), 'checks': all_errors,
            'input_shape': inp['shape'].tolist(), 'on_board_verified': False, 'micro_runtime_verified': False}
    dump(OUT / 'export_checks.json', export)
    review = {'date_india': '2026-12-10', 'training_runs_completed': len(results), 'summary': summary,
        'ranking': ranked, 'selected_candidate': chosen, 'primary_seed': SEEDS[0],
        'selected_candidate_meets_gate': gates[chosen], 'S02_descriptive_only': s02_score['development'],
        'fresh_validation_done': False, 'original_final_test_accessed': False,
        'dropbox_model_changed': False, 'board_uploaded': False, 'export': export,
        'decision': ('Local candidate only; verify C++ preprocessing and Micro runtime, then measure on board and validate fresh data' if gates[chosen] else 'Do not replace the current shared model; neither improvement nor deployment is assumed from these results'),
        'limitations': ['Development set is reused for stopping and candidate selection', 'S02 influenced the experiment plan and is no longer untouched validation', 'Overlapping windows are correlated', 'S01 and S02 include P01 only', 'Board timing, memory, and new model live performance have not been measured']}
    dump(OUT / 'review_summary.json', review)
    with (OUT / 'comparison.csv').open('w', newline='') as stream:
        w = csv.writer(stream)
        w.writerow(['Model', 'Mean development accuracy (%)', 'Mean macro F1', 'P01 activity accuracy (%)', 'P02 activity accuracy (%)', *[l + ' mean recall (%)' for l in LABELS]])
        for n in ['original128', 'refreshed128', 'balanced128', 'balanced160']:
            r = summary[n]
            w.writerow([n, r['mean_accuracy'] * 100, r['mean_macro_f1'], r['mean_participant_activity_accuracy']['P01'] * 100, r['mean_participant_activity_accuracy']['P02'] * 100, *[r['mean_class_recall'][l] * 100 for l in LABELS]])
    rows = ''.join('<tr><td>' + html.escape(n) + '</td><td>' + f"{r['mean_accuracy']:.2%}</td><td>{r['mean_macro_f1']:.3f}</td><td>{r['mean_participant_activity_accuracy']['P01']:.2%}</td><td>{r['mean_participant_activity_accuracy']['P02']:.2%}</td>" + ''.join(f"<td>{r['mean_class_recall'][l]:.2%}</td>" for l in LABELS) + '</tr>' for n, r in summary.items())
    text = '<!doctype html><html><head><meta charset="utf-8"><title>WiFiHAR model comparison</title><style>body{font:16px/1.5 Arial,sans-serif;margin:30px;color:#222}table{border-collapse:collapse}td,th{padding:8px;border:1px solid #ccc;text-align:left}th{background:#eee}</style></head><body><h1>WiFiHAR model comparison</h1><p>December 10, 2026. Three fixed training runs for each planned version. Training uses 1592 windows from 45 trials. The earlier 540 development windows are used for selection.</p><table><tr><th>Model</th><th>Accuracy</th><th>Macro F1</th><th>P01 activities</th><th>P02 activities</th>' + ''.join('<th>' + l.replace('_', ' ') + ' recall</th>' for l in LABELS) + '</tr>' + rows + '</table>'
    text += '<h2>Decision</h2><p>Chosen by the fixed development rule: ' + chosen + '. Comparison gate: ' + str(gates[chosen]) + '. ' + html.escape(review['decision']) + '</p>'
    r = s02_score['development']
    text += f"<h2>S02 replay, for description only</h2><p>Primary seed {SEEDS[0]}. Accuracy {r['accuracy']:.2%}; macro F1 {r['macro_f1']:.3f}; walking recall {r['per_class']['walking_in_place']['recall']:.2%}; trial-vote accuracy {r['trial_majority_vote']['accuracy']:.2%}. This is not fresh validation.</p>"
    text += '<h2>Limits and next work</h2><ul>' + ''.join('<li>' + html.escape(x) + '</li>' for x in review['limitations']) + '</ul><p>The user confirmed full-duration walking for all three S02 walking trials. No shared model replacement or board upload was performed.</p></body></html>'
    (OUT / 'review.html').write_text(text)
    check_hashes(protected)
    dump(OUT / 'verification.json', {'all_protected_files_unchanged': True, 'six_runs_completed': len(results) == 6,
        'all_six_models_reload_exactly': all(r['model_reload_exact'] for r in results.values()),
        'selection_frozen_before_S02_predictions': True, 'S02_not_used_to_fit_or_rank': True,
        'original_final_test_accessed': False, 'dropbox_writes': False, 'board_uploaded': False,
        'input_checks_sha256': sha(OUT / 'input_checks.json'),
        'selection_freeze_sha256': sha(OUT / 'selection_freeze.json'),
        'artifacts': {p.name: sha(p) for p in [OUT / 'review_summary.json', OUT / 'comparison.csv', OUT / 'export_checks.json', OUT / 'selected_S02_results.json', OUT / 'review.html']}})
    print('EXPERIMENT_COMPLETE', json.dumps({'chosen': chosen, 'gate_passed': gates[chosen], 'S02_accuracy': r['accuracy'], 'S02_walking_recall': r['per_class']['walking_in_place']['recall'], 'export': export, 'decision': review['decision']}), flush=True)


if __name__ == '__main__':
    main()
