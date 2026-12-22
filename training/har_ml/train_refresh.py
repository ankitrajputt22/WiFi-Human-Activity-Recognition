"""Repeat the existing statistics MLP with S01 added; no new architecture search."""
import os
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
os.environ.setdefault('TF_NUM_INTRAOP_THREADS', '2')
os.environ.setdefault('TF_NUM_INTEROP_THREADS', '2')
os.environ.setdefault('OMP_NUM_THREADS', '2')
from pathlib import Path
import hashlib
import json
import time

import numpy as np
import tensorflow as tf
from sklearn.preprocessing import StandardScaler
from improve import build, stats
from train import evaluate, metric

BASE = Path(__file__).resolve().parent
DATA = BASE / 'run_refresh_v1'
OUT = DATA / 'retraining'
SEEDS = [20261122, 20261123, 20261124]
SPEC = {'name': 'statistics_mlp', 'kind': 'mlp', 'transform': 'statistics128', 'hidden': [32, 16]}
LABELS = ['standing', 'walking_in_place', 'arm_raises', 'torso_bends', 'background']


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def dump(p, value):
    p.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def person_metrics(y, pred, ids, splits):
    result = {}
    for person in ['P01', 'P02']:
        mask = np.asarray([splits[str(t)]['participant_code'] == person for t in ids]) & (y != 4)
        result[person] = {'windows': int(mask.sum()),
                          'accuracy': float(np.mean(y[mask] == pred[mask])),
                          'per_activity_recall': {
                              label: float(np.mean(pred[mask & (y == k)] == k))
                              for k, label in enumerate(LABELS[:4])}}
    return result


def main():
    OUT.mkdir(exist_ok=True)
    (OUT / 'models').mkdir(exist_ok=True)
    protected = [DATA / n for n in ['train.npz', 'development.npz', 'normalization.npz',
                                  'trial_splits.json', 'preprocessing_protocol.json']]
    protected += [BASE / 'run_v1' / n for n in ['train.npz', 'development.npz', 'normalization.npz',
                                              'trial_splits.json', 'preprocessing_protocol.json']]
    protected += [BASE / 'run_v2/statistics_normalization.npz']
    protected += [BASE / 'run_v2/models' / (('statistics_mlp' if i == 0 else f'statistics_mlp_seed{s}') + '.keras')
                  for i, s in enumerate(SEEDS)]
    shared = Path('<original-data-root>/deployment/live_statistics_v1/main')
    protected += [shared / n for n in ['har_model.cc', 'har_statistics.h']]
    plan = {
        'review_date': '2026-11-29', 'candidate': SPEC, 'seeds': SEEDS,
        'retained_model_seed': SEEDS[0], 'new_data': 'S01 training only, 517 windows',
        'training_windows': 1592, 'development_windows': 540,
        'architecture_search': False, 'optimizer': 'Adam, learning rate 0.0007',
        'maximum_epochs': 100, 'batch_size': 32,
        'early_stopping': 'Existing development loss, patience 12, restore best weights.',
        'learning_rate_reduction': 'Existing development loss, patience 5, factor 0.5, minimum 0.00005.',
        'scaling': 'Frozen original channel scaling; statistics scaling fitted only on combined training windows.',
        'comparison': 'Same architecture and three fixed seeds as the current statistics MLP; report all seeds and P02 activity-only results.',
        'decision_rule': 'Local candidate only if mean development macro F1 improves and mean P02 activity-only accuracy does not decrease. Keep the primary seed; never select the best seed.',
        'deployment_policy': 'No shared model change or upload in this step. Fresh S02 and board verification remain required.',
        'S02_used': False, 'final_test_used': False,
        'limitations': ['Development set is reused for early stopping and model review.',
                        'Overlapping windows are correlated.', 'S01 contains P01 only.',
                        'Activity-only participant scores exclude empty-room background trials.'],
        'protected_files': {str(p): sha(p) for p in protected},
        'source_sha256': sha(Path(__file__)),
    }
    pp = OUT / 'experiment_plan.json'
    if pp.exists():
        assert json.loads(pp.read_text()) == plan, 'Plan/inputs changed during this run.'
    else:
        dump(pp, plan)
    train = np.load(DATA / 'train.npz', allow_pickle=False)
    dev = np.load(DATA / 'development.npz', allow_pickle=False)
    splits = {d['trial_id']: d for d in json.loads((DATA / 'trial_splits.json').read_text())}
    assert train['X'].shape == (1592, 200, 32) and dev['X'].shape == (540, 200, 32)
    assert all(splits[str(t)]['split'] == 'train' for t in train['trial_id'])
    assert all(splits[str(t)]['split'] == 'development' for t in dev['trial_id'])
    assert set(train['trial_id']).isdisjoint(dev['trial_id'])
    assert not any('20261116' in str(t) for t in np.concatenate([train['trial_id'], dev['trial_id']]))
    ft, fd = stats(train['X']), stats(dev['X'])
    scaler = StandardScaler().fit(ft)
    mean, scale = scaler.mean_.astype('f4'), scaler.scale_.astype('f4')
    np.savez(OUT / 'statistics_normalization.npz', mean=mean, scale=scale)
    x, xd = ((ft - mean) / scale).astype('f4'), ((fd - mean) / scale).astype('f4')
    assert np.isfinite(x).all() and np.isfinite(xd).all()
    assert np.allclose(x.mean(0), 0, atol=1e-5)
    old_norm = np.load(BASE / 'run_v2/statistics_normalization.npz')
    old_xd = ((fd - old_norm['mean']) / old_norm['scale']).astype('f4')
    results_path = OUT / 'development_results.json'
    results = json.loads(results_path.read_text()) if results_path.exists() else {}
    for seed in SEEDS:
        name = f'statistics_mlp_seed{seed}'
        if name in results:
            continue
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(seed)
        tf.config.experimental.enable_op_determinism()
        model = build(SPEC)
        assert model.count_params() == 4741
        model.compile(optimizer=tf.keras.optimizers.Adam(.0007),
                      loss='sparse_categorical_crossentropy', metrics=['accuracy'])
        opts = tf.data.Options()
        opts.threading.private_threadpool_size = 2
        td = tf.data.Dataset.from_tensor_slices((x, train['y'])).shuffle(len(x), seed=seed).batch(32).with_options(opts)
        dd = tf.data.Dataset.from_tensor_slices((xd, dev['y'])).batch(64).with_options(opts)

        class Progress(tf.keras.callbacks.Callback):
            def on_epoch_end(self, epoch, logs=None):
                if epoch == 0 or (epoch + 1) % 20 == 0:
                    print(name, 'epoch', epoch + 1, {k: round(float(v), 4) for k, v in logs.items()}, flush=True)

        begin = time.monotonic()
        history = model.fit(td, validation_data=dd, epochs=100, verbose=0, callbacks=[
            Progress(), tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=12, restore_best_weights=True),
            tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', patience=5, factor=.5, min_lr=.00005)])
        probabilities = model(xd, training=False).numpy()
        pred = probabilities.argmax(1)
        path = OUT / 'models' / (name + '.keras')
        model.save(path)
        reloaded = tf.keras.models.load_model(path)(xd, training=False).numpy()
        assert np.array_equal(probabilities, reloaded)
        train_pred = model(x, training=False).numpy().argmax(1)
        new_mask = np.asarray([splits[str(t)].get('collection_session') == 'S01' for t in train['trial_id']])
        results[name] = {'seed': seed, 'parameters': model.count_params(),
                         'epochs_run': len(history.history['loss']),
                         'best_epoch': int(np.argmin(history.history['val_loss']) + 1),
                         'training_seconds': time.monotonic() - begin,
                         'development': evaluate(dev['y'], pred, dev['trial_id']),
                         'participant_activity_only': person_metrics(dev['y'], pred, dev['trial_id'], splits),
                         'training_accuracy': float(np.mean(train_pred == train['y'])),
                         'S01_training_accuracy_not_validation': float(np.mean(train_pred[new_mask] == train['y'][new_mask])),
                         'model_reload_exact': True,
                         'history': {k: [float(v) for v in vals] for k, vals in history.history.items()}}
        np.savez_compressed(OUT / (name + '_development_predictions.npz'), probabilities=probabilities,
                            prediction=pred, truth=dev['y'], trial_id=dev['trial_id'], window_start_s=dev['window_start_s'])
        dump(results_path, results)
        print('SEED_COMPLETE', seed, 'accuracy', results[name]['development']['accuracy'],
              'macro_f1', results[name]['development']['macro_f1'], flush=True)

    baseline_results = {}
    old_saved = json.loads((BASE / 'run_v2/development_results.json').read_text())
    for i, seed in enumerate(SEEDS):
        name = 'statistics_mlp' if i == 0 else f'statistics_mlp_seed{seed}'
        model = tf.keras.models.load_model(BASE / 'run_v2/models' / (name + '.keras'))
        prob = model(old_xd, training=False).numpy()
        saved = np.load(BASE / 'run_v2' / (name + '_development_predictions.npz'))
        assert np.array_equal(prob.argmax(1), saved['prediction'])
        assert np.allclose(prob, saved['probabilities'], atol=1e-6)
        score = evaluate(dev['y'], prob.argmax(1), dev['trial_id'])
        assert score['accuracy'] == old_saved[name]['development']['accuracy']
        baseline_results[str(seed)] = {'development': score,
                                      'participant_activity_only': person_metrics(dev['y'], prob.argmax(1), dev['trial_id'], splits)}
    dump(OUT / 'baseline_recheck.json', baseline_results)

    def aggregate(items):
        return {'mean_accuracy': float(np.mean([r['development']['accuracy'] for r in items])),
                'mean_macro_f1': float(np.mean([r['development']['macro_f1'] for r in items])),
                'seed_accuracies': [r['development']['accuracy'] for r in items],
                'seed_macro_f1': [r['development']['macro_f1'] for r in items],
                'mean_participant_activity_accuracy': {
                    p: float(np.mean([r['participant_activity_only'][p]['accuracy'] for r in items]))
                    for p in ['P01', 'P02']}}

    new_summary = aggregate([results[f'statistics_mlp_seed{s}'] for s in SEEDS])
    old_summary = aggregate([baseline_results[str(s)] for s in SEEDS])
    promising = (new_summary['mean_macro_f1'] > old_summary['mean_macro_f1'] and
                 new_summary['mean_participant_activity_accuracy']['P02'] >= old_summary['mean_participant_activity_accuracy']['P02'])
    primary = results[f'statistics_mlp_seed{SEEDS[0]}']
    summary = {'baseline': old_summary, 'refreshed': new_summary,
               'primary_seed': SEEDS[0], 'primary_development': primary['development'],
               'primary_participant_activity_only': primary['participant_activity_only'],
               'local_candidate_meets_comparison_rule': promising,
               'decision': 'Keep as a local candidate pending fresh S02 and embedded checks.' if promising else
                           'Do not promote based on this development comparison. Preserve results for review.',
               'shared_model_changed': False, 'board_uploaded': False,
               'S02_used': False, 'final_test_used': False,
               'limitations': plan['limitations']}
    dump(OUT / 'review_summary.json', summary)

    primary_model = tf.keras.models.load_model(OUT / 'models' / f'statistics_mlp_seed{SEEDS[0]}.keras')
    expected = primary_model(xd, training=False).numpy()
    converter = tf.lite.TFLiteConverter.from_keras_model(primary_model)
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
    binary = converter.convert()
    model_path = OUT / 'models/statistics_mlp_fp32.tflite'
    model_path.write_bytes(binary)
    interpreter = tf.lite.Interpreter(model_content=binary, num_threads=1,
        experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_REF)
    interpreter.allocate_tensors()
    inp, out = interpreter.get_input_details()[0], interpreter.get_output_details()[0]
    assert inp['shape'].tolist() == [1, 128] and inp['dtype'] == np.float32
    probs = []
    for row in xd:
        interpreter.set_tensor(inp['index'], row[None])
        interpreter.invoke()
        probs.append(interpreter.get_tensor(out['index'])[0].copy())
    probs = np.asarray(probs)
    error = float(np.max(np.abs(probs - expected)))
    assert error < 1e-5 and np.array_equal(probs.argmax(1), expected.argmax(1))
    from tensorflow.lite.python import schema_py_generated as schema
    codes = {v: k for k, v in vars(schema.BuiltinOperator).items() if isinstance(v, int)}
    flat = schema.Model.GetRootAsModel(binary, 0)
    operators = [codes[flat.OperatorCodes(i).BuiltinCode()] for i in range(flat.OperatorCodesLength())]
    assert set(operators) <= {'FULLY_CONNECTED', 'SOFTMAX'}
    fixtures = OUT / 'host_fixtures'
    fixtures.mkdir(exist_ok=True)
    dev['X'].astype('<f4').tofile(fixtures / 'development_input.f32')
    probs.astype('<f4').tofile(fixtures / 'expected_probabilities.f32')
    np.savez_compressed(OUT / 'tflite_development_predictions.npz', probabilities=probs, prediction=probs.argmax(1))
    dump(OUT / 'export_checks.json', {'model_bytes': len(binary), 'sha256': sha(model_path),
         'input_shape': inp['shape'].tolist(), 'operators': operators,
         'maximum_probability_difference': error, 'matching_predictions': 540,
         'model_reload_verified_all_seeds': True, 'on_board_verified': False})
    assert all(sha(Path(p)) == digest for p, digest in plan['protected_files'].items())
    dump(OUT / 'verification.json', {'all_protected_files_unchanged': True,
         'training_scaler_only': True, 'all_three_baselines_reloaded_and_matched': True,
         'all_three_new_models_reloaded_and_matched': True,
         'all_540_tflite_predictions_match': True, 'S02_used': False, 'final_test_used': False})
    print('TRAINING_AND_EXPORT_COMPLETE', json.dumps({
        'baseline': old_summary, 'refreshed': new_summary, 'decision': summary['decision'],
        'export_bytes': len(binary), 'conversion_max_error': error}), flush=True)


if __name__ == '__main__':
    main()
