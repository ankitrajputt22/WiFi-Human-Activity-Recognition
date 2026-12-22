"""Descriptive walking review and prospective experiment plan; no model fitting."""
import os
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
os.environ.setdefault('TF_NUM_INTRAOP_THREADS', '2')
os.environ.setdefault('TF_NUM_INTEROP_THREADS', '2')
from pathlib import Path
import collections
import hashlib
import html
import json

import numpy as np
import tensorflow as tf
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent
RUN = BASE / 'run_refresh_v1'
S02 = RUN / 'S02_comparison'
RETRAIN = RUN / 'retraining'
OUT = RUN / 'walking_review'
LABELS = ['standing', 'walking_in_place', 'arm_raises', 'torso_bends', 'background']


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def dump(p, d):
    p.write_text(json.dumps(d, indent=2, allow_nan=False) + '\n')


def stats(x):
    return np.concatenate([x.mean(1), x.std(1), np.abs(np.diff(x, axis=1)).mean(1), np.ptp(x, axis=1)], axis=1).astype('f4')


def temporal_summary(x):
    centered = x - x.mean(1, keepdims=True)
    power = np.abs(np.fft.rfft(centered, axis=1)) ** 2
    hz = np.fft.rfftfreq(200, d=.01)
    ratios = power[:, (hz >= .5) & (hz <= 5), :].sum(1) / (power[:, 1:, :].sum(1) + 1e-9)
    return {'mean_population_std_across_channels': x.std(1).mean(1),
            'mean_absolute_successive_difference_across_channels': np.abs(np.diff(x, axis=1)).mean((1, 2)),
            'mean_0p5_to_5Hz_energy_ratio_across_channels': ratios.mean(1)}


def quantiles(values):
    values = np.asarray(values)
    return {'count': len(values), 'minimum': float(values.min()),
            'p25': float(np.quantile(values, .25)), 'median': float(np.median(values)),
            'p75': float(np.quantile(values, .75)), 'maximum': float(values.max())}


def main():
    assert not OUT.exists(), 'Preserve the first error review.'
    frozen = json.loads((S02 / 'evaluation_plan.json').read_text())['protected_files']
    protected = dict(frozen)
    for p in [RUN / 'S01.npz', S02 / 'S02_windows.npz', S02 / 'refreshed_primary_predictions.npz',
              RETRAIN / 'development_results.json', S02 / 'model_results.json',
              S02 / 'comparison_summary.json', S02 / 'verification.json']:
        protected[str(p)] = sha(p)
    assert all(sha(Path(p)) == h for p, h in protected.items())
    OUT.mkdir()
    dump(OUT / 'review_scope.json', {
        'purpose': 'Describe walking errors and define a bounded future experiment, not improve a model in this review.',
        'source_sha256': sha(Path(__file__)), 'protected_inputs': protected,
        'S02_status': 'Previously inspected validation block; now also informs a future development plan. Historical fixed-model scores remain unchanged.',
        'not_done': ['No model or scaler fitting', 'No threshold or smoothing changes',
                     'No seed selection', 'No original final-test access', 'No Dropbox writes']})
    data = np.load(S02 / 'S02_windows.npz')
    saved = np.load(S02 / 'refreshed_primary_predictions.npz')
    assert all(np.array_equal(data[k], saved[k]) for k in ['trial_id', 'window_start_s'])
    assert np.array_equal(data['y'], saved['truth'])
    y, pred, prob = saved['truth'], saved['prediction'], saved['probabilities']
    assert np.array_equal(prob.argmax(1), pred)
    audits = {d['trial_id']: d for d in json.loads((S02 / 'window_audit.json').read_text())}
    manifest_path = Path('<original-data-root>/recordings/development_refresh/S02/manifest.jsonl')
    raw_metadata = {d['trial_id']: d for d in [json.loads(l) for l in manifest_path.read_text().splitlines() if l.strip()]}
    summary = json.loads((S02 / 'comparison_summary.json').read_text())
    walking_trials = sorted(set(data['trial_id'][y == 1]))
    assert len(walking_trials) == 3
    per_trial = []
    errors = []
    for trial in walking_trials:
        mask = data['trial_id'] == trial
        assert np.all(y[mask] == 1)
        a = audits[str(trial)]
        q = raw_metadata[str(trial)]['quality']
        coverage = a['window_coverage']
        assert len(coverage) == int(mask.sum())
        assert not a['excluded_windows'] and int(mask.sum()) == 37
        correct = pred[mask] == 1
        quality_groups = {}
        for label, which in [('correct', correct), ('incorrect', ~correct)]:
            selected = [c for c, use in zip(coverage, which) if use]
            if selected:
                quality_groups[label] = {
                    'window_count': len(selected),
                    'records_per_window': quantiles([c['records'] for c in selected]),
                    'missing_sender_fraction': quantiles([c['missing_sequence_fraction'] for c in selected])}
        item = {'trial_id': str(trial), 'repetition': a['repetition'],
                'correct_windows': int(correct.sum()), 'total_windows': int(mask.sum()),
                'recall': float(correct.mean()), 'excluded_windows': 0,
                'prediction_counts': {LABELS[int(k)]: int(v) for k, v in collections.Counter(pred[mask]).items()},
                'record_rate_hz': q['record_rate_hz'], 'maximum_gap_s': q['maximum_gap_s'],
                'trial_missing_sender_fraction': q['missing_sequence_fraction'],
                'complete_rows_parse_fraction': q['complete_row_parse_fraction'],
                'window_quality_by_outcome': quality_groups,
                'walking_output_probability': quantiles(prob[mask, 1])}
        per_trial.append(item)
        for idx in np.flatnonzero(mask & (pred != y)):
            errors.append({'trial_id': str(trial), 'window_start_s': float(data['window_start_s'][idx]),
                           'recorded_activity': 'walking_in_place', 'predicted_activity': LABELS[int(pred[idx])],
                           'output_probabilities_not_calibrated': prob[idx].tolist()})
    assert sum(d['correct_windows'] for d in per_trial) == 36
    assert sum(d['total_windows'] for d in per_trial) == 111
    assert len(errors) == 75
    s01 = np.load(RUN / 'S01.npz')
    normalization = np.load(RETRAIN / 'statistics_normalization.npz')
    model_path = RETRAIN / 'models/statistics_mlp_fp32.tflite'
    it = tf.lite.Interpreter(model_path=str(model_path), num_threads=1,
        experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_REF)
    it.allocate_tensors()
    inp, out = it.get_input_details()[0], it.get_output_details()[0]
    z = ((stats(s01['X']) - normalization['mean']) / normalization['scale']).astype('f4')
    training_predictions = []
    for row in z:
        it.set_tensor(inp['index'], row[None])
        it.invoke()
        training_predictions.append(int(it.get_tensor(out['index'])[0].argmax()))
    training_predictions = np.asarray(training_predictions)
    training_reference = []
    for trial in sorted(set(s01['trial_id'][s01['y'] == 1])):
        mask = s01['trial_id'] == trial
        training_reference.append({'trial_id': str(trial), 'windows': int(mask.sum()),
                                   'correct_windows': int((training_predictions[mask] == 1).sum()),
                                   'recall_training_only': float(np.mean(training_predictions[mask] == 1))})
    dev = json.loads((RETRAIN / 'development_results.json').read_text())['statistics_mlp_seed20261122']
    distributions = {}
    for name, dataset in [('S01_training', s01), ('S02_inspected', data)]:
        desc = temporal_summary(dataset['X'])
        distributions[name] = {label: {k: quantiles(v[dataset['y'] == i]) for k, v in desc.items()}
                               for i, label in enumerate(LABELS)}
    assignments = {d['trial_id']: d for d in json.loads((RUN / 'trial_splits.json').read_text())}
    train = np.load(RUN / 'train.npz')
    cells = collections.Counter((assignments[str(t)]['recording_date'], assignments[str(t)]['participant_code'], LABELS[int(label)])
                                for t, label in zip(train['trial_id'], train['y']))
    weights = np.asarray([len(train['y']) / (len(cells) * cells[(assignments[str(t)]['recording_date'], assignments[str(t)]['participant_code'], LABELS[int(label)])])
                          for t, label in zip(train['trial_id'], train['y'])], dtype='f4')
    assert len(cells) == 20 and np.isclose(weights.mean(), 1)
    for cell in cells:
        mask = np.asarray([(assignments[str(t)]['recording_date'], assignments[str(t)]['participant_code'], LABELS[int(label)]) == cell
                           for t, label in zip(train['trial_id'], train['y'])])
        assert np.isclose(weights[mask].sum(), len(train['y']) / len(cells))
    evidence = {'status': 'walking_error_review_complete',
        'S02_walking_windows': 111, 'correct_walking_windows': 36, 'incorrect_walking_windows': 75,
        'walking_recall': 36 / 111, 'walking_prediction_counts': dict(collections.Counter(LABELS[int(v)] for v in pred[y == 1])),
        'walking_trials': per_trial,
        'quality_finding': 'All 37 windows per walking trial survive the frozen checks. No malformed complete rows or window exclusions occur in these three trials. Gap-based exclusions do not explain the walking errors.',
        'S01_training_walking_reference_not_validation': training_reference,
        'old_development_walking_recall_refreshed_primary': dev['development']['per_class']['walking_in_place']['recall'],
        'old_development_walking_recall_by_participant': {
            p: dev['participant_activity_only'][p]['per_activity_recall']['walking_in_place'] for p in ['P01', 'P02']},
        'descriptive_window_distributions': distributions,
        'feature_finding': 'Current 128 inputs summarize amplitude and successive differences; they do not explicitly represent frequency-band energy. The proposed band-energy feature already exists in the earlier desktop baseline. Its usefulness for this compact model remains untested.',
        'cause_limit': 'Saved CSI, labels and predictions do not establish the physical cause or actual pace. Numerical runtime agreement does not establish label accuracy. No physical mistake by P01 is inferred.',
        'fit_performed': False, 'threshold_changed': False, 'final_test_opened': False,
        'S02_used_as_development_evidence_for_future_plan': True}
    plan = {'status': 'prospective_local_experiment_defined_not_run',
        'motivation': 'Walking errors persist across otherwise usable S02 trials; old-development regressions must also be addressed.',
        'input_files': {str(RUN / n): sha(RUN / n) for n in ['train.npz', 'development.npz', 'trial_splits.json', 'normalization.npz']},
        'training_data': 'Existing combined training only: 1592 windows, 45 whole trials. Do not fit on S02.',
        'early_stopping_and_ranking_data': 'Existing original 540-window development set; already reused, not untouched validation.',
        'baseline': 'Existing unweighted refreshed 128-input model across seeds 20261122/23/24; no baseline retraining required.',
        'candidates': [
            {'name': 'balanced128', 'input_features': 128, 'hidden': [32, 16], 'parameters': 4741,
             'change': 'Only training sample weights; same current feature definition.'},
            {'name': 'balanced160', 'input_features': 160, 'hidden': [32, 16], 'parameters': 5765,
             'change': 'Same sample weights, plus the 32 existing per-channel 0.5-to-5 Hz energy ratios from train.py features().'}],
        'sample_weight_rule': 'For cell=(Windows collection date, participant code, class), weight_i=N/(number_of_cells * windows_in_cell). All 20 observed cells have equal total weight. Mean sample weight is one. Empty-room participant codes are collection-block labels.',
        'weight_rule_checked': True,
        'feature_scaling': 'Frozen original channel scaler; feature scaler fitted only on combined training windows before weights; no S02 fit.',
        'spectral_definition': 'Mean-center each of 32 channels within the 200-sample window. Compute rFFT powers. Divide the sum at 0.5..5 Hz inclusive by the sum of all non-DC rFFT powers plus 1e-9, matching train.py exactly. Append 32 ratios after the current 128 statistics.',
        'frequency_limit': 'Two-second windows give a 0.5 Hz grid. This feature is a hypothesis, not proof of cadence or a promised fix.',
        'seeds': [20261122, 20261123, 20261124], 'new_training_runs': 6,
        'maximum_epochs': 100, 'batch_size': 32, 'optimizer': 'Adam 0.0007',
        'stopping': 'Same original development-loss EarlyStopping patience 12, restore best; learning-rate reduction patience 5, factor 0.5, minimum 0.00005.',
        'ranking': 'Three-seed mean original-development macro F1; tie-break mean minimum per-class recall; retain seed 20261122 and never pick the best seed.',
        'local_comparison_gate': 'Must exceed the original pre-S01 three-seed mean macro F1 0.6946699648042 without reducing original P02 activity-only mean accuracy 0.5208333333333334. Report all class recalls and per-participant results, even if the gate fails.',
        'S02_role': 'Descriptive secondary replay after ranking only. S02 has informed this plan, so future scores are development observations, not new validation.',
        'no_deployment_automatic': 'No Dropbox model replacement. Require export parity, C++ feature parity, Micro checks and actual ESP timing/memory checks before any deployment recommendation.',
        'additional_compute_risk': 'The 160-feature candidate adds spectral processing outside the neural network. ESP cost and memory must be measured; no timing claim is made.',
        'fresh_validation': 'After candidate and criteria are frozen, collect a separate P01 15-trial session at least 24 elapsed hours after the latest development recording and on a later Windows local date. This is a chosen practical separation rule, not a guarantee of independence. Record timestamps and actual setup.',
        'P02_scope': 'For updated claims about P02, also validate a new P02 session. P02 is already represented in original training, so this is not an unseen-person test. An additional unseen participant is needed for an unseen-person claim.',
        'physical_instructions': 'Keep original board geometry and marked position. Walk in place at a steady comfortable pace with natural arm movement. Confirm the activity is continuous for the full capture. Do not adjust movement to chase predicted labels.',
        'final_test': 'Original November 16 waveforms remain unopened. Final acceptance targets remain to be agreed and frozen before final testing.',
        'training_started': False, 'new_recording_requested_now': False}
    dump(OUT / 'error_evidence.json', evidence)
    dump(OUT / 'incorrect_walking_windows.json', errors)
    dump(OUT / 'improvement_plan.json', plan)
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
    fig, axes = plt.subplots(3, 1, figsize=(11, 8.5), sharex=True, layout='constrained')
    for ax, item, trial in zip(axes, per_trial, walking_trials):
        mask = data['trial_id'] == trial
        ax.axhline(1, ls='--', color=colors[1], lw=1, label='Recorded: walking in place')
        ax.scatter(data['window_start_s'][mask], pred[mask], c=[colors[int(k)] for k in pred[mask]], s=32)
        ax.set(yticks=range(5), yticklabels=[s.replace('_', ' ') for s in LABELS], ylim=(-.5, 4.5),
               xlim=(-.5, 20), title=f'Repetition {item["repetition"]}: {item["correct_windows"]}/37 walking windows correct; no excluded windows')
        ax.grid(axis='x', alpha=.2)
    axes[-1].set_xlabel('Window start time within the trial (seconds)')
    fig.suptitle('Refreshed model: walking errors on inspected S02 data')
    fig.savefig(OUT / 'walking_predictions.png', dpi=160)
    plt.close(fig)
    rows_html = ''.join(f'<tr><td>{d["repetition"]}</td><td>{d["correct_windows"]}/37 ({d["recall"]:.2%})</td>'
        f'<td>{d["record_rate_hz"]:.2f}</td><td>{d["maximum_gap_s"]:.3f}</td><td>{d["trial_missing_sender_fraction"]:.2%}</td>'
        f'<td>{html.escape(str(d["prediction_counts"]))}</td></tr>' for d in per_trial)
    training_text = '; '.join(f'{d["correct_windows"]}/{d["windows"]}' for d in training_reference)
    text = f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Walking error review and improvement plan</title><style>body{{font:16px/1.5 Arial;max-width:1100px;margin:32px auto;padding:0 20px}}table{{border-collapse:collapse;width:100%}}td,th{{border:1px solid #bbb;padding:8px;text-align:left}}th{{background:#eee}}img{{max-width:100%}}h1,h2{{line-height:1.25}}</style></head><body>
<h1>Walking error review and improvement plan</h1><p>November 29, 2026. This is a development review. No training or board upload was performed.</p>
<h2>What the saved data shows</h2><p>The refreshed model correctly labels 36 of 111 S02 walking windows (32.43%). The 75 errors are 29 standing, 19 arm raises and 27 torso bends. No walking window was removed by the frozen gap or missing-reading rules. All three trials have 37 usable windows, valid parsed rows, and matching stored checksums.</p>
<table><tr><th>Repetition</th><th>Walking correct</th><th>Readings/s</th><th>Maximum gap (s)</th><th>Missing sender IDs</th><th>Predicted labels</th></tr>{rows_html}</table>
<img src="walking_predictions.png" alt="Predicted activity for every window in each of the three S02 walking trials. The dashed line marks recorded walking.">
<p>On S01 walking examples used for training, the same model gives {training_text} correct windows across the three repetitions. Those are training scores, not independent validation. On the earlier development data, walking recall is {evidence['old_development_walking_recall_refreshed_primary']:.2%} overall. The per-participant walking recalls are {evidence['old_development_walking_recall_by_participant']['P01']:.2%} for P01 and {evidence['old_development_walking_recall_by_participant']['P02']:.2%} for P02.</p>
<p>Quality exclusions do not explain the errors. Mac and Micro calculations already agree on S02. The physical cause is still unknown. The saved data does not prove that P01 walked incorrectly or that the boards moved. The current features summarize movement but have no explicit frequency-band inputs.</p>
<h2>Bounded local experiment</h2><p>Keep the current models as references. Test only two alternatives, with three fixed seeds each: (1) the same 128-input network with equal total training weight for each collection-block/class cell; (2) the same weighted network with 32 extra frequency-band energy ratios. The spectral feature already exists in the earlier desktop baseline. It is an untested hypothesis for this compact network.</p>
<p>Use only the existing 1,592 combined training windows to fit models and scalers. Keep the existing 540 original development windows for stopping and ranking. Keep the same optimizer, 100-epoch limit and stopping rules. Rank by three-seed mean development macro F1, retain seed 20261122, and report every result. The comparison must improve the original mean macro F1 of 0.695 without reducing its P02 activity-only mean accuracy of 52.08%. Failure means no automatic replacement.</p>
<p>S02 can be replayed after ranking as secondary development evidence. It now informs this plan, so future S02 scores cannot be called new untouched validation. No S02 training is proposed. Export, C++ feature parity and Micro checks are required. Spectral processing adds computation outside the network; actual ESP memory and time must be measured.</p>
<h2>Validation after any change</h2><p>Freeze the candidate and evaluation criteria before collecting or opening fresh validation. Use a genuinely separate P01 15-trial session, at least 24 elapsed hours after the latest development capture and on a later Windows local date. This is a chosen practical separation rule, not a guarantee of independence. Keep the original geometry and record the actual timestamps. A new P02 session is needed for updated P02 claims; P02 is already seen during original training.</p>
<p>Walk in place at a comfortable steady pace with natural arm movement. Keep doing it for the whole recording. Do not change the activity to chase the predicted label. No new recording is needed for the local experiment itself. Original November 16 final-test waveforms remain reserved. Final acceptance targets still need to be agreed before final testing.</p>
</body></html>'''
    (OUT / 'review.html').write_text(text)
    assert all(sha(Path(p)) == h for p, h in protected.items())
    assert sum(d['prediction_counts'].get('walking_in_place', 0) for d in per_trial) == 36
    dump(OUT / 'verification.json', {'protected_inputs_unchanged': True,
        'all_111_walking_predictions_accounted_for': True, 'all_75_error_windows_saved': True,
        'coverage_aligned_with_saved_window_order': True,
        'prospective_training_weight_rule_checked_all_20_cells': True,
        'no_models_fitted': True, 'no_threshold_changed': True, 'no_Dropbox_writes': True,
        'original_final_test_opened': False,
        'files': {n: sha(OUT / n) for n in ['error_evidence.json', 'improvement_plan.json', 'review.html',
                                         'incorrect_walking_windows.json', 'walking_predictions.png']}})
    print('WALKING_REVIEW_COMPLETE', json.dumps({'walking_trials': per_trial,
        'training_reference_not_validation': training_reference,
        'plan_training_runs': 6, 'report': str(OUT / 'review.html')}), flush=True)


if __name__ == '__main__':
    main()
