"""Write the fixed S02 comparison and preserve its limits and checks."""
from pathlib import Path
import hashlib
import html
import json
import os
os.environ.setdefault('MPLCONFIGDIR', str(Path(__file__).resolve().parent / 'plot_cache'))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent
OUT = BASE / 'run_refresh_v1/S02_comparison'
LABELS = ['standing', 'walking_in_place', 'arm_raises', 'torso_bends', 'background']
MODELS = ['original_primary', 'refreshed_primary']


def main():
    summary = json.loads((OUT / 'comparison_summary.json').read_text())
    results = json.loads((OUT / 'model_results.json').read_text())
    micro = json.loads((OUT / 'micro_verification.json').read_text())
    verify = json.loads((OUT / 'verification.json').read_text())
    plan = json.loads((OUT / 'evaluation_plan.json').read_text())
    assert verify['micro_host_check_passed_both_models']
    assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest() == h for p, h in plan['protected_files'].items())
    for name in MODELS:
        p = np.load(OUT / (name + '_predictions.npz'))
        r = results[name]
        assert len(p['truth']) == summary['usable_windows'] == 535
        assert len(set(p['trial_id'])) == 15
        assert r['accuracy'] == float(np.mean(p['truth'] == p['prediction']))
        matrix = np.asarray(r['confusion_matrix'])
        assert matrix.sum() == 535 and np.trace(matrix) == int((p['truth'] == p['prediction']).sum())
        for i, label in enumerate(LABELS):
            assert r['per_class'][label]['recall'] == matrix[i, i] / matrix[i].sum()
        assert micro[name]['cases'] == 535 and micro[name]['passes'] == 2
    comparison = json.loads((BASE / 'run_refresh_v1/retraining/review_summary.json').read_text())
    a, b = results['original_primary'], results['refreshed_primary']
    recalls = ''.join(f'<tr><td>{label.replace("_", " ")}</td><td>{summary["class_window_counts"][label]}</td>'
        f'<td>{a["per_class"][label]["recall"]:.2%}</td><td>{b["per_class"][label]["recall"]:.2%}</td></tr>' for label in LABELS)
    majority = {name: {d['trial_id']: d for d in results[name]['trial_predictions']} for name in MODELS}
    trial_rows = ''
    for d in json.loads((OUT / 'trial_assignments.json').read_text()):
        trial = d['trial_id']
        old, new = majority['original_primary'][trial], majority['refreshed_primary'][trial]
        trial_rows += (f'<tr><td>{html.escape(d["activity"].replace("_", " "))}</td><td>{d["repetition"]}</td>'
            f'<td>{new["window_count"]}</td><td>{LABELS[old["predicted"]].replace("_", " ")}</td>'
            f'<td>{LABELS[new["predicted"]].replace("_", " ")}</td></tr>')
    names = ['Original model', 'Refreshed model']
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.5), layout='constrained')
    maximum = max(max(max(row) for row in results[n]['confusion_matrix']) for n in MODELS)
    for ax, name, title in zip(axes, MODELS, names):
        cm = np.asarray(results[name]['confusion_matrix'])
        image = ax.imshow(cm, cmap='Blues', vmin=0, vmax=maximum)
        ax.set(xticks=range(5), yticks=range(5), xticklabels=[x.replace('_', '\n') for x in LABELS],
               yticklabels=[x.replace('_', ' ') for x in LABELS], xlabel='Predicted activity',
               ylabel='Recorded activity', title=f'{title}: S02 saved-raw replay')
        for i in range(5):
            for j in range(5):
                ax.text(j, i, str(cm[i, j]), ha='center', va='center', color='white' if cm[i, j] > maximum / 2 else 'black')
    fig.colorbar(image, ax=list(axes), label='Windows', shrink=.8)
    fig.savefig(OUT / 'S02_confusion_matrices.png', dpi=160)
    plt.close(fig)
    text = f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>S02 fixed-model comparison</title><style>body{{font:16px/1.5 Arial,sans-serif;max-width:1100px;margin:32px auto;padding:0 20px;color:#222}}table{{border-collapse:collapse;width:100%;margin:16px 0}}th,td{{border:1px solid #bbb;text-align:left;padding:8px}}th{{background:#f2f2f2}}img{{width:100%;height:auto}}h1,h2{{line-height:1.25}}</style></head><body>
<h1>S02 fixed-model comparison</h1><p>Reviewed November 29, 2026. P01 performed 15 trials on November 29 in Windows local time.</p>
<p><strong>The refreshed model performs much better on this new block, but walking remains weak. This does not establish reliable five-activity recognition.</strong></p>
<h2>Data and method</h2><p>S02 supplied 535 usable two-second windows. Another 20 windows failed the unchanged quality limits: {html.escape(str(summary['exclusion_reasons']))}. All 15 trials remain represented. The raw recording quality check excluded one malformed complete row. No trial was used for fitting, scaler estimation, early stopping, seed selection or threshold tuning.</p>
<p>The two models, their primary seed 20261122, scalers and preprocessing were fixed before S02 predictions were made. Both models receive the same 200 by 32 window, followed by the same 128 statistics and each model's own training-fitted feature scaler. Their original hashes were verified. No original November 16 final-test waveform was opened.</p>
<h2>Validation results</h2><table><tr><th>Metric</th><th>Original primary model</th><th>Refreshed primary model</th></tr>
<tr><td>Window accuracy</td><td>{a['accuracy']:.2%} (147/535)</td><td>{b['accuracy']:.2%} (436/535)</td></tr>
<tr><td>Macro F1</td><td>{a['macro_f1']:.3f}</td><td>{b['macro_f1']:.3f}</td></tr>
<tr><td>Balanced accuracy</td><td>{a['balanced_accuracy']:.2%}</td><td>{b['balanced_accuracy']:.2%}</td></tr>
<tr><td>Trial-majority accuracy</td><td>5/15 ({a['trial_majority_vote']['accuracy']:.2%})</td><td>13/15 ({b['trial_majority_vote']['accuracy']:.2%})</td></tr></table>
<h2>Per-activity recall</h2><p>Recall is the share of recorded activity windows given the correct label.</p><table><tr><th>Recorded activity</th><th>Usable windows</th><th>Original recall</th><th>Refreshed recall</th></tr>{recalls}</table>
<p>The original model predicts standing for many activities and every background window. The refreshed model correctly identifies 36 of 111 walking windows. Its walking errors are 29 standing, 19 arm raises and 27 torso bends. Walking repetitions 1 and 2 have incorrect trial-majority labels; repetition 3 is correct.</p>
<h2>Confusion matrices</h2><img src="S02_confusion_matrices.png" alt="Confusion matrices for both models on 535 S02 windows; rows show recorded activities and columns show predicted activities.">
<h2>All trial-majority predictions</h2><p>Voting across a trial is an additional offline summary. It is not a live smoothing rule and does not replace per-window results.</p><table><tr><th>Recorded activity</th><th>Repetition</th><th>Windows</th><th>Original vote</th><th>Refreshed vote</th></tr>{trial_rows}</table>
<h2>Checks</h2><p>Keras and exported TFLite predictions matched on every S02 window for each model. The actual TensorFlow Lite Micro host runtime also matched every prediction for both models, on 535 cases twice, including the C++ statistics and scalers. Maximum Micro probability differences were {micro['original_primary']['maximum_probability_difference']:.3g} for the original and {micro['refreshed_primary']['maximum_probability_difference']:.3g} for the refreshed model. Each used 1,904 bytes of host tensor arena with 65,536 reserved. This excludes buffers, stacks and device system memory. These are Mac runtime checks, not ESP live measurements.</p>
<h2>Limits and decision</h2><p>{html.escape(summary['session_separation_limitation'])} There is no new P02 validation in S02. Overlapping windows are correlated, so the 535 windows are not 535 independent trials. The block was recorded rather than observed as live board predictions.</p>
<p>The prior development comparison must also be reported: three-seed mean accuracy fell from {comparison['baseline']['mean_accuracy']:.2%} to {comparison['refreshed']['mean_accuracy']:.2%}, and the primary model fell from 74.07% to 68.52%. The refreshed model did not pass the prespecified existing-development rule. The new block shows better results near S01, with a tradeoff on earlier sessions.</p>
<p><strong>No automatic model replacement or board upload.</strong> Keep both models and all results. The next development task is to study walking errors and define a bounded improvement plan. Any further use of S02 to guide changes must be described as development use. It can no longer serve as untouched validation for those changes. A separate later session is needed to check future changes fairly.</p>
<p>Board B still has the raw recording firmware from the previous upload. The original final test remains reserved. Freeze model choices and acceptance criteria before using it.</p>
</body></html>'''
    (OUT / 'review.html').write_text(text)
    status = {'current_stage': 'S02 fixed-model comparison complete',
        'S01_role': 'training addition', 'S02_role': 'inspected validation block',
        'S02_used_for_fitting_or_tuning': False, 'S02_may_be_called_untouched_for_future_tuning': False,
        'original_final_test_reserved': True, 'shared_model_changed': False, 'board_uploaded': False,
        'next_development_task': 'Walking error review and bounded improvement plan; preserve all reported regressions and use separate data to validate future changes.'}
    (OUT / 'current_status.json').write_text(json.dumps(status, indent=2) + '\n')
    verify.update(summary_metrics_recomputed_from_saved_predictions=True,
        all_five_class_recalls_verified=True, report_saved=True,
        files={name: hashlib.sha256((OUT / name).read_bytes()).hexdigest() for name in
               ['review.html', 'S02_confusion_matrices.png', 'model_results.json', 'comparison_summary.json',
                'micro_verification.json', 'current_status.json']})
    (OUT / 'verification.json').write_text(json.dumps(verify, indent=2) + '\n')
    print('REPORT_COMPLETE', OUT / 'review.html', flush=True)


if __name__ == '__main__':
    main()
