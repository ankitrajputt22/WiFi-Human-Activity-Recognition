"""Add checked S01 windows to training without opening S02 or final-test waveforms."""
from pathlib import Path
import collections
import importlib.util
import json
import shutil

import numpy as np

import prepare

BASE = Path(__file__).resolve().parent
FROZEN = BASE / 'run_v1'
OUT = BASE / 'run_refresh_v1'
ROOT = Path('<original-data-root>')
SOURCE = ROOT / 'recordings/development_refresh/S01'


def main():
    protected = [FROZEN / n for n in (
        'train.npz', 'development.npz', 'normalization.npz',
        'preprocessing_protocol.json', 'trial_splits.json')]
    protected += [BASE / 'prepare.py',
                  BASE / 'run_v2/statistics_normalization.npz']
    before = {str(p): prepare.sha(p) for p in protected}
    assert not OUT.exists(), 'Output already exists; preserve it and review before rerunning.'
    assert not (SOURCE.parent / 'capture.lock').exists(), 'Recording is still active.'
    policy = json.loads((FROZEN / 'preprocessing_protocol.json').read_text())
    assert policy == prepare.protocol(), 'Frozen preprocessing code/policy mismatch.'
    plan_path = ROOT / 'deployment/raw_capture_refresh_v1/collection_plan.json'
    plan = json.loads(plan_path.read_text())
    session = json.loads((SOURCE / 'session.json').read_text())
    assert session['participant'] == 'P01' and session['role'] == 'training_addition'
    assert session['plan_sha256'] == prepare.sha(plan_path)
    assert session['setup_sha256'] == prepare.sha(ROOT / 'pilot_setup.json')
    assert session['capture_source_sha256'] == policy['source_firmware_sha256']
    metadata = [json.loads(s) for s in (SOURCE / 'manifest.jsonl').read_text().splitlines() if s.strip()]
    trials = [d for d in metadata if d['accepted']]
    expected = {(d['activity'], d['repetition']) for d in plan['sessions']['S01']['trials']}
    slots = [(d['activity'], d['repetition']) for d in trials]
    assert len(trials) == len(set(slots)) == 15 and set(slots) == expected
    assert all(f.with_name(f.name.replace('.started.json', '.json')).exists()
               for f in SOURCE.glob('*.started.json'))

    old_splits = json.loads((FROZEN / 'trial_splits.json').read_text())
    old_ids = {d['trial_id'] for d in old_splits}
    old_hashes = {d['raw_sha256'] for d in old_splits}
    assert len(old_ids) == 75
    assert not old_ids & {d['trial_id'] for d in trials}
    assert not old_hashes & {d['quality']['sha256'] for d in trials}
    assignments = old_splits + [
        {'trial_id': d['trial_id'], 'recording_date': d['recording_date'],
         'participant_code': 'P01', 'activity_label': d['activity'],
         'repetition': d['repetition'], 'split': 'train',
         'collection_session': 'S01', 'raw_sha256': d['quality']['sha256']}
        for d in trials]
    OUT.mkdir()
    prepare.dump(OUT / 'trial_splits.json', assignments)
    prepare.dump(OUT / 'dataset_policy.json', {
        'new_training_source': 'S01 only; all 15 whole trials assigned before window construction',
        'normalization': 'Reuse original training-only per-channel mean/scale, without refitting.',
        'window_policy': 'Unchanged frozen v1 preprocessing and quality limits.',
        'development': 'Original 15 development trials and 540 windows, unchanged.',
        'S02': 'Not opened; reserved for new later-date validation after model choices are frozen.',
        'final_test': 'Original 30 November 16 trials remain reserved; no raw waveforms opened.',
        'scope': 'P01-focused additional training; improvement on unseen people is not established.'})

    spec = importlib.util.spec_from_file_location('checked_capture', ROOT / 'tools/pilot_recorder.py')
    analyzer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(analyzer)
    norm = np.load(FROZEN / 'normalization.npz')
    mean, scale = norm['mean'], norm['scale']
    assert mean.shape == scale.shape == (32,) and np.all(scale > 0)
    xs, ys, groups, times, audits = [], [], [], [], []
    seen_hashes = set()
    for d in trials:
        path = SOURCE / d['raw_filename']
        assert json.loads((SOURCE / (d['trial_id'] + '.json')).read_text()) == d
        assert d['capture_error'] is None and d['session'] == 'S01'
        assert d['recording_date'] == session['collection_date']
        assert d['setup_sha256'] == session['setup_sha256']
        assert d['source_sha256'] == policy['source_firmware_sha256']
        assert d['occupancy_count'] == (0 if d['activity'] == 'background' else 1)
        quality = analyzer.analyze(path, 20)
        assert quality['accepted']
        assert all(quality[k] == v for k, v in d['quality'].items() if k != 'raw_file_path')
        assert quality['sha256'] not in seen_hashes
        seen_hashes.add(quality['sha256'])
        ts, ids, raw, phy = prepare.read_valid(path)
        assert len(ts) == quality['complete_record_count']
        assert np.all(np.diff(ts) > 0) and np.all(np.diff(ids) > 0)
        windows, starts, excluded, coverage = prepare.make_windows(ts, ids, raw, policy)
        assert windows.ndim == 3 and windows.shape[1:] == (200, 32)
        assert np.isfinite(windows).all() and len(windows) > 0
        # Independently check every retained interval against the original timestamps.
        t = (ts - ts[0]) / 1e6
        gap_indices = np.flatnonzero(np.diff(t) > policy['maximum_interpolation_gap_s'])
        for start, cov in zip(starts, coverage):
            assert t[0] <= start and start + 2 <= t[-1]
            assert not any(t[i] < start + 2 and t[i + 1] > start for i in gap_indices)
            assert cov['records'] >= policy['minimum_window_records']
            assert cov['missing_sequence_fraction'] <= policy['maximum_window_missing_sequence_fraction']
        z = (windows - mean) / scale
        assert z.dtype == np.float32 and np.isfinite(z).all()
        assert np.allclose(z * scale + mean, windows, rtol=1e-5, atol=1e-6)
        xs.append(z)
        ys.extend([policy['labels'].index(d['activity'])] * len(z))
        groups.extend([d['trial_id']] * len(z))
        times.extend(starts)
        audits.append({'trial_id': d['trial_id'], 'activity': d['activity'],
                       'repetition': d['repetition'], 'raw_sha256': quality['sha256'],
                       'records': len(ts), 'window_count': len(z), 'phy': phy,
                       'excluded_windows': excluded, 'window_coverage': coverage})
        print(d['activity'], d['repetition'], len(z), 'windows;', len(excluded), 'excluded', flush=True)

    new = {'X': np.concatenate(xs), 'y': np.asarray(ys, dtype=np.int64),
           'trial_id': np.asarray(groups), 'window_start_s': np.asarray(times, dtype=np.float64)}
    old = np.load(FROZEN / 'train.npz')
    dev = np.load(FROZEN / 'development.npz')
    assert set(old.files) == set(new) == set(dev.files)
    combined = {k: np.concatenate([old[k], new[k]]) for k in new}
    assert not set(combined['trial_id']) & set(dev['trial_id'])
    reserved = {d['trial_id'] for d in assignments if d['split'] == 'final_test_reserved'}
    assert len(reserved) == 30
    assert not reserved & (set(combined['trial_id']) | set(dev['trial_id']))
    assert len(set(combined['trial_id'])) == 45 and len(set(dev['trial_id'])) == 15
    np.savez_compressed(OUT / 'S01.npz', **new)
    np.savez_compressed(OUT / 'train.npz', **combined)
    for name in ['development.npz', 'normalization.npz', 'preprocessing_protocol.json']:
        shutil.copyfile(FROZEN / name, OUT / name)
        assert prepare.sha(OUT / name) == before[str(FROZEN / name)]
    saved = np.load(OUT / 'train.npz')
    assert all(np.array_equal(saved[k][:len(old[k])], old[k]) for k in new)
    assert all(np.array_equal(saved[k][len(old[k]):], new[k]) for k in new)
    assert all(prepare.sha(Path(p)) == digest for p, digest in before.items())
    assert not (OUT / 'final_test.npz').exists()
    reasons = collections.Counter(e['reason'] for a in audits for e in a['excluded_windows'])
    summary = {
        'status': 'prepared_and_verified', 'labels': policy['labels'],
        'S01_collection_date_windows': session['collection_date'],
        'new_trial_count': 15, 'combined_train_trial_count': 45,
        'original_train_windows': len(old['y']), 'S01_windows': len(new['y']),
        'combined_train_windows': len(combined['y']), 'development_windows': len(dev['y']),
        'S01_windows_by_class': dict(collections.Counter(policy['labels'][i] for i in new['y'])),
        'combined_train_windows_by_class': dict(collections.Counter(policy['labels'][i] for i in combined['y'])),
        'excluded_S01_windows': sum(reasons.values()), 'exclusion_reasons': dict(reasons),
        'input_shape': [200, 32], 'original_files_unchanged': before,
        'checks': ['all raw hashes, quality and sidecars match', 'complete balanced 15-trial S01',
                   'strictly increasing counters and timestamps', 'no retained interval crosses a long gap',
                   'normalization round-trip verified', 'saved arrays reload exactly',
                   'whole-trial train/development isolation', 'no final-test trial windows'],
        'S02_opened': False, 'final_test_opened': False, 'model_trained': False,
        'normalization_refitted': False,
        'limitation': 'S01 is training data, so its future training accuracy is not independent validation.'}
    prepare.dump(OUT / 'S01_window_audit.json', audits)
    prepare.dump(OUT / 'dataset_summary.json', summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
