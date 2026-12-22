"""Replay both frozen S02 models with the real Micro host runtime and C++ features."""
from pathlib import Path
import hashlib
import json
import re
import subprocess

BASE = Path(__file__).resolve().parent
OUT = BASE / 'run_refresh_v1/S02_comparison'
DEPLOY = BASE.parent / 'deployment_work'
SRC = DEPLOY / 'dependencies/esp-tflite-micro-1.3.5'
LITE = SRC / 'tensorflow/lite'
MICRO = LITE / 'micro'


def runtime_objects():
    files = list(MICRO.glob('*.cc')) + list((MICRO / 'tflite_bridge').glob('*.cc')) + list((MICRO / 'kernels').glob('*.cc'))
    for folder in ['memory_planner', 'arena_allocator']:
        files += list((MICRO / folder).glob('*.cc'))
    files += [LITE / f for f in ['kernels/kernel_util.cc', 'core/c/common.cc', 'core/api/flatbuffer_conversions.cc',
        'core/api/tensor_utils.cc', 'kernels/internal/common.cc', 'kernels/internal/quantization_util.cc',
        'kernels/internal/portable_tensor_utils.cc', 'kernels/internal/tensor_utils.cc',
        'kernels/internal/tensor_ctypes.cc', 'kernels/internal/reference/portable_tensor_utils.cc',
        'kernels/internal/reference/comparisons.cc']]
    files += [SRC / 'tensorflow/compiler/mlir/lite/core/api/error_reporter.cc',
              SRC / 'tensorflow/compiler/mlir/lite/schema/schema_utils.cc']
    files = sorted(set(f for f in files if f.name != 'kernel_runner.cc' and not f.name.startswith('mock')
                       and not any(x in f.name for x in ['_test', '_mock', 'test_helper'])))
    objects = []
    for f in files:
        cached = DEPLOY / 'host_build' / (hashlib.sha256(str(f).encode()).hexdigest()[:12] + '.o')
        assert cached.exists() and cached.stat().st_mtime > f.stat().st_mtime
        objects.append(cached)
    return objects


def main():
    freeze = json.loads((OUT / 'pre_evaluation_freeze.json').read_text())
    count = json.loads((OUT / 'comparison_summary.json').read_text())['usable_windows']
    original = (DEPLOY / 'micro_review_check.cc').read_text()
    assert 'x.size() != 540 * 6400 || expected.size() != 540 * 5' in original
    check = original.replace('x.size() != 540 * 6400 || expected.size() != 540 * 5',
        'x.empty() || x.size() % 6400 || expected.size() != (x.size() / 6400) * 5')
    check = check.replace('i < 540', 'i < int(x.size() / 6400)')
    check = check.replace('cases=540 passes=2', 'cases=%zu passes=2')
    check = check.replace('argv[4],interpreter.arena_used_bytes()', 'argv[4],x.size()/6400,interpreter.arena_used_bytes()')
    objects = runtime_objects()
    headers = {'original_primary': DEPLOY / 'statistics_replay_v2/main/har_statistics.h',
               'refreshed_primary': BASE / 'run_refresh_v1/retraining/host_fixtures/har_statistics.h'}
    results = {}
    for name, header in headers.items():
        folder = OUT / 'micro_host' / name
        folder.mkdir(parents=True, exist_ok=True)
        (folder / 'har_statistics.h').write_bytes(header.read_bytes())
        source = folder / 'check.cc'
        source.write_text(check)
        flags = ['-std=c++17', '-O2', '-DTF_LITE_STATIC_MEMORY', '-DTF_LITE_DISABLE_X86_NEON', '-Wno-deprecated-declarations']
        for p in [SRC, SRC / 'third_party/flatbuffers/include', SRC / 'third_party/gemmlowp',
                  SRC / 'third_party/ruy', SRC / 'third_party/kissfft', folder]:
            flags += ['-I', str(p)]
        obj, exe = folder / 'check.o', folder / 'check'
        subprocess.run(['/usr/bin/clang++', *flags, '-c', str(source), '-o', str(obj)], check=True)
        subprocess.run(['/usr/bin/clang++', str(obj), *map(str, objects), '-o', str(exe)], check=True)
        result = subprocess.run([str(exe), freeze['models'][name]['path'], str(OUT / 'input_windows.f32'),
                                str(OUT / (name + '_probabilities.f32')), 'statistics'], capture_output=True, text=True)
        (folder / 'output.log').write_text(result.stdout + result.stderr)
        print(name, result.stdout, result.stderr, flush=True)
        assert result.returncode == 0
        m = re.search(r'cases=(\d+) passes=(\d+) arena_reserved=(\d+) arena_used=(\d+) max_abs_error=([\deE.+-]+)', result.stdout)
        assert m and int(m[1]) == count and int(m[2]) == 2
        results[name] = {'status': 'passed', 'cases': int(m[1]), 'passes': int(m[2]),
            'arena_reserved_bytes': int(m[3]), 'arena_used_bytes_host': int(m[4]),
            'maximum_probability_difference': float(m[5]),
            'Cxx_features_included': True, 'matching_predictions_each_pass': count,
            'null_and_nonfinite_checks_passed': True,
            'statistics_header_sha256': hashlib.sha256(header.read_bytes()).hexdigest(),
            'model_sha256': freeze['models'][name]['sha256'], 'on_board_verified_on_S02': False,
            'memory_scope': 'Host tensor arena only; excludes buffers, stacks and device system memory.'}
    plan = json.loads((OUT / 'evaluation_plan.json').read_text())
    assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest() == h for p, h in plan['protected_files'].items())
    (OUT / 'micro_verification.json').write_text(json.dumps(results, indent=2) + '\n')
    summary = json.loads((OUT / 'comparison_summary.json').read_text())
    summary['micro_host_check_pending'] = False
    summary['micro_host_check_passed_both_models'] = True
    (OUT / 'comparison_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    verification = json.loads((OUT / 'verification.json').read_text())
    verification['micro_host_check_passed_both_models'] = True
    verification['micro_windows_each_model'] = count
    verification['micro_passes_each_model'] = 2
    (OUT / 'verification.json').write_text(json.dumps(verification, indent=2) + '\n')


if __name__ == '__main__':
    main()
