"""Check the refreshed export with the existing Micro runtime and C++ statistics path."""
from pathlib import Path
import hashlib
import json
import re
import subprocess

import numpy as np

BASE = Path(__file__).resolve().parent
OUT = BASE / 'run_refresh_v1/retraining'
DEPLOY = BASE.parent / 'deployment_work'
SRC = DEPLOY / 'dependencies/esp-tflite-micro-1.3.5'
LITE = SRC / 'tensorflow/lite'
MICRO = LITE / 'micro'
FIXTURES = OUT / 'host_fixtures'


def literal(value):
    s = format(float(np.float32(value)), '.9g')
    return s + ('' if '.' in s or 'e' in s else '.0') + 'f'


def main():
    normalization = np.load(OUT / 'statistics_normalization.npz')
    header = (DEPLOY / 'statistics_replay_v2/main/har_statistics.h').read_text()
    for name, key in [('Mean', 'mean'), ('Scale', 'scale')]:
        replacement = f'constexpr float kStatistics{name}[128] = {{' + ', '.join(literal(v) for v in normalization[key]) + '};'
        header, count = re.subn(r'constexpr float kStatistics' + name + r'\[128\] = \{[^}]*\};', replacement, header)
        assert count == 1
    (FIXTURES / 'har_statistics.h').write_text(header)
    check = FIXTURES / 'micro_check.cc'
    check.write_bytes((DEPLOY / 'micro_review_check.cc').read_bytes())
    flags = ['-std=c++17', '-O2', '-DTF_LITE_STATIC_MEMORY', '-DTF_LITE_DISABLE_X86_NEON', '-Wno-deprecated-declarations']
    for p in [SRC, SRC / 'third_party/flatbuffers/include', SRC / 'third_party/gemmlowp',
              SRC / 'third_party/ruy', SRC / 'third_party/kissfft', FIXTURES]:
        flags += ['-I', str(p)]
    obj = FIXTURES / 'micro_check.o'
    subprocess.run(['/usr/bin/clang++', *flags, '-c', str(check), '-o', str(obj)], check=True)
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
    objects = [obj]
    for f in files:
        cached = DEPLOY / 'host_build' / (hashlib.sha256(str(f).encode()).hexdigest()[:12] + '.o')
        assert cached.exists() and cached.stat().st_mtime > f.stat().st_mtime, f'Runtime cache needs rebuild: {f}'
        objects.append(cached)
    exe = FIXTURES / 'micro_check'
    subprocess.run(['/usr/bin/clang++', *map(str, objects), '-o', str(exe)], check=True)
    result = subprocess.run([str(exe), str(OUT / 'models/statistics_mlp_fp32.tflite'),
                             str(FIXTURES / 'development_input.f32'),
                             str(FIXTURES / 'expected_probabilities.f32'), 'statistics'], capture_output=True, text=True)
    (OUT / 'micro_verification.log').write_text(result.stdout + result.stderr)
    print(result.stdout, result.stderr, flush=True)
    assert result.returncode == 0
    match = re.search(r'cases=(\d+) passes=(\d+) arena_reserved=(\d+) arena_used=(\d+) max_abs_error=([\deE.+-]+)', result.stdout)
    assert match and int(match[1]) == 540 and int(match[2]) == 2
    plan = json.loads((OUT / 'experiment_plan.json').read_text())
    assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest() == digest
               for p, digest in plan['protected_files'].items())
    verification = {'status': 'passed', 'runtime': 'Actual TensorFlow Lite Micro 1.3.5 host build',
                    'cases': int(match[1]), 'passes': int(match[2]),
                    'arena_reserved_bytes': int(match[3]), 'arena_used_bytes_host': int(match[4]),
                    'maximum_probability_difference': float(match[5]),
                    'Cxx_statistics_and_new_scaler_included': True,
                    'null_and_nonfinite_input_checks_passed': True,
                    'model_sha256': hashlib.sha256((OUT / 'models/statistics_mlp_fp32.tflite').read_bytes()).hexdigest(),
                    'statistics_header_sha256': hashlib.sha256((FIXTURES / 'har_statistics.h').read_bytes()).hexdigest(),
                    'on_board_verified': False,
                    'memory_limit': 'Host tensor arena only; excludes preprocessing buffers, stacks, and device system memory.',
                    'protected_files_unchanged': True, 'S02_used': False, 'final_test_used': False}
    (OUT / 'micro_verification.json').write_text(json.dumps(verification, indent=2) + '\n')


if __name__ == '__main__':
    main()
