"""Check the selected 160-input model using C++ features and actual Micro kernels on the Mac."""
from pathlib import Path
import hashlib
import json
import re
import subprocess
import numpy as np
from train import features

BASE = Path(__file__).resolve().parent
RUN = BASE / 'run_refresh_v1/balanced_experiment_v1'
DEPLOY = BASE.parent / 'deployment_work'
SRC = DEPLOY / 'dependencies/esp-tflite-micro-1.3.5'
LITE = SRC / 'tensorflow/lite'
MICRO = LITE / 'micro'
OUT = RUN / 'micro_host'


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def dump(p, d):
    Path(p).write_text(json.dumps(d, indent=2, allow_nan=False) + '\n')


def literal(v):
    s = format(float(np.float32(v)), '.9g')
    return s + ('' if '.' in s or 'e' in s else '.0') + 'f'


def main():
    summary = json.loads((RUN / 'review_summary.json').read_text())
    assert summary['selected_candidate'] == 'balanced160' and summary['selected_candidate_meets_gate']
    model = RUN / 'models/balanced160_primary_fp32.tflite'
    export = json.loads((RUN / 'export_checks.json').read_text())
    assert sha(model) == export['sha256']
    OUT.mkdir(exist_ok=True)
    norm = np.load(RUN / 'balanced160_normalization.npz')
    arrays = ''
    for name, value in [('Mean', norm['mean']), ('Scale', norm['scale'])]:
        arrays += f'constexpr float k{name}[160] = {{' + ','.join(literal(v) for v in value) + '};\n'
    for label, fn in [('Cos', np.cos), ('Sin', np.sin)]:
        coeff = fn(2 * np.pi * np.arange(1, 11)[:, None] * np.arange(200)[None, :] / 200).astype('f4')
        arrays += f'constexpr float k{label}[10][200] = {{' + ',\n'.join('{' + ','.join(literal(v) for v in row) + '}' for row in coeff) + '};\n'
    header = '''#pragma once
#include <algorithm>
#include <cmath>
namespace har {
''' + arrays + '''
inline bool BuildStatistics160(const float* x, float* out) {
    if (!x || !out) return false;
    for (int c = 0; c < 32; ++c) {
        float mean = 0.0f, low = x[c], high = x[c], change = 0.0f;
        for (int t = 0; t < 200; ++t) {
            const float value = x[t * 32 + c];
            if (!std::isfinite(value)) return false;
            mean += value;
            low = std::min(low, value); high = std::max(high, value);
            if (t) change += std::fabs(value - x[(t - 1) * 32 + c]);
        }
        mean /= 200.0f;
        float variance = 0.0f;
        double sumsq = 0.0, dc = 0.0, nyquist = 0.0;
        double real[10] = {}, imaginary[10] = {};
        for (int t = 0; t < 200; ++t) {
            const float delta = x[t * 32 + c] - mean;
            variance += delta * delta;
            sumsq += double(delta) * delta;
            dc += delta;
            nyquist += (t % 2 ? -double(delta) : double(delta));
            for (int k = 0; k < 10; ++k) {
                real[k] += double(delta) * kCos[k][t];
                imaginary[k] += double(delta) * kSin[k][t];
            }
        }
        double band = 0.0;
        for (int k = 0; k < 10; ++k) band += real[k] * real[k] + imaginary[k] * imaginary[k];
        const double denominator = std::max(0.0, (200.0 * sumsq - dc * dc + nyquist * nyquist) / 2.0);
        const float value[5] = {mean, std::sqrt(variance / 200.0f), change / 199.0f, high - low,
                                float(band / (denominator + 1e-9))};
        for (int k = 0; k < 5; ++k) {
            const int j = k * 32 + c;
            out[j] = (value[k] - kMean[j]) / kScale[j];
            if (!std::isfinite(out[j])) return false;
        }
    }
    return true;
}
}
'''
    (OUT / 'har_statistics160.h').write_text(header)
    harness = '''#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iterator>
#include <vector>
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "har_statistics160.h"
template <typename T> std::vector<T> read(const char* path) {
    std::ifstream f(path, std::ios::binary);
    std::vector<char> bytes((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    if (bytes.empty() || bytes.size() % sizeof(T)) return {};
    std::vector<T> values(bytes.size() / sizeof(T));
    std::memcpy(values.data(), bytes.data(), bytes.size()); return values;
}
int main(int argc, char** argv) {
    if (argc != 5) return 1;
    auto binary = read<std::uint8_t>(argv[1]);
    auto x = read<float>(argv[2]); auto expected = read<float>(argv[3]); auto features = read<float>(argv[4]);
    const int cases = int(x.size() / 6400);
    if (binary.empty() || x.size() % 6400 || expected.size() != cases * 5 || features.size() != cases * 160) return 2;
    const auto* model = tflite::GetModel(binary.data());
    tflite::MicroMutableOpResolver<2> resolver;
    if (resolver.AddFullyConnected() != kTfLiteOk || resolver.AddSoftmax() != kTfLiteOk) return 3;
    alignas(16) static std::uint8_t arena[65536];
    tflite::MicroInterpreter interpreter(model, resolver, arena, sizeof(arena));
    if (interpreter.AllocateTensors() != kTfLiteOk) return 4;
    if (interpreter.input(0)->bytes != 160 * sizeof(float)) return 5;
    float maximum = 0.0f, feature_max = 0.0f;
    for (int pass = 0; pass < 2; ++pass) {
        for (int i = 0; i < cases; ++i) {
            if (!har::BuildStatistics160(x.data() + i * 6400, interpreter.input(0)->data.f)) return 6;
            for (int j = 0; j < 160; ++j) {
                const float error = std::fabs(interpreter.input(0)->data.f[j] - features[i * 160 + j]);
                feature_max = std::max(feature_max, error);
                if (error > 0.00002f) { std::printf("FEATURE_ERROR case=%d feature=%d error=%.9g\\n", i, j, double(error)); return 13; }
            }
            if (interpreter.Invoke() != kTfLiteOk) return 7;
            const float* p = interpreter.output(0)->data.f;
            int actual = 0, wanted = 0;
            for (int k = 0; k < 5; ++k) {
                if (!std::isfinite(p[k])) return 8;
                const float error = std::fabs(p[k] - expected[i * 5 + k]);
                maximum = std::max(maximum, error);
                if (error > 0.0001f) { std::printf("OUTPUT_ERROR case=%d class=%d error=%.9g\\n", i, k, double(error)); return 9; }
                if (p[k] > p[actual]) actual = k;
                if (expected[i * 5 + k] > expected[i * 5 + wanted]) wanted = k;
            }
            if (actual != wanted) return 10;
        }
    }
    float out[160]; float invalid[6400] = {};
    if (har::BuildStatistics160(nullptr, out) || har::BuildStatistics160(invalid, nullptr)) return 11;
    invalid[0] = std::nanf("");
    if (har::BuildStatistics160(invalid, out)) return 12;
    invalid[0] = INFINITY;
    if (har::BuildStatistics160(invalid, out)) return 14;
    std::printf("MICRO_BALANCED_PASS cases=%d passes=2 arena_reserved=65536 arena_used=%zu max_abs_error=%.9g feature_max_error=%.9g\\n", cases, interpreter.arena_used_bytes(), double(maximum), double(feature_max));
    return 0;
}
'''
    (OUT / 'check.cc').write_text(harness)
    dev = np.load(BASE / 'run_refresh_v1/development.npz', allow_pickle=False)
    s02 = np.load(BASE / 'run_refresh_v1/S02_comparison/S02_windows.npz', allow_pickle=False)
    devp = np.load(RUN / 'balanced160_seed20261122_development_predictions.npz', allow_pickle=False)
    s02p = np.load(RUN / 'selected_S02_predictions.npz', allow_pickle=False)
    raw = np.concatenate([dev['X'], s02['X']])
    expected = np.concatenate([devp['probabilities'], s02p['probabilities']])
    raw_features = features(raw)
    normalized = ((raw_features - norm['mean']) / norm['scale']).astype('f4')
    raw.astype('<f4').tofile(OUT / 'input.f32')
    expected.astype('<f4').tofile(OUT / 'probabilities.f32')
    normalized.astype('<f4').tofile(OUT / 'features.f32')
    flags = ['-std=c++17', '-O2', '-DTF_LITE_STATIC_MEMORY', '-DTF_LITE_DISABLE_X86_NEON', '-Wno-deprecated-declarations']
    for p in [SRC, SRC / 'third_party/flatbuffers/include', SRC / 'third_party/gemmlowp', SRC / 'third_party/ruy', SRC / 'third_party/kissfft', OUT]:
        flags += ['-I', str(p)]
    obj = OUT / 'check.o'
    subprocess.run(['/usr/bin/clang++', *flags, '-c', str(OUT / 'check.cc'), '-o', str(obj)], check=True)
    files = list(MICRO.glob('*.cc')) + list((MICRO / 'tflite_bridge').glob('*.cc')) + list((MICRO / 'kernels').glob('*.cc'))
    for folder in ['memory_planner', 'arena_allocator']:
        files += list((MICRO / folder).glob('*.cc'))
    files += [LITE / f for f in ['kernels/kernel_util.cc', 'core/c/common.cc', 'core/api/flatbuffer_conversions.cc', 'core/api/tensor_utils.cc',
        'kernels/internal/common.cc', 'kernels/internal/quantization_util.cc', 'kernels/internal/portable_tensor_utils.cc',
        'kernels/internal/tensor_utils.cc', 'kernels/internal/tensor_ctypes.cc', 'kernels/internal/reference/portable_tensor_utils.cc', 'kernels/internal/reference/comparisons.cc']]
    files += [SRC / 'tensorflow/compiler/mlir/lite/core/api/error_reporter.cc', SRC / 'tensorflow/compiler/mlir/lite/schema/schema_utils.cc']
    files = sorted(set(f for f in files if f.name != 'kernel_runner.cc' and not f.name.startswith('mock') and not any(x in f.name for x in ['_test', '_mock', 'test_helper'])))
    objects = [obj]
    for f in files:
        cached = DEPLOY / 'host_build' / (hashlib.sha256(str(f).encode()).hexdigest()[:12] + '.o')
        assert cached.exists() and cached.stat().st_mtime > f.stat().st_mtime, f'Runtime object needs rebuild: {f}'
        objects.append(cached)
    exe = OUT / 'check'
    subprocess.run(['/usr/bin/clang++', *map(str, objects), '-o', str(exe)], check=True)
    result = subprocess.run([str(exe), str(model), str(OUT / 'input.f32'), str(OUT / 'probabilities.f32'), str(OUT / 'features.f32')], capture_output=True, text=True)
    (OUT / 'output.log').write_text(result.stdout + result.stderr)
    print(result.stdout, result.stderr, flush=True)
    assert result.returncode == 0, f'Micro verification failed: {result.returncode}'
    match = re.search(r'cases=(\d+) passes=(\d+) arena_reserved=(\d+) arena_used=(\d+) max_abs_error=([\deE.+-]+) feature_max_error=([\deE.+-]+)', result.stdout)
    assert match and int(match[1]) == 1075 and int(match[2]) == 2
    verification = {'status': 'passed', 'runtime': 'Actual TensorFlow Lite Micro 1.3.5 host build, Mac only',
        'development_windows': 540, 'S02_inspected_windows': 535, 'passes': 2, 'all_activity_predictions_match': True,
        'maximum_probability_difference': float(match[5]), 'maximum_scaled_feature_difference': float(match[6]),
        'arena_reserved_bytes': int(match[3]), 'arena_used_bytes_host': int(match[4]),
        'cpp_spectral_method': 'DFT bins 1 to 10 (0.5 to 5 Hz), non-DC rFFT total via Parseval including the Nyquist term',
        'cpp_tables_bytes': 16000, 'null_nan_infinity_checks_passed': True,
        'model_sha256': sha(model), 'header_sha256': sha(OUT / 'har_statistics160.h'),
        'harness_sha256': sha(OUT / 'check.cc'), 'verification_script_sha256': sha(Path(__file__)),
        'on_board_verified': False, 'fresh_validation_done': False, 'original_final_test_accessed': False,
        'memory_limit': 'Host tensor arena only; excludes input windows, spectral tables, preprocessing scratch, stacks, and device system memory',
        'board_cost': 'ESP32-S3 preprocessing time, flash/RAM placement and power still require actual device measurements'}
    dump(RUN / 'micro_verification.json', verification)


if __name__ == '__main__':
    main()
