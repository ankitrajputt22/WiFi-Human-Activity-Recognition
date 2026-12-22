from pathlib import Path
import json,hashlib,shutil
import numpy as np
B=Path(__file__).resolve().parent;R=B/'run_v2';D=B.parent/'deployment_work';P=D/'statistics_replay_v2';OLD=D/'cnn_replay_suite_v1'
P.mkdir(exist_ok=True)
for f in OLD.rglob('*'):
 if f.is_file() and '.DS_Store' not in f.name:
  q=P/f.relative_to(OLD);q.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(f,q)
def lit(v):
 s=format(float(np.float32(v)),'.9g');return s+('' if '.' in s or 'e' in s else '.0')+'f'
def array(name,a):return 'const unsigned char '+name+'[] = {\n'+'\n'.join('  '+', '.join('0x%02x'%v for v in a[i:i+12])+',' for i in range(0,len(a),12))+'\n};\n'
model=(R/'models/statistics_mlp_fp32.tflite').read_bytes()
(P/'main/har_model.cc').write_text('#include "har_model.h"\nalignas(16) '+array('g_har_model',model)+'const std::size_t g_har_model_size = sizeof(g_har_model);\n')
n=np.load(R/'statistics_normalization.npz');h='''#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
namespace har {
'''
h+='constexpr float kStatisticsMean[128] = {'+', '.join(lit(v) for v in n['mean'])+'};\n'
h+='constexpr float kStatisticsScale[128] = {'+', '.join(lit(v) for v in n['scale'])+'};\n'
h+='''inline bool BuildStatistics128(const float* x, float* out) {
    if (!x || !out) return false;
    for (int c = 0; c < 32; ++c) {
        float mean = 0.0f, lo = x[c], hi = x[c], mad = 0.0f;
        for (int t = 0; t < 200; ++t) {
            const float value = x[t * 32 + c];
            if (!std::isfinite(value)) return false;
            mean += value;
            lo = std::min(lo, value); hi = std::max(hi, value);
            if (t) mad += std::fabs(value - x[(t - 1) * 32 + c]);
        }
        mean /= 200.0f;
        float variance = 0.0f;
        for (int t = 0; t < 200; ++t) {
            const float delta = x[t * 32 + c] - mean;
            variance += delta * delta;
        }
        const float values[4] = {mean, std::sqrt(variance / 200.0f), mad / 199.0f, hi - lo};
        for (int k = 0; k < 4; ++k) {
            const int j = k * 32 + c;
            out[j] = (values[k] - kStatisticsMean[j]) / kStatisticsScale[j];
            if (!std::isfinite(out[j])) return false;
        }
    }
    return true;
}
}
'''
(P/'main/har_statistics.h').write_text(h)
manifest=json.loads((OLD/'replay_manifest.json').read_text());dev=np.load(B/'run_v1/development.npz');pred=np.load(R/'statistics_mlp_tflite_development.npz')
cases=manifest['cases']
for case in cases:
 i=case['development_index'];assert str(dev['trial_id'][i])==case['trial_id']
 prob=pred['probabilities'][i];case['expected_probabilities']=prob.tolist();case['expected_prediction']=list(manifest['cases_per_recorded_activity'])[int(prob.argmax())]
s=(P/'main/replay_sample.cc').read_text();start=s.index('const float g_har_expected_probabilities');end=s.index('const int g_har_recorded_labels',start)
s=s[:start]+'const float g_har_expected_probabilities[kHarReplayCount][kHarClassCount] = {\n'+''.join('  {'+', '.join(lit(v) for v in c['expected_probabilities'])+'},\n' for c in cases)+'};\nconst int g_har_expected_classes[kHarReplayCount] = {'+', '.join(str(int(np.argmax(c['expected_probabilities']))) for c in cases)+'};\n'+s[end:]
(P/'main/replay_sample.cc').write_text(s)
s=(P/'main/har_inference.cc').read_text().replace('#include "har_model.h"','#include "har_model.h"\n#include "har_statistics.h"')
a=s.index('    static tflite::MicroMutableOpResolver');z=s.index('    static tflite::MicroInterpreter',a)
s=s[:a]+'''    static tflite::MicroMutableOpResolver<2> resolver;
    static bool registered = false;
    if (!registered) {
        if (resolver.AddFullyConnected() != kTfLiteOk || resolver.AddSoftmax() != kTfLiteOk) return nullptr;
        registered = true;
    }
'''+s[z:]
s=s.replace('input->dims->size != 3','input->dims->size != 2').replace('input->dims->data[1] != 200 || input->dims->data[2] != 32','input->dims->data[1] != 128').replace('input->bytes != kHarSamples * kHarChannels * sizeof(float)','input->bytes != 128 * sizeof(float)').replace('input->bytes != 6400 * sizeof(float)','input->bytes != 128 * sizeof(float)')
s=s.replace('std::memcpy(input->data.f, g_har_replay_inputs[case_index], input->bytes);\n    return true;','return har::BuildStatistics128(g_har_replay_inputs[case_index], input->data.f);')
(P/'main/har_inference.cc').write_text(s)
s=(P/'main/app_main.cc').read_text().replace('HAR_SUITE','HAR_STATS_SUITE').replace('input=1x200x32 dtype=float32','input=1x128 source_window=200x32 features=mean_std_mad_range dtype=float32').replace('scope=development_replay_agreement','scope=statistics_development_replay_agreement')
(P/'main/app_main.cc').write_text(s)
s=(P/'CMakeLists.txt').read_text().replace('project(har_cnn_replay_suite VERSION 1.1.0)','project(har_statistics_replay VERSION 2.0.0)');(P/'CMakeLists.txt').write_text(s)
manifest.update(version='2.0.0',model='statistics_mlp_fp32.tflite',model_sha256=hashlib.sha256(model).hexdigest(),model_bytes=len(model),input_shape=[1,128],source_window_shape=[200,32],feature_order=['mean[32]','population_std[32]','mean_absolute_successive_difference[32]','range[32]'],feature_scaler_fit='train only',feature_scaler_sha256=hashlib.sha256((R/'statistics_normalization.npz').read_bytes()).hexdigest(),operators=['FULLY_CONNECTED','SOFTMAX'],on_board_verified=False)
(P/'replay_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
indices=[c['development_index'] for c in cases]
assert len(indices)==15 and len({c['trial_id'] for c in cases})==15
for c in cases:assert not c['trial_id'].startswith('20261116')
print('PREPARED_STATISTICS_REPLAY',P)
