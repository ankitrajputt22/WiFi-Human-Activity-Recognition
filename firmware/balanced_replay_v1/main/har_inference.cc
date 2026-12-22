#include "har_inference.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include "har_model.h"
#include "har_statistics160.h"
#include "replay_sample.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"

tflite::MicroInterpreter* CreateHarInterpreter(std::uint8_t* arena, std::size_t bytes) {
    if (!arena || reinterpret_cast<std::uintptr_t>(arena) % 16 != 0 || bytes == 0) return nullptr;
    const tflite::Model* model = tflite::GetModel(g_har_model);
    if (!model || model->version() != TFLITE_SCHEMA_VERSION) return nullptr;
    static tflite::MicroMutableOpResolver<2> resolver;
    static bool registered = false;
    if (!registered) {
        if (resolver.AddFullyConnected() != kTfLiteOk || resolver.AddSoftmax() != kTfLiteOk) return nullptr;
        registered = true;
    }
    static tflite::MicroInterpreter interpreter(model, resolver, arena, bytes);
    if (interpreter.AllocateTensors() != kTfLiteOk) return nullptr;
    const TfLiteTensor* input = interpreter.input(0);
    const TfLiteTensor* output = interpreter.output(0);
    if (!input || input->type != kTfLiteFloat32 || input->dims->size != 2 ||
        input->dims->data[0] != 1 || input->dims->data[1] != 160 ||
        input->bytes != 160 * sizeof(float)) return nullptr;
    if (!output || output->type != kTfLiteFloat32 || output->dims->size != 2 ||
        output->dims->data[0] != 1 || output->dims->data[1] != 5 ||
        output->bytes != kHarClassCount * sizeof(float)) return nullptr;
    return &interpreter;
}

bool LoadHarReplayInput(tflite::MicroInterpreter* interpreter, std::size_t case_index) {
    if (!interpreter || case_index >= kHarReplayCount) return false;
    TfLiteTensor* input = interpreter->input(0);
    if (!input || input->type != kTfLiteFloat32 || input->bytes != 160 * sizeof(float)) return false;
    return har::BuildStatistics160(g_har_replay_inputs[case_index], input->data.f);
}

bool CheckHarReplayOutput(tflite::MicroInterpreter* interpreter, float* probabilities,
                          float* maximum_error, int* predicted_class, std::size_t case_index) {
    if (case_index >= kHarReplayCount || !interpreter || !probabilities || !maximum_error || !predicted_class) return false;
    const TfLiteTensor* output = interpreter->output(0);
    if (!output || output->type != kTfLiteFloat32 || output->bytes != 5 * sizeof(float)) return false;
    *maximum_error = 0.0f;
    *predicted_class = 0;
    for (std::size_t i = 0; i < kHarClassCount; ++i) {
        probabilities[i] = output->data.f[i];
        if (!std::isfinite(probabilities[i])) return false;
        *maximum_error = std::max(*maximum_error, std::fabs(probabilities[i] - g_har_expected_probabilities[case_index][i]));
        if (probabilities[i] > probabilities[*predicted_class]) *predicted_class = static_cast<int>(i);
    }
    return *maximum_error <= kHarProbabilityTolerance && *predicted_class == g_har_expected_classes[case_index];
}
