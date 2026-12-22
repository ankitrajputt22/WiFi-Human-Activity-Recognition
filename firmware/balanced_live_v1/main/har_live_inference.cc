#include "har_live_inference.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include "har_model.h"
#include "har_statistics160.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"

tflite::MicroInterpreter* CreateLiveInterpreter(std::uint8_t* arena, std::size_t bytes) {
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
        output->bytes != 5 * sizeof(float)) return nullptr;
    return &interpreter;
}

bool LoadLiveFeatures(tflite::MicroInterpreter* interpreter, const float* prepared_window) {
    if (!interpreter || !prepared_window) return false;
    auto* input = interpreter->input(0);
    if (!input || input->type != kTfLiteFloat32 || input->bytes != 160 * sizeof(float)) return false;
    return har::BuildStatistics160(prepared_window, input->data.f);
}

bool ReadLivePrediction(tflite::MicroInterpreter* interpreter, float* probabilities, int* predicted) {
    if (!interpreter || !probabilities || !predicted) return false;
    const auto* output = interpreter->output(0);
    if (!output || output->type != kTfLiteFloat32 || output->bytes != 5 * sizeof(float)) return false;
    *predicted = 0;
    float total = 0.0f;
    for (int k = 0; k < 5; ++k) {
        probabilities[k] = output->data.f[k];
        if (!std::isfinite(probabilities[k]) || probabilities[k] < 0.0f || probabilities[k] > 1.0f) return false;
        total += probabilities[k];
        if (probabilities[k] > probabilities[*predicted]) *predicted = k;
    }
    return std::fabs(total - 1.0f) < 0.001f;
}
