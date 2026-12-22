#pragma once
#include <cstdint>
#include <cstddef>
#include "tensorflow/lite/micro/micro_interpreter.h"
tflite::MicroInterpreter* CreateLiveInterpreter(std::uint8_t* arena, std::size_t bytes);
bool LoadLiveFeatures(tflite::MicroInterpreter* interpreter, const float* prepared_window);
bool ReadLivePrediction(tflite::MicroInterpreter* interpreter, float* probabilities, int* predicted);
