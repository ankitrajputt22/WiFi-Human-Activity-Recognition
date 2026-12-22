#pragma once
#include <cstddef>
#include <cstdint>
#include "tensorflow/lite/micro/micro_interpreter.h"

tflite::MicroInterpreter* CreateHarInterpreter(std::uint8_t* arena, std::size_t bytes);
bool LoadHarReplayInput(tflite::MicroInterpreter* interpreter, std::size_t case_index);
bool CheckHarReplayOutput(tflite::MicroInterpreter* interpreter, float* probabilities,
                          float* maximum_error, int* predicted_class, std::size_t case_index);
