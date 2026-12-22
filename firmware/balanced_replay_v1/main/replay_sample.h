#pragma once
#include <cstddef>
constexpr std::size_t kHarSamples = 200;
constexpr std::size_t kHarChannels = 32;
constexpr std::size_t kHarClassCount = 5;
constexpr std::size_t kHarReplayCount = 15;
constexpr float kHarProbabilityTolerance = 0.002f;
extern const float g_har_replay_inputs[kHarReplayCount][kHarSamples * kHarChannels];
extern const float g_har_expected_probabilities[kHarReplayCount][kHarClassCount];
extern const int g_har_expected_classes[kHarReplayCount];
extern const int g_har_recorded_labels[kHarReplayCount];
extern const char* const g_har_class_names[kHarClassCount];
extern const char* const g_har_trial_ids[kHarReplayCount];
extern const float g_har_window_start_s[kHarReplayCount];
