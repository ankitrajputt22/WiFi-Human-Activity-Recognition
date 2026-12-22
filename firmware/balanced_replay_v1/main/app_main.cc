#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include "sdkconfig.h"
#include "esp_heap_caps.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "har_inference.h"
#include "har_model.h"
#include "replay_sample.h"

static void PrintTiming(std::size_t case_index, const char* stage, std::int64_t* times, int runs, std::int64_t sum) {
    std::sort(times, times + runs);
    const int p95 = static_cast<int>(std::ceil(0.95 * runs)) - 1;
    std::printf("HAR_TIMING case=%u stage=%s runs=%d mean_us=%.2f p95_us=%lld min_us=%lld max_us=%lld\n",
                static_cast<unsigned>(case_index), stage, runs, static_cast<double>(sum) / runs,
                static_cast<long long>(times[p95]), static_cast<long long>(times[0]), static_cast<long long>(times[runs - 1]));
}

extern "C" void app_main() {
    constexpr std::size_t arena_bytes = CONFIG_HAR_TENSOR_ARENA_KB * 1024;
    constexpr int runs = CONFIG_HAR_BENCHMARK_RUNS;
    constexpr int warmups = 5;
    std::printf("\nHAR_BALANCED_TIMING_V1 cases=%u model_bytes=%u input=1x160 source_window=200x32 features=mean_std_mad_range_band_0p5_5Hz dtype=float32\n",
                static_cast<unsigned>(kHarReplayCount), static_cast<unsigned>(g_har_model_size));
    std::printf("HAR_MODEL_SHA256 f23455312babc6bc0ba64472305ba46059e8db3c4979b6d482e27bf36e8bf5e8\n");
    std::printf("HAR_CONFIG cpu_mhz=%d tensor_arena_kb=%d benchmark_runs=%d\n", CONFIG_ESP_DEFAULT_CPU_FREQ_MHZ, CONFIG_HAR_TENSOR_ARENA_KB, runs);
    const std::size_t heap_before = heap_caps_get_free_size(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    auto* arena = static_cast<std::uint8_t*>(heap_caps_aligned_alloc(16, arena_bytes, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT));
    if (!arena) {
        std::printf("HAR_BALANCED_SUITE_FAIL stage=arena_allocation\n"); std::fflush(stdout); return;
    }
    auto* interpreter = CreateHarInterpreter(arena, arena_bytes);
    if (!interpreter) {
        std::printf("HAR_BALANCED_SUITE_FAIL stage=tensor_allocation\n"); std::fflush(stdout); return;
    }
    std::printf("arena_reserved_bytes=%u arena_used_bytes=%u internal_heap_before=%u internal_heap_after=%u\n",
                static_cast<unsigned>(arena_bytes), static_cast<unsigned>(interpreter->arena_used_bytes()),
                static_cast<unsigned>(heap_before),
                static_cast<unsigned>(heap_caps_get_free_size(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT)));
    std::size_t passed = 0;
    std::int64_t all_feature_us = 0, all_invoke_us = 0, all_combined_us = 0;
    float suite_error = 0.0f;
    std::int64_t combined_worst_us = 0;
    for (std::size_t c = 0; c < kHarReplayCount; ++c) {
        std::printf("HAR_CASE_BEGIN case=%u trial=%s window_start_s=%.3f recorded_activity=%s host_expected_prediction=%s\n",
                    static_cast<unsigned>(c), g_har_trial_ids[c], static_cast<double>(g_har_window_start_s[c]),
                    g_har_class_names[g_har_recorded_labels[c]], g_har_class_names[g_har_expected_classes[c]]);
        for (int i = 0; i < warmups; ++i) {
            if (!LoadHarReplayInput(interpreter, c) || interpreter->Invoke() != kTfLiteOk) {
                std::printf("HAR_BALANCED_SUITE_FAIL stage=warmup case=%u run=%d\n", static_cast<unsigned>(c), i);
                std::fflush(stdout); return;
            }
        }
        float probabilities[5] = {}, error = 0.0f;
        int predicted = -1;
        if (!CheckHarReplayOutput(interpreter, probabilities, &error, &predicted, c)) {
            std::printf("HAR_BALANCED_SUITE_FAIL stage=warmup_agreement case=%u error=%.9g\n", static_cast<unsigned>(c), static_cast<double>(error));
            std::fflush(stdout); return;
        }
        std::int64_t elapsed[runs], feature_times[runs], combined_times[runs];
        std::int64_t sum = 0, feature_sum = 0, combined_sum = 0;
        for (int i = 0; i < runs; ++i) {
            const std::int64_t combined_start = esp_timer_get_time();
            if (!LoadHarReplayInput(interpreter, c)) {
                std::printf("HAR_BALANCED_SUITE_FAIL stage=load_input case=%u\n", static_cast<unsigned>(c)); std::fflush(stdout); return;
            }
            const std::int64_t start = esp_timer_get_time();
            const TfLiteStatus status = interpreter->Invoke();
            const std::int64_t end = esp_timer_get_time();
            feature_times[i] = start - combined_start;
            elapsed[i] = end - start;
            combined_times[i] = end - combined_start;
            if (feature_times[i] < 0 || elapsed[i] < 0 || combined_times[i] != feature_times[i] + elapsed[i]) {
                std::printf("HAR_BALANCED_SUITE_FAIL stage=timer_consistency case=%u run=%d\n", static_cast<unsigned>(c), i);
                std::fflush(stdout); return;
            }
            feature_sum += feature_times[i];
            sum += elapsed[i];
            combined_sum += combined_times[i];
            if (status != kTfLiteOk) {
                std::printf("HAR_BALANCED_SUITE_FAIL stage=invoke case=%u run=%d\n", static_cast<unsigned>(c), i);
                std::fflush(stdout); return;
            }
            if (!CheckHarReplayOutput(interpreter, probabilities, &error, &predicted, c)) {
                std::printf("HAR_BALANCED_SUITE_FAIL stage=timed_agreement case=%u run=%d error=%.9g\n",
                            static_cast<unsigned>(c), i, static_cast<double>(error)); std::fflush(stdout); return;
            }
            suite_error = std::max(suite_error, error);
            combined_worst_us = std::max(combined_worst_us, combined_times[i]);
            if ((i + 1) % 10 == 0) vTaskDelay(1);
        }
        std::sort(elapsed, elapsed + runs);
        const int p95 = static_cast<int>(std::ceil(0.95 * runs)) - 1;
        for (std::size_t k = 0; k < kHarClassCount; ++k)
            std::printf("HAR_PROB case=%u class=%s probability=%.9g expected=%.9g\n", static_cast<unsigned>(c),
                        g_har_class_names[k], static_cast<double>(probabilities[k]), static_cast<double>(g_har_expected_probabilities[c][k]));
        std::printf("HAR_CASE_PASS case=%u prediction=%s runs=%d warmups=%d mean_us=%.2f p95_us=%lld min_us=%lld max_us=%lld max_abs_error=%.9g\n",
                    static_cast<unsigned>(c), g_har_class_names[predicted], runs, warmups, static_cast<double>(sum) / runs,
                    static_cast<long long>(elapsed[p95]), static_cast<long long>(elapsed[0]), static_cast<long long>(elapsed[runs - 1]),
                    static_cast<double>(error));
        PrintTiming(c, "statistics160_features", feature_times, runs, feature_sum);
        PrintTiming(c, "model_invoke", elapsed, runs, sum);
        PrintTiming(c, "features_plus_invoke", combined_times, runs, combined_sum);
        all_feature_us += feature_sum; all_invoke_us += sum; all_combined_us += combined_sum;
        ++passed;
        std::fflush(stdout);
        vTaskDelay(1);
    }
    std::printf("HAR_BALANCED_SUITE_PASS cases_passed=%u cases_total=%u max_abs_error=%.9g tolerance=%.6f\n",
                static_cast<unsigned>(passed), static_cast<unsigned>(kHarReplayCount), static_cast<double>(suite_error),
                static_cast<double>(kHarProbabilityTolerance));
    const double total_runs = static_cast<double>(kHarReplayCount) * runs;
    std::printf("HAR_TIMING_SUMMARY cases=%u runs_per_case=%d total_runs=%u feature_mean_us=%.2f invoke_mean_us=%.2f combined_mean_us=%.2f\n",
                static_cast<unsigned>(kHarReplayCount), runs, static_cast<unsigned>(kHarReplayCount * runs),
                all_feature_us / total_runs, all_invoke_us / total_runs, all_combined_us / total_runs);
    std::printf("scope=prepared_window_to_statistics_to_probabilities live_capture=off final_test_used=no raw_csi_preprocessing_timing=not_measured power=not_measured\n");
    std::printf("timing_scope=feature_scaling_and_invoke_included capture_window_wait_and_csi_resampling_normalization_excluded serial_output_and_agreement_checks_excluded timer_call_overhead_included\n");
    std::printf("HAR_PROCESSING_BUDGET step_us=500000 worst_combined_us=%lld within_step=%s\n", static_cast<long long>(combined_worst_us), combined_worst_us <= 500000 ? "yes" : "no");
    std::printf("HAR_MEMORY tensor_arena_reserved=%u tensor_arena_used=%u internal_heap_free=%u model_flash_bytes=%u replay_float_bytes=%u spectral_table_bytes=16000\n", static_cast<unsigned>(arena_bytes), static_cast<unsigned>(interpreter->arena_used_bytes()), static_cast<unsigned>(heap_caps_get_free_size(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT)), static_cast<unsigned>(g_har_model_size), static_cast<unsigned>(kHarReplayCount * kHarSamples * kHarChannels * sizeof(float)));
    std::printf("HAR_BALANCED_TEST_DONE status=PASS\n");
    std::fflush(stdout);
}
