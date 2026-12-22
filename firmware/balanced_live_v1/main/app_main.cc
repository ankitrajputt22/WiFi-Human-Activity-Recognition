#include <cstdint>
#include <cstdio>
#include "sdkconfig.h"
#include "esp_heap_caps.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/queue.h"
#include "har_live_inference.h"
#include "har_live_window.h"
#include "har_model.h"
#include "live_radio.h"

static har::LiveWindow windows;
static float prepared_window[200 * 32];
#ifdef CONFIG_HAR_LIVE_FEATURE_LOG
static float diagnostic_input[160];
static void PrintDiagnosticInput(std::uint32_t n, std::uint32_t start_us) {
    static_assert(sizeof(float) == 4, "Float32 required");
    constexpr char alphabet[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    const auto* bytes = reinterpret_cast<const unsigned char*>(diagnostic_input);
    char encoded[857];
    std::size_t position = 0;
    for (std::size_t i = 0; i < sizeof(diagnostic_input); i += 3) {
        const unsigned int a = bytes[i];
        const unsigned int b = i + 1 < sizeof(diagnostic_input) ? bytes[i + 1] : 0;
        const unsigned int c = i + 2 < sizeof(diagnostic_input) ? bytes[i + 2] : 0;
        const unsigned int value = (a << 16) | (b << 8) | c;
        encoded[position++] = alphabet[(value >> 18) & 63];
        encoded[position++] = alphabet[(value >> 12) & 63];
        encoded[position++] = i + 1 < sizeof(diagnostic_input) ? alphabet[(value >> 6) & 63] : '=';
        encoded[position++] = i + 2 < sizeof(diagnostic_input) ? alphabet[value & 63] : '=';
    }
    encoded[position] = '\0';
    std::printf("HAR_LIVE_FEATURE n=%lu start_us=%lu count=160 encoding=base64_le_f32 data=%s\n", static_cast<unsigned long>(n), static_cast<unsigned long>(start_us), encoded);
}
#endif
static const char* const labels[5] = {"standing", "walking_in_place", "arm_raises", "torso_bends", "background"};

extern "C" void app_main() {
    std::printf("\nHAR_BALANCED_LIVE_V1 model=balanced160 dtype=float32 channel=11 bandwidth=HT40 step_ms=500 window_ms=2000\n");
    std::printf("HAR_MODEL_SHA256 f23455312babc6bc0ba64472305ba46059e8db3c4979b6d482e27bf36e8bf5e8\n");
    std::printf("scope=experimental_live_predictions final_test_used=no power=not_measured UART=115200\n");
    constexpr std::size_t arena_bytes = CONFIG_HAR_TENSOR_ARENA_KB * 1024;
    auto* arena = static_cast<std::uint8_t*>(heap_caps_aligned_alloc(16, arena_bytes, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT));
    if (!arena) { std::printf("HAR_LIVE_FAIL stage=arena_allocation\n"); std::fflush(stdout); return; }
    auto* interpreter = CreateLiveInterpreter(arena, arena_bytes);
    if (!interpreter) { std::printf("HAR_LIVE_FAIL stage=tensor_allocation\n"); std::fflush(stdout); return; }
    QueueHandle_t queue = xQueueCreate(HAR_QUEUE_DEPTH, sizeof(har_raw_packet_t));
    if (!queue) { std::printf("HAR_LIVE_FAIL stage=queue_allocation\n"); std::fflush(stdout); return; }
    har_radio_start(queue);
    std::printf("HAR_LIVE_READY model_bytes=%u arena_reserved_bytes=%u arena_used_bytes=%u frame_buffer_bytes=%u prepared_window_bytes=%u queue_payload_bytes=%u internal_heap_free=%u\n",
                static_cast<unsigned>(g_har_model_size), static_cast<unsigned>(arena_bytes),
                static_cast<unsigned>(interpreter->arena_used_bytes()), static_cast<unsigned>(sizeof(windows)),
                static_cast<unsigned>(sizeof(prepared_window)), static_cast<unsigned>(HAR_QUEUE_DEPTH * sizeof(har_raw_packet_t)),
                static_cast<unsigned>(heap_caps_get_free_size(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT)));
    std::printf("timing_scope=frame_normalization_per_packet_and_window_resampling_features_invoke_separate window_wait_and_logging_excluded\n");
#ifdef CONFIG_HAR_LIVE_FEATURE_LOG
    std::printf("diagnostics=model_input_float32 count=160 every_n_predictions=2 feature_timing_includes_snapshot_copy=yes\n");
#else
    std::printf("diagnostics=off\n");
#endif
    std::fflush(stdout);
    std::uint32_t prepared_count = 0, predictions = 0, skipped = 0, resets = 0, stale_drops = 0, invalid = 0;
    std::int64_t frame_sum_us = 0, frame_max_us = 0, last_fresh_us = 0, last_health_us = esp_timer_get_time();
    bool silence_reset = false;
    while (true) {
        har_raw_packet_t packet;
        if (xQueueReceive(queue, &packet, pdMS_TO_TICKS(250)) == pdTRUE) {
            const std::int64_t now = esp_timer_get_time();
            if (now - packet.callback_us > HAR_STALE_QUEUE_US) {
                ++stale_drops; windows.Reset(); ++resets;
            } else {
                bool restarted = false;
                const std::int64_t begin_frame = esp_timer_get_time();
                const bool valid = windows.Push(packet.timestamp, packet.sequence, packet.raw, HAR_RAW_BYTES, &restarted);
                const std::int64_t frame_us = esp_timer_get_time() - begin_frame;
                if (valid) {
                    ++prepared_count; frame_sum_us += frame_us;
                    if (frame_us > frame_max_us) frame_max_us = frame_us;
                    last_fresh_us = packet.callback_us; silence_reset = false;
                    if (restarted) { ++resets; std::printf("HAR_LIVE_RESET reason=counter_or_timestamp_discontinuity\n"); }
                    while (windows.Ready()) {
                        har::WindowQuality quality;
                        const std::int64_t start = esp_timer_get_time();
                        if (!windows.Build(prepared_window, quality)) {
                            ++skipped;
                            std::printf("HAR_LIVE_SKIP reason=%s start_us=%lu records=%lu gap_us=%lu missing_fraction=%.6f\n", quality.reason,
                                        static_cast<unsigned long>(quality.start_us), static_cast<unsigned long>(quality.records),
                                        static_cast<unsigned long>(quality.maximum_gap_us), static_cast<double>(quality.missing_fraction));
                            continue;
                        }
                        const std::int64_t resample_end = esp_timer_get_time();
                        if (!LoadLiveFeatures(interpreter, prepared_window)) {
                            std::printf("HAR_LIVE_FAIL stage=feature_preparation\n"); std::fflush(stdout); return;
                        }
#ifdef CONFIG_HAR_LIVE_FEATURE_LOG
                        const bool emit_input = (predictions % 2) == 0;
                        if (emit_input) {
                            const float* input = interpreter->input(0)->data.f;
                            for (int k = 0; k < 160; ++k) diagnostic_input[k] = input[k];
                        }
#endif
                        const std::int64_t feature_end = esp_timer_get_time();
                        if (interpreter->Invoke() != kTfLiteOk) {
                            std::printf("HAR_LIVE_FAIL stage=inference\n"); std::fflush(stdout); return;
                        }
                        const std::int64_t invoke_end = esp_timer_get_time();
                        float probabilities[5]; int predicted = 0;
                        if (!ReadLivePrediction(interpreter, probabilities, &predicted)) {
                            std::printf("HAR_LIVE_FAIL stage=output_validation\n"); std::fflush(stdout); return;
                        }
                        const auto age_us = esp_timer_get_time() - packet.callback_us;
                        if (age_us > HAR_STALE_QUEUE_US) { ++skipped; std::printf("HAR_LIVE_SKIP reason=stale_result age_us=%lld\n", static_cast<long long>(age_us)); continue; }
                        ++predictions;
                        std::printf("HAR_LIVE_PRED n=%lu label=%s probability=%.6f start_us=%lu end_us=%lu records=%lu missing_fraction=%.6f max_gap_us=%lu resample_us=%lld features_us=%lld invoke_us=%lld window_compute_us=%lld age_us=%lld\n",
                                    static_cast<unsigned long>(predictions), labels[predicted], static_cast<double>(probabilities[predicted]),
                                    static_cast<unsigned long>(quality.start_us), static_cast<unsigned long>(quality.end_us),
                                    static_cast<unsigned long>(quality.records), static_cast<double>(quality.missing_fraction), static_cast<unsigned long>(quality.maximum_gap_us),
                                    static_cast<long long>(resample_end-start), static_cast<long long>(feature_end-resample_end),
                                    static_cast<long long>(invoke_end-feature_end), static_cast<long long>(invoke_end-start), static_cast<long long>(age_us));
                        std::printf("HAR_LIVE_PROB standing=%.6f walking_in_place=%.6f arm_raises=%.6f torso_bends=%.6f background=%.6f\n",
                                    static_cast<double>(probabilities[0]), static_cast<double>(probabilities[1]), static_cast<double>(probabilities[2]),
                                    static_cast<double>(probabilities[3]), static_cast<double>(probabilities[4]));
#ifdef CONFIG_HAR_LIVE_FEATURE_LOG
                        if (emit_input) {
                            PrintDiagnosticInput(predictions, quality.start_us);
                        }
#endif
                        std::fflush(stdout);
                    }
                } else ++invalid;
            }
        }
        const std::int64_t now = esp_timer_get_time();
        if (last_fresh_us && now - last_fresh_us > 1000000 && !silence_reset) {
            windows.Reset(); ++resets; silence_reset = true;
            std::printf("HAR_LIVE_RESET reason=no_fresh_data\n");
        }
        if (now-last_health_us >= 2000000) {
            const auto radio = har_radio_stats();
            const bool fresh = last_fresh_us && now-last_fresh_us <= 1000000;
            std::printf("HAR_LIVE_HEALTH model_sha256=f23455312babc6bc0ba64472305ba46059e8db3c4979b6d482e27bf36e8bf5e8 state=%s received=%lu filtered=%lu queued=%lu queue_drops=%lu backlog=%u prepared=%lu invalid=%lu predictions=%lu skipped=%lu resets=%lu stale_drops=%lu frame_prepare_mean_us=%.2f frame_prepare_max_us=%lld heap_free=%u\n",
                        fresh ? (windows.Count() ? "collecting" : "warming_up") : "waiting_for_csi",
                        static_cast<unsigned long>(radio.received), static_cast<unsigned long>(radio.filtered), static_cast<unsigned long>(radio.queued),
                        static_cast<unsigned long>(radio.queue_drops), static_cast<unsigned>(uxQueueMessagesWaiting(queue)), static_cast<unsigned long>(prepared_count),
                        static_cast<unsigned long>(invalid), static_cast<unsigned long>(predictions), static_cast<unsigned long>(skipped), static_cast<unsigned long>(resets),
                        static_cast<unsigned long>(stale_drops), prepared_count ? static_cast<double>(frame_sum_us)/prepared_count : 0.0,
                        static_cast<long long>(frame_max_us), static_cast<unsigned>(heap_caps_get_free_size(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT)));
            last_health_us = now; std::fflush(stdout);
        }
    }
}
