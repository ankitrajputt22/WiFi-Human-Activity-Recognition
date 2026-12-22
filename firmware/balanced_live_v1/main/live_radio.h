#pragma once
#include <stdint.h>
#include "freertos/FreeRTOS.h"
#include "freertos/queue.h"
#ifdef __cplusplus
extern "C" {
#endif
#define HAR_RAW_BYTES 384
#define HAR_QUEUE_DEPTH 64
#define HAR_STALE_QUEUE_US 250000

typedef struct {
    uint32_t timestamp;
    uint32_t sequence;
    int64_t callback_us;
    int8_t raw[HAR_RAW_BYTES];
} har_raw_packet_t;
typedef struct {
    uint32_t received;
    uint32_t filtered;
    uint32_t queued;
    uint32_t queue_drops;
} har_radio_stats_t;
void har_radio_start(QueueHandle_t queue);
har_radio_stats_t har_radio_stats(void);
#ifdef __cplusplus
}
#endif
