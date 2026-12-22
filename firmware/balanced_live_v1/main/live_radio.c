/*
 * SPDX-FileCopyrightText: 2025-2026 Espressif Systems (Shanghai) CO LTD
 * SPDX-License-Identifier: Apache-2.0
 * Modified for WifiHAR live packet filtering and queued processing.
 */
#include <stdint.h>
#include <stdatomic.h>
#include <string.h>
#include "live_radio.h"
#include "esp_err.h"
#include "esp_event.h"
#include "esp_netif.h"
#include "esp_now.h"
#include "esp_wifi.h"
#include "esp_timer.h"
#include "nvs_flash.h"

static QueueHandle_t packet_queue;
static const uint8_t sender_mac[6] = {0x1a, 0, 0, 0, 0, 0};
static _Atomic uint32_t received_count, filtered_count, queued_count, dropped_count;

static void receive_csi(void* context, wifi_csi_info_t* info) {
    (void)context;
    atomic_fetch_add_explicit(&received_count, 1, memory_order_relaxed);
    if (!info || !info->buf || info->len != HAR_RAW_BYTES ||
        memcmp(info->mac, sender_mac, 6) || !info->payload || info->payload_len < 19 ||
        info->rx_ctrl.channel != 11 || info->rx_ctrl.secondary_channel != 2 ||
        info->rx_ctrl.sig_mode != 1 || info->rx_ctrl.cwb != 1 || info->rx_ctrl.stbc != 0) {
        atomic_fetch_add_explicit(&filtered_count, 1, memory_order_relaxed);
        return;
    }
    har_raw_packet_t packet;
    packet.timestamp = info->rx_ctrl.timestamp;
    memcpy(&packet.sequence, info->payload + 15, sizeof(packet.sequence));
    packet.callback_us = esp_timer_get_time();
    memcpy(packet.raw, info->buf, HAR_RAW_BYTES);
    if (xQueueSend(packet_queue, &packet, 0) == pdTRUE)
        atomic_fetch_add_explicit(&queued_count, 1, memory_order_relaxed);
    else atomic_fetch_add_explicit(&dropped_count, 1, memory_order_relaxed);
}

har_radio_stats_t har_radio_stats(void) {
    har_radio_stats_t s;
    s.received = atomic_load_explicit(&received_count, memory_order_relaxed);
    s.filtered = atomic_load_explicit(&filtered_count, memory_order_relaxed);
    s.queued = atomic_load_explicit(&queued_count, memory_order_relaxed);
    s.queue_drops = atomic_load_explicit(&dropped_count, memory_order_relaxed);
    return s;
}

void har_radio_start(QueueHandle_t queue) {
    packet_queue = queue;
    esp_err_t result = nvs_flash_init();
    if (result == ESP_ERR_NVS_NO_FREE_PAGES || result == ESP_ERR_NVS_NEW_VERSION_FOUND) {
        ESP_ERROR_CHECK(nvs_flash_erase());
        result = nvs_flash_init();
    }
    ESP_ERROR_CHECK(result);
    ESP_ERROR_CHECK(esp_event_loop_create_default());
    ESP_ERROR_CHECK(esp_netif_init());
    wifi_init_config_t init = WIFI_INIT_CONFIG_DEFAULT();
    ESP_ERROR_CHECK(esp_wifi_init(&init));
    ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_STA));
    ESP_ERROR_CHECK(esp_wifi_set_storage(WIFI_STORAGE_RAM));
    ESP_ERROR_CHECK(esp_wifi_set_bandwidth(WIFI_IF_STA, WIFI_BW_HT40));
    ESP_ERROR_CHECK(esp_wifi_start());
    ESP_ERROR_CHECK(esp_wifi_set_ps(WIFI_PS_NONE));
    ESP_ERROR_CHECK(esp_wifi_set_channel(11, WIFI_SECOND_CHAN_BELOW));
    ESP_ERROR_CHECK(esp_wifi_set_mac(WIFI_IF_STA, sender_mac));
    ESP_ERROR_CHECK(esp_now_init());
    ESP_ERROR_CHECK(esp_now_set_pmk((const uint8_t*)"pmk1234567890123"));
    esp_now_peer_info_t peer = {0};
    peer.channel = 11;
    peer.ifidx = WIFI_IF_STA;
    memset(peer.peer_addr, 0xff, 6);
    ESP_ERROR_CHECK(esp_now_add_peer(&peer));
    esp_now_rate_config_t rate = {0};
    rate.phymode = WIFI_PHY_MODE_HT40;
    rate.rate = WIFI_PHY_RATE_MCS0_LGI;
    ESP_ERROR_CHECK(esp_now_set_peer_rate_config(peer.peer_addr, &rate));
    ESP_ERROR_CHECK(esp_wifi_set_promiscuous(true));
    wifi_csi_config_t csi = {0};
    csi.lltf_en = true;
    csi.htltf_en = true;
    csi.stbc_htltf2_en = true;
    csi.ltf_merge_en = true;
    csi.channel_filter_en = true;
    csi.manu_scale = false;
    ESP_ERROR_CHECK(esp_wifi_set_csi_config(&csi));
    ESP_ERROR_CHECK(esp_wifi_set_csi_rx_cb(receive_csi, NULL));
    ESP_ERROR_CHECK(esp_wifi_set_csi(true));
}
