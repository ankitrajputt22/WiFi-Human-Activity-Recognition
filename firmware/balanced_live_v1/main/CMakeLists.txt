idf_component_register(
    SRCS "app_main.cc" "live_radio.c" "har_model.cc" "har_live_inference.cc"
    INCLUDE_DIRS "."
    PRIV_REQUIRES esp_timer heap esp_wifi esp_event esp_netif nvs_flash
)
target_compile_features(${COMPONENT_LIB} PRIVATE cxx_std_17)
