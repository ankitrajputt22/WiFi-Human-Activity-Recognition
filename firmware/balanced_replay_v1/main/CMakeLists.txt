idf_component_register(
    SRCS "app_main.cc" "har_inference.cc" "har_model.cc" "replay_sample.cc"
    INCLUDE_DIRS "."
    PRIV_REQUIRES esp_timer heap
)
target_compile_features(${COMPONENT_LIB} PRIVATE cxx_std_17)
