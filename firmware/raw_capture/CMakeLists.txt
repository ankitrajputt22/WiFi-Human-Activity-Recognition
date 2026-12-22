cmake_minimum_required(VERSION 3.16)
set(IDF_TARGET "esp32s3" CACHE STRING "Receiver target")
include($ENV{IDF_PATH}/tools/cmake/project.cmake)
project(har_raw_refresh VERSION 1.0.0)
