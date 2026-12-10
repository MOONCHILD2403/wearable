cmake_minimum_required(VERSION 3.28.0)
find_package(Zephyr REQUIRED HINTS $ENV{ZEPHYR_BASE})
project(virtual_watch_activity_inference)

target_sources(app PRIVATE src/main.cpp)
target_include_directories(app PRIVATE "${CMAKE_CURRENT_LIST_DIR}/../../phase-a/student")
target_include_directories(app PRIVATE "${CMAKE_CURRENT_LIST_DIR}/generated")
