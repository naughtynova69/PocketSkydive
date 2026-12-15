cmake_minimum_required(VERSION 3.22.1)
project("pocketskydive")

# Link directly to our zero-dependency C++17 PocketRadix engine headers
set(POCKETRADIX_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../../../../engine/pocketradix")

add_library(pocketskydive SHARED
    pocketskydive_jni.cpp
)

target_include_directories(pocketskydive PRIVATE
    "${POCKETRADIX_DIR}"
)

target_compile_features(pocketskydive PRIVATE cxx_std_17)
target_compile_options(pocketskydive PRIVATE -O3 -Wall -Wextra)

find_library(log-lib log)
target_link_libraries(pocketskydive ${log-lib})
