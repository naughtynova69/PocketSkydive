cmake_minimum_required(VERSION 3.22.1)
project("pocketskydive")

# Link directly to our zero-dependency C++17 PocketRadix/OpenSky engine headers
set(POCKETRADIX_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../../../../engine/pocketradix")

add_library(pocketskydive SHARED
    pocketskydive_jni.cpp
)

target_include_directories(pocketskydive PRIVATE
    "${POCKETRADIX_DIR}"
)

target_compile_features(pocketskydive PRIVATE cxx_std_17)
# ARMv8.2-A NEON + DotProd + FP16 for Samsung Galaxy F23 5G (Snapdragon 750G)
# Avoid -ffast-math to preserve NaN/Inf guards in the firewall/gate paths.
if(ANDROID_ABI STREQUAL "arm64-v8a")
    target_compile_options(pocketskydive PRIVATE
        -O3 -flto -march=armv8.2-a+dotprod+fp16
        -fno-math-errno -fno-trapping-math
        -Wall -Wextra
    )
    target_link_options(pocketskydive PRIVATE -flto)
else()
    target_compile_options(pocketskydive PRIVATE -O3 -Wall -Wextra)
endif()

find_library(log-lib log)
target_link_libraries(pocketskydive ${log-lib} android)
