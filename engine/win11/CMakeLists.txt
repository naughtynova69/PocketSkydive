cmake_minimum_required(VERSION 3.22)
project(opensky_win CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(POCKETRADIX_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../pocketradix")

add_executable(opensky_win_daemon opensky_win_daemon.cpp)
target_include_directories(opensky_win_daemon PRIVATE "${POCKETRADIX_DIR}")
target_link_libraries(opensky_win_daemon PRIVATE ws2_32 psapi)
if(MSVC)
    target_compile_options(opensky_win_daemon PRIVATE /O2 /W3)
else()
    target_compile_options(opensky_win_daemon PRIVATE -O2 -Wall -Wextra)
endif()

add_executable(win_overlay win_overlay.cpp)
target_link_libraries(win_overlay PRIVATE gdi32 user32)
if(MSVC)
    target_compile_options(win_overlay PRIVATE /O2 /W3)
else()
    target_compile_options(win_overlay PRIVATE -O2 -Wall -Wextra)
endif()

add_library(opensky_win_engine SHARED opensky_win_engine.cpp)
target_include_directories(opensky_win_engine PRIVATE "${POCKETRADIX_DIR}")
if(MSVC)
    target_compile_options(opensky_win_engine PRIVATE /O2 /arch:AVX2)
else()
    target_compile_options(opensky_win_engine PRIVATE -O2 -mavx2 -mfma)
endif()

# Optional Vulkan iGPU compute shaders (compile when glslc is available)
find_program(GLSLC_EXECUTABLE glslc)
if(GLSLC_EXECUTABLE)
    set(SHADER_OUT_DIR "${CMAKE_CURRENT_BINARY_DIR}/shaders")
    file(MAKE_DIRECTORY "${SHADER_OUT_DIR}")
    foreach(shader w4a16_gemv fwht)
        add_custom_command(
            OUTPUT "${SHADER_OUT_DIR}/${shader}.spv"
            COMMAND ${GLSLC_EXECUTABLE} -O "${POCKETRADIX_DIR}/shaders/${shader}.comp" -o "${SHADER_OUT_DIR}/${shader}.spv"
            DEPENDS "${POCKETRADIX_DIR}/shaders/${shader}.comp"
        )
        add_custom_target(${shader}_spv ALL DEPENDS "${SHADER_OUT_DIR}/${shader}.spv")
    endforeach()
else()
    message(STATUS "glslc not found: Vulkan iGPU shaders not compiled; CPU AVX2/AVX-512 decode remains active.")
endif()
