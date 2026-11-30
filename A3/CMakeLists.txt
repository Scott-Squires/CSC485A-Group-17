cmake_minimum_required(VERSION 3.24)

# Default to the local GPU's architecture; override with -DCMAKE_CUDA_ARCHITECTURES=75
# to match the Colab T4 (sm_75).
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES native)
endif()

project(A3 LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE RelWithDebInfo)
endif()

add_executable(a3
    src/main.cu
    src/cuda_common.h
    src/data_generator.h
    src/GEMM.hpp
)
target_include_directories(a3 PRIVATE src)

target_compile_options(a3 PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr -lineinfo>
    $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<NOT:$<CONFIG:Debug>>>:-O3>
)

# `cmake --build build --target run` builds and runs the benchmark.
add_custom_target(run
    COMMAND a3
    DEPENDS a3
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
    USES_TERMINAL
)
