cmake_minimum_required(VERSION 3.24)
project(qwen4_engine LANGUAGES C CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_ARCHITECTURES 89) # RTX 4050 Laptop (AD107, sm_89)

if(NOT WIN32)
    message(FATAL_ERROR "This build configuration targets Windows 11 (x64, MSVC + CUDA).")
endif()

find_package(CUDAToolkit REQUIRED)

# ggml backend configuration (static link, CUDA sm_89 + CPU AVX2/FMA/F16C)
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(GGML_STATIC       ON  CACHE BOOL "" FORCE)
set(GGML_BACKEND_DL   OFF CACHE BOOL "" FORCE)
set(GGML_CUDA         ON  CACHE BOOL "" FORCE)
set(GGML_CPU          ON  CACHE BOOL "" FORCE)
set(GGML_NATIVE       OFF CACHE BOOL "" FORCE)
set(GGML_AVX2         ON  CACHE BOOL "" FORCE)
set(GGML_FMA          ON  CACHE BOOL "" FORCE)
set(GGML_F16C         ON  CACHE BOOL "" FORCE)
set(GGML_BMI2         ON  CACHE BOOL "" FORCE)
set(GGML_CUDA_F16     ON  CACHE BOOL "" FORCE)
set(GGML_BUILD_TESTS  OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)

set(QWEN4_GGML_DIR "" CACHE PATH "Path to local ggml source directory (optional; fetched if empty)")
if(QWEN4_GGML_DIR AND EXISTS "${QWEN4_GGML_DIR}/CMakeLists.txt")
    add_subdirectory("${QWEN4_GGML_DIR}" "${CMAKE_BINARY_DIR}/ggml")
else()
    include(FetchContent)
    FetchContent_Declare(
        ggml
        GIT_REPOSITORY https://github.com/ggml-org/ggml.git
        GIT_TAG        1b7fc2e968acd728a254926a97e673ce375e0942
    )
    FetchContent_MakeAvailable(ggml)
endif()

include(FetchContent)
set(HTTPLIB_COMPILE OFF CACHE BOOL "" FORCE)
set(HTTPLIB_INSTALL OFF CACHE BOOL "" FORCE)
FetchContent_Declare(
    cpp_httplib
    GIT_REPOSITORY https://github.com/yhirose/cpp-httplib.git
    GIT_TAG        v0.18.3
    GIT_SHALLOW    TRUE
)
FetchContent_MakeAvailable(cpp_httplib)

set(JSON_BuildTests OFF CACHE BOOL "" FORCE)
set(JSON_Install    OFF CACHE BOOL "" FORCE)
FetchContent_Declare(
    nlohmann_json
    GIT_REPOSITORY https://github.com/nlohmann/json.git
    GIT_TAG        v3.11.3
    GIT_SHALLOW    TRUE
)
FetchContent_MakeAvailable(nlohmann_json)

add_library(qwen4_core STATIC
    include/tier_loader.hpp
    include/ngram_prefetch.hpp
    include/cpu_pool.hpp
    include/moe_dispatcher.hpp
    include/gpu_ops.hpp
    include/vram_expert_cache.hpp
    include/qwen4_model.hpp
    include/tokenizer.hpp
    include/dflash2_format.hpp
    include/dflash2_drafter.hpp
    include/http_server.hpp
    include/web_ui.hpp
    src/tier_loader.cpp
    src/cpu_pool.cpp
    src/moe_dispatcher.cpp
    src/moe_kernels.cu
    src/gpu_kernels.cu
    src/dflash2_kernels.cu
    src/dflash2_drafter.cpp
    src/vram_expert_cache.cpp
    src/qwen4_model.cpp
    src/tokenizer.cpp
    src/http_server.cpp
)

target_include_directories(qwen4_core
    PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
)

target_compile_definitions(qwen4_core
    PUBLIC
        WIN32_LEAN_AND_MEAN
        NOMINMAX
        _WIN32_WINNT=0x0A00
        _CRT_SECURE_NO_WARNINGS
)

target_compile_options(qwen4_core
    PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:/O2 /arch:AVX2 /Zc:__cplusplus /EHsc /bigobj /W4>
        $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math -Xcompiler=/O2,/arch:AVX2,/Zc:__cplusplus,/EHsc>
)

target_link_libraries(qwen4_core
    PUBLIC
        ggml
        CUDA::cudart
        httplib::httplib
        nlohmann_json::nlohmann_json
        kernel32
        ws2_32
)

add_executable(qwen4_test
    src/main.cpp
)
target_link_libraries(qwen4_test PRIVATE qwen4_core winmm)
