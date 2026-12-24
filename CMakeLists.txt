cmake_minimum_required(VERSION 3.24)

if(POLICY CMP0141)
  cmake_policy(SET CMP0141 NEW)
  if(NOT DEFINED CMAKE_MSVC_DEBUG_INFORMATION_FORMAT)
    set(CMAKE_MSVC_DEBUG_INFORMATION_FORMAT "Embedded" CACHE STRING "MSVC debug info format")
  endif()
endif()

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES "75;89" CACHE STRING "Target CUDA SM architectures")
endif()

project(baryte VERSION 0.1.0 LANGUAGES CXX CUDA)

if(NOT CMAKE_CONFIGURATION_TYPES AND NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_EXTENSIONS OFF)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

option(BARYTE_BUILD_TESTS "Build C++/CUDA unit tests" ON)
option(BARYTE_BUILD_TOOLS "Build CLI tools" ON)
option(BARYTE_BUILD_PYTHON_OPS "Build PyTorch torch.library bindings" ON)
option(BARYTE_BUILD_BENCHMARKS "Build microbenchmark harness and benchmarks" ON)
option(BARYTE_CUDA_LINEINFO "Embed CUDA lineinfo for Nsight profiling" ON)

find_package(CUDAToolkit REQUIRED)

add_library(baryte_core STATIC
  csrc/core/logging.cpp
  csrc/core/device_info.cpp
)

target_include_directories(baryte_core
  PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc
)

target_link_libraries(baryte_core
  PUBLIC
    CUDA::cudart
)

if(WIN32)
  target_compile_definitions(baryte_core
    PUBLIC
      NOMINMAX
      WIN32_LEAN_AND_MEAN
  )
endif()

target_compile_options(baryte_core
  PUBLIC
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:MSVC>>:/W4;/permissive-;/Zc:__cplusplus;/utf-8;/EHsc>
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<OR:$<CXX_COMPILER_ID:GNU>,$<CXX_COMPILER_ID:Clang>>>:-Wall;-Wextra;-Wpedantic>
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
    $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<BOOL:${BARYTE_CUDA_LINEINFO}>>:-lineinfo>
    $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CXX_COMPILER_ID:MSVC>>:-Xcompiler=/Zc:__cplusplus;-Xcompiler=/utf-8;-Xcompiler=/EHsc>
)

add_library(baryte_runtime_loader STATIC
  csrc/runtime/loader/json_lite.cpp
  csrc/runtime/loader/mmap_file.cpp
  csrc/runtime/loader/safetensors.cpp
  csrc/runtime/loader/model_config.cpp
  csrc/runtime/loader/w4a16_loader.cpp
)

target_include_directories(baryte_runtime_loader
  PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc
)

target_link_libraries(baryte_runtime_loader
  PUBLIC
    baryte_core
)

if(BARYTE_BUILD_TOOLS)
  add_executable(baryte_device_info
    csrc/tools/device_info_main.cpp
  )
  target_link_libraries(baryte_device_info
    PRIVATE
      baryte_core
  )
endif()

add_library(baryte_kernels STATIC
  csrc/kernels/attention/paged_attention.cu
  csrc/kernels/attention/quantized_scatter.cu
  csrc/kernels/attention/ref_attention.cu
  csrc/kernels/moe/ref_moe.cu
  csrc/kernels/moe/router_topk.cu
  csrc/kernels/moe/align_plan.cu
  csrc/kernels/moe/gate_up_swiglu.cu
  csrc/kernels/moe/down_scatter.cu
  csrc/kernels/moe/moe_forward.cu
  csrc/kernels/elementwise/vector_add.cu
  csrc/kernels/elementwise/fused_norm.cu
  csrc/kernels/elementwise/rmsnorm.cu
  csrc/kernels/elementwise/qk_norm.cu
  csrc/kernels/elementwise/rope.cu
  csrc/kernels/elementwise/swiglu.cu
  csrc/kernels/elementwise/embedding.cu
  csrc/kernels/linear/cublas_gemm.cu
  csrc/kernels/linear/output_projection.cu
  csrc/kernels/sampling/select_token.cu
  csrc/kernels/w4a16/w4a16_ref.cu
  csrc/kernels/w4a16/w4a16_gemv.cu
  csrc/kernels/w4a16/w4a16_gemm.cu
)

target_include_directories(baryte_kernels
  PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc
)

target_link_libraries(baryte_kernels
  PUBLIC
    baryte_core
    CUDA::cublas
)

add_library(baryte_runtime_kv_cache STATIC
  csrc/runtime/kv_cache/contiguous_kv_cache.cpp
  csrc/runtime/kv_cache/paged_kv_cache_manager.cpp
  csrc/runtime/kv_cache/paged_kv_pool.cu
)

target_include_directories(baryte_runtime_kv_cache
  PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc
)

target_link_libraries(baryte_runtime_kv_cache
  PUBLIC
    baryte_kernels
    baryte_runtime_loader
)

add_library(baryte_runtime_model STATIC
  csrc/runtime/model/sampler.cpp
  csrc/runtime/model/step_runner.cpp
  csrc/runtime/model/telemetry.cu
  csrc/runtime/model/transformer_layer.cu
  csrc/runtime/model/transformer_model.cu
)

target_include_directories(baryte_runtime_model
  PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc
)

target_link_libraries(baryte_runtime_model
  PUBLIC
    baryte_kernels
    baryte_runtime_kv_cache
    baryte_runtime_loader
)

add_library(baryte_runtime_scheduler STATIC
  csrc/runtime/scheduler/scheduler.cpp
  csrc/runtime/scheduler/serving_engine.cpp
)

target_include_directories(baryte_runtime_scheduler
  PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc
)

target_link_libraries(baryte_runtime_scheduler
  PUBLIC
    baryte_runtime_model
)

if(BARYTE_BUILD_TOOLS)
  add_executable(baryte_verify_layers
    csrc/tools/verify_layers_main.cpp
  )
  target_link_libraries(baryte_verify_layers
    PRIVATE
      baryte_runtime_model
  )

  add_executable(baryte_generate
    csrc/tools/generate_main.cpp
  )
  target_link_libraries(baryte_generate
    PRIVATE
      baryte_runtime_model
  )

  add_executable(baryte_verify_paged csrc/tools/verify_paged_main.cu)
  target_link_libraries(baryte_verify_paged PRIVATE baryte_runtime_scheduler)
endif()

if(BARYTE_BUILD_PYTHON_OPS)
  find_package(Python3 COMPONENTS Interpreter REQUIRED)
  execute_process(
    COMMAND "${Python3_EXECUTABLE}" -c "import torch, torch.utils.cpp_extension as e; print('|'.join(e.include_paths())); print(e.library_paths()[0]); print(int(torch._C._GLIBCXX_USE_CXX11_ABI))"
    RESULT_VARIABLE _baryte_torch_probe_rc
    OUTPUT_VARIABLE _baryte_torch_probe_out
    ERROR_VARIABLE _baryte_torch_probe_err
  )
  if(NOT _baryte_torch_probe_rc EQUAL 0)
    message(FATAL_ERROR "Failed to query PyTorch paths via ${Python3_EXECUTABLE}: ${_baryte_torch_probe_err}")
  endif()

  string(STRIP "${_baryte_torch_probe_out}" _baryte_torch_probe_out)
  string(REPLACE "\r\n" "\n" _baryte_torch_probe_out "${_baryte_torch_probe_out}")
  string(REPLACE "\\" "/" _baryte_torch_probe_out "${_baryte_torch_probe_out}")
  string(REPLACE "\n" ";" _baryte_torch_lines "${_baryte_torch_probe_out}")

  list(GET _baryte_torch_lines 0 _baryte_torch_inc_raw)
  list(GET _baryte_torch_lines 1 BARYTE_TORCH_LIB_DIR)
  list(GET _baryte_torch_lines 2 BARYTE_TORCH_CXX11_ABI)
  string(REPLACE "|" ";" BARYTE_TORCH_INCLUDE_DIRS "${_baryte_torch_inc_raw}")

  if(NOT WIN32)
    target_compile_definitions(baryte_core
      PUBLIC
        _GLIBCXX_USE_CXX11_ABI=${BARYTE_TORCH_CXX11_ABI}
    )
    # Propagate PyTorch's C++11 ABI setting to FetchContent subprojects (e.g. GTest) on Linux.
    add_compile_definitions(_GLIBCXX_USE_CXX11_ABI=${BARYTE_TORCH_CXX11_ABI})
  endif()

  foreach(_torch_lib_name IN ITEMS torch torch_cpu torch_cuda c10 c10_cuda)
    string(TOUPPER "${_torch_lib_name}" _torch_lib_upper)
    find_library(BARYTE_LIB_${_torch_lib_upper}
      NAMES ${_torch_lib_name}
      PATHS "${BARYTE_TORCH_LIB_DIR}"
      NO_DEFAULT_PATH
      REQUIRED
    )
  endforeach()

  add_library(baryte_ops_ext SHARED
    python/baryte_ops/csrc/ops.cpp
    python/baryte_ops/csrc/output_projection.cpp
    python/baryte_ops/csrc/quantized_kv.cpp
    python/baryte_ops/csrc/select_token.cpp
  )
  set_target_properties(baryte_ops_ext PROPERTIES
    OUTPUT_NAME "_baryte_ops"
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/python/baryte_ops"
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/python/baryte_ops"
    ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/python/baryte_ops"
  )
  if(NOT WIN32)
    set_target_properties(baryte_ops_ext PROPERTIES
      BUILD_RPATH "${BARYTE_TORCH_LIB_DIR}"
      INSTALL_RPATH "${BARYTE_TORCH_LIB_DIR}"
    )
  endif()
  target_include_directories(baryte_ops_ext
    SYSTEM PRIVATE
      ${BARYTE_TORCH_INCLUDE_DIRS}
  )
  target_link_libraries(baryte_ops_ext
    PRIVATE
      baryte_kernels
      CUDA::cudart
      ${BARYTE_LIB_TORCH}
      ${BARYTE_LIB_TORCH_CPU}
      ${BARYTE_LIB_TORCH_CUDA}
      ${BARYTE_LIB_C10}
      ${BARYTE_LIB_C10_CUDA}
  )
  target_compile_options(baryte_ops_ext
    PRIVATE
      $<$<CXX_COMPILER_ID:MSVC>:/wd4251;/wd4275;/wd4267;/wd4244;/wd4702>
  )
endif()

if(BARYTE_BUILD_BENCHMARKS)
  add_library(baryte_bench_core STATIC
    benchmarks/micro/bench_harness.cu
  )
  target_include_directories(baryte_bench_core
    PUBLIC
      ${CMAKE_CURRENT_SOURCE_DIR}/benchmarks
  )
  target_link_libraries(baryte_bench_core
    PUBLIC
      baryte_core
  )

  add_executable(baryte_bench_copy
    benchmarks/micro/bench_copy.cu
  )
  target_link_libraries(baryte_bench_copy
    PRIVATE
      baryte_bench_core
  )

  add_executable(baryte_bench_rope
    benchmarks/micro/bench_rope.cu
  )
  target_link_libraries(baryte_bench_rope
    PRIVATE
      baryte_bench_core
      baryte_kernels
  )

  add_executable(baryte_bench_fused_norm benchmarks/micro/bench_fused_norm.cu)
  target_link_libraries(baryte_bench_fused_norm PRIVATE baryte_bench_core baryte_runtime_kv_cache)

  add_executable(baryte_bench_quantized_kv benchmarks/micro/bench_quantized_kv.cu)
  target_link_libraries(baryte_bench_quantized_kv PRIVATE baryte_bench_core baryte_kernels)

  add_executable(baryte_bench_output_projection benchmarks/micro/bench_output_projection.cu)
  target_link_libraries(baryte_bench_output_projection PRIVATE baryte_bench_core baryte_kernels)

  add_executable(baryte_bench_paged_attention benchmarks/micro/bench_paged_attention.cu)
  target_link_libraries(baryte_bench_paged_attention PRIVATE baryte_bench_core baryte_kernels)

  add_executable(baryte_bench_paged_forward benchmarks/micro/bench_paged_forward.cu)
  target_link_libraries(baryte_bench_paged_forward PRIVATE baryte_bench_core baryte_runtime_model)

  add_executable(baryte_bench_chunked_prefill benchmarks/serving/bench_chunked_prefill.cu)
  target_link_libraries(baryte_bench_chunked_prefill PRIVATE baryte_bench_core baryte_runtime_scheduler)

  add_executable(baryte_bench_decode_steps benchmarks/serving/bench_decode_steps.cu)
  target_link_libraries(baryte_bench_decode_steps PRIVATE baryte_bench_core baryte_runtime_scheduler)

  add_executable(baryte_bench_moe_router benchmarks/micro/bench_moe_router.cu)
  target_link_libraries(baryte_bench_moe_router PRIVATE baryte_bench_core baryte_kernels)

  add_executable(baryte_bench_moe_align_plan benchmarks/micro/bench_moe_align_plan.cu)
  target_link_libraries(baryte_bench_moe_align_plan PRIVATE baryte_bench_core baryte_kernels)

  add_executable(baryte_bench_moe_gate_up benchmarks/micro/bench_moe_gate_up.cu)
  target_link_libraries(baryte_bench_moe_gate_up PRIVATE baryte_bench_core baryte_kernels)

  add_executable(baryte_bench_moe_down_scatter benchmarks/micro/bench_moe_down_scatter.cu)
  target_link_libraries(baryte_bench_moe_down_scatter PRIVATE baryte_bench_core baryte_kernels)

  add_executable(baryte_bench_moe_crossover benchmarks/micro/bench_moe_crossover.cu)
  target_link_libraries(baryte_bench_moe_crossover PRIVATE baryte_bench_core baryte_kernels baryte_runtime_loader)

  add_executable(baryte_bench_w4a16_gemv
    benchmarks/micro/bench_w4a16_gemv.cu
  )
  target_link_libraries(baryte_bench_w4a16_gemv
    PRIVATE
      baryte_bench_core
      baryte_kernels
  )

  add_executable(baryte_bench_w4a16_gemm
    benchmarks/micro/bench_w4a16_gemm.cu
  )
  target_link_libraries(baryte_bench_w4a16_gemm
    PRIVATE
      baryte_bench_core
      baryte_kernels
  )
endif()

if(BARYTE_BUILD_TESTS)
  enable_testing()
  include(FetchContent)
  set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
  set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)

  FetchContent_Declare(
    googletest
    URL https://github.com/google/googletest/archive/refs/tags/v1.15.2.tar.gz
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    FIND_PACKAGE_ARGS NAMES GTest
  )
  FetchContent_MakeAvailable(googletest)
  include(GoogleTest)

  add_executable(baryte_core_tests
    tests/cpp/core_test.cu
  )
  target_link_libraries(baryte_core_tests
    PRIVATE
      baryte_core
      GTest::gtest_main
  )
  gtest_discover_tests(baryte_core_tests)

  add_executable(baryte_dense_kernels_tests
    tests/cpp/dense_kernels_test.cu
  )
  target_link_libraries(baryte_dense_kernels_tests
    PRIVATE
      baryte_kernels
      GTest::gtest_main
  )
  gtest_discover_tests(baryte_dense_kernels_tests)

  add_executable(baryte_output_projection_tests tests/cpp/output_projection_test.cu)
  target_link_libraries(baryte_output_projection_tests PRIVATE baryte_kernels GTest::gtest_main)
  gtest_discover_tests(baryte_output_projection_tests)

  add_executable(baryte_loader_tests
    tests/cpp/loader_test.cpp
  )
  target_link_libraries(baryte_loader_tests
    PRIVATE
      baryte_runtime_loader
      GTest::gtest_main
  )
  gtest_discover_tests(baryte_loader_tests)

  add_executable(baryte_w4a16_tests
    tests/cpp/w4a16_test.cu
  )
  target_link_libraries(baryte_w4a16_tests
    PRIVATE
      baryte_kernels
      baryte_runtime_loader
      GTest::gtest_main
  )
  gtest_discover_tests(baryte_w4a16_tests)

  add_executable(baryte_attention_tests
    tests/cpp/attention_test.cu
  )
  target_link_libraries(baryte_attention_tests
    PRIVATE
      baryte_runtime_kv_cache
      GTest::gtest_main
  )
  gtest_discover_tests(baryte_attention_tests)

  add_executable(baryte_quantized_kv_tests tests/cpp/quantized_kv_test.cu)
  target_link_libraries(baryte_quantized_kv_tests PRIVATE baryte_kernels GTest::gtest_main)
  gtest_discover_tests(baryte_quantized_kv_tests)

  add_executable(baryte_paged_attention_tests tests/cpp/paged_attention_test.cu)
  target_link_libraries(baryte_paged_attention_tests PRIVATE baryte_runtime_kv_cache GTest::gtest_main)
  gtest_discover_tests(baryte_paged_attention_tests)

  add_executable(baryte_paged_kv_cache_tests tests/cpp/paged_kv_cache_test.cpp)
  target_link_libraries(baryte_paged_kv_cache_tests PRIVATE baryte_runtime_kv_cache GTest::gtest_main)
  gtest_discover_tests(baryte_paged_kv_cache_tests)

  add_executable(baryte_fused_norm_tests tests/cpp/fused_norm_test.cu)
  target_link_libraries(baryte_fused_norm_tests PRIVATE baryte_runtime_kv_cache GTest::gtest_main)
  gtest_discover_tests(baryte_fused_norm_tests)

  add_executable(baryte_moe_kernels_tests
    tests/cpp/moe_kernels_test.cu
    tests/cpp/moe_gate_up_test.cu
    tests/cpp/moe_down_scatter_test.cu
    tests/cpp/moe_forward_test.cu
  )
  target_link_libraries(baryte_moe_kernels_tests
    PRIVATE
      baryte_kernels
      GTest::gtest_main
  )
  gtest_discover_tests(baryte_moe_kernels_tests)

  add_executable(baryte_transformer_layer_tests
    tests/cpp/transformer_layer_test.cu
  )
  target_link_libraries(baryte_transformer_layer_tests
    PRIVATE
      baryte_runtime_model
      GTest::gtest_main
  )
  gtest_discover_tests(baryte_transformer_layer_tests)

  add_executable(baryte_transformer_model_tests
    tests/cpp/transformer_model_test.cu
  )
  target_link_libraries(baryte_transformer_model_tests
    PRIVATE
      baryte_runtime_model
      GTest::gtest_main
  )
  gtest_discover_tests(baryte_transformer_model_tests)

  add_executable(baryte_select_token_tests tests/cpp/select_token_test.cu)
  target_link_libraries(baryte_select_token_tests PRIVATE baryte_runtime_model GTest::gtest_main)
  gtest_discover_tests(baryte_select_token_tests)

  add_executable(baryte_paged_forward_tests tests/cpp/paged_forward_test.cu)
  target_link_libraries(baryte_paged_forward_tests PRIVATE baryte_runtime_model GTest::gtest_main)
  gtest_discover_tests(baryte_paged_forward_tests)

  add_executable(baryte_step_runner_tests tests/cpp/step_runner_test.cu)
  target_link_libraries(baryte_step_runner_tests PRIVATE baryte_runtime_model GTest::gtest_main)
  gtest_discover_tests(baryte_step_runner_tests)

  add_executable(baryte_scheduler_tests tests/cpp/scheduler_test.cu)
  target_link_libraries(baryte_scheduler_tests PRIVATE baryte_runtime_scheduler GTest::gtest_main)
  gtest_discover_tests(baryte_scheduler_tests)

  if(BARYTE_BUILD_BENCHMARKS)
    add_executable(baryte_bench_tests
      tests/cpp/bench_harness_test.cu
    )
    target_link_libraries(baryte_bench_tests
      PRIVATE
        baryte_bench_core
        GTest::gtest_main
    )
    gtest_discover_tests(baryte_bench_tests)
  endif()
endif()
