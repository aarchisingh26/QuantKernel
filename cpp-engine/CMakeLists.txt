cmake_minimum_required(VERSION 3.24)

project(QuantKernelEngine VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(QK_BUILD_TESTS "Build GoogleTest suite" ON)
option(QK_BUILD_TOOLS "Build command-line validation tools" ON)
option(QK_BUILD_BENCHMARKS "Build Google Benchmark harness" ON)
set(QK_SANITIZERS "" CACHE STRING "Comma-separated sanitizers, for example address,undefined")
option(QK_WARNINGS_AS_ERRORS "Treat compiler warnings as errors" ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

add_library(qk_warnings INTERFACE)
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    target_compile_options(qk_warnings INTERFACE
        -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wsign-conversion
        -Wold-style-cast -Wnon-virtual-dtor -Woverloaded-virtual -Wdouble-promotion)
    if(QK_WARNINGS_AS_ERRORS)
        target_compile_options(qk_warnings INTERFACE -Werror)
    endif()
endif()

add_library(qk_sanitizers INTERFACE)
if(QK_SANITIZERS)
    target_compile_options(qk_sanitizers INTERFACE -fsanitize=${QK_SANITIZERS} -fno-omit-frame-pointer -fno-sanitize-recover=all)
    target_link_options(qk_sanitizers INTERFACE -fsanitize=${QK_SANITIZERS})
endif()

add_library(quantkernel_core
    src/core/validation.cpp
    src/models/generalized_black.cpp
    src/models/black_scholes.cpp
    src/models/garman_kohlhagen.cpp
    src/models/black76.cpp
    src/models/fx_forward.cpp
    src/engine/pricing_engine.cpp
    src/greeks/finite_difference.cpp
    src/instruments/valuation.cpp
    src/volatility/implied_volatility.cpp
    src/math/inverse_normal.cpp
    src/montecarlo/monte_carlo.cpp
)
add_library(quantkernel::core ALIAS quantkernel_core)
target_include_directories(quantkernel_core PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>)
target_compile_features(quantkernel_core PUBLIC cxx_std_20)
target_link_libraries(quantkernel_core PRIVATE qk_warnings PUBLIC qk_sanitizers)
set_target_properties(quantkernel_core PROPERTIES POSITION_INDEPENDENT_CODE ON)

if(QK_BUILD_TOOLS)
    add_executable(qk_greeks_bump_study tools/greeks_bump_study.cpp)
    target_link_libraries(qk_greeks_bump_study PRIVATE quantkernel::core qk_warnings)

    add_executable(qk_price tools/price_cli.cpp)
    target_link_libraries(qk_price PRIVATE quantkernel::core qk_warnings)
endif()

include(FetchContent)

if(QK_BUILD_BENCHMARKS)
    FetchContent_Declare(
        googlebenchmark
        URL https://github.com/google/benchmark/archive/refs/tags/v1.9.1.tar.gz
        URL_HASH SHA256=32131c08ee31eeff2c8968d7e874f3cb648034377dfc32a4c377fa8796d84981
        DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    )
    set(BENCHMARK_ENABLE_TESTING OFF CACHE BOOL "" FORCE)
    set(BENCHMARK_ENABLE_INSTALL OFF CACHE BOOL "" FORCE)
    set(BENCHMARK_ENABLE_WERROR OFF CACHE BOOL "" FORCE)
    FetchContent_MakeAvailable(googlebenchmark)

    add_executable(quantkernel_benchmarks benchmarks/bench_normal.cpp benchmarks/bench_pricing.cpp)
    target_link_libraries(quantkernel_benchmarks PRIVATE quantkernel::core qk_warnings benchmark::benchmark_main)
endif()

if(QK_BUILD_TESTS)
    FetchContent_Declare(
        googletest
        URL https://github.com/google/googletest/archive/refs/tags/v1.15.2.tar.gz
        URL_HASH SHA256=7b42b4d6ed48810c5362c265a17faebe90dc2373c885e5216439d37927f02926
        DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    )
    set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
    set(BUILD_GMOCK OFF CACHE BOOL "" FORCE)
    FetchContent_MakeAvailable(googletest)

    enable_testing()
    add_executable(quantkernel_tests
        tests/test_normal.cpp
        tests/test_black_scholes.cpp
        tests/test_garman_kohlhagen.cpp
        tests/test_black76.cpp
        tests/test_engine.cpp
        tests/test_finite_difference.cpp
        tests/test_quantlib_reference.cpp
        tests/test_high_precision_reference.cpp
        tests/test_boundaries.cpp
        tests/test_instruments.cpp
        tests/test_implied_volatility.cpp
        tests/test_random.cpp
        tests/test_monte_carlo.cpp
    )
    target_link_libraries(quantkernel_tests PRIVATE quantkernel::core qk_warnings GTest::gtest_main)
    target_compile_definitions(quantkernel_tests PRIVATE
        QK_TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/data")

    include(GoogleTest)
    gtest_discover_tests(quantkernel_tests)
endif()
