cmake_minimum_required(VERSION 3.16)
project(bocpd_test_suite C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

message(STATUS "Building BOCPD Library - Test Suite")

#===============================================================================
# Source Directories
#===============================================================================

set(SRC_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../src)
set(INCLUDE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../include)
set(TEST_DIR ${CMAKE_CURRENT_SOURCE_DIR})

#===============================================================================
# Compiler Flags
#===============================================================================

if(MSVC)
    # The Debug configuration turns on run-time checks (/RTC1), which cannot be
    # combined with optimization, so it is left unoptimized
    set(BOCPD_COMPILE_FLAGS /arch:AVX2 /W4 $<$<NOT:$<CONFIG:Debug>>:/O1>)
    set(BOCPD_LINK_FLAGS)
else()
    set(BOCPD_COMPILE_FLAGS -march=native -mavx2 -mfma -O3 -Wall -Wextra -mstackrealign)
    set(BOCPD_LINK_FLAGS -lm)
endif()

#===============================================================================
# MinGW AVX Stack Alignment
#===============================================================================
#
# Win64 GCC cannot realign a stack frame past 16 bytes, but GCC before 16 still
# emits aligned 32-byte moves against locals, e.g. the vectorized initialisation
# of a 32-byte bocpd_prior_t. Those fault whenever RSP happens to be 16 mod 32.
# -mstackrealign does not help on this target. This option makes the assembler
# encode every aligned vector move as its unaligned form, which costs nothing on
# aligned data, and applies to each translation unit it is compiled into.

if(MINGW)
    include(CheckCCompilerFlag)
    check_c_compiler_flag("-Wa,-muse-unaligned-vector-move" BOCPD_HAS_UNALIGNED_VECTOR_MOVE)
    if(BOCPD_HAS_UNALIGNED_VECTOR_MOVE)
        list(APPEND BOCPD_COMPILE_FLAGS -Wa,-muse-unaligned-vector-move)
    else()
        message(WARNING "This assembler lacks -muse-unaligned-vector-move (binutils "
                        "2.38+). AVX builds may crash randomly on misaligned stacks.")
    endif()
endif()

#===============================================================================
# AVX2 Library
#===============================================================================

add_library(bocpd_asm STATIC
    ${SRC_DIR}/bocpd_ultra_opt_asm.c
    ${INCLUDE_DIR}/bocpd_asm.h          # Optional but recommended
)

target_include_directories(bocpd_asm PUBLIC ${INCLUDE_DIR})
target_compile_options(bocpd_asm PRIVATE ${BOCPD_COMPILE_FLAGS})

# The tables are built with log() and lgamma()
if(NOT WIN32)
    target_link_libraries(bocpd_asm PUBLIC m)
endif()

#===============================================================================
# Test Executables
#===============================================================================

# Benchmark
add_executable(bocpd_bench
    ${TEST_DIR}/bocpd_bench.c
)

target_link_libraries(bocpd_bench PRIVATE bocpd_asm)
target_include_directories(bocpd_bench PRIVATE ${INCLUDE_DIR})
target_compile_options(bocpd_bench PRIVATE ${BOCPD_COMPILE_FLAGS})
target_compile_definitions(bocpd_bench PRIVATE STANDALONE)

if(WIN32 AND MINGW)
    target_link_options(bocpd_bench PRIVATE -mconsole)
endif()

if(UNIX OR MINGW)
    target_link_libraries(bocpd_bench PRIVATE m)
endif()

# Fast implementation test (AVX2 version)
add_executable(test_bocpd_fast
    ${TEST_DIR}/test_bocpd_fast.c
)

target_link_libraries(test_bocpd_fast PRIVATE bocpd_asm)
target_include_directories(test_bocpd_fast PRIVATE ${INCLUDE_DIR})
target_compile_options(test_bocpd_fast PRIVATE ${BOCPD_COMPILE_FLAGS})
target_compile_definitions(test_bocpd_fast PRIVATE STANDALONE)

if(WIN32 AND MINGW)
    target_link_options(test_bocpd_fast PRIVATE -mconsole)
endif()

if(UNIX OR MINGW)
    target_link_libraries(test_bocpd_fast PRIVATE m)
endif()

#===============================================================================
# Naive vs Optimized Benchmark
#===============================================================================

add_executable(test_naiveBench
    ${TEST_DIR}/test_naiveBench.c
)

target_link_libraries(test_naiveBench PRIVATE bocpd_asm)
target_include_directories(test_naiveBench PRIVATE ${INCLUDE_DIR})
target_compile_options(test_naiveBench PRIVATE ${BOCPD_COMPILE_FLAGS})
target_compile_definitions(test_naiveBench PRIVATE STANDALONE)

if(WIN32 AND MINGW)
    target_link_options(test_naiveBench PRIVATE -mconsole)
endif()

if(UNIX OR MINGW)
    target_link_libraries(test_naiveBench PRIVATE m)
endif()

# Add to CTest
add_test(NAME NaiveBench COMMAND test_naiveBench)
set_tests_properties(NaiveBench PROPERTIES TIMEOUT 120)

# Custom target to run it
add_custom_target(run_naive_bench
    COMMAND test_naiveBench
    DEPENDS test_naiveBench
    COMMENT "Running Naive vs Optimized benchmark..."
)

#===============================================================================
# Series Driver for the Binance Pipeline
#===============================================================================
#
# binance/pipeline.py prepares a series from market data, pipes it through this
# program and reads the detector's reports back. The test is the program's own
# check on a built-in series, which needs no data and no Python.

add_executable(bocpd_series
    ${TEST_DIR}/binance/bocpd_series.c
)

target_link_libraries(bocpd_series PRIVATE bocpd_asm)
target_include_directories(bocpd_series PRIVATE ${INCLUDE_DIR})
target_compile_options(bocpd_series PRIVATE ${BOCPD_COMPILE_FLAGS})

if(WIN32 AND MINGW)
    target_link_options(bocpd_series PRIVATE -mconsole)
endif()

if(UNIX OR MINGW)
    target_link_libraries(bocpd_series PRIVATE m)
endif()

#===============================================================================
# CTest Integration
#===============================================================================

enable_testing()

add_test(NAME Benchmark COMMAND bocpd_bench)
add_test(NAME FastAVX2 COMMAND test_bocpd_fast)
add_test(NAME SeriesDriver COMMAND bocpd_series --self-test)

set_tests_properties(Benchmark PROPERTIES TIMEOUT 120)
set_tests_properties(FastAVX2 PROPERTIES TIMEOUT 60)
set_tests_properties(SeriesDriver PROPERTIES TIMEOUT 60)

#===============================================================================
# Custom Targets
#===============================================================================

# Run all tests
add_custom_target(run_tests
    COMMAND ${CMAKE_CTEST_COMMAND} --output-on-failure
    DEPENDS bocpd_bench test_bocpd_fast
    COMMENT "Running all BOCPD tests..."
)

# Run benchmark only
add_custom_target(run_bench
    COMMAND bocpd_bench
    DEPENDS bocpd_bench
    COMMENT "Running BOCPD benchmark..."
)

# Run AVX2 tests
add_custom_target(run_fast
    COMMAND test_bocpd_fast
    DEPENDS test_bocpd_fast
    COMMENT "Running AVX2 tests..."
)

#===============================================================================
# Address Sanitizer Option
#===============================================================================

option(ENABLE_ASAN "Enable AddressSanitizer" OFF)

if(ENABLE_ASAN)
    if(NOT MSVC)
        set(ASAN_FLAGS -fsanitize=address -fno-omit-frame-pointer -g)
        
        target_compile_options(test_bocpd_fast PRIVATE ${ASAN_FLAGS})
        target_link_options(test_bocpd_fast PRIVATE ${ASAN_FLAGS})
        
        message(STATUS "AddressSanitizer ENABLED")
    else()
        target_compile_options(test_bocpd_fast PRIVATE /fsanitize=address)
        message(STATUS "AddressSanitizer ENABLED (MSVC)")
    endif()
endif()


#===============================================================================
# OpenMP parallelization
#===============================================================================

option(BOCPD_USE_OPENMP "Enable OpenMP parallelization" ON)

if(BOCPD_USE_OPENMP)
    find_package(OpenMP)
    if(OpenMP_C_FOUND)
        target_link_libraries(bocpd_asm PUBLIC OpenMP::OpenMP_C)
        target_compile_definitions(bocpd_asm PUBLIC BOCPD_OPENMP_ENABLED)
    endif()
endif()

#===============================================================================
# Build Summary
#===============================================================================

message(STATUS "")
message(STATUS "╔════════════════════════════════════════════════════════════╗")
message(STATUS "║              BOCPD Test Suite Configuration                ║")
message(STATUS "╚════════════════════════════════════════════════════════════╝")
message(STATUS "")
message(STATUS "Directories:")
message(STATUS "  Sources:         ${SRC_DIR}")
message(STATUS "  Headers:         ${INCLUDE_DIR}")
message(STATUS "  Tests:           ${TEST_DIR}")
message(STATUS "")
message(STATUS "Build configuration:")
message(STATUS "  Build type:       ${CMAKE_BUILD_TYPE}")
message(STATUS "  AddressSanitizer: ${ENABLE_ASAN}")
message(STATUS "")
message(STATUS "Libraries:")
message(STATUS "  bocpd_asm        - AVX2 intrinsics")
message(STATUS "")
message(STATUS "Test targets:")
message(STATUS "  bocpd_bench      - Benchmark")
message(STATUS "  test_bocpd_fast  - AVX2 tests")
message(STATUS "  bocpd_series     - Series driver for binance/pipeline.py")
message(STATUS "")
message(STATUS "Custom targets (make <target>):")
message(STATUS "  run_tests        - Run all tests via CTest")
message(STATUS "  run_bench        - Run benchmark only")
message(STATUS "  run_fast         - Run AVX2 tests only")
message(STATUS "")