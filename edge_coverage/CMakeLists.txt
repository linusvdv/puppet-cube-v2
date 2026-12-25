cmake_minimum_required(VERSION 3.23.1 FATAL_ERROR)

project(EdgeCoverage)

set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(THREADS_PREFER_PTHREAD_FLAG ON)
find_package(Threads REQUIRED)

# cuda (the walk kernel); default archs cover both the a100 (sm_80) and
# rtx 4070 (sm_89) - override with -DCUDA_ARCH=<list>
find_package(CUDAToolkit REQUIRED)
if(NOT CMAKE_CUDA_COMPILER)
    set(CMAKE_CUDA_COMPILER "${CUDAToolkit_BIN_DIR}/nvcc")
endif()
set(CMAKE_CUDA_SEPARABLE_COMPILATION ON)
enable_language(CUDA)
set(CMAKE_CUDA_USE_RESPONSE_FILE_FOR_INCLUDES OFF)
set(CUDA_ARCH "80;89" CACHE STRING "Cuda architectures")
set(CMAKE_CUDA_ARCHITECTURES ${CUDA_ARCH})
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

# the solver sources this tool reuses; settings.cpp is NOT linked (the tool
# defines Settings::root_path itself and calls Settings::SetRootPath)
set(SOLVER_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../src)

add_executable(edge_cov
    src/main.cpp
    src/prep.cpp
    src/self_test.cpp
    src/walk.cu
    ${SOLVER_DIR}/logger.cpp
    ${SOLVER_DIR}/rotation.cpp
    ${SOLVER_DIR}/corner.cpp
)

target_include_directories(edge_cov PRIVATE
    src
    ${SOLVER_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
)

target_link_libraries(edge_cov PRIVATE Threads::Threads)

target_compile_options(edge_cov PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -g>
    $<$<COMPILE_LANGUAGE:CUDA>:-Wall -Wextra --expt-extended-lambda -diag-suppress 68 -lineinfo>
)

# LTO inlines corner::Rotate into the prep loops (like the main build)
include(CheckIPOSupported)
check_ipo_supported(RESULT ipo_supported OUTPUT ipo_error LANGUAGES CXX)
if(ipo_supported)
    set_property(TARGET edge_cov PROPERTY INTERPROCEDURAL_OPTIMIZATION TRUE)
    message(STATUS "LTO enabled (CXX)")
else()
    message(WARNING "LTO not supported: ${ipo_error}")
endif()
