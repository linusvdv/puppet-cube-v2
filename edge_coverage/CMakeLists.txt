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

# the solver sources this tool reuses - since the --solve_tail feature
# edge_cov links the FULL solver (the exact searcher) and is the single
# end-to-end executable: walk -> sync -> derive + solve the tail
set(SOLVER_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../src)

add_executable(edge_cov
    src/main.cpp
    src/prep.cpp
    src/self_test.cpp
    src/solve_tail.cpp
    src/walk.cu
    ${SOLVER_DIR}/logger.cpp
    ${SOLVER_DIR}/settings.cpp
    ${SOLVER_DIR}/tablebase.cpp
    ${SOLVER_DIR}/random_position.cpp
    ${SOLVER_DIR}/thread_pool.cpp
    ${SOLVER_DIR}/search.cpp
    ${SOLVER_DIR}/leaf_search.cpp
    ${SOLVER_DIR}/info.cpp
    ${SOLVER_DIR}/duplicate_rotations.cpp
    ${SOLVER_DIR}/transposition_table.cpp
    ${SOLVER_DIR}/rotation.cpp
    ${SOLVER_DIR}/corner.cpp
    ${SOLVER_DIR}/joint.cpp
    ${SOLVER_DIR}/position_input.cpp
)

target_compile_definitions(edge_cov PRIVATE USE_CUDA)

target_sources(edge_cov PRIVATE
    ${SOLVER_DIR}/corner.cu
    ${SOLVER_DIR}/info.cu
    ${SOLVER_DIR}/joint.cu
    ${SOLVER_DIR}/leaf_search.cu
    ${SOLVER_DIR}/tablebase.cu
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

# LTO inlines corner::Rotate into the prep loops and the search hot paths
# (like the main build; CXX+CUDA now that edge_cov carries the solver)
include(CheckIPOSupported)
check_ipo_supported(RESULT ipo_supported OUTPUT ipo_error LANGUAGES CXX CUDA)
if(ipo_supported)
    set_property(TARGET edge_cov PROPERTY INTERPROCEDURAL_OPTIMIZATION TRUE)
    message(STATUS "LTO enabled for edge_cov (CXX+CUDA)")
else()
    message(WARNING "LTO not supported: ${ipo_error}")
endif()

# ===========================================
# edge_search: optimal solves of the unhit bitmap positions (links the
# full solver: the same search the cli binary runs)
# ===========================================

# parallel_hashmap: search.hpp includes <parallel_hashmap/phmap.h> (nothing
# in the core actually uses it) - reuse an already fetched copy from the
# repo's build dirs when present, else fetch like the main build
set(PHMAP_DIR "" CACHE PATH "parallel-hashmap source dir (empty = auto)")
if(PHMAP_DIR STREQUAL "")
    foreach(cand IN ITEMS
            ${CMAKE_CURRENT_SOURCE_DIR}/../build/_deps/parallel-hashmap-src
            ${CMAKE_CURRENT_SOURCE_DIR}/../build_cont/_deps/parallel-hashmap-src)
        if(EXISTS ${cand})
            set(PHMAP_DIR ${cand})
            break()
        endif()
    endforeach()
endif()
if(PHMAP_DIR STREQUAL "")
    include(FetchContent)
    FetchContent_Declare(parallel-hashmap
        GIT_REPOSITORY https://github.com/greg7mdp/parallel-hashmap.git
        GIT_TAG v1.3.12)
    FetchContent_MakeAvailable(parallel-hashmap)
    set(PHMAP_DIR ${parallel-hashmap_SOURCE_DIR})
endif()

set(SOLVER_CORE_SOURCES
    ${SOLVER_DIR}/logger.cpp
    ${SOLVER_DIR}/settings.cpp
    ${SOLVER_DIR}/tablebase.cpp
    ${SOLVER_DIR}/random_position.cpp
    ${SOLVER_DIR}/thread_pool.cpp
    ${SOLVER_DIR}/search.cpp
    ${SOLVER_DIR}/leaf_search.cpp
    ${SOLVER_DIR}/info.cpp
    ${SOLVER_DIR}/duplicate_rotations.cpp
    ${SOLVER_DIR}/transposition_table.cpp
    ${SOLVER_DIR}/rotation.cpp
    ${SOLVER_DIR}/corner.cpp
    ${SOLVER_DIR}/joint.cpp
    ${SOLVER_DIR}/position_input.cpp
    src/prep.cpp
)

add_executable(edge_search
    src/search_unhit.cpp
    ${SOLVER_CORE_SOURCES}
)

target_compile_definitions(edge_search PRIVATE USE_CUDA)

target_sources(edge_search PRIVATE
    ${SOLVER_DIR}/corner.cu
    ${SOLVER_DIR}/info.cu
    ${SOLVER_DIR}/joint.cu
    ${SOLVER_DIR}/leaf_search.cu
    ${SOLVER_DIR}/tablebase.cu
)

target_include_directories(edge_search PRIVATE
    src
    ${SOLVER_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${PHMAP_DIR}
)

# edge_cov links the full solver since --solve_tail - it needs the phmap
# include as well (the target is defined above, before PHMAP_DIR resolves)
target_include_directories(edge_cov PRIVATE ${PHMAP_DIR})

target_link_libraries(edge_search PRIVATE Threads::Threads)

target_compile_options(edge_search PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -g>
    $<$<COMPILE_LANGUAGE:CUDA>:-Wall -Wextra --expt-extended-lambda -diag-suppress 68 -lineinfo>
)

# the search wants lto (host + device, like the main build)
check_ipo_supported(RESULT ipo_supported_search OUTPUT ipo_error_search LANGUAGES CXX CUDA)
if(ipo_supported_search)
    set_property(TARGET edge_search PROPERTY INTERPROCEDURAL_OPTIMIZATION TRUE)
    message(STATUS "LTO enabled for edge_search (CXX+CUDA)")
else()
    message(WARNING "LTO not supported for edge_search: ${ipo_error_search}")
endif()

# ===========================================
# depth_dist: optimal depth of uniformly sampled positions per corner
# heuristic value (the god's number shape study) - links the full solver
# ===========================================

add_executable(depth_dist
    src/depth_dist.cpp
    ${SOLVER_CORE_SOURCES}
)

target_compile_definitions(depth_dist PRIVATE USE_CUDA)

target_sources(depth_dist PRIVATE
    ${SOLVER_DIR}/corner.cu
    ${SOLVER_DIR}/info.cu
    ${SOLVER_DIR}/joint.cu
    ${SOLVER_DIR}/leaf_search.cu
    ${SOLVER_DIR}/tablebase.cu
)

target_include_directories(depth_dist PRIVATE
    src
    ${SOLVER_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${PHMAP_DIR}
)

target_link_libraries(depth_dist PRIVATE Threads::Threads)

target_compile_options(depth_dist PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -g>
    $<$<COMPILE_LANGUAGE:CUDA>:-Wall -Wextra --expt-extended-lambda -diag-suppress 68 -lineinfo>
)

check_ipo_supported(RESULT ipo_supported_dd OUTPUT ipo_error_dd LANGUAGES CXX CUDA)
if(ipo_supported_dd)
    set_property(TARGET depth_dist PROPERTY INTERPROCEDURAL_OPTIMIZATION TRUE)
    message(STATUS "LTO enabled for depth_dist (CXX+CUDA)")
else()
    message(WARNING "LTO not supported for depth_dist: ${ipo_error_dd}")
endif()
