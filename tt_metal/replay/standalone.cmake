# SPDX-FileCopyrightText: © 2026 TheHPXProject
#
# SPDX-License-Identifier: Apache-2.0

# tt_metal_replay on its own, with tt_metal/replay as the top-level source directory: for a host that has none of
# tt-metal's runtime, such as the X280 cores of a Blackhole card. Brings in what the library's sources need, at the
# versions tt-metal uses (third_party/CMakeLists.txt): fmt, nlohmann_json (json_fwd.hpp only), spdlog with tt-logger,
# and flatbuffers, plus the headers of tt_stl (here), hostdevcommon and UMD (the submodule tt_metal/third_party/umd) from this
# repository. Nothing of tt-metal's runtime, UMD's library or hwloc is built or linked.
#
# Cross-compiling, for example for the card:
#   cmake -S tt_metal/replay -B build-replay-riscv64 -G Ninja \
#       -DCMAKE_TOOLCHAIN_FILE=cmake/riscv64-linux-gcc-toolchain.cmake -DCMAKE_CXX_COMPILER=riscv64-linux-gnu-g++ \
#       -DCMAKE_SYSROOT=<sysroot> -DTT_METAL_REPLAY_FLATC=<flatc 24.3.25 built for the build host>
# flatc generates the headers of the schemas, so it has to run on the build host; without TT_METAL_REPLAY_FLATC it is
# built from flatbuffers' sources, which works only when not cross-compiling.

set(TT_METAL_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../..")
cmake_path(NORMAL_PATH TT_METAL_ROOT)
if(NOT EXISTS "${TT_METAL_ROOT}/tt_metal/third_party/umd/tt-umd/api/tt-umd/types/arch.hpp")
    message(FATAL_ERROR "Missing the UMD submodule.  Run: git submodule update --init tt_metal/third_party/umd")
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# As tt-metal compiles: its dispatch code uses AVX2 on x86-64 (memcpy.hpp)
set(TT_X86_MARCH "x86-64-v3" CACHE STRING "x86_64 architecture passed to -march")
add_compile_options(
    "$<$<STREQUAL:${CMAKE_SYSTEM_PROCESSOR},x86_64>:-march=${TT_X86_MARCH}>"
    -Wall
)

get_property(isMultiConfig GLOBAL PROPERTY GENERATOR_IS_MULTI_CONFIG)
if(NOT isMultiConfig AND NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE RelWithDebInfo CACHE STRING "Build type")
endif()

# The same source cache as a build of all of tt-metal, at the root of the repository
if(NOT DEFINED CPM_SOURCE_CACHE AND NOT DEFINED ENV{CPM_SOURCE_CACHE})
    set(CPM_SOURCE_CACHE "${TT_METAL_ROOT}/.cpmcache" CACHE STRING "Path to CPM source cache")
endif()
list(PREPEND CMAKE_MODULE_PATH "${TT_METAL_ROOT}/cmake")
include(CPM)
include(flatbuffers) # GENERATE_FBS_HEADER()

# The dependencies with EXCLUDE_FROM_ALL: only what the library needs is built, and none of them is installed with it
# (install.cmake installs fmt's headers, the only ones its users need).

CPMAddPackage(
    NAME fmt
    EXCLUDE_FROM_ALL YES
    GITHUB_REPOSITORY fmtlib/fmt
    GIT_TAG 11.1.4
    OPTIONS
        "CMAKE_MESSAGE_LOG_LEVEL NOTICE"
)
CPMAddPackage(
    NAME nlohmann_json
    EXCLUDE_FROM_ALL YES
    GITHUB_REPOSITORY nlohmann/json
    GIT_TAG v3.11.3
    OPTIONS
        "CMAKE_MESSAGE_LOG_LEVEL NOTICE"
        "JSON_BuildTests OFF"
)
CPMAddPackage(
    NAME spdlog
    EXCLUDE_FROM_ALL YES
    GITHUB_REPOSITORY gabime/spdlog
    VERSION 1.15.2
    OPTIONS
        "CMAKE_MESSAGE_LOG_LEVEL NOTICE"
        "SPDLOG_FMT_EXTERNAL_HO ON"
        "BUILD_SHARED_LIBS OFF"
)
CPMAddPackage(
    NAME tt-logger
    EXCLUDE_FROM_ALL YES
    GITHUB_REPOSITORY tenstorrent/tt-logger
    VERSION 1.1.8
    OPTIONS
        "TT_LOGGER_BUILD_TESTING OFF"
)

# flatc runs on the build host: a given one when cross-compiling, else built here
set(TT_METAL_REPLAY_FLATC "" CACHE FILEPATH "flatc (24.3.25) of the build host, needed when cross-compiling")
if(TT_METAL_REPLAY_FLATC)
    set(_build_flatc OFF)
elseif(CMAKE_CROSSCOMPILING)
    message(FATAL_ERROR "Cross-compiling needs TT_METAL_REPLAY_FLATC, a flatc 24.3.25 that runs on the build host")
else()
    set(_build_flatc ON)
endif()
CPMAddPackage(
    NAME flatbuffers
    EXCLUDE_FROM_ALL YES
    GITHUB_REPOSITORY google/flatbuffers
    GIT_TAG v24.3.25
    OPTIONS
        "FLATBUFFERS_BUILD_FLATC ${_build_flatc}"
        "FLATBUFFERS_BUILD_TESTS OFF"
        "FLATBUFFERS_SKIP_MONSTER_EXTRA ON"
        "FLATBUFFERS_STRICT_MODE OFF"
        "FLATBUFFERS_INSTALL OFF"
)
if(TT_METAL_REPLAY_FLATC)
    # GENERATE_FBS_HEADER() runs the target flatc
    add_executable(flatc IMPORTED)
    set_target_properties(flatc PROPERTIES IMPORTED_LOCATION "${TT_METAL_REPLAY_FLATC}")
endif()

# tt_stl under the name a build of all of tt-metal gives it; only its headers, its one source isn't used
add_library(tt_metal_replay_tt_stl INTERFACE)
add_library(TT::STL ALIAS tt_metal_replay_tt_stl)
target_include_directories(tt_metal_replay_tt_stl INTERFACE "${TT_METAL_ROOT}/tt_stl")
target_link_libraries(
    tt_metal_replay_tt_stl
    INTERFACE
        fmt::fmt-header-only
        tt-logger::tt-logger
        nlohmann_json::nlohmann_json # json_fwd.hpp, for tt-metalium/vocabulary/core_coord.hpp
)
