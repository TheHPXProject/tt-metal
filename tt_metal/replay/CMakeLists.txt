# SPDX-FileCopyrightText: © 2026 TheHPXProject
#
# SPDX-License-Identifier: Apache-2.0

# tt_metal_replay: replays command lists saved by CommandList::save() without tt-metal's host runtime, through a
# DeviceMemory its user implements (device_memory.hpp). It is built from tt-metal's own sources for the commands, so
# that what it writes is what tt-metal writes.
#
# A shared library linked with --no-undefined: if any of these sources still reaches into the host runtime
# (MetalContext, UMD, the HAL), the link fails here, and not on the card.
#
# Built in two ways:
# - with all of tt-metal (add_subdirectory(replay) in tt_metal/CMakeLists.txt), next to the runtime and its tests;
# - on its own, with this directory as the top-level source directory, for a host without tt-metal's runtime, such as
#   the X280 cores of a Blackhole card (standalone.cmake).

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    cmake_minimum_required(VERSION 3.25...4.2)
    project(
        tt_metal_replay
        VERSION 0.85.0 # the tag of tt-metal the fork is on, v0.85.0-rc1
        DESCRIPTION "Replays command lists saved by tt-metal without its host runtime"
        LANGUAGES
            CXX
    )
    include(standalone.cmake)
    set(TT_METAL_REPLAY_STANDALONE ON)
    # the generated headers of tt-metal's own schemas (TT::Metalium generates them otherwise)
    set(TT_METAL_REPLAY_API_GENERATED "${CMAKE_CURRENT_BINARY_DIR}/api")
else()
    set(TT_METAL_ROOT "${PROJECT_SOURCE_DIR}")
    set(TT_METAL_REPLAY_STANDALONE OFF)
    set(TT_METAL_REPLAY_API_GENERATED "${PROJECT_BINARY_DIR}/tt_metal/api")
endif()

add_library(tt_metal_replay SHARED)
add_library(TT::Metalium::Replay ALIAS tt_metal_replay)

target_sources(
    tt_metal_replay
    PRIVATE
        # the commands, from tt-metal's dispatch code
        ${TT_METAL_ROOT}/tt_metal/impl/dispatch/device_command.cpp
        ${TT_METAL_ROOT}/tt_metal/impl/dispatch/device_command_calculator.cpp
        # the replay command and the patches, as tt-metal's command queue builds them
        ${TT_METAL_ROOT}/tt_metal/impl/trace/replay_commands.cpp
        ${TT_METAL_ROOT}/tt_metal/distributed/command_list_patch.cpp
        # the ring arithmetic of the command queues, as HostCq and DeviceCqBacking use it
        ${TT_METAL_ROOT}/tt_metal/impl/dispatch/system_memory_cq_interface.cpp
        ${TT_METAL_ROOT}/tt_metal/impl/dispatch/command_queue_offsets.cpp
        ${TT_METAL_ROOT}/tt_metal/impl/dispatch/fetch_queue.cpp
        # the replayer's own: its command queue over DeviceMemory, and saved command lists
        command_queue.cpp
        command_list.cpp
        handover.cpp
        journal.cpp
        program_times.cpp
)

# The handover as a file (save_handover(), load_handover())
GENERATE_FBS_HEADER(
    replay_handover.fbs
    OUTPUT_DIR ${CMAKE_CURRENT_BINARY_DIR}
)
target_sources(tt_metal_replay PRIVATE ${FBS_GENERATED_HEADER_FILE})

# On its own, the headers of the schema of saved command lists are generated here
if(TT_METAL_REPLAY_STANDALONE)
    foreach(schema mesh_coordinate command_list_image)
        GENERATE_FBS_HEADER(
            ${TT_METAL_ROOT}/tt_metal/api/tt-metalium/serialized_descriptors/${schema}.fbs
            TARGET tt_metal_replay
            OUTPUT_DIR ${TT_METAL_REPLAY_API_GENERATED}/tt-metalium/serialized_descriptors
        )
        target_sources(tt_metal_replay PRIVATE ${FBS_GENERATED_HEADER_FILE})
    endforeach()
endif()

target_include_directories(
    tt_metal_replay
    PUBLIC
        "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>"
    PRIVATE
        # the include paths the shared sources were written for, and the generated schema of saved command lists
        ${TT_METAL_ROOT}
        ${TT_METAL_REPLAY_API_GENERATED}
        ${CMAKE_CURRENT_BINARY_DIR}
        ${TT_METAL_ROOT}/tt_metal
        ${TT_METAL_ROOT}/tt_metal/api
        ${TT_METAL_ROOT}/tt_metal/impl
        ${TT_METAL_ROOT}/tt_metal/impl/dispatch
        ${TT_METAL_ROOT}/tt_metal/hw/inc
        # hostdevcommon and the types of UMD the dispatch headers use (arch, coordinates, atomics), only their
        # headers: TT::Metalium::HostDevCommon would link UMD's library, and with it hwloc
        ${TT_METAL_ROOT}/tt_metal/hostdevcommon/api
        ${TT_METAL_ROOT}/tt_metal/third_party/umd/tt-umd/api
        ${TT_METAL_ROOT}/tt_metal/third_party/umd/tt-umd-utils/api
)

# Only header libraries and the logger; deliberately not tt_metal, umd::tt-umd or Metalium::Metal::Impl.
target_link_libraries(
    tt_metal_replay
    PRIVATE
        fmt::fmt-header-only
        TT::STL
        tt-logger::tt-logger
        FlatBuffers::FlatBuffers
)

# With all of tt-metal, the headers of the schema of saved command lists are generated with TT::Metalium's
# (GENERATE_FBS_HEADER in tt_metal/CMakeLists.txt).
if(NOT TT_METAL_REPLAY_STANDALONE)
    add_dependencies(tt_metal_replay tt_metal)
endif()

target_link_options(tt_metal_replay PRIVATE "LINKER:--no-undefined")

# On its own, replay_check compares this build with a run on a device (check/replay_check.cpp)
if(TT_METAL_REPLAY_STANDALONE)
    include(install.cmake)

    find_package(Threads REQUIRED)
    # journal_check needs no device: it takes a queue over from writers that die (check/journal_check.cpp)
    foreach(check replay_check journal_check)
        add_executable(${check} check/${check}.cpp)
        target_link_libraries(${check} PRIVATE tt_metal_replay)
        # the library's headers include tt-metal's, as its sources do
        target_include_directories(${check} PRIVATE $<TARGET_PROPERTY:tt_metal_replay,INCLUDE_DIRECTORIES>)
        target_link_libraries(
            ${check}
            PRIVATE
                fmt::fmt-header-only
                TT::STL
                Threads::Threads
        )
    endforeach()
endif()
