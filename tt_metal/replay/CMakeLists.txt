# SPDX-FileCopyrightText: © 2026 TheHPXProject
#
# SPDX-License-Identifier: Apache-2.0

# tt_metal_replay: replays command lists saved by CommandList::save() without tt-metal's host runtime, through a
# DeviceMemory its user implements (device_memory.hpp). It is built from tt-metal's own sources for the commands, so
# that what it writes is what tt-metal writes.
#
# A shared library linked with --no-undefined: if any of these sources still reaches into the host runtime
# (MetalContext, UMD, the HAL), the link fails here, and not on the card.

add_library(tt_metal_replay SHARED)
add_library(TT::Metalium::Replay ALIAS tt_metal_replay)

target_sources(
    tt_metal_replay
    PRIVATE
        # the commands, from tt-metal's dispatch code
        ${PROJECT_SOURCE_DIR}/tt_metal/impl/dispatch/device_command.cpp
        ${PROJECT_SOURCE_DIR}/tt_metal/impl/dispatch/device_command_calculator.cpp
        # the replay command and the patches, as tt-metal's command queue builds them
        ${PROJECT_SOURCE_DIR}/tt_metal/impl/trace/replay_commands.cpp
        ${PROJECT_SOURCE_DIR}/tt_metal/distributed/command_list_patch.cpp
        # the ring arithmetic of the command queues, as HostCq and DeviceCqBacking use it
        ${PROJECT_SOURCE_DIR}/tt_metal/impl/dispatch/system_memory_cq_interface.cpp
        ${PROJECT_SOURCE_DIR}/tt_metal/impl/dispatch/command_queue_offsets.cpp
        ${PROJECT_SOURCE_DIR}/tt_metal/impl/dispatch/fetch_queue.cpp
        # the replayer's own: its command queue over DeviceMemory, and saved command lists
        command_queue.cpp
        command_list.cpp
        handover.cpp
)

# The handover as a file (save_handover(), load_handover())
GENERATE_FBS_HEADER(
    replay_handover.fbs
    OUTPUT_DIR ${CMAKE_CURRENT_BINARY_DIR}
)
target_sources(tt_metal_replay PRIVATE ${FBS_GENERATED_HEADER_FILE})

target_include_directories(
    tt_metal_replay
    PUBLIC
        "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>"
    PRIVATE
        # the include paths the shared sources were written for, and the generated schema of saved command lists
        ${PROJECT_SOURCE_DIR}
        ${PROJECT_BINARY_DIR}/tt_metal/api
        ${CMAKE_CURRENT_BINARY_DIR}
        ${PROJECT_SOURCE_DIR}/tt_metal
        ${PROJECT_SOURCE_DIR}/tt_metal/api
        ${PROJECT_SOURCE_DIR}/tt_metal/impl
        ${PROJECT_SOURCE_DIR}/tt_metal/impl/dispatch
)

# Only header libraries and the logger; deliberately not tt_metal, umd::tt-umd or Metalium::Metal::Impl.
target_link_libraries(
    tt_metal_replay
    PRIVATE
        fmt::fmt-header-only
        TT::STL
        tt-logger::tt-logger
        TT::Metalium::HostDevCommon
        FlatBuffers::FlatBuffers
)

# The schema's header is generated with TT::Metalium's (GENERATE_FBS_HEADER in tt_metal/CMakeLists.txt).
add_dependencies(tt_metal_replay tt_metal)

target_link_options(tt_metal_replay PRIVATE "LINKER:--no-undefined")
