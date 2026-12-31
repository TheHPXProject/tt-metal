# SPDX-FileCopyrightText: © 2026 TheHPXProject
#
# SPDX-License-Identifier: Apache-2.0

# Installing tt_metal_replay built on its own, as a CMake package:
#   find_package(tt_metal_replay) and target_link_libraries(... TT::Metalium::Replay)
# Its public headers include some of tt-metal's (the commands, the queues' arithmetic, the replay settings), UMD's
# types and tt_stl's span; those are installed with them, at the paths of this repository, under
# include/tt_metal_replay, together with fmt's headers, which they use. Nothing else of tt-metal is installed.

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

set(_replay_include "${CMAKE_INSTALL_INCLUDEDIR}/tt_metal_replay")

# The public headers and every header of this repository they include. A header missing here makes a user's build
# fail, not this one: check/install_test builds a user of the installed package.
set(_replay_installed_headers
    # the library's own
    tt_metal/replay/command_list.hpp
    tt_metal/replay/command_queue.hpp
    tt_metal/replay/device_memory.hpp
    tt_metal/replay/device_settings.hpp
    tt_metal/replay/handover.hpp
    tt_metal/replay/journal.hpp
    tt_metal/replay/program_times.hpp
    # what they include
    tt_metal/api/tt-metalium/mesh/sub_device_types.hpp
    tt_metal/api/tt-metalium/vocabulary/hal_types.hpp
    tt_metal/common/env_lib.hpp
    tt_metal/distributed/command_list_patch.hpp
    tt_metal/hostdevcommon/api/hostdevcommon/common_values.hpp
    tt_metal/impl/dispatch/command_alignments.hpp
    tt_metal/impl/dispatch/command_sink.hpp
    tt_metal/impl/dispatch/device_command.hpp
    tt_metal/impl/dispatch/dispatch_settings.hpp
    tt_metal/impl/dispatch/fetch_queue.hpp
    tt_metal/impl/dispatch/kernels/cq_commands.hpp
    tt_metal/impl/dispatch/launch_message_ring_buffer_state.hpp
    tt_metal/impl/dispatch/system_memory_cq_interface.hpp
    tt_metal/impl/dispatch/vector_aligned.hpp
    tt_metal/impl/trace/replay_commands.hpp
    tt_metal/impl/trace/trace_buffer.hpp
    tt_metal/third_party/umd/tt-umd/api/tt-umd/types/core_coordinates.hpp
    tt_metal/third_party/umd/tt-umd/api/tt-umd/types/xy_pair.hpp
    tt_stl/tt_stl/aligned_allocator.hpp
    tt_stl/tt_stl/span.hpp
    tt_stl/tt_stl/strong_type.hpp
)
foreach(header IN LISTS _replay_installed_headers)
    cmake_path(GET header PARENT_PATH dir)
    install(
        FILES
            "${TT_METAL_ROOT}/${header}"
        DESTINATION "${_replay_include}/${dir}"
        COMPONENT replay-dev
    )
endforeach()
install(
    DIRECTORY
        "${fmt_SOURCE_DIR}/include/fmt"
    DESTINATION "${_replay_include}"
    COMPONENT replay-dev
)

# For a user, the include directories the library's sources are compiled with, below include/tt_metal_replay
foreach(
    dir
    .
    tt_metal
    tt_metal/api
    tt_metal/impl
    tt_metal/impl/dispatch
    tt_metal/replay
    tt_metal/hostdevcommon/api
    tt_metal/third_party/umd/tt-umd/api
    tt_stl
)
    target_include_directories(tt_metal_replay PUBLIC "$<INSTALL_INTERFACE:${_replay_include}/${dir}>")
endforeach()
# fmt as the library uses it, from its headers alone
target_compile_definitions(tt_metal_replay PUBLIC "$<INSTALL_INTERFACE:FMT_HEADER_ONLY=1>")
target_compile_features(tt_metal_replay PUBLIC cxx_std_20)

set_target_properties(tt_metal_replay PROPERTIES EXPORT_NAME Replay)
install(
    TARGETS
        tt_metal_replay
    EXPORT tt_metal_replay-targets
    LIBRARY
        DESTINATION "${CMAKE_INSTALL_LIBDIR}"
        COMPONENT replay-runtime
)
install(
    EXPORT tt_metal_replay-targets
    NAMESPACE TT::Metalium::
    DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/tt_metal_replay"
    COMPONENT replay-dev
)
file(
    WRITE "${CMAKE_CURRENT_BINARY_DIR}/tt_metal_replay-config.cmake"
    "include(\"\${CMAKE_CURRENT_LIST_DIR}/tt_metal_replay-targets.cmake\")\n"
)
write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/tt_metal_replay-config-version.cmake"
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY ExactVersion
)
install(
    FILES
        "${CMAKE_CURRENT_BINARY_DIR}/tt_metal_replay-config.cmake"
        "${CMAKE_CURRENT_BINARY_DIR}/tt_metal_replay-config-version.cmake"
    DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/tt_metal_replay"
    COMPONENT replay-dev
)
