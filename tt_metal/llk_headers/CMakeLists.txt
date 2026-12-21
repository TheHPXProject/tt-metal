# SPDX-FileCopyrightText: © 2026 TheHPXProject
#
# SPDX-License-Identifier: Apache-2.0

# tt_metal_llk: the headers of tt-llk and the LLK API for programs of the compute processors of a Blackhole card that
# another project compiles itself, without tt-metal's runtime and its build of kernels. Only headers, nothing is
# compiled here:
#   cmake -S tt_metal/llk_headers -B build-llk-headers -DCMAKE_INSTALL_PREFIX=<prefix>
#   cmake --install build-llk-headers
#
# A user calls find_package(tt_metal_llk) and gets
# - TT::Metalium::Llk, an interface target with the include directories;
# - tt_metal_llk_INCLUDE_DIRS, the same as a list, for custom commands (these programs are compiled by sfpi's compiler,
#   which is rarely the compiler of the project);
# - tt_metal_llk_SFPI_VERSION, the version of sfpi these headers are made for. sfpi has sfpi.h itself.

cmake_minimum_required(VERSION 3.25...4.2)
project(
    tt_metal_llk
    VERSION 0.85.0 # the tag of tt-metal the fork is on, v0.85.0-rc1
    DESCRIPTION "Headers of tt-llk and the LLK API for Blackhole"
    LANGUAGES
        NONE
)

include(CMakePackageConfigHelpers)

cmake_path(SET _metal NORMALIZE "${CMAKE_CURRENT_SOURCE_DIR}/..")
# not GNUInstallDirs, which needs a language: these directories don't depend on the architecture
set(_prefix "include/tt_metal_llk")

file(STRINGS "${_metal}/sfpi-version" _sfpi REGEX "^sfpi_version=")
string(REGEX REPLACE "^sfpi_version='(.*)'$" "\\1" SFPI_VERSION "${_sfpi}")
if(NOT SFPI_VERSION MATCHES "^[0-9]+\\.[0-9]+\\.[0-9]+$")
    message(FATAL_ERROR "No version of sfpi in ${_metal}/sfpi-version")
endif()

# Whole directories, so that another operation of tt-llk doesn't need another installation; at the paths they have in
# this repository, as some headers include others relative to it.
foreach(
    dir
    tt-llk/tt_llk_blackhole/common/inc
    tt-llk/tt_llk_blackhole/llk_lib
    tt-llk/common
    tt-llk/tools/include
    hw/ckernels/blackhole/metal/llk_api
    hw/inc/api/numeric
    hw/inc/hostdev
    hw/inc/internal/tt-1xx/blackhole
    hostdevcommon/api
)
    cmake_path(GET dir PARENT_PATH parent)
    install(
        DIRECTORY
            "${_metal}/${dir}"
        DESTINATION "${_prefix}/${parent}"
        FILES_MATCHING
        PATTERN "*.h"
        PATTERN "*.hpp"
        PATTERN "*.inc"
        PATTERN "*.def"
    )
endforeach()

# Single headers. Those of tt-llk's tests: how a compute processor starts without tt-metal's firmware (boot.h,
# ckernel_helper.h), and the calls of the library without the LLK API. Nothing else of the tests is meant for others.
foreach(
    header
    hw/inc/internal/risc_attribs.h
    tt-llk/tests/helpers/include/boot.h
    tt-llk/tests/helpers/include/ckernel_helper.h
    tt-llk/tests/helpers/include/llk_lib_math_wrappers.h
    tt-llk/tests/helpers/include/llk_lib_pack_wrappers.h
)
    cmake_path(GET header PARENT_PATH parent)
    install(FILES "${_metal}/${header}" DESTINATION "${_prefix}/${parent}")
endforeach()

install(FILES "${_metal}/../LICENSE" DESTINATION "${_prefix}")
install(FILES "${_metal}/tt-llk/LICENSE" DESTINATION "${_prefix}/tt-llk")

# The include directories, in the order of tt-llk's own tests
set(_include_dirs
    tt-llk/tt_llk_blackhole/llk_lib
    tt-llk/tt_llk_blackhole/common/inc
    tt-llk/tt_llk_blackhole/common/inc/sfpu
    tt-llk/common
    tt-llk/tools/include
    hw/inc
    tt-llk/tests/helpers/include
    hostdevcommon/api
    hw/inc/internal/tt-1xx/blackhole
    hw/ckernels/blackhole/metal/llk_api
    hw/ckernels/blackhole/metal/llk_api/llk_sfpu
)
list(TRANSFORM _include_dirs PREPEND "\${PACKAGE_PREFIX_DIR}/${_prefix}/")
list(JOIN _include_dirs "\n    " LLK_INCLUDE_DIRS)

set(_config_dir "share/cmake/tt_metal_llk")
configure_package_config_file(
    tt_metal_llk-config.cmake.in
    "${CMAKE_CURRENT_BINARY_DIR}/tt_metal_llk-config.cmake"
    INSTALL_DESTINATION "${_config_dir}"
    NO_SET_AND_CHECK_MACRO
    NO_CHECK_REQUIRED_COMPONENTS_MACRO
)
# for every architecture: they are headers for the card
write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/tt_metal_llk-config-version.cmake"
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY ExactVersion
    ARCH_INDEPENDENT
)
install(
    FILES
        "${CMAKE_CURRENT_BINARY_DIR}/tt_metal_llk-config.cmake"
        "${CMAKE_CURRENT_BINARY_DIR}/tt_metal_llk-config-version.cmake"
    DESTINATION "${_config_dir}"
)
