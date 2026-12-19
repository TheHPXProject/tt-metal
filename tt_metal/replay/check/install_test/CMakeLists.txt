# SPDX-FileCopyrightText: © 2026 TheHPXProject
#
# SPDX-License-Identifier: Apache-2.0

# A user of an installed tt_metal_replay: builds replay_check from the installed package alone, as the HPX module
# that drives the replay on a Blackhole card would. Configure with CMAKE_PREFIX_PATH set to the installation.

cmake_minimum_required(VERSION 3.25...4.2)
project(tt_metal_replay_install_test LANGUAGES CXX)

find_package(tt_metal_replay 0.85.0 REQUIRED)

add_executable(replay_check ../replay_check.cpp)
target_link_libraries(replay_check PRIVATE TT::Metalium::Replay)
