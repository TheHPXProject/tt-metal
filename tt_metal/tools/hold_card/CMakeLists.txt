# SPDX-FileCopyrightText: © 2026 TheHPXProject
#
# SPDX-License-Identifier: Apache-2.0

# hold_card holds a Blackhole card for replayers on its nodes (tt_metal/replay)
add_executable(hold_card hold_card.cpp)
target_link_libraries(
    hold_card
    PRIVATE
        Metalium::Metal
        TT::Metalium::Replay
)
# Uses headers that tt-metal doesn't install. Not linked with Metalium::Metal::Impl: that would be a second copy of
# what is in tt-metal's library
target_include_directories(
    hold_card
    PRIVATE
        $<TARGET_PROPERTY:Metalium::Metal,INCLUDE_DIRECTORIES>
        ${PROJECT_SOURCE_DIR}
        ${PROJECT_SOURCE_DIR}/tt_metal
        ${PROJECT_SOURCE_DIR}/tt_metal/impl
)

# A replay library of another version shows at the start then, and not once the card is open and a model at work
target_link_options(hold_card PRIVATE "LINKER:-z,now")

# its answers and the list of the weights, without a device
add_executable(holder_questions_check holder_questions_check.cpp)
add_executable(weights_list_check weights_list_check.cpp)

set_target_properties(
    hold_card
    holder_questions_check
    weights_list_check
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY
            ${PROJECT_BINARY_DIR}/tools
)
