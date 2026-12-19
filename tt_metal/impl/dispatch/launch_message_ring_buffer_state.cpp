// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "launch_message_ring_buffer_state.hpp"

#include "llrt/hal.hpp"

namespace tt::tt_metal {

// The state is kept inline in the header, without the HAL; the ring's size there has to be the firmware's.
static_assert(LaunchMessageRingBufferState::num_entries == dev_msgs::launch_msg_buffer_num_entries);
static_assert((LaunchMessageRingBufferState::num_entries & (LaunchMessageRingBufferState::num_entries - 1)) == 0);

}  // namespace tt::tt_metal
