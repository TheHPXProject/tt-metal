// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <cstdint>

namespace tt::tt_metal {

// Used to track the position of the current launch message to write to in the launch message ring buffer on the cores
// we dispatch programs to.
// The multicast cores and unicast cores are tracked separately to not need to modify state when we only need to
// dispatch to one of the core groups.
// Inline, with the size of the ring as a constant here, so that code built without the HAL can keep this state too.
class LaunchMessageRingBufferState {
public:
    // dev_msgs::launch_msg_buffer_num_entries, a power of 2; launch_message_ring_buffer_state.cpp checks that they
    // agree.
    static constexpr uint32_t num_entries = 8;

    void inc_mcast_wptr(uint32_t inc_val) {
        multicast_cores_launch_message_wptr_ = (multicast_cores_launch_message_wptr_ + inc_val) & (num_entries - 1);
    }

    void inc_unicast_wptr(uint32_t inc_val) {
        unicast_cores_launch_message_wptr_ = (unicast_cores_launch_message_wptr_ + inc_val) & (num_entries - 1);
    }

    void set_mcast_wptr(uint32_t val) { multicast_cores_launch_message_wptr_ = val & (num_entries - 1); }

    void set_unicast_wptr(uint32_t val) { unicast_cores_launch_message_wptr_ = val & (num_entries - 1); }

    uint32_t get_mcast_wptr() const { return multicast_cores_launch_message_wptr_; }

    uint32_t get_unicast_wptr() const { return unicast_cores_launch_message_wptr_; }

    void reset() {
        multicast_cores_launch_message_wptr_ = 0;
        unicast_cores_launch_message_wptr_ = 0;
    }

private:
    uint32_t multicast_cores_launch_message_wptr_ = 0;
    uint32_t unicast_cores_launch_message_wptr_ = 0;
};

}  // namespace tt::tt_metal
