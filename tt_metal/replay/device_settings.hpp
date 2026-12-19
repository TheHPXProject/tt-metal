// SPDX-FileCopyrightText: © 2026 TheHPXProject
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <vector>

#include "tt_metal/impl/dispatch/launch_message_ring_buffer_state.hpp"
#include "tt_metal/impl/trace/replay_commands.hpp"

namespace tt::tt_metal::replay {

// One DRAM bank, as tt-metal's allocator and device see it: where its pages are on the chip's network.
struct DramBank {
    // A DRAM core of the bank's channel, translated coordinates: the one tt-metal's command queue patches through
    // (IDevice::virtual_core_from_logical_core(logical_core_from_dram_channel(...)))
    uint32_t noc_x = 0;
    uint32_t noc_y = 0;
    // its encoding in dispatch commands: IDevice::get_noc_unicast_encoding(k_dispatch_downstream_noc, core)
    uint32_t noc_xy = 0;
    // the bank's offset, added to a buffer's address: Allocator::get_bank_offset(), Buffer::page_address(bank, 0) -
    // Buffer::address()
    int64_t offset = 0;
};

// What a replayer needs to know of the opened device, beyond its command queues. tt-metal's host runtime has these
// values once it has opened the device.
struct DeviceSettings {
    // tt::ARCH, as CommandList::save() records it
    uint32_t arch = 0;
    // the DRAM banks, in the order of their bank ids
    std::vector<DramBank> dram_banks;
    // HalMemType::DRAM
    uint32_t dram_alignment = 0;
    // DispatchMemMap::max_prefetch_command_size()
    uint32_t max_prefetch_command_size = 0;
    // what the replay command depends on, for every sub-device (trace_dispatch::make_replay_settings())
    trace_dispatch::ReplaySettings replay;
};

// The state of the workers that a command queue keeps between what it sends them: FDMeshCommandQueue's
// expected_num_workers_completed_ and its shared worker_launch_message_buffer_state. The runtime that opened the device
// hands it over; replays move it on.
struct WorkerState {
    DispatchArray<uint32_t> expected_num_workers_completed{};
    DispatchArray<LaunchMessageRingBufferState> launch_message_buffer_state{};
};

}  // namespace tt::tt_metal::replay
