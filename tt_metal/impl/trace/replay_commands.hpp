// SPDX-FileCopyrightText: © 2026 TheHPXProject
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <unordered_map>
#include <vector>

#include <tt-metalium/mesh/sub_device_types.hpp>
#include "dispatch/dispatch_settings.hpp"
#include "trace_buffer.hpp"
#include "tt_metal/impl/dispatch/command_alignments.hpp"
#include "tt_metal/impl/dispatch/device_command.hpp"

namespace tt::tt_metal {
class LaunchMessageRingBufferState;
}

// The commands that replay a trace or a command list from DRAM, built from plain values only, so that a replayer
// without tt-metal's host runtime runs the same code (see CommandList::save()). issue_trace_commands() and
// compute_trace_cmd_size() take these values from MetalContext and MeshDevice.
namespace tt::tt_metal::trace_dispatch {

// What the replay commands depend on. Fixed once the device is open.
struct ReplaySettings {
    CommandAlignments alignments;
    // DispatchQueryManager::dispatch_s_enabled()
    bool dispatch_s_enabled = false;
    // DispatchQueryManager::distributed_dispatcher()
    bool distributed_dispatcher = false;
    // Per sub-device, indexed by SubDeviceId; only those that the replay names are used:
    // Hal::make_go_msg_u32(RUN_MSG_REPLAY_TRACE, DispatchMemMap::get_dispatch_message_update_offset(index))
    DispatchArray<uint32_t> replay_go_signal{};
    // DispatchMemMap::get_dispatch_stream_index(index)
    DispatchArray<uint32_t> dispatch_stream_index{};
    // MeshDevice::num_worker_cores(HalProgrammableCoreType::TENSIX, id)
    DispatchArray<uint32_t> num_worker_cores{};
    // MeshDeviceImpl::has_noc_mcast_txns(id)
    DispatchArray<bool> has_noc_mcast_txns{};
};

// Bytes of issue queue that write_replay_commands() fills for num_sub_devices sub-devices.
uint32_t replay_command_size(const ReplaySettings& settings, uint32_t num_sub_devices);

// Writes the commands that replay buffer_num_pages pages of buffer_page_size bytes (a power of 2) at buffer_address,
// interleaved over the DRAM banks: the go signals that reset the workers, the waits for them, and
// CQ_PREFETCH_CMD_EXEC_BUF. expected_num_workers_completed and worker_launch_message_buffer_state are the command
// queue's state before the replay; update_worker_state_post_trace_execution() moves it past the replay.
void write_replay_commands(
    HugepageDeviceCommand& command_sequence,
    const ReplaySettings& settings,
    const std::unordered_map<SubDeviceId, TraceWorkerDescriptor>& trace_worker_descriptors,
    const std::vector<SubDeviceId>& sub_device_ids,
    uint32_t buffer_address,
    uint32_t buffer_page_size,
    uint32_t buffer_num_pages,
    const DispatchArray<uint32_t>& expected_num_workers_completed,
    const DispatchArray<LaunchMessageRingBufferState>& worker_launch_message_buffer_state);

// Moves the command queue's worker state past a replay: the worker counters and the launch-message write pointers,
// what update_worker_state_post_trace_execution() does to them. Its config buffer managers are left to the runtime,
// which only its own dispatch of programs uses.
void update_worker_state_after_replay(
    const std::unordered_map<SubDeviceId, TraceWorkerDescriptor>& trace_worker_descriptors,
    DispatchArray<LaunchMessageRingBufferState>& worker_launch_message_buffer_state,
    DispatchArray<uint32_t>& expected_num_workers_completed);

}  // namespace tt::tt_metal::trace_dispatch
