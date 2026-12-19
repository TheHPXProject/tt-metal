// SPDX-FileCopyrightText: © 2026 TheHPXProject
//
// SPDX-License-Identifier: Apache-2.0

#include "replay_commands.hpp"

#include <tt_stl/assert.hpp>
#include <tt-metalium/utils/math.hpp>
#include "dispatch/kernels/cq_commands.hpp"
#include "dispatch/launch_message_ring_buffer_state.hpp"

namespace tt::tt_metal::trace_dispatch {

uint32_t replay_command_size(const ReplaySettings& settings, uint32_t num_sub_devices) {
    const uint32_t pcie_alignment = settings.alignments.pcie;
    const uint32_t go_signals_cmd_size =
        align(sizeof(CQPrefetchCmd) + sizeof(CQDispatchCmd), pcie_alignment) * num_sub_devices;
    // dispatch_d -> dispatch_s sem update (send only if dispatch_s is running)
    return (settings.dispatch_s_enabled * pcie_alignment) +
           // go signal cmd
           go_signals_cmd_size +
           // wait to ensure that reset go signal was processed (dispatch_d)
           // when dispatch_s and dispatch_d are running on 2 cores, workers update dispatch_s.
           // dispatch_s is responsible for resetting worker count and giving dispatch_d the
           // latest worker state. This is encapsulated in the dispatch_s wait command (only to
           // be sent when dispatch is distributed on 2 cores)
           ((pcie_alignment + (settings.distributed_dispatcher * pcie_alignment)) * num_sub_devices) +
           // CQ_PREFETCH_CMD_EXEC_BUF
           pcie_alignment;
}

void write_replay_commands(
    HugepageDeviceCommand& command_sequence,
    const ReplaySettings& settings,
    const std::unordered_map<SubDeviceId, TraceWorkerDescriptor>& trace_worker_descriptors,
    const std::vector<SubDeviceId>& sub_device_ids,
    uint32_t buffer_address,
    uint32_t buffer_page_size,
    uint32_t buffer_num_pages,
    const DispatchArray<uint32_t>& expected_num_workers_completed,
    const DispatchArray<LaunchMessageRingBufferState>& worker_launch_message_buffer_state) {
    DispatcherSelect dispatcher_for_go_signal = DispatcherSelect::DISPATCH_MASTER;
    if (settings.dispatch_s_enabled) {
        uint16_t index_bitmask = 0;
        for (const auto& id : sub_device_ids) {
            index_bitmask |= 1 << *id;
        }
        command_sequence.add_notify_dispatch_s_go_signal_cmd(false, index_bitmask);
        dispatcher_for_go_signal = DispatcherSelect::DISPATCH_SUBORDINATE;
    }
    for (const auto& [id, desc] : trace_worker_descriptors) {
        auto index = *id;
        // Wait to ensure that all kernels have completed. Then send the reset_rd_ptr go_signal.
        command_sequence.add_dispatch_go_signal_mcast(
            expected_num_workers_completed[index],
            settings.replay_go_signal[index],
            settings.dispatch_stream_index[index],
            desc.num_traced_programs_needing_go_signal_multicast && settings.has_noc_mcast_txns[index]
                ? index
                : CQ_DISPATCH_CMD_GO_NO_MULTICAST_OFFSET,
            worker_launch_message_buffer_state[index].get_mcast_wptr(),
            dispatcher_for_go_signal);
    }
    // Wait to ensure that all workers have reset their read_ptr. dispatch_d will stall until all workers have completed
    // this step, before sending kernel config data to workers or notifying dispatch_s that its safe to send the
    // go_signal. Clear the dispatch <--> worker semaphore, since trace starts at 0.
    for (const auto& [id, desc] : trace_worker_descriptors) {
        auto index = *id;
        uint32_t expected_num_workers = expected_num_workers_completed[index];
        if (desc.num_traced_programs_needing_go_signal_multicast) {
            expected_num_workers += settings.num_worker_cores[index];
        }
        if (settings.distributed_dispatcher) {
            command_sequence.add_dispatch_wait(
                CQ_DISPATCH_CMD_WAIT_FLAG_WAIT_STREAM | CQ_DISPATCH_CMD_WAIT_FLAG_CLEAR_STREAM,
                0,
                settings.dispatch_stream_index[index],
                expected_num_workers,
                1);
        }
        command_sequence.add_dispatch_wait(
            CQ_DISPATCH_CMD_WAIT_FLAG_WAIT_STREAM | CQ_DISPATCH_CMD_WAIT_FLAG_CLEAR_STREAM,
            0,
            settings.dispatch_stream_index[index],
            expected_num_workers);
    }
    uint32_t page_size_log2 = __builtin_ctz(buffer_page_size);
    TT_ASSERT((buffer_page_size & (buffer_page_size - 1)) == 0, "Page size must be a power of 2");
    command_sequence.add_prefetch_exec_buf(buffer_address, page_size_log2, buffer_num_pages);
}

void update_worker_state_after_replay(
    const std::unordered_map<SubDeviceId, TraceWorkerDescriptor>& trace_worker_descriptors,
    DispatchArray<LaunchMessageRingBufferState>& worker_launch_message_buffer_state,
    DispatchArray<uint32_t>& expected_num_workers_completed) {
    for (const auto& [id, desc] : trace_worker_descriptors) {
        auto index = *id;
        // Update the expected worker cores counter due to trace programs completion
        expected_num_workers_completed[index] = desc.num_completion_worker_cores;
        // After trace runs, the rdptr on each worker will be incremented by the number of programs in the trace
        // Update the wptr on host to match state. If the trace doesn't execute on a
        // class of worker (unicast or multicast), it doesn't reset or modify the
        // state for those workers.
        if (desc.num_traced_programs_needing_go_signal_multicast) {
            worker_launch_message_buffer_state[index].set_mcast_wptr(
                desc.num_traced_programs_needing_go_signal_multicast);
        }
    }
}

}  // namespace tt::tt_metal::trace_dispatch
