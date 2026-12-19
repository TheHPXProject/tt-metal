// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>

#include <tt_stl/assert.hpp>
#include "tt-metalium/mesh/legacy/device.hpp"
#include "tt-metalium/mesh/mesh_device.hpp"
#include "distributed/mesh_device_impl.hpp"
#include "impl/context/metal_context.hpp"
#include "impl/context/metal_env_impl.hpp"
#include "dispatch/kernels/cq_commands.hpp"
#include "llrt/hal.hpp"
#include <tt-metalium/vocabulary/hal_types.hpp>
#include "dispatch/launch_message_ring_buffer_state.hpp"
#include <tt_stl/strong_type.hpp>
#include "dispatch/host_cq.hpp"
#include "trace_buffer.hpp"
#include <tt-metalium/utils/math.hpp>
#include "tt_metal/impl/dispatch/device_command.hpp"
#include "tt_metal/impl/trace/dispatch.hpp"
#include "dispatch/worker_config_buffer.hpp"
#include <impl/dispatch/dispatch_query_manager.hpp>
#include <impl/dispatch/dispatch_mem_map.hpp>

namespace tt::tt_metal::trace_dispatch {

namespace {

// The settings that don't depend on sub-devices.
ReplaySettings make_basic_replay_settings(MetalContext& metal_ctx) {
    ReplaySettings settings;
    settings.alignments = command_alignments(metal_ctx);
    settings.dispatch_s_enabled = metal_ctx.get_dispatch_query_manager().dispatch_s_enabled();
    settings.distributed_dispatcher = metal_ctx.get_dispatch_query_manager().distributed_dispatcher();
    return settings;
}

// The settings of sub-device id; those of its workers only with_workers.
void add_sub_device_replay_settings(
    ReplaySettings& settings, distributed::MeshDevice* mesh_device, HostCq& cq, SubDeviceId id, bool with_workers) {
    MetalContext& metal_ctx = cq.backing().context();
    auto index = *id;
    settings.replay_go_signal[index] = cq.backing().env().get_hal().make_go_msg_u32(
        dev_msgs::RUN_MSG_REPLAY_TRACE, metal_ctx.dispatch_mem_map().get_dispatch_message_update_offset(index));
    settings.dispatch_stream_index[index] = metal_ctx.dispatch_mem_map().get_dispatch_stream_index(index);
    if (with_workers) {
        settings.num_worker_cores[index] = mesh_device->num_worker_cores(HalProgrammableCoreType::TENSIX, id);
        settings.has_noc_mcast_txns[index] = mesh_device->impl().has_noc_mcast_txns(id);
    }
}

}  // namespace

ReplaySettings make_replay_settings(
    distributed::MeshDevice* mesh_device,
    HostCq& cq,
    const std::unordered_map<SubDeviceId, TraceWorkerDescriptor>& trace_worker_descriptors) {
    MetalContext& metal_ctx = cq.backing().context();
    ReplaySettings settings = make_basic_replay_settings(metal_ctx);
    for (const auto& [id, desc] : trace_worker_descriptors) {
        // Only used for programs that need the multicast go signal; asked only then, as before
        add_sub_device_replay_settings(
            settings, mesh_device, cq, id, desc.num_traced_programs_needing_go_signal_multicast != 0);
    }
    return settings;
}

ReplaySettings make_replay_settings(
    distributed::MeshDevice* mesh_device, HostCq& cq, const std::vector<SubDeviceId>& sub_device_ids) {
    ReplaySettings settings = make_basic_replay_settings(cq.backing().context());
    for (const auto id : sub_device_ids) {
        add_sub_device_replay_settings(settings, mesh_device, cq, id, /*with_workers=*/true);
    }
    return settings;
}

void issue_trace_commands(
    distributed::MeshDevice* mesh_device,
    HostCq& cq,
    const TraceDispatchMetadata& dispatch_md,
    const DispatchArray<uint32_t>& expected_num_workers_completed,
    const DispatchArray<LaunchMessageRingBufferState>& worker_launch_message_buffer_state) {
    MetalContext& metal_ctx = cq.backing().context();
    void* cmd_region = cq.issue_queue_reserve(dispatch_md.cmd_sequence_sizeB);
    HugepageDeviceCommand command_sequence(metal_ctx, cmd_region, dispatch_md.cmd_sequence_sizeB);
    write_replay_commands(
        command_sequence,
        make_replay_settings(mesh_device, cq, dispatch_md.trace_worker_descriptors),
        dispatch_md.trace_worker_descriptors,
        dispatch_md.sub_device_ids,
        dispatch_md.trace_buffer_address,
        dispatch_md.trace_buffer_page_size,
        dispatch_md.trace_buffer_num_pages,
        expected_num_workers_completed,
        worker_launch_message_buffer_state);
    cq.publish(dispatch_md.cmd_sequence_sizeB, /*stall_prefetcher=*/true);
}

uint32_t compute_trace_cmd_size(ContextId context_id, uint32_t num_sub_devices) {
    return replay_command_size(make_basic_replay_settings(MetalContext::instance(context_id)), num_sub_devices);
}

void update_worker_state_post_trace_execution(
    const std::unordered_map<SubDeviceId, TraceWorkerDescriptor>& trace_worker_descriptors,
    DispatchArray<LaunchMessageRingBufferState>& worker_launch_message_buffer_state,
    DispatchArray<WorkerConfigBufferMgr>& config_buffer_mgr,
    DispatchArray<uint32_t>& expected_num_workers_completed) {
    update_worker_state_after_replay(
        trace_worker_descriptors, worker_launch_message_buffer_state, expected_num_workers_completed);
    for (const auto& [id, desc] : trace_worker_descriptors) {
        auto index = *id;
        // The config buffer manager is unaware of what memory is used inside the trace, so mark all memory as used so
        // that it will force a stall and avoid stomping on in-use state.
        // TODO(jbauman): Reuse old state from the trace.
        config_buffer_mgr[index].mark_completely_full(expected_num_workers_completed[index]);
    }
}

// Assumes pages are interleaved across all banks starting at 0
std::size_t compute_interleaved_trace_buf_page_size(uint32_t buf_size, const uint32_t num_banks) {
    // Tuneable parameters for the trace buffer - heavily affect prefetcher
    // read performance. TODO: Explore ideal page size for the trace buffer
    // to maximize read bandwidth.
    // Min size is bounded by NOC transfer efficiency
    // Max size is bounded by Prefetcher CmdDatQ size
    constexpr uint32_t kExecBufPageMin = kMinTraceBufPageSize;
    constexpr uint32_t kExecBufPageMax = kMaxTraceBufPageSize;
    // If the trace buffer uses at least 2 pages per bank (for a specific page size), require using that page size or
    // larger to improve prefetcher read performance. This limits wasted space to at most 33% or the page size * the
    // number of banks, whichever is smaller.
    constexpr uint32_t kMinPagesPerBankForceUse = 2;

    // The algorithm below currently minimizes the amount of wasted space due to
    // padding
    std::vector<uint32_t> candidates;
    candidates.reserve(__builtin_clz(kExecBufPageMin) - __builtin_clz(kExecBufPageMax) + 1);
    for (uint32_t size = 1; size <= kExecBufPageMax; size <<= 1) {
        if (size >= kExecBufPageMin) {
            candidates.push_back(size);
        }
    }
    uint32_t min_waste = -1;
    uint32_t pick = 0;
    // Pick the largest size that minimizes waste
    for (const uint32_t size : candidates) {
        // Pad data to the next fully banked size
        uint32_t fully_banked = num_banks * size;
        uint32_t padded_size = (buf_size + fully_banked - 1) / fully_banked * fully_banked;
        uint32_t waste = padded_size - buf_size;
        if (waste <= min_waste || (buf_size / (num_banks * size) >= kMinPagesPerBankForceUse)) {
            min_waste = waste;
            pick = size;
        }
    }
    TT_FATAL(
        pick >= kExecBufPageMin and pick <= kExecBufPageMax,
        "pick {} not between min_size {} and max_size {}",
        pick,
        kExecBufPageMin,
        kExecBufPageMax);
    return pick;
}

}  // namespace tt::tt_metal::trace_dispatch
