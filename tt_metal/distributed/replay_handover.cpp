// SPDX-FileCopyrightText: © 2026 TheHPXProject
//
// SPDX-License-Identifier: Apache-2.0

#include "replay_handover.hpp"

#include <array>
#include <random>

#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt_stl/assert.hpp>

#include "impl/allocator/allocator.hpp"
#include "impl/context/metal_context.hpp"
#include "impl/context/metal_env_impl.hpp"
#include "impl/dispatch/command_queue_common.hpp"
#include "impl/dispatch/dispatch_mem_map.hpp"
#include "impl/dispatch/host_cq.hpp"
#include "impl/dispatch/topology.hpp"
#include "impl/trace/dispatch.hpp"
#include "tt_metal/distributed/fd_mesh_command_queue.hpp"
#include "tt_metal/distributed/mesh_device_impl.hpp"
#include "tt_metal/replay/journal.hpp"

namespace tt::tt_metal::replay {

namespace {

// The single device of mesh_device, and its command queue cq_id.
std::pair<IDevice*, distributed::FDMeshCommandQueue*> device_and_queue(
    distributed::MeshDevice& mesh_device, uint8_t cq_id) {
    const auto devices = mesh_device.get_devices();
    TT_FATAL(devices.size() == 1, "A replayer takes over the queue of one device, the mesh has {}", devices.size());
    auto* queue = dynamic_cast<distributed::FDMeshCommandQueue*>(&mesh_device.mesh_command_queue(cq_id));
    TT_FATAL(queue != nullptr, "A replayer takes over a fast-dispatch command queue");
    return {devices.front(), queue};
}

}  // namespace

Handover hand_over(distributed::MeshDevice& mesh_device, uint8_t cq_id) {
    auto [device, queue] = device_and_queue(mesh_device, cq_id);
    queue->finish();

    HostCq& cq = host_cq(*device, cq_id);
    CqBacking& backing = cq.backing();
    TT_FATAL(backing.is_dram_backed(), "A replayer writes command queues in DRAM: set TT_METAL_DRAM_BACKED_CQ=1");
    MetalContext& ctx = backing.context();
    const auto& hal = backing.env().get_hal();
    const auto& mem_map = ctx.dispatch_mem_map();
    const auto& allocator = device->allocator_impl();

    Handover handover;

    // The device: its DRAM banks as FDMeshCommandQueue::enqueue_command_list_patch() finds them, and what the commands
    // depend on. tt-metal's virtual coordinates are the translated ones the replayer uses.
    handover.device.arch = static_cast<uint32_t>(mesh_device.arch());
    const uint32_t num_banks = allocator->get_num_banks(BufferType::DRAM);
    for (uint32_t bank = 0; bank < num_banks; ++bank) {
        const CoreCoord core = device->virtual_core_from_logical_core(
            device->logical_core_from_dram_channel(allocator->get_dram_channel_from_bank_id(bank)), CoreType::DRAM);
        handover.device.dram_banks.push_back({
            .noc_x = static_cast<uint32_t>(core.x),
            .noc_y = static_cast<uint32_t>(core.y),
            .noc_xy = device->get_noc_unicast_encoding(k_dispatch_downstream_noc, core),
            .offset = allocator->get_bank_offset(BufferType::DRAM, bank),
        });
    }
    handover.device.dram_alignment = hal.get_alignment(HalMemType::DRAM);
    handover.device.max_prefetch_command_size = mem_map.max_prefetch_command_size();
    handover.device.replay =
        trace_dispatch::make_replay_settings(&mesh_device, cq, mesh_device.impl().get_sub_device_ids());

    // The queue, as DramCqBacking lays it out: in the bank CqBacking::kDramBankId, which is dram_banks[0].
    const auto fetch_queue = backing.fetch_queue(cq_id);
    const DramBank& cq_bank = handover.device.dram_banks.at(CqBacking::kDramBankId);
    // Every host address type has a slot of the host's alignment, of which ISSUE_Q_WR uses one word. The second half of
    // that slot holds the replayer's marker.
    const uint32_t issue_q_wr_addr = mem_map.get_host_command_queue_addr(CommandQueueHostAddrType::ISSUE_Q_WR);
    const uint32_t slot_size =
        issue_q_wr_addr - mem_map.get_host_command_queue_addr(CommandQueueHostAddrType::ISSUE_Q_RD);
    const uint32_t marker_addr = issue_q_wr_addr + slot_size / 2;
    TT_FATAL(
        slot_size / 2 >= sizeof(uint32_t) && marker_addr % hal.get_write_alignment(HalMemType::DRAM) == 0,
        "No room for a marker the dispatcher can write, in a slot of {} B",
        slot_size);
    // The replayer's journal, at the end of the completion queue: a replayer reads nothing back, so nobody writes there
    // until the queue is taken back, and what the runtime had there it has read (finish() above).
    const SystemMemoryCQInterface& interface = cq.cq_interface();
    const uint32_t journal_addr = (interface.completion_fifo_limit << 4) - Journal::size_B;
    TT_FATAL(
        interface.command_completion_region_size >= Journal::size_B &&
            journal_addr % hal.get_alignment(HalMemType::DRAM) == 0,
        "No room for a journal in a completion queue of {} B",
        interface.command_completion_region_size);
    // Records of an earlier handover must not be there any more, and the new session tells them apart as well
    const std::array<uint32_t, Journal::size_B / sizeof(uint32_t)> cleared{};
    auto& cluster = backing.env().get_cluster();
    const uint32_t dram_channel = allocator->get_dram_channel_from_bank_id(CqBacking::kDramBankId);
    cluster.write_dram_vec(cleared.data(), sizeof(cleared), device->id(), dram_channel, journal_addr);
    cluster.dram_barrier(device->id());
    std::random_device random;
    const uint64_t session = uint64_t{random()} << 32 | random();

    handover.cq = CommandQueueSettings{
        .cq_id = cq_id,
        .dram_noc_x = cq_bank.noc_x,
        .dram_noc_y = cq_bank.noc_y,
        .cq_size = backing.cq_size(),
        .cq_start = mem_map.get_host_command_queue_addr(CommandQueueHostAddrType::UNRESERVED),
        .dram_base = static_cast<uint32_t>(hal.get_dev_addr(HalDramMemAddrType::DRAM_BACKED_COMMAND_QUEUES)),
        .issue_alignment = backing.issue_alignment(),
        .issue_q_wr_addr = issue_q_wr_addr,
        .prefetcher_noc_x = static_cast<uint32_t>(fetch_queue.prefetcher_core.x),
        .prefetcher_noc_y = static_cast<uint32_t>(fetch_queue.prefetcher_core.y),
        .fetch_queue = fetch_queue.layout,
        .prefetch_q_rd_addr = mem_map.get_device_command_queue_addr(CommandQueueDeviceAddrType::PREFETCH_Q_RD, cq_id),
        .marker_addr = marker_addr,
        .journal_addr = journal_addr,
        .session = session,
    };

    // Where the runtime left the queue and the workers.
    handover.cq_state = CommandQueueState{
        .issue_fifo_wr_ptr = cq.cq_interface().issue_fifo_wr_ptr,
        .issue_fifo_wr_toggle = cq.cq_interface().issue_fifo_wr_toggle,
        .fetch_queue = fetch_queue.state,
    };
    handover.workers = WorkerState{
        .expected_num_workers_completed = queue->expected_num_workers_completed(),
        .launch_message_buffer_state = queue->worker_launch_message_buffer_state(),
    };
    return handover;
}

void take_back(
    distributed::MeshDevice& mesh_device, uint8_t cq_id, const CommandQueueState& cq_state, const WorkerState& workers) {
    auto [device, queue] = device_and_queue(mesh_device, cq_id);
    HostCq& cq = host_cq(*device, cq_id);
    cq.set_issue_queue_write_ptr(cq_state.issue_fifo_wr_ptr, cq_state.issue_fifo_wr_toggle);
    cq.backing().set_fetch_queue_state(cq_id, cq_state.fetch_queue);
    queue->take_back_worker_state(workers.expected_num_workers_completed, workers.launch_message_buffer_state);
}

}  // namespace tt::tt_metal::replay
