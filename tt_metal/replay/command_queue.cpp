// SPDX-FileCopyrightText: © 2026 TheHPXProject
//
// SPDX-License-Identifier: Apache-2.0

#include "command_queue.hpp"

#include <cstring>

#include <tt-metalium/utils/math.hpp>
#include <tt_stl/assert.hpp>

namespace tt::tt_metal::replay {

namespace {

// The queue's ring as DramCqBacking builds it (DeviceCqBacking::make_cq_interfaces()), at the state handed over.
SystemMemoryCQInterface make_cq_interface(const CommandQueueSettings& settings, const CommandQueueState& state) {
    SystemMemoryCQInterface cq_interface(
        /*channel=*/0,
        settings.cq_id,
        settings.cq_size,
        settings.cq_start,
        settings.issue_alignment,
        settings.dram_base);
    cq_interface.issue_fifo_wr_ptr = state.issue_fifo_wr_ptr;
    cq_interface.issue_fifo_wr_toggle = state.issue_fifo_wr_toggle;
    return cq_interface;
}

}  // namespace

CommandQueue::CommandQueue(DeviceMemory& memory, const CommandQueueSettings& settings, const CommandQueueState& state) :
    memory_(memory),
    settings_(settings),
    cq_interface_(make_cq_interface(settings, state)),
    fetch_queue_(settings.fetch_queue, state.fetch_queue),
    issue_queue_base_(cq_interface_.issue_queue_base_16B() << 4),
    issue_queue_copy_(cq_interface_.command_issue_region_size) {
    TT_FATAL(
        state.issue_fifo_wr_ptr >= cq_interface_.issue_queue_base_16B() &&
            state.issue_fifo_wr_ptr < cq_interface_.issue_fifo_limit,
        "Write pointer {} is outside the issue queue [{}, {}) of CQ {}",
        state.issue_fifo_wr_ptr,
        cq_interface_.issue_queue_base_16B(),
        cq_interface_.issue_fifo_limit,
        settings.cq_id);
}

void* CommandQueue::issue_queue_reserve(uint32_t cmd_size_B) {
    TT_ASSERT(
        cmd_size_B <= (cq_interface_.issue_fifo_size << 4),
        "Command of {} B does not fit in issue queue {} of {} B",
        cmd_size_B,
        settings_.cq_id,
        cq_interface_.issue_fifo_size << 4);
    return host_ptr(cq_interface_.issue_queue_reserve(cmd_size_B, settings_.issue_alignment));
}

void CommandQueue::cq_write(const void* data, uint32_t size_B, uint32_t write_ptr) {
    std::memcpy(host_ptr(write_ptr), data, size_B);
}

void CommandQueue::issue_queue_push_back(uint32_t push_size_B) {
    const uint32_t start_addr = cq_interface_.issue_queue_push_back(push_size_B, settings_.issue_alignment);
    const uint32_t size_B = align(push_size_B, settings_.issue_alignment);
    // DramCqBacking::issue_queue_pushed(): the commands to DRAM, ...
    memory_.write(settings_.dram_noc_x, settings_.dram_noc_y, start_addr, host_ptr(start_addr), size_B);
    // ... and the new write pointer next to the queue, where DeviceCqBacking keeps it for hang debugging.
    const uint32_t wr_ptr_16B = cq_interface_.issue_fifo_wr_ptr;
    memory_.write(
        settings_.dram_noc_x,
        settings_.dram_noc_y,
        cq_interface_.offset + settings_.issue_q_wr_addr,
        &wr_ptr_16B,
        sizeof(wr_ptr_16B));
}

void CommandQueue::wait_for_fetch_queue_space() {
    // DeviceCqBacking::fetch_queue_reserve_back(), without its timeout: the host decides how long to wait.
    while (fetch_queue_.full()) {
        uint32_t fence = 0;
        memory_.read(
            settings_.prefetcher_noc_x, settings_.prefetcher_noc_y, settings_.prefetch_q_rd_addr, &fence, sizeof(fence));
        fetch_queue_.set_read_ptr(fence);
        if (fetch_queue_.full()) {
            memory_.yield();
        }
    }
}

void CommandQueue::fetch_queue_reserve_back() {
    wait_for_fetch_queue_space();
    // Wrap at the end of the fetch queue.
    if (fetch_queue_.wrap()) {
        wait_for_fetch_queue_space();
    }
}

void CommandQueue::fetch_queue_write(uint32_t command_size_B, bool stall_prefetcher) {
    const uint32_t entry = fetch_queue_.entry(command_size_B, stall_prefetcher);
    // The prefetcher must not see the entry before the commands it points to.
    memory_.fence();
    if (fetch_queue_.layout().entry_size_B == 2) {
        const auto entry16 = static_cast<uint16_t>(entry);
        memory_.write(
            settings_.prefetcher_noc_x, settings_.prefetcher_noc_y, fetch_queue_.write_ptr(), &entry16, sizeof(entry16));
    } else {
        memory_.write(
            settings_.prefetcher_noc_x, settings_.prefetcher_noc_y, fetch_queue_.write_ptr(), &entry, sizeof(entry));
    }
    fetch_queue_.advance();
}

CommandQueueState CommandQueue::state() const {
    return {
        .issue_fifo_wr_ptr = cq_interface_.issue_fifo_wr_ptr,
        .issue_fifo_wr_toggle = cq_interface_.issue_fifo_wr_toggle,
        .fetch_queue = fetch_queue_.state(),
    };
}

}  // namespace tt::tt_metal::replay
