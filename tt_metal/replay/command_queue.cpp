// SPDX-FileCopyrightText: © 2026 TheHPXProject
//
// SPDX-License-Identifier: Apache-2.0

#include "command_queue.hpp"

#include "journal.hpp"

#include <cstring>

#include <tt-metalium/utils/math.hpp>
#include <tt_stl/assert.hpp>
#include "tt_metal/impl/dispatch/device_command.hpp"
#include "tt_metal/impl/dispatch/device_command_calculator.hpp"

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

CommandQueue::CommandQueue(
    DeviceMemory& memory, const CommandQueueSettings& settings, const JournalRecord& record, const QueueOwner& owner) :
    CommandQueue(memory, settings, record.state) {
    TT_FATAL(!record.given_back, "CQ {} was given back", settings.cq_id);
    last_marker_ = record.last_marker;
    journal_ = std::make_unique<Journal>(memory, settings, owner);
    record_ = std::make_unique<JournalRecord>(record);
    // For a new handover the first record, which the first command needs as the one before it. After take_over() it is
    // there already, and the same again.
    journal_->write(*record_);
    memory_.fence();
}

CommandQueue::~CommandQueue() = default;

void CommandQueue::set_workers(const WorkerState& workers) {
    if (record_) {
        record_->workers = workers;
    }
}

void CommandQueue::write_record() {
    if (!journal_) {
        return;
    }
    TT_FATAL(!record_->given_back, "CQ {} was given back", settings_.cq_id);
    FetchQueueWriter after = fetch_queue_;
    after.advance();
    ++record_->number;
    record_->state = state();
    record_->state.fetch_queue = after.state();
    record_->last_marker = last_marker_;
    journal_->write(*record_);
}

void CommandQueue::close_journal() {
    if (!journal_) {
        return;
    }
    record_->state = state();
    record_->given_back = true;
    // In both places: the runtime uses this memory again and may write over one of them
    for (int i = 0; i != 2; ++i) {
        ++record_->number;
        journal_->write(*record_);
        memory_.fence();
    }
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
    // Not left to the fence before the entry: publish() may wait for room in between, and a fence may only cover the
    // writes of the core it runs on, which can be another one after a wait.
    memory_.fence();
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
    // Here and not earlier: only now is there room for the entry. Before, the one of the last lap may still be there,
    // taken already, and would be mistaken for this one.
    write_record();
    // The prefetcher must not see the entry before the commands it points to, nor before its record.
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

uint32_t CommandQueue::read_marker() const {
    TT_FATAL(settings_.marker_addr != 0, "The handover of CQ {} has no word for markers", settings_.cq_id);
    uint32_t marker = 0;
    memory_.read(settings_.dram_noc_x, settings_.dram_noc_y, marker_address(), &marker, sizeof(marker));
    return marker;
}

uint32_t CommandQueue::record_marker(const DeviceSettings& device, const WorkerState& workers) {
    // Go on from what is in the word, so that a marker of an earlier replayer isn't taken for this one.
    const uint32_t marker = (last_marker_ ? *last_marker_ : read_marker()) + 1;

    std::vector<uint32_t> sub_devices;
    for (uint32_t i = 0; i < device.replay.num_worker_cores.size(); ++i) {
        if (device.replay.num_worker_cores[i] != 0) {
            sub_devices.push_back(i);
        }
    }
    TT_FATAL(!sub_devices.empty(), "The handover names no sub-device with worker cores");

    // The bank of the queue, in the encoding of the dispatcher's commands
    const DramBank* bank = nullptr;
    for (const DramBank& candidate : device.dram_banks) {
        if (candidate.noc_x == settings_.dram_noc_x && candidate.noc_y == settings_.dram_noc_y) {
            bank = &candidate;
            break;
        }
    }
    TT_FATAL(bank != nullptr, "The queue is in none of the DRAM banks of the handover");

    DeviceCommandCalculator calculator(device.replay.alignments);
    for (size_t i = 0; i + 1 < sub_devices.size(); ++i) {
        calculator.add_dispatch_wait();
    }
    calculator.add_dispatch_wait_with_prefetch_stall();
    calculator.add_dispatch_write_linear<true, true>(sizeof(marker));
    const uint32_t size_B = calculator.write_offset_bytes();

    void* cmd_region = issue_queue_reserve(size_B);
    HugepageDeviceCommand command_sequence(device.replay.alignments, cmd_region, size_B);
    // Wait for the workers of every sub-device, leaving their counters as they are: the next replay waits for the same.
    for (uint32_t sub_device : sub_devices) {
        const uint32_t stream = device.replay.dispatch_stream_index[sub_device];
        const uint32_t count = workers.expected_num_workers_completed[sub_device];
        if (sub_device != sub_devices.back()) {
            command_sequence.add_dispatch_wait(CQ_DISPATCH_CMD_WAIT_FLAG_WAIT_STREAM, 0, stream, count);
        } else {
            command_sequence.add_dispatch_wait_with_prefetch_stall(
                CQ_DISPATCH_CMD_WAIT_FLAG_WAIT_STREAM | CQ_DISPATCH_CMD_WAIT_FLAG_BARRIER, 0, stream, count);
        }
    }
    command_sequence.add_dispatch_write_linear<true, true>(0, bank->noc_xy, marker_address(), sizeof(marker), &marker);
    last_marker_ = marker;
    set_workers(workers);
    publish(size_B);
    return marker;
}

bool CommandQueue::marker_reached(uint32_t marker) const {
    // The word goes past markers that nobody waited for, and may wrap around.
    return static_cast<int32_t>(read_marker() - marker) >= 0;
}

void CommandQueue::wait_for_marker(uint32_t marker) const {
    while (!marker_reached(marker)) {
        memory_.yield();
    }
}

CommandQueueState CommandQueue::state() const {
    return {
        .issue_fifo_wr_ptr = cq_interface_.issue_fifo_wr_ptr,
        .issue_fifo_wr_toggle = cq_interface_.issue_fifo_wr_toggle,
        .fetch_queue = fetch_queue_.state(),
    };
}

}  // namespace tt::tt_metal::replay
