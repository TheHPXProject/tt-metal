// SPDX-FileCopyrightText: © 2026 TheHPXProject
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

#include "device_memory.hpp"
#include "device_settings.hpp"
#include "tt_metal/impl/dispatch/command_sink.hpp"
#include "tt_metal/impl/dispatch/fetch_queue.hpp"
#include "tt_metal/impl/dispatch/system_memory_cq_interface.hpp"

namespace tt::tt_metal::replay {

// One command queue of an opened device, kept in DRAM as with TT_METAL_DRAM_BACKED_CQ, seen from the host that writes
// it. The values come from tt-metal's host runtime once it has opened the device: what DramCqBacking and
// DeviceCqBacking take from DispatchMemMap, the dispatch core manager and the allocator.
struct CommandQueueSettings {
    uint8_t cq_id = 0;

    // The DRAM core of the bank that holds the command queues (CqBacking::kDramBankId), translated coordinates.
    uint32_t dram_noc_x = 0;
    uint32_t dram_noc_y = 0;

    // The queue's layout in DRAM, the arguments DramCqBacking passes to SystemMemoryCQInterface:
    // its CQ size (CqBacking::cq_size()), CommandQueueHostAddrType::UNRESERVED, the base of the DRAM region
    // (HalDramMemAddrType::DRAM_BACKED_COMMAND_QUEUES) and the issue alignment (HalMemType::DRAM).
    uint32_t cq_size = 0;
    uint32_t cq_start = 0;
    uint32_t dram_base = 0;
    uint32_t issue_alignment = 0;

    // CommandQueueHostAddrType::ISSUE_Q_WR: where the queue keeps a copy of the write pointer, for hang debugging.
    uint32_t issue_q_wr_addr = 0;

    // The prefetcher of this queue, translated coordinates, its fetch queue, and its read pointer in L1
    // (CommandQueueDeviceAddrType::PREFETCH_Q_RD).
    uint32_t prefetcher_noc_x = 0;
    uint32_t prefetcher_noc_y = 0;
    FetchQueueLayout fetch_queue;
    uint32_t prefetch_q_rd_addr = 0;

    // A word next to the queue, relative like issue_q_wr_addr, for CommandQueue::record_marker(). 0 if there is none.
    uint32_t marker_addr = 0;

    // Where a replayer notes the state of the queue (journal.hpp), an address in the queue's bank: Journal::size_B
    // bytes that nobody else uses until the queue is given back. 0 if there are none.
    uint32_t journal_addr = 0;
    // Different for each handover, so that notes of an earlier one aren't taken for this one's.
    uint64_t session = 0;
};

// Where the writer left the queue: HostCq's write pointer and DeviceCqBacking's place in the fetch queue. The runtime
// that opened the device hands it over; a replayer hands it back after its replays.
struct CommandQueueState {
    // SystemMemoryCQInterface::issue_fifo_wr_ptr, in 16 B words, and its toggle
    uint32_t issue_fifo_wr_ptr = 0;
    bool issue_fifo_wr_toggle = false;
    FetchQueueState fetch_queue;
};

struct QueueOwner;
struct JournalRecord;
class Journal;

// Writes commands into the queue through DeviceMemory, as HostCq with DramCqBacking does it: commands are assembled in
// a host copy of the issue queue, pushed to DRAM, and published with an entry in the prefetcher's fetch queue. The ring
// arithmetic is tt-metal's own (SystemMemoryCQInterface, FetchQueueWriter); only the reads and writes are this class's.
// The completion queue isn't used: replaying and patching command lists reads nothing back, and markers, which tell
// when a replay has run, are a word of their own.
class CommandQueue final : public CommandSink {
public:
    // memory must outlive this object.
    CommandQueue(DeviceMemory& memory, const CommandQueueSettings& settings, const CommandQueueState& state);

    // The same with a journal, so that another program can go on with the queue if this one dies (journal.hpp).
    // record.state is where the queue starts: with a new handover its state, workers and number 0, else what
    // take_over() returned.
    CommandQueue(
        DeviceMemory& memory,
        const CommandQueueSettings& settings,
        const JournalRecord& record,
        const QueueOwner& owner);
    ~CommandQueue() override;

    void* issue_queue_reserve(uint32_t cmd_size_B) override;
    void cq_write(const void* data, uint32_t size_B, uint32_t write_ptr) override;
    uint32_t issue_queue_write_ptr() const override { return cq_interface_.issue_fifo_wr_ptr << 4; }
    void issue_queue_push_back(uint32_t push_size_B) override;
    void fetch_queue_reserve_back() override;
    void fetch_queue_write(uint32_t command_size_B, bool stall_prefetcher) override;

    // The state of the workers after the command that is published next, for the journal. Whoever queues a command that
    // changes it calls this first.
    void set_workers(const WorkerState& workers);

    // Notes in the journal that the queue is given back, once everything queued has run: nobody can take it over then,
    // and nothing can be queued any more. Fenced.
    void close_journal();

    // Marks the end of what was queued so far: once the workers have run it, the dispatcher writes the returned number
    // to the marker word. As issue_record_event_commands() does it for events, but without the completion queue, whose
    // state belongs to the runtime that opened the device. workers is the state after the last replay.
    uint32_t record_marker(const DeviceSettings& device, const WorkerState& workers);

    // Whether the workers have run everything queued before this marker.
    bool marker_reached(uint32_t marker) const;

    // Waits for it, in DeviceMemory::yield(). The caller's host decides about a timeout.
    void wait_for_marker(uint32_t marker) const;

    const CommandQueueSettings& settings() const { return settings_; }

    // Where this queue is now, to hand it on.
    CommandQueueState state() const;

private:
    // Host pointer for an issue-queue address, as CqBacking::host_ptr().
    char* host_ptr(uint32_t cq_addr) { return issue_queue_copy_.data() + (cq_addr - issue_queue_base_); }

    // Address of the marker word in the bank of the queue.
    uint32_t marker_address() const { return cq_interface_.offset + settings_.marker_addr; }
    uint32_t read_marker() const;

    // Waits until the prefetcher has made room for one entry.
    void wait_for_fetch_queue_space();

    DeviceMemory& memory_;
    const CommandQueueSettings settings_;
    SystemMemoryCQInterface cq_interface_;
    FetchQueueWriter fetch_queue_;
    // Host copy of the issue queue, which commands are assembled in, as DramCqBacking's staging buffer.
    uint32_t issue_queue_base_ = 0;
    std::vector<char> issue_queue_copy_;
    // Notes the state after the entry that is written next.
    void write_record();

    // Only with a journal: it, and what its last record says.
    std::unique_ptr<Journal> journal_;
    std::unique_ptr<JournalRecord> record_;
    // The last marker recorded; not known before the first, as another replayer may have left one.
    std::optional<uint32_t> last_marker_;
};

}  // namespace tt::tt_metal::replay
