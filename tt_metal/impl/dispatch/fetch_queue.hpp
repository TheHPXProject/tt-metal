// SPDX-FileCopyrightText: © 2026 TheHPXProject
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

namespace tt::tt_metal {

// The prefetcher's fetch queue, seen from the host that writes it: a ring of entries in the prefetcher's L1, one per
// command in the issue queue, each holding the command's size. Only the ring arithmetic and the entry format, from
// plain values; reading and writing the prefetcher's L1 are the caller's. DeviceCqBacking uses it, and so does a
// replayer of command lists without tt-metal's host runtime.
struct FetchQueueLayout {
    // L1 address of the first entry: CommandQueueDeviceAddrType::UNRESERVED of the CQ
    uint32_t base = 0;
    // past the last entry: base + DispatchMemMap::prefetch_q_entries() * entry_size_B
    uint32_t limit = 0;
    // DispatchMemMap::prefetch_q_entry_size_bytes(): 2, or 4 for a cached fetch queue
    uint32_t entry_size_B = 0;
    // DispatchMemMap::max_prefetch_command_size()
    uint32_t max_command_size_B = 0;
    // DispatchMemMap::prefetch_q_cached(): the prefetcher polls the queue through its cache, and entries carry a phase
    bool cached = false;
};

// Where the writer is: kept by the writer, so that another writer can take over the queue where this one left it.
struct FetchQueueState {
    // L1 address of the next entry
    uint32_t write_ptr = 0;
    // how far the writer may write: the prefetcher's read pointer (CommandQueueDeviceAddrType::PREFETCH_Q_RD) as last
    // read, or the limit before the first lap
    uint32_t fence = 0;
    // phase bit of the current lap. The ring starts zeroed, which reads as phase 0, so the first lap writes phase 1.
    uint32_t phase = 1;
};

class FetchQueueWriter {
public:
    FetchQueueWriter() = default;

    // A fetch queue that nothing has been written to yet.
    explicit FetchQueueWriter(const FetchQueueLayout& layout);

    // A fetch queue that another writer has written up to state.
    FetchQueueWriter(const FetchQueueLayout& layout, const FetchQueueState& state);

    const FetchQueueLayout& layout() const { return layout_; }

    const FetchQueueState& state() const { return state_; }

    // L1 address of the next entry.
    uint32_t write_ptr() const { return state_.write_ptr; }

    // No room for an entry: the writer has caught up with the prefetcher's read pointer as last read. The caller reads
    // it again and passes it to set_read_ptr() until there is room.
    bool full() const { return state_.write_ptr == state_.fence; }

    void set_read_ptr(uint32_t read_ptr) { state_.fence = read_ptr; }

    // At the limit, moves to the base, and flips the phase of a cached fetch queue. Returns whether it did; full() must
    // be checked again then.
    bool wrap();

    // The entry for a command of command_size_B bytes. With stall_prefetcher, the prefetcher won't fetch past it.
    uint32_t entry(uint32_t command_size_B, bool stall_prefetcher) const;

    // Moves past the entry just written.
    void advance() { state_.write_ptr += layout_.entry_size_B; }

private:
    FetchQueueLayout layout_;
    FetchQueueState state_;
};

}  // namespace tt::tt_metal
