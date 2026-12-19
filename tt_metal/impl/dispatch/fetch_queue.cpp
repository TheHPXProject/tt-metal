// SPDX-FileCopyrightText: © 2026 TheHPXProject
//
// SPDX-License-Identifier: Apache-2.0

#include "fetch_queue.hpp"

#include <tt_stl/assert.hpp>

#include "dispatch_settings.hpp"
#include "kernels/cq_prefetch.hpp"

namespace tt::tt_metal {

FetchQueueWriter::FetchQueueWriter(const FetchQueueLayout& layout) :
    FetchQueueWriter(layout, FetchQueueState{.write_ptr = layout.base, .fence = layout.limit}) {}

FetchQueueWriter::FetchQueueWriter(const FetchQueueLayout& layout, const FetchQueueState& state) :
    layout_(layout), state_(state) {
    TT_ASSERT(layout_.entry_size_B == 2 || layout_.entry_size_B == 4, "Fetch queue entries are 2 or 4 bytes");
    TT_ASSERT(!layout_.cached || layout_.entry_size_B == 4, "Cached fetch queue entries must be 4 bytes");
}

bool FetchQueueWriter::wrap() {
    if (state_.write_ptr != layout_.limit) {
        return false;
    }
    state_.write_ptr = layout_.base;
    if (layout_.cached) {
        state_.phase ^= 1U;
    }
    return true;
}

uint32_t FetchQueueWriter::entry(uint32_t command_size_B, bool stall_prefetcher) const {
    TT_ASSERT(
        command_size_B <= layout_.max_command_size_B,
        "Generated prefetcher command of size {} B exceeds max command size {} B",
        command_size_B,
        layout_.max_command_size_B);
    const uint32_t shift_for_msb = layout_.entry_size_B * 8 - 1;
    const uint32_t max_encodable = 1u << shift_for_msb;
    TT_ASSERT(
        (command_size_B >> DispatchSettings::PREFETCH_Q_LOG_MINSIZE) < max_encodable,
        "FetchQ command too large to represent");
    TT_ASSERT(command_size_B > 0, "Command size must be greater than 0");
    uint32_t entry_val = command_size_B >> DispatchSettings::PREFETCH_Q_LOG_MINSIZE;

    // Trace replay takes over the prefetcher's cmd_data_q, so commands fetched along with a trace command would be
    // corrupted. The stall flag, the entry's MSB, stops the prefetcher from fetching past this entry.
    if (stall_prefetcher) {
        entry_val |= 1u << shift_for_msb;
    }

    if (layout_.cached) {
        constexpr uint32_t phase_bit = PrefetchConstants::PREFETCH_Q_PHASE_BIT;
        static_assert(
            sizeof(command_size_B) * 8 - DispatchSettings::PREFETCH_Q_LOG_MINSIZE <= phase_bit,
            "FetchQ entry size field would overlap the phase bit");
        entry_val |= state_.phase << phase_bit;
    }
    return entry_val;
}

}  // namespace tt::tt_metal
