// SPDX-FileCopyrightText: © 2026 TheHPXProject
//
// SPDX-License-Identifier: Apache-2.0

#include "program_times.hpp"

#include <algorithm>
#include <array>
#include <cstddef>

#include <tt_stl/assert.hpp>

#include "tt_metal/impl/dispatch/kernels/program_times_ring.hpp"

namespace tt::tt_metal::replay {

namespace {

static_assert(ProgramTimesReader::capacity == PROGRAM_TIMES_CAPACITY);

// Records are copied into this many at a time
constexpr size_t kAtOnce = 32;

uint64_t time_of(const realtime_profiler_timestamp_t& stamp) { return (uint64_t{stamp.time_hi} << 32) | stamp.time_lo; }

}  // namespace

ProgramTimesReader::ProgramTimesReader(DeviceMemory& memory, const ProgramTimesPlace& place) :
    memory_(memory), place_(place) {
    TT_FATAL(place.address != 0, "The device doesn't note when programs run");
}

std::optional<uint64_t> ProgramTimesReader::look() {
    constexpr size_t words = offsetof(ProgramTimesRing, records) / sizeof(uint32_t);
    std::array<uint32_t, words> head{};
    memory_.read(place_.noc_x, place_.noc_y, place_.address, head.data(), sizeof(head));
    const auto word = [&](size_t offset) { return head[offset / sizeof(uint32_t)]; };

    // the device counts in 32 bits
    recorded_ += word(offsetof(ProgramTimesRing, written)) - static_cast<uint32_t>(recorded_);
    const uint32_t hi = word(offsetof(ProgramTimesRing, clock_hi));
    const uint32_t lo = word(offsetof(ProgramTimesRing, clock_lo));
    if (word(offsetof(ProgramTimesRing, running)) != 1 || hi != word(offsetof(ProgramTimesRing, clock_hi_again)) ||
        (hi == 0 && lo == 0)) {
        return std::nullopt;
    }
    return (uint64_t{hi} << 32) | lo;
}

void ProgramTimesReader::skip_to_end() {
    if (recorded_ != 0) {
        ProgramTime last;
        next_ = recorded_ - 1;
        read({&last, 1});
    }
}

size_t ProgramTimesReader::read(ttsl::Span<ProgramTime> out) {
    // Nobody waits for this reader, so the oldest records may go while it reads. Those of the older half are left out:
    // then the device would have to run half a ring of commands during one read
    if (available() > capacity / 2) {
        lost_ += available() - capacity / 2;
        next_ = recorded_ - capacity / 2;
    }
    size_t done = 0;
    while (done != out.size() && available() != 0) {
        const uint64_t slot = next_ % capacity;
        const size_t count = std::min({kAtOnce, out.size() - done, size_t(available()), size_t(capacity - slot)});
        std::array<realtime_profiler_record_t, kAtOnce> records;
        memory_.read(
            place_.noc_x,
            place_.noc_y,
            place_.address + offsetof(ProgramTimesRing, records) + slot * sizeof(realtime_profiler_record_t),
            records.data(),
            count * sizeof(realtime_profiler_record_t));
        for (size_t i = 0; i != count; ++i) {
            const auto& record = records[i];
            // A record in which no program was seen to complete still has the end of the one that was in its slot
            // before
            end_ = std::max(end_, time_of(record.kernel_end));
            dropped_ = record.kernel_end.header;
            out[done + i] = {
                .start = time_of(record.kernel_start),
                .end = end_,
                .program_id = record.kernel_start.id,
                .command = record.kernel_start.header,
                .dropped = dropped_,
            };
        }
        next_ += count;
        done += count;
    }
    return done;
}

}  // namespace tt::tt_metal::replay
