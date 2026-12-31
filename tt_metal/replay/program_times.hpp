// SPDX-FileCopyrightText: © 2026 TheHPXProject
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>

#include <tt_stl/span.hpp>

#include "device_memory.hpp"

// When the programs of a command queue ran on the device, noted by the dispatcher (cq_program_times.cpp), for a
// replayer to read while they run. The dispatcher never waits for a reader, and a reader never makes it wait.
namespace tt::tt_metal::replay {

// Where the records are: an address in L1 of the core at (noc_x, noc_y). Without an address, nothing is noted.
struct ProgramTimesPlace {
    uint32_t noc_x = 0;
    uint32_t noc_y = 0;
    uint32_t address = 0;
};

// One record: the time from the end of one command of dispatch_s to the end of the next. Times are the device's wall
// clock, in cycles.
struct ProgramTime {
    // When dispatch_s was done with the command before `command`. If that one started a program, this is its start.
    uint64_t start = 0;
    // When the count of workers that are done last changed, up to the end of `command`. For a program in this record
    // that is its end. The same as in the record before if it hasn't changed since, so not after `start`, and 0 before
    // the first change. The first 16 records of a full ring can have an older one.
    uint64_t end = 0;
    // The number of the program that started at `start`, as the real-time profiler has it. 0 if it has none, or if
    // `command` is another one than a go signal or a flush. If dispatch_d had to drop a number, later ones can be off.
    uint32_t program_id = 0;
    // CQDispatchCmdId of the command that ended this record. A go signal isn't always a program: the start of a replay
    // sends one, too, to reset the workers.
    uint32_t command = 0;
    uint32_t dropped = 0;  // records lost before this one, since the start
};

class ProgramTimesReader {
public:
    // The device's last records, at most, are kept there
    static constexpr uint32_t capacity = 32768;

    // memory must outlive this object. Starts with the oldest record that is still there
    ProgramTimesReader(DeviceMemory& memory, const ProgramTimesPlace& place);

    // Looks at the device: how many records there are, and what time it is there. One read of 64 B. Without a time if
    // the device was just writing it, or if nothing writes there any more.
    std::optional<uint64_t> look();

    // Records that the last look() has found and that weren't read yet
    uint64_t available() const { return recorded_ - next_; }

    // The next records, the oldest first, as many as fit into `out` and as the last look() has found: at most one read
    // for each. Returns their number. Leaves out those that may be overwritten while they are read, see lost().
    size_t read(ttsl::Span<ProgramTime> out);

    // The number of the command that the next record belongs to, counted from the start. Commands without a record
    // count as well: those that the dispatcher had to drop, once the record after them was read.
    uint64_t command() const { return next_ + dropped_; }

    // Goes on after the records that the last look() has found. Reads the last one of them, so that command() is exact.
    void skip_to_end();

    // Records that this reader was too late for
    uint64_t lost() const { return lost_; }

private:
    DeviceMemory& memory_;
    ProgramTimesPlace place_;
    uint64_t recorded_ = 0;
    uint64_t next_ = 0;
    uint64_t lost_ = 0;
    uint64_t end_ = 0;  // of the last program that a record has seen to end
    uint32_t dropped_ = 0;
};

}  // namespace tt::tt_metal::replay
