// SPDX-FileCopyrightText: © 2026 TheHPXProject
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <vector>

namespace tt::tt_metal::distributed {
class MeshDevice;
}

// When the programs of command queue 0 ran on the device, taken by the dispatcher itself. For queues that are written
// by a replayer, where tt-metal's real-time profiler can't be used: that needs the host to read along, and makes the
// dispatcher wait if it doesn't. Here the dispatcher never waits, and the last records stay on the device.
namespace tt::tt_metal {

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

struct ProgramTimes {
    // The last ones, in their order; at most 32768
    std::vector<ProgramTime> commands;
    // All since the start, but for the dropped ones. Starts again at 0 after 2^32, and then fewer are read until the
    // ring is full again
    uint32_t recorded = 0;
    // As the dispatcher counts them
    uint32_t dropped = 0;
};

// Starts to record. mesh_device has a single device with its dispatcher on Tensix cores, and its queue has been
// finished, so that the dispatcher runs. Doesn't use the queue: a replayer may have it already, but not work with it
// yet. Ends when the device is closed. Throws if tt-metal's own real-time profiler runs (which it does by itself on
// hosts with an IOMMU), if there is no core for it, or if its kernel doesn't start; the device can be used all the same
// then, without the times.
void start_program_times(distributed::MeshDevice& mesh_device);

// What was recorded so far. The queue has to be the runtime's, with nothing in it: this uses it.
ProgramTimes read_program_times(distributed::MeshDevice& mesh_device);

}  // namespace tt::tt_metal
