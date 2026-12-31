// SPDX-FileCopyrightText: © 2026 TheHPXProject
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <vector>

#include "tt_metal/replay/program_times.hpp"

namespace tt::tt_metal::distributed {
class MeshDevice;
}

// When the programs of command queue 0 ran on the device, taken by the dispatcher itself. For queues that are written
// by a replayer, where tt-metal's real-time profiler can't be used: that needs the host to read along, and makes the
// dispatcher wait if it doesn't. Here the dispatcher never waits, and the last records stay on the device.
namespace tt::tt_metal {

using ProgramTime = replay::ProgramTime;

struct ProgramTimes {
    // The last ones, in their order; at most 32768
    std::vector<ProgramTime> commands;
    // All since the start, but for the dropped ones. Starts again at 0 after 2^32, and then fewer are read until the
    // ring is full again
    uint32_t recorded = 0;
    // As the dispatcher counts them
    uint32_t dropped = 0;
};

// Starts to record, and returns where, for a replayer that reads the records while programs run. mesh_device has a
// single device with its dispatcher on Tensix cores, and its queue has been finished, so that the dispatcher runs.
// Doesn't use the queue: a replayer may have it already, but not work with it yet. Ends when the device is closed.
// Throws if tt-metal's own real-time profiler runs (which it does by itself on hosts with an IOMMU), if there is no
// core for it, or if its kernel doesn't start; the device can be used all the same then, without the times.
replay::ProgramTimesPlace start_program_times(distributed::MeshDevice& mesh_device);

// What was recorded so far. The queue has to be the runtime's, with nothing in it: this uses it.
ProgramTimes read_program_times(distributed::MeshDevice& mesh_device);

}  // namespace tt::tt_metal
