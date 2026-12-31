// SPDX-FileCopyrightText: © 2026 TheHPXProject
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <iosfwd>
#include <string>
#include <utility>

#include <tt_stl/span.hpp>

#include "command_queue.hpp"
#include "device_memory.hpp"
#include "device_settings.hpp"
#include "program_times.hpp"

namespace tt::tt_metal::replay {

// A command queue of an opened device handed to a replayer: what it needs to know of the device and the queue, and
// where the runtime left them. tt-metal's host runtime fills it (replay::hand_over()); a replayer elsewhere reads it
// from the file save_handover() writes.
struct Handover {
    DeviceSettings device;
    CommandQueueSettings cq;
    CommandQueueState cq_state;
    WorkerState workers;
    ProgramTimesPlace program_times;  // only to read; without an address if there are none
};

// Writes handover as a flatbuffer (replay_handover.fbs, identifier "TTRH").
void save_handover(const Handover& handover, std::ostream& out);

// Reads a file of save_handover(). Fails if it isn't one, or not of this format version.
Handover load_handover(ttsl::Span<const std::byte> file);
Handover read_handover(const std::string& path);

// Whether both are of the same device, queue and session. Where the queue and the workers are may differ, and whether
// they say where the times of programs are: a replayer of an older version doesn't hand that on.
bool same_device(const Handover& a, const Handover& b);

// Where the queue is in the memory of its DRAM bank: [first, second)
std::pair<uint64_t, uint64_t> queue_region(const CommandQueueSettings& cq);

// Throws if the queue on the device isn't where the handover says: then it is an old one, of another opening of the
// device or of another run. tt-metal and the replayer both keep a copy of the write pointer next to the queue. Only
// reads.
void check_queue(DeviceMemory& memory, const Handover& handover);

// For a Blackhole p150a whose nodes run Linux in DRAM channels 4 to 7: throws unless every bank of the handover, and
// the queue's, is one of channels 0 to 3. Not for a card with a harvested channel, which has them at other coordinates;
// the handover doesn't tell.
void check_banks(const Handover& handover);

}  // namespace tt::tt_metal::replay
