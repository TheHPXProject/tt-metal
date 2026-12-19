// SPDX-FileCopyrightText: © 2026 TheHPXProject
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <iosfwd>

#include <tt_stl/span.hpp>

#include "command_queue.hpp"
#include "device_settings.hpp"

namespace tt::tt_metal::replay {

// A command queue of an opened device handed to a replayer: what it needs to know of the device and the queue, and
// where the runtime left them. tt-metal's host runtime fills it (replay::hand_over()); a replayer elsewhere reads it
// from the file save_handover() writes.
struct Handover {
    DeviceSettings device;
    CommandQueueSettings cq;
    CommandQueueState cq_state;
    WorkerState workers;
};

// Writes handover as a flatbuffer (replay_handover.fbs, identifier "TTRH").
void save_handover(const Handover& handover, std::ostream& out);

// Reads a file of save_handover(). Fails if it isn't one, or not of this format version.
Handover load_handover(ttsl::Span<const std::byte> file);

}  // namespace tt::tt_metal::replay
