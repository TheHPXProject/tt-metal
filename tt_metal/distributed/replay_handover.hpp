// SPDX-FileCopyrightText: © 2026 TheHPXProject
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "tt_metal/replay/command_queue.hpp"
#include "tt_metal/replay/device_settings.hpp"

namespace tt::tt_metal::distributed {
class MeshDevice;
}

// Handing a command queue of an opened device to tt_metal_replay, a writer outside this runtime, and taking it back.
namespace tt::tt_metal::replay {

// What a replayer needs to know of the device and the queue, and where this runtime left them.
struct Handover {
    DeviceSettings device;
    CommandQueueSettings cq;
    CommandQueueState cq_state;
    WorkerState workers;
};

// Hands command queue cq_id of mesh_device, a single device with its command queues in DRAM
// (TT_METAL_DRAM_BACKED_CQ), to a replayer. Finishes the queue first. The runtime must not use the queue until
// take_back().
Handover hand_over(distributed::MeshDevice& mesh_device, uint8_t cq_id);

// Takes command queue cq_id back where a replayer left it.
void take_back(
    distributed::MeshDevice& mesh_device, uint8_t cq_id, const CommandQueueState& cq_state, const WorkerState& workers);

}  // namespace tt::tt_metal::replay
