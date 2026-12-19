// SPDX-FileCopyrightText: © 2026 TheHPXProject
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

namespace tt::tt_metal {

class MetalContext;

// The alignments that the sizes and offsets of dispatch commands follow, from the HAL of the device. Kept as plain
// values, so that commands can be built without a MetalContext, by a replayer of command lists that runs without
// tt-metal's host runtime (see CommandList::save()).
struct CommandAlignments {
    // HalMemType::HOST: of commands in the issue queue
    uint32_t pcie = 0;
    // HalMemType::L1: of payloads written to cores
    uint32_t l1 = 0;
};

// The alignments of the devices of ctx.
CommandAlignments command_alignments(const MetalContext& ctx);

}  // namespace tt::tt_metal
