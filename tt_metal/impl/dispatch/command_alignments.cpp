// SPDX-FileCopyrightText: © 2026 TheHPXProject
//
// SPDX-License-Identifier: Apache-2.0

#include "command_alignments.hpp"

#include "device_command.hpp"
#include "impl/context/metal_context.hpp"

namespace tt::tt_metal {

CommandAlignments command_alignments(const MetalContext& ctx) {
    return {.pcie = ctx.hal().get_alignment(HalMemType::HOST), .l1 = ctx.hal().get_alignment(HalMemType::L1)};
}

// The constructors of DeviceCommand that take a MetalContext are here, with the host runtime, and not in
// device_command.cpp: its explicit instantiation of DeviceCommand would otherwise pull them, and with them
// MetalContext, into code built without the runtime.
template <bool hugepage_write>
DeviceCommand<hugepage_write>::DeviceCommand(MetalContext& ctx) : DeviceCommand(command_alignments(ctx)) {}

template <bool hugepage_write>
DeviceCommand<hugepage_write>::DeviceCommand(MetalContext& ctx, void* cmd_region, uint32_t cmd_sequence_sizeB) :
    DeviceCommand(command_alignments(ctx), cmd_region, cmd_sequence_sizeB) {}

template <bool hugepage_write>
template <bool hp_w, typename std::enable_if_t<!hp_w, int>>
DeviceCommand<hugepage_write>::DeviceCommand(MetalContext& ctx, uint32_t cmd_sequence_sizeB) :
    DeviceCommand(command_alignments(ctx), cmd_sequence_sizeB) {}

template DeviceCommand<true>::DeviceCommand(MetalContext&);
template DeviceCommand<false>::DeviceCommand(MetalContext&);
template DeviceCommand<true>::DeviceCommand(MetalContext&, void*, uint32_t);
template DeviceCommand<false>::DeviceCommand(MetalContext&, void*, uint32_t);
template DeviceCommand<false>::DeviceCommand(MetalContext&, uint32_t);

}  // namespace tt::tt_metal
