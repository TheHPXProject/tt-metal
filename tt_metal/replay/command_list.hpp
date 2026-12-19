// SPDX-FileCopyrightText: © 2026 TheHPXProject
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

#include <tt_stl/span.hpp>

#include "command_queue.hpp"
#include "device_memory.hpp"
#include "device_settings.hpp"
#include "tt_metal/distributed/command_list_patch.hpp"
#include "tt_metal/impl/trace/trace_buffer.hpp"

namespace tt::tt_metal::replay {

// The new values of a command list's parameters, by name, as CmdListArgPatch has them.
struct ArgPatch {
    std::map<std::string, uint32_t> runtime_args;
    std::map<std::string, uint32_t> common_runtime_args;
    // The words EmitBindingCrtaValues() writes for a tensor: its address, then its page size or its shape, as the
    // parameter's tensor field in the image says.
    std::map<std::string, std::vector<uint32_t>> tensor_args;
};

// A command list saved by CommandList::save(), for the device of one replayer. It writes, patches and replays the list
// with tt-metal's own code for the commands (write_replay_commands(), write_patch_commands()), as CommandList does it
// from the host runtime.
class CommandList {
public:
    // Reads an image of CommandList::save() for the device at device_coord in the mesh the list was built for, (0, 0)
    // for a single device. Fails if the image isn't one, or isn't for this format version, architecture or number of
    // DRAM banks.
    CommandList(
        ttsl::Span<const std::byte> image, const DeviceSettings& device, std::vector<uint32_t> device_coord = {0, 0});

    // The command queue the list was built for.
    uint8_t cq_id() const { return cq_id_; }

    // Writes the kernel binaries and the command stream into DRAM, where save() found them, directly through memory,
    // as tt-metal's builder wrote them. Fenced at the end, so that a replay queued after it finds them.
    void write_to_device(DeviceMemory& memory) const;

    // Changes parameters, as CommandList::update_args() does: the windows of the command stream that hold them are
    // rewritten in DRAM by the dispatcher, through cq. Fails, and changes nothing, for an unknown parameter or tensor
    // words of the wrong number.
    void update_args(CommandQueue& cq, const ArgPatch& patch);

    // Replays the list through cq, as CommandList::replay() does, and moves workers past it.
    void replay(CommandQueue& cq, WorkerState& workers) const;

private:
    // An interleaved buffer in DRAM, as the image describes it.
    struct Buffer {
        uint64_t address = 0;
        uint32_t page_size = 0;
        uint32_t num_pages = 0;
    };

    // Where byte offset of buffer is: the bank it's in, and its address there, as Buffer::page_address() places pages.
    std::pair<const DramBank*, uint64_t> location_of(const Buffer& buffer, uint32_t offset) const;

    // Writes words to buffer from its start, padded with zeros to whole pages.
    void write_buffer(DeviceMemory& memory, const Buffer& buffer, const std::vector<uint32_t>& words) const;

    // A place the parameter's value goes, in the command stream.
    struct Target {
        uint32_t offset = 0;
        uint32_t num_words = 0;
    };

    DeviceSettings device_;
    uint8_t cq_id_ = 0;
    uint32_t window_size_ = 0;
    Buffer command_buffer_;
    // the command stream of this device, with the parameters' values when the list was saved
    std::vector<uint32_t> stream_;
    std::vector<std::pair<Buffer, std::vector<uint32_t>>> binaries_;
    // the parameters, by kind, with their places in this device's stream
    std::map<std::string, std::vector<Target>> runtime_targets_;
    std::map<std::string, std::vector<Target>> common_runtime_targets_;
    std::map<std::string, std::vector<Target>> tensor_targets_;
    // the current contents of the windows that hold parameters, as CommandListParameterRegistry::windows
    command_list_patch::StreamWindows windows_;
    // the workers of the list, by sub-device, and the sub-devices in the order the replay names them
    std::unordered_map<SubDeviceId, TraceWorkerDescriptor> worker_descriptors_;
    std::vector<SubDeviceId> sub_device_ids_;
};

}  // namespace tt::tt_metal::replay
