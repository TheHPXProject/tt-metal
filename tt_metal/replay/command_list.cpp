// SPDX-FileCopyrightText: © 2026 TheHPXProject
//
// SPDX-License-Identifier: Apache-2.0

#include "command_list.hpp"

#include <algorithm>
#include <limits>

#include <flatbuffers/flatbuffers.h>
#include <tt-metalium/serialized_descriptors/command_list_image_generated.h>
#include <tt-metalium/utils/math.hpp>
#include <tt_stl/assert.hpp>

#include "tt_metal/impl/dispatch/device_command.hpp"

namespace tt::tt_metal::replay {

namespace fb = distributed::flatbuffer;

namespace {

// The format version that CommandList::save() writes and this reader knows.
constexpr uint32_t kFormatVersion = 1;

bool range_contains(const fb::CommandListDeviceRange* range, const std::vector<uint32_t>& coord) {
    if (range == nullptr || range->start() == nullptr || range->end() == nullptr) {
        return false;
    }
    const auto* start = range->start()->values();
    const auto* end = range->end()->values();
    if (start == nullptr || end == nullptr || start->size() != coord.size() || end->size() != coord.size()) {
        return false;
    }
    for (size_t i = 0; i < coord.size(); ++i) {
        if (coord[i] < start->Get(i) || coord[i] > end->Get(i)) {
            return false;
        }
    }
    return true;
}

}  // namespace

CommandList::CommandList(
    ttsl::Span<const std::byte> image, const DeviceSettings& device, std::vector<uint32_t> device_coord) :
    device_(device) {
    const auto* data = reinterpret_cast<const uint8_t*>(image.data());
    ::flatbuffers::Verifier verifier(data, image.size());
    TT_FATAL(fb::VerifyCommandListImageBuffer(verifier), "Not an image of CommandList::save()");
    const fb::CommandListImage& list = *fb::GetCommandListImage(data);
    TT_FATAL(
        list.format_version() == kFormatVersion,
        "Command-list image of format {}, this replayer reads format {}",
        list.format_version(),
        kFormatVersion);
    TT_FATAL(list.arch() == device_.arch, "Command-list image for arch {}, the device is {}", list.arch(), device_.arch);
    TT_FATAL(
        list.num_dram_banks() == device_.dram_banks.size(),
        "Command-list image for {} DRAM banks, the device has {}",
        list.num_dram_banks(),
        device_.dram_banks.size());
    TT_FATAL(
        list.command_buffer() != nullptr && list.streams() != nullptr && list.workers() != nullptr,
        "Command-list image without its command buffer, streams or workers");

    cq_id_ = list.cq_id();
    window_size_ = list.patch_window_size();
    TT_FATAL(
        window_size_ != 0 && window_size_ % sizeof(uint32_t) == 0 && window_size_ % device_.dram_alignment == 0,
        "Patch window of {} B doesn't fit DRAM alignment {} B",
        window_size_,
        device_.dram_alignment);
    const auto& command_buffer = *list.command_buffer();
    command_buffer_ = {
        .address = command_buffer.address(),
        .page_size = command_buffer.page_size(),
        .num_pages = command_buffer.num_pages()};
    TT_FATAL(
        command_buffer_.page_size != 0 && command_buffer_.page_size % window_size_ == 0,
        "Command buffer pages of {} B don't hold whole patch windows of {} B",
        command_buffer_.page_size,
        window_size_);

    // This device's command stream: the one whose devices hold device_coord.
    std::optional<uint32_t> stream_index;
    for (uint32_t i = 0; i < list.streams()->size(); ++i) {
        const auto* stream = list.streams()->Get(i);
        if (range_contains(stream->devices(), device_coord)) {
            TT_FATAL(!stream_index.has_value(), "Command-list image with two streams for one device");
            stream_index = i;
            if (stream->words() != nullptr) {
                stream_.assign(stream->words()->begin(), stream->words()->end());
            }
        }
    }
    TT_FATAL(stream_index.has_value(), "Command-list image without a stream for this device");
    TT_FATAL(
        stream_.size() * sizeof(uint32_t) <= uint64_t{command_buffer_.page_size} * command_buffer_.num_pages,
        "Command stream larger than its buffer");

    if (list.binaries() != nullptr) {
        for (const auto* binaries : *list.binaries()) {
            if (!range_contains(binaries->devices(), device_coord) || binaries->buffer() == nullptr ||
                binaries->words() == nullptr) {
                continue;
            }
            const auto& buffer = *binaries->buffer();
            TT_FATAL(buffer.page_size() != 0, "Kernel binaries in a buffer with pages of 0 B");
            binaries_.emplace_back(
                Buffer{.address = buffer.address(), .page_size = buffer.page_size(), .num_pages = buffer.num_pages()},
                std::vector<uint32_t>(binaries->words()->begin(), binaries->words()->end()));
        }
    }

    // The parameters with their places in this stream, and the windows that hold them, as capture_patch_windows()
    // takes them from the stream in tt-metal's builder.
    if (list.args() != nullptr) {
        for (const auto* arg : *list.args()) {
            TT_FATAL(arg->name() != nullptr, "Command-list parameter without a name");
            auto& by_name = arg->kind() == fb::CommandListArgKind::Runtime         ? runtime_targets_
                            : arg->kind() == fb::CommandListArgKind::CommonRuntime ? common_runtime_targets_
                                                                                   : tensor_targets_;
            auto& targets = by_name[arg->name()->str()];
            if (arg->targets() == nullptr) {
                continue;
            }
            for (const auto* target : *arg->targets()) {
                if (target->stream() != *stream_index) {
                    continue;
                }
                TT_FATAL(
                    target->offset() % sizeof(uint32_t) == 0 &&
                        target->offset() + uint64_t{target->num_words()} * sizeof(uint32_t) <=
                            uint64_t{command_buffer_.page_size} * command_buffer_.num_pages,
                    "Command-list parameter '{}' outside its command buffer",
                    arg->name()->str());
                targets.push_back({.offset = target->offset(), .num_words = target->num_words()});
                command_list_patch::capture_target_windows(
                    windows_, window_size_, stream_, target->offset(), target->num_words());
            }
        }
    }

    for (const auto* workers : *list.workers()) {
        const SubDeviceId id{workers->sub_device_id()};
        TT_FATAL(
            *id < DispatchSettings::DISPATCH_MESSAGE_ENTRIES, "Command-list image names sub-device {}", *id);
        sub_device_ids_.push_back(id);
        worker_descriptors_[id] = TraceWorkerDescriptor{
            .num_completion_worker_cores = workers->num_completion_worker_cores(),
            .num_traced_programs_needing_go_signal_multicast =
                workers->num_traced_programs_needing_go_signal_multicast(),
            .num_traced_programs_needing_go_signal_unicast = workers->num_traced_programs_needing_go_signal_unicast(),
        };
    }
}

std::pair<const DramBank*, uint64_t> CommandList::location_of(const Buffer& buffer, uint32_t offset) const {
    const auto num_banks = static_cast<uint32_t>(device_.dram_banks.size());
    const uint32_t page = offset / buffer.page_size;
    const DramBank& bank = device_.dram_banks[page % num_banks];
    const uint64_t aligned_page_size = align(buffer.page_size, device_.dram_alignment);
    return {
        &bank,
        buffer.address + static_cast<uint64_t>(bank.offset) + (page / num_banks) * aligned_page_size +
            (offset % buffer.page_size)};
}

void CommandList::write_buffer(DeviceMemory& memory, const Buffer& buffer, const std::vector<uint32_t>& words) const {
    const uint64_t size_B = uint64_t{words.size()} * sizeof(uint32_t);
    TT_FATAL(
        size_B <= uint64_t{buffer.page_size} * buffer.num_pages,
        "{} B don't fit a buffer of {} pages of {} B",
        size_B,
        buffer.num_pages,
        buffer.page_size);
    // Whole pages, as tt-metal's builder writes them; the last one padded with zeros.
    std::vector<std::byte> page(buffer.page_size);
    const auto* bytes = reinterpret_cast<const std::byte*>(words.data());
    for (uint64_t offset = 0; offset < size_B; offset += buffer.page_size) {
        const uint64_t count = std::min<uint64_t>(buffer.page_size, size_B - offset);
        std::fill(std::copy_n(bytes + offset, count, page.begin()), page.end(), std::byte{0});
        const auto [bank, address] = location_of(buffer, static_cast<uint32_t>(offset));
        memory.write(bank->noc_x, bank->noc_y, address, page.data(), page.size());
    }
}

void CommandList::write_to_device(DeviceMemory& memory) const {
    for (const auto& [buffer, words] : binaries_) {
        write_buffer(memory, buffer, words);
    }
    write_buffer(memory, command_buffer_, stream_);
    memory.fence();
}

void CommandList::update_args(CommandQueue& cq, const ArgPatch& patch) {
    TT_FATAL(cq.settings().cq_id == cq_id_, "Command list built for CQ {}, patched on CQ {}", cq_id_, cq.settings().cq_id);

    // Words are applied to copies of their windows, so that a rejected patch leaves the list unchanged.
    command_list_patch::StagedWindows staged_windows;
    auto stage = [&](const Target& target, ttsl::Span<const uint32_t> words) {
        command_list_patch::stage_patch_words(
            staged_windows,
            window_size_,
            /*stream=*/0,
            target.offset,
            words,
            [&](size_t /*stream*/, uint32_t window_offset) -> const std::vector<uint32_t>& {
                return windows_.at(window_offset);
            });
    };
    auto stage_scalars = [&](const auto& values, const auto& targets_by_name, const char* kind) {
        for (const auto& [name, value] : values) {
            const auto it = targets_by_name.find(name);
            TT_FATAL(it != targets_by_name.end(), "Unknown command-list {} parameter '{}'", kind, name);
            for (const auto& target : it->second) {
                stage(target, ttsl::Span<const uint32_t>(&value, 1));
            }
        }
    };
    stage_scalars(patch.runtime_args, runtime_targets_, "runtime");
    stage_scalars(patch.common_runtime_args, common_runtime_targets_, "common-runtime");
    for (const auto& [name, words] : patch.tensor_args) {
        const auto it = tensor_targets_.find(name);
        TT_FATAL(it != tensor_targets_.end(), "Unknown command-list tensor parameter '{}'", name);
        for (const auto& target : it->second) {
            TT_FATAL(words.size() == target.num_words, "Command-list tensor parameter '{}' changed size", name);
            stage(target, words);
        }
    }
    if (staged_windows.empty()) {
        return;
    }

    // The windows to the DRAM banks their bytes are in, as FDMeshCommandQueue::enqueue_command_list_patch() does.
    std::vector<command_list_patch::PatchWrite> writes;
    writes.reserve(staged_windows.size());
    for (const auto& [key, words] : staged_windows) {
        const auto [bank, address] = location_of(command_buffer_, key.second);
        writes.push_back({.noc_xy = bank->noc_xy, .address = address, .words = words});
    }
    command_list_patch::write_patch_commands(
        cq, device_.replay.alignments, device_.max_prefetch_command_size, writes);
    for (auto& [key, words] : staged_windows) {
        windows_[key.second] = std::move(words);
    }
}

void CommandList::replay(CommandQueue& cq, WorkerState& workers) const {
    TT_FATAL(cq.settings().cq_id == cq_id_, "Command list built for CQ {}, replayed on CQ {}", cq_id_, cq.settings().cq_id);
    TT_FATAL(
        command_buffer_.address <= std::numeric_limits<uint32_t>::max(),
        "Command buffer at {:#x}, beyond what the replay command addresses",
        command_buffer_.address);
    // As FDMeshCommandQueue::submit_replay_buffer() with trace_dispatch::issue_trace_commands().
    const uint32_t size_B =
        trace_dispatch::replay_command_size(device_.replay, static_cast<uint32_t>(sub_device_ids_.size()));
    void* cmd_region = cq.issue_queue_reserve(size_B);
    HugepageDeviceCommand command_sequence(device_.replay.alignments, cmd_region, size_B);
    trace_dispatch::write_replay_commands(
        command_sequence,
        device_.replay,
        worker_descriptors_,
        sub_device_ids_,
        static_cast<uint32_t>(command_buffer_.address),
        command_buffer_.page_size,
        command_buffer_.num_pages,
        workers.expected_num_workers_completed,
        workers.launch_message_buffer_state);
    // Known before the command is published, for the queue's journal
    WorkerState after = workers;
    trace_dispatch::update_worker_state_after_replay(
        worker_descriptors_, after.launch_message_buffer_state, after.expected_num_workers_completed);
    cq.set_workers(after);
    cq.publish(size_B, /*stall_prefetcher=*/true);
    workers = after;
}

}  // namespace tt::tt_metal::replay
