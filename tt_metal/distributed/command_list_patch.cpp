// SPDX-FileCopyrightText: © 2026 TheHPXProject
//
// SPDX-License-Identifier: Apache-2.0

#include "command_list_patch.hpp"

#include <algorithm>

#include "tt_metal/impl/dispatch/command_sink.hpp"
#include "tt_metal/impl/dispatch/device_command.hpp"
#include "tt_metal/impl/dispatch/device_command_calculator.hpp"
#include "tt_metal/impl/dispatch/kernels/cq_commands.hpp"

namespace tt::tt_metal::command_list_patch {

void capture_target_windows(
    StreamWindows& windows,
    uint32_t window_size,
    ttsl::Span<const uint32_t> stream,
    uint32_t stream_offset,
    uint32_t num_words) {
    const uint32_t window_words = window_size / sizeof(uint32_t);
    const uint32_t end = stream_offset + num_words * sizeof(uint32_t);
    for (uint32_t offset = stream_offset - stream_offset % window_size; offset < end; offset += window_size) {
        auto [it, inserted] = windows.try_emplace(offset);
        if (!inserted) {
            continue;
        }
        it->second.assign(window_words, 0);
        const size_t first_word = offset / sizeof(uint32_t);
        if (first_word < stream.size()) {
            const size_t count = std::min<size_t>(window_words, stream.size() - first_word);
            std::copy_n(stream.begin() + first_word, count, it->second.begin());
        }
    }
}

void stage_patch_words(
    StagedWindows& staged,
    uint32_t window_size,
    size_t stream,
    uint32_t stream_offset,
    ttsl::Span<const uint32_t> words,
    const std::function<const std::vector<uint32_t>&(size_t stream, uint32_t window_offset)>& current_window) {
    for (uint32_t i = 0; i < words.size(); ++i) {
        const uint32_t offset = stream_offset + i * sizeof(uint32_t);
        const uint32_t window_offset = offset - offset % window_size;
        auto [window, inserted] = staged.try_emplace({stream, window_offset});
        if (inserted) {
            window->second = current_window(stream, window_offset);
        }
        window->second[(offset - window_offset) / sizeof(uint32_t)] = words[i];
    }
}

void write_patch_commands(
    CommandSink& sink,
    const CommandAlignments& alignments,
    uint32_t max_command_size,
    const std::vector<PatchWrite>& writes) {
    const uint32_t stall_size = [&] {
        DeviceCommandCalculator calculator(alignments);
        calculator.add_dispatch_wait_with_prefetch_stall();
        return calculator.write_offset_bytes();
    }();
    // Writes writes[begin, end) as one fetch-queue entry.
    auto enqueue_patch_batch = [&](size_t begin, size_t end, uint32_t write_bytes, bool append_stall) {
        const uint32_t cmd_sequence_sizeB = write_bytes + (append_stall ? stall_size : 0);
        void* cmd_region = sink.issue_queue_reserve(cmd_sequence_sizeB);
        HugepageDeviceCommand command_sequence(alignments, cmd_region, cmd_sequence_sizeB);
        for (size_t i = begin; i < end; ++i) {
            const PatchWrite& write = writes[i];
            command_sequence.add_dispatch_write_linear<true, true>(
                0, write.noc_xy, write.address, write.words.size() * sizeof(uint32_t), write.words.data());
        }
        if (append_stall) {
            command_sequence.add_dispatch_wait_with_prefetch_stall(CQ_DISPATCH_CMD_WAIT_FLAG_BARRIER, 0, 0, 0);
        }
        sink.publish(cmd_sequence_sizeB);
    };
    // Pack writes into batches no larger than max_command_size. The last batch also carries the stall.
    size_t batch_begin = 0;
    uint32_t batch_bytes = 0;
    for (size_t i = 0; i < writes.size(); ++i) {
        const uint32_t bytes = [&] {
            DeviceCommandCalculator calculator(alignments);
            calculator.add_dispatch_write_linear<true, true>(writes[i].words.size() * sizeof(uint32_t));
            return calculator.write_offset_bytes();
        }();
        const bool batch_has_writes = i > batch_begin;
        const bool write_overflows_batch = [&] {
            const bool is_last_patch = i == writes.size() - 1;
            const uint32_t required_stall_bytes = is_last_patch ? stall_size : 0;
            return batch_bytes + bytes + required_stall_bytes > max_command_size;
        }();
        if (batch_has_writes && write_overflows_batch) {
            enqueue_patch_batch(batch_begin, i, batch_bytes, /*append_stall=*/false);
            batch_begin = i;
            batch_bytes = 0;
        }
        batch_bytes += bytes;
    }
    enqueue_patch_batch(batch_begin, writes.size(), batch_bytes, /*append_stall=*/true);
}

}  // namespace tt::tt_metal::command_list_patch
