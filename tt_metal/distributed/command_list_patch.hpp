// SPDX-FileCopyrightText: © 2026 TheHPXProject
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <functional>
#include <map>
#include <unordered_map>
#include <utility>
#include <vector>

#include <tt-metalium/vocabulary/hal_types.hpp>
#include <tt_stl/span.hpp>
#include "tt_metal/impl/dispatch/command_alignments.hpp"

namespace tt::tt_metal {
class CommandSink;
}

// How CommandList::update_args() changes a command list in DRAM, from plain values only, so that a replayer without
// tt-metal's host runtime runs the same code (see CommandList::save()). DRAM is written in aligned windows; a patch
// rewrites every window that holds a changed word, with the window's other words as they are.
// The replayer finds a parameter's places in the windows once, when it loads a list, and doesn't stage its words here:
// the windows it takes from a stream, and the commands that write them, are the same.
namespace tt::tt_metal::command_list_patch {

// The current contents of the windows of one command stream that hold parameters, by byte offset in the stream.
using StreamWindows = std::unordered_map<uint32_t, std::vector<uint32_t>>;

// Windows being patched, by (command stream, byte offset of the window in the stream), each window_size bytes.
using StagedWindows = std::map<std::pair<size_t, uint32_t>, std::vector<uint32_t>>;

// Copies the windows that hold num_words words at byte offset stream_offset out of stream into windows, by byte offset
// in the stream, unless they are there already. Words past the end of the stream are zero, the padding of the
// stream's last page.
void capture_target_windows(
    StreamWindows& windows,
    uint32_t window_size,
    ttsl::Span<const uint32_t> stream,
    uint32_t stream_offset,
    uint32_t num_words);

// Puts words at byte offset stream_offset of command stream stream into staged, starting each window that isn't staged
// yet from current_window(stream, window_offset), its present contents.
void stage_patch_words(
    StagedWindows& staged,
    uint32_t window_size,
    size_t stream,
    uint32_t stream_offset,
    ttsl::Span<const uint32_t> words,
    const std::function<const std::vector<uint32_t>&(size_t stream, uint32_t window_offset)>& current_window);

// One window to write: to NOC endpoint noc_xy at address.
struct PatchWrite {
    uint32_t noc_xy = 0;
    DeviceAddr address = 0;
    ttsl::Span<const uint32_t> words;
};

// Writes the windows through the dispatcher, as linear writes into sink, packed into fetch-queue entries of at most
// max_command_size bytes. The last entry ends with a stall of the prefetcher: it reads ahead of the dispatcher, so
// without the stall a later replay could fetch the command list before these writes land.
void write_patch_commands(
    CommandSink& sink,
    const CommandAlignments& alignments,
    uint32_t max_command_size,
    const std::vector<PatchWrite>& writes);

}  // namespace tt::tt_metal::command_list_patch
