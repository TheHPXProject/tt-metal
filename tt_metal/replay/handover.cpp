// SPDX-FileCopyrightText: © 2026 TheHPXProject
//
// SPDX-License-Identifier: Apache-2.0

#include "handover.hpp"

#include <ostream>
#include <vector>

#include <flatbuffers/flatbuffers.h>
#include <tt_stl/assert.hpp>

#include "replay_handover_generated.h"

namespace tt::tt_metal::replay {

namespace fb = flatbuffer;

namespace {

// Bump when the schema changes incompatibly.
constexpr uint32_t kFormatVersion = 1;

// get(i) for each sub-device index i, as a vector for the flatbuffer.
template <typename Get>
auto per_sub_device(Get get) {
    std::vector<decltype(get(size_t{}))> values(DispatchSettings::DISPATCH_MESSAGE_ENTRIES);
    for (size_t i = 0; i < values.size(); ++i) {
        values[i] = get(i);
    }
    return values;
}

// The entries of a flatbuffer vector into a DispatchArray; fails unless there is one per sub-device index.
template <typename T, typename Vector>
DispatchArray<T> dispatch_array(const Vector* values, const char* name) {
    DispatchArray<T> result{};
    TT_FATAL(
        values != nullptr && values->size() == result.size(),
        "Handover with {} entries of {}, the replayer has {} sub-device indices",
        values == nullptr ? 0 : values->size(),
        name,
        result.size());
    for (size_t i = 0; i < result.size(); ++i) {
        result[i] = static_cast<T>(values->Get(i));
    }
    return result;
}

// The table a handover must have.
template <typename T>
const T& required(const T* value, const char* name) {
    TT_FATAL(value != nullptr, "Handover without its {}", name);
    return *value;
}

}  // namespace

void save_handover(const Handover& handover, std::ostream& out) {
    ::flatbuffers::FlatBufferBuilder fbb;
    const auto& device = handover.device;
    const auto& replay = device.replay;
    constexpr size_t n = DispatchSettings::DISPATCH_MESSAGE_ENTRIES;

    std::vector<::flatbuffers::Offset<fb::DramBank>> banks;
    for (const auto& bank : device.dram_banks) {
        banks.push_back(fb::CreateDramBank(fbb, bank.noc_x, bank.noc_y, bank.noc_xy, bank.offset));
    }
    // flatbuffers takes bools as std::vector<bool> only
    const std::vector<bool> mcast_txns = per_sub_device([&](size_t i) { return replay.has_noc_mcast_txns[i]; });
    const auto replay_settings = fb::CreateReplaySettings(
        fbb,
        replay.alignments.pcie,
        replay.alignments.l1,
        replay.dispatch_s_enabled,
        replay.distributed_dispatcher,
        fbb.CreateVector(replay.replay_go_signal.data(), n),
        fbb.CreateVector(replay.dispatch_stream_index.data(), n),
        fbb.CreateVector(replay.num_worker_cores.data(), n),
        fbb.CreateVector(mcast_txns));
    const auto device_settings = fb::CreateDeviceSettings(
        fbb,
        device.arch,
        fbb.CreateVector(banks),
        device.dram_alignment,
        device.max_prefetch_command_size,
        replay_settings);

    const auto& cq = handover.cq;
    const auto& layout = cq.fetch_queue;
    const auto cq_settings = fb::CreateCommandQueueSettings(
        fbb,
        cq.cq_id,
        cq.dram_noc_x,
        cq.dram_noc_y,
        cq.cq_size,
        cq.cq_start,
        cq.dram_base,
        cq.issue_alignment,
        cq.issue_q_wr_addr,
        cq.prefetcher_noc_x,
        cq.prefetcher_noc_y,
        fb::CreateFetchQueueLayout(
            fbb, layout.base, layout.limit, layout.entry_size_B, layout.max_command_size_B, layout.cached),
        cq.prefetch_q_rd_addr,
        cq.marker_addr,
        cq.journal_addr,
        cq.session);

    const auto& state = handover.cq_state;
    const auto cq_state = fb::CreateCommandQueueState(
        fbb,
        state.issue_fifo_wr_ptr,
        state.issue_fifo_wr_toggle,
        fb::CreateFetchQueueState(
            fbb, state.fetch_queue.write_ptr, state.fetch_queue.fence, state.fetch_queue.phase));

    const auto& workers = handover.workers;
    const auto& launch = workers.launch_message_buffer_state;
    const auto worker_state = fb::CreateWorkerState(
        fbb,
        fbb.CreateVector(workers.expected_num_workers_completed.data(), n),
        fbb.CreateVector(per_sub_device([&](size_t i) { return launch[i].get_mcast_wptr(); })),
        fbb.CreateVector(per_sub_device([&](size_t i) { return launch[i].get_unicast_wptr(); })));

    fb::FinishHandoverBuffer(
        fbb, fb::CreateHandover(fbb, kFormatVersion, device_settings, cq_settings, cq_state, worker_state));
    out.write(reinterpret_cast<const char*>(fbb.GetBufferPointer()), static_cast<std::streamsize>(fbb.GetSize()));
    TT_FATAL(out.good(), "save_handover() could not write the handover");
}

Handover load_handover(ttsl::Span<const std::byte> file) {
    const auto* data = reinterpret_cast<const uint8_t*>(file.data());
    ::flatbuffers::Verifier verifier(data, file.size());
    TT_FATAL(fb::VerifyHandoverBuffer(verifier), "Not a file of save_handover()");
    const fb::Handover& in = *fb::GetHandover(data);
    TT_FATAL(
        in.format_version() == kFormatVersion,
        "Handover of format {}, this replayer reads format {}",
        in.format_version(),
        kFormatVersion);

    Handover handover;
    const auto& device = required(in.device(), "device settings");
    const auto& replay = required(device.replay(), "replay settings");
    handover.device.arch = device.arch();
    if (device.dram_banks() != nullptr) {
        for (const auto* bank : *device.dram_banks()) {
            handover.device.dram_banks.push_back(
                {.noc_x = bank->noc_x(), .noc_y = bank->noc_y(), .noc_xy = bank->noc_xy(), .offset = bank->offset()});
        }
    }
    TT_FATAL(!handover.device.dram_banks.empty(), "Handover without DRAM banks");
    handover.device.dram_alignment = device.dram_alignment();
    handover.device.max_prefetch_command_size = device.max_prefetch_command_size();
    auto& settings = handover.device.replay;
    settings.alignments = {.pcie = replay.pcie_alignment(), .l1 = replay.l1_alignment()};
    settings.dispatch_s_enabled = replay.dispatch_s_enabled();
    settings.distributed_dispatcher = replay.distributed_dispatcher();
    settings.replay_go_signal = dispatch_array<uint32_t>(replay.replay_go_signal(), "replay_go_signal");
    settings.dispatch_stream_index = dispatch_array<uint32_t>(replay.dispatch_stream_index(), "dispatch_stream_index");
    settings.num_worker_cores = dispatch_array<uint32_t>(replay.num_worker_cores(), "num_worker_cores");
    settings.has_noc_mcast_txns = dispatch_array<bool>(replay.has_noc_mcast_txns(), "has_noc_mcast_txns");

    const auto& cq = required(in.cq(), "command queue settings");
    const auto& layout = required(cq.fetch_queue(), "fetch queue layout");
    handover.cq = CommandQueueSettings{
        .cq_id = cq.cq_id(),
        .dram_noc_x = cq.dram_noc_x(),
        .dram_noc_y = cq.dram_noc_y(),
        .cq_size = cq.cq_size(),
        .cq_start = cq.cq_start(),
        .dram_base = cq.dram_base(),
        .issue_alignment = cq.issue_alignment(),
        .issue_q_wr_addr = cq.issue_q_wr_addr(),
        .prefetcher_noc_x = cq.prefetcher_noc_x(),
        .prefetcher_noc_y = cq.prefetcher_noc_y(),
        .fetch_queue =
            FetchQueueLayout{
                .base = layout.base(),
                .limit = layout.limit(),
                .entry_size_B = layout.entry_size(),
                .max_command_size_B = layout.max_command_size(),
                .cached = layout.cached(),
            },
        .prefetch_q_rd_addr = cq.prefetch_q_rd_addr(),
        .marker_addr = cq.marker_addr(),
        .journal_addr = cq.journal_addr(),
        .session = cq.session(),
    };

    const auto& state = required(in.cq_state(), "command queue state");
    const auto& fetch_state = required(state.fetch_queue(), "fetch queue state");
    handover.cq_state = CommandQueueState{
        .issue_fifo_wr_ptr = state.issue_fifo_wr_ptr(),
        .issue_fifo_wr_toggle = state.issue_fifo_wr_toggle(),
        .fetch_queue =
            FetchQueueState{.write_ptr = fetch_state.write_ptr(), .fence = fetch_state.fence(), .phase = fetch_state.phase()},
    };

    const auto& workers = required(in.workers(), "worker state");
    handover.workers.expected_num_workers_completed =
        dispatch_array<uint32_t>(workers.expected_num_workers_completed(), "expected_num_workers_completed");
    const auto mcast = dispatch_array<uint32_t>(workers.launch_message_mcast_wptr(), "launch_message_mcast_wptr");
    const auto unicast = dispatch_array<uint32_t>(workers.launch_message_unicast_wptr(), "launch_message_unicast_wptr");
    for (size_t i = 0; i < mcast.size(); ++i) {
        handover.workers.launch_message_buffer_state[i].set_mcast_wptr(mcast[i]);
        handover.workers.launch_message_buffer_state[i].set_unicast_wptr(unicast[i]);
    }
    return handover;
}

}  // namespace tt::tt_metal::replay
