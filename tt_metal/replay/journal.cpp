// SPDX-FileCopyrightText: © 2026 TheHPXProject
//
// SPDX-License-Identifier: Apache-2.0

#include "journal.hpp"

#include <algorithm>
#include <chrono>
#include <sstream>
#include <vector>

#include <tt_stl/assert.hpp>

namespace tt::tt_metal::replay {

namespace {

constexpr uint32_t kMagic = 0x4c4a5254;  // "TRJL"
constexpr size_t kSubDevices = DispatchSettings::DISPATCH_MESSAGE_ENTRIES;
// magic, session (2), owner (4), number, given back, queue (2), fetch queue (3), marker (2), workers (3 for each
// sub-device), checksum
constexpr size_t kWords = 17 + 3 * kSubDevices;
static_assert(kWords * sizeof(uint32_t) <= Journal::place_size_B);
using Words = std::array<uint32_t, kWords>;

// For checksum(), which takes the four bytes of a word at once: table n has the checksum of each byte with n zero bytes
// behind it.
constexpr auto kChecksumTables = [] {
    std::array<std::array<uint32_t, 256>, 4> tables{};
    for (uint32_t byte = 0; byte < 256; ++byte) {
        uint32_t crc = byte;
        for (int bit = 0; bit < 8; ++bit) {
            crc = (crc >> 1) ^ ((crc & 1u) != 0 ? 0xedb88320u : 0u);
        }
        tables[0][byte] = crc;
    }
    for (size_t n = 1; n < tables.size(); ++n) {
        for (size_t byte = 0; byte < 256; ++byte) {
            const uint32_t crc = tables[n - 1][byte];
            tables[n][byte] = (crc >> 8) ^ tables[0][crc & 0xffu];
        }
    }
    return tables;
}();

// CRC-32 (as zlib's) of the words before the last. Not a sum: words that are partly old and partly new must not pass.
// With tables, as it is computed for each command: bit by bit it takes a good part of the time to write one. The values
// must not change: a record can be read by a program built from another version.
uint32_t checksum(const Words& words) {
    uint32_t crc = ~0u;
    for (size_t i = 0; i + 1 < words.size(); ++i) {
        crc ^= words[i];
        crc = kChecksumTables[3][crc & 0xffu] ^ kChecksumTables[2][(crc >> 8) & 0xffu] ^
              kChecksumTables[1][(crc >> 16) & 0xffu] ^ kChecksumTables[0][crc >> 24];
    }
    return ~crc;
}

uint32_t place_address(const CommandQueueSettings& settings, uint32_t place) {
    return settings.journal_addr + place * Journal::place_size_B;
}

// Whether a writer that noted this state last can have left the queue's write pointer there: where the state says, or
// after one more command, which may have wrapped to the start of the queue.
bool can_be_write_ptr(
    uint32_t write_ptr_16B, const CommandQueueState& state, const SystemMemoryCQInterface& queue, uint32_t most_B) {
    const uint32_t base = queue.issue_queue_base_16B(), limit = queue.issue_fifo_limit;
    const uint32_t most = most_B >> 4, noted = state.issue_fifo_wr_ptr;
    const bool further = write_ptr_16B >= noted && write_ptr_16B <= noted + most;
    const bool wrapped = noted + most >= limit && write_ptr_16B <= base + most;
    return write_ptr_16B >= base && write_ptr_16B < limit && (further || wrapped);
}

}  // namespace

Journal::Journal(DeviceMemory& memory, const CommandQueueSettings& settings, const QueueOwner& owner) :
    memory_(memory), settings_(settings), owner_(owner) {
    TT_FATAL(settings.journal_addr != 0, "The handover of CQ {} has no place for a journal", settings.cq_id);
}

void Journal::write(const JournalRecord& record) {
    Words words{};
    size_t n = 0;
    const auto put = [&](uint32_t value) { words[n++] = value; };
    put(kMagic);
    put(static_cast<uint32_t>(settings_.session));
    put(static_cast<uint32_t>(settings_.session >> 32));
    std::for_each(owner_.boot_id.begin(), owner_.boot_id.end(), put);
    put(record.number);
    put(record.given_back ? 1 : 0);
    put(record.state.issue_fifo_wr_ptr);
    put(record.state.issue_fifo_wr_toggle ? 1 : 0);
    put(record.state.fetch_queue.write_ptr);
    put(record.state.fetch_queue.fence);
    put(record.state.fetch_queue.phase);
    put(record.last_marker ? 1 : 0);
    put(record.last_marker.value_or(0));
    for (size_t i = 0; i < kSubDevices; ++i) {
        put(record.workers.expected_num_workers_completed[i]);
        put(record.workers.launch_message_buffer_state[i].get_mcast_wptr());
        put(record.workers.launch_message_buffer_state[i].get_unicast_wptr());
    }
    TT_FATAL(n + 1 == words.size(), "A journal record has {} words, not {}", n + 1, words.size());
    words[n] = checksum(words);
    memory_.write(
        settings_.dram_noc_x,
        settings_.dram_noc_y,
        place_address(settings_, record.number % 2),
        words.data(),
        sizeof(words));
}

std::optional<JournalRecord> Journal::read(uint32_t place) const { return read(place, /*any_owner=*/false); }

std::optional<JournalRecord> Journal::read_of_any_owner(uint32_t place) const {
    return read(place, /*any_owner=*/true);
}

std::optional<JournalRecord> Journal::read(uint32_t place, bool any_owner) const {
    Words words{};
    memory_.read(
        settings_.dram_noc_x, settings_.dram_noc_y, place_address(settings_, place), words.data(), sizeof(words));
    if (words.back() != checksum(words)) {
        return std::nullopt;
    }
    size_t n = 0;
    const auto get = [&] { return words[n++]; };
    bool ours = get() == kMagic;
    ours = get() == static_cast<uint32_t>(settings_.session) && ours;
    ours = get() == static_cast<uint32_t>(settings_.session >> 32) && ours;
    for (uint32_t id : owner_.boot_id) {
        ours = (get() == id || any_owner) && ours;
    }
    if (!ours) {
        return std::nullopt;
    }
    JournalRecord record;
    record.number = get();
    record.given_back = get() != 0;
    record.state.issue_fifo_wr_ptr = get();
    record.state.issue_fifo_wr_toggle = get() != 0;
    record.state.fetch_queue.write_ptr = get();
    record.state.fetch_queue.fence = get();
    record.state.fetch_queue.phase = get();
    const bool has_marker = get() != 0;
    const uint32_t marker = get();
    if (has_marker) {
        record.last_marker = marker;
    }
    for (size_t i = 0; i < kSubDevices; ++i) {
        record.workers.expected_num_workers_completed[i] = get();
        record.workers.launch_message_buffer_state[i].set_mcast_wptr(get());
        record.workers.launch_message_buffer_state[i].set_unicast_wptr(get());
    }
    if (record.number % 2 != place) {
        return std::nullopt;
    }
    return record;
}

TakenOver take_over(DeviceMemory& memory, const Handover& handover, const QueueOwner& owner, uint32_t time_limit_ms) {
    using clock = std::chrono::steady_clock;
    const auto& cq = handover.cq;
    const auto& layout = cq.fetch_queue;
    // What the decision below relies on: the prefetcher clears an entry that it takes, entries are written at once,
    // and it moves through the queue by the same sizes as the writer.
    TT_FATAL(!layout.cached && layout.entry_size_B == 4, "Can't take over a fetch queue of this kind");
    TT_FATAL(
        cq.issue_alignment != 0 && handover.device.replay.alignments.pcie % cq.issue_alignment == 0,
        "Commands aligned to {} B don't fill an issue queue aligned to {} B",
        handover.device.replay.alignments.pcie,
        cq.issue_alignment);

    const Journal journal(memory, cq, owner);
    const std::array<std::optional<JournalRecord>, 2> places{journal.read(0), journal.read(1)};
    TT_FATAL(
        places[0].has_value() || places[1].has_value(),
        "The journal of CQ {} has no record of this handover and program",
        cq.cq_id);
    const bool second = !places[0] || (places[1] && places[1]->number > places[0]->number);
    const JournalRecord& last = *places[second ? 1 : 0];
    const auto& before = places[second ? 0 : 1];
    // The one before may be broken: then the program died while it wrote the next record there
    TT_FATAL(
        !before || before->number + 1 == last.number,
        "The journal of CQ {} has records that don't belong together",
        cq.cq_id);
    TT_FATAL(!last.given_back, "CQ {} was given back", cq.cq_id);

    const uint32_t write_ptr = last.state.fetch_queue.write_ptr;
    TT_FATAL(
        write_ptr > layout.base && write_ptr <= layout.limit && (write_ptr - layout.base) % layout.entry_size_B == 0,
        "The journal of CQ {} names no entry of the fetch queue",
        cq.cq_id);
    // A device that was opened again since usually has its write pointer somewhere else. Not always: that nobody has
    // opened it is up to the caller. Near the older record is right as well: whoever goes on from it moves the pointer
    // before the next record is written.
    const SystemMemoryCQInterface queue(
        /*channel=*/0, cq.cq_id, cq.cq_size, cq.cq_start, cq.issue_alignment, cq.dram_base);
    const uint32_t most_B = layout.max_command_size_B;
    uint32_t queue_write_ptr = 0;
    memory.read(
        cq.dram_noc_x, cq.dram_noc_y, queue.offset + cq.issue_q_wr_addr, &queue_write_ptr, sizeof(queue_write_ptr));
    TT_FATAL(
        can_be_write_ptr(queue_write_ptr, last.state, queue, most_B) ||
            (before && can_be_write_ptr(queue_write_ptr, before->state, queue, most_B)),
        "The write pointer of CQ {} is {}, which isn't where its journal ends, at {}: the device was opened again",
        cq.cq_id,
        queue_write_ptr,
        last.state.issue_fifo_wr_ptr);

    const uint32_t entry_addr = write_ptr - layout.entry_size_B;
    const uint32_t entry_before = (entry_addr == layout.base ? layout.limit : entry_addr) - layout.entry_size_B;

    struct Seen {
        uint32_t entry = 0;
        uint32_t read_ptr = 0;
    };
    // The prefetcher clears the entry, then moves its read pointer to it. So the entry is read first: if it is clear
    // because it was taken, the read pointer follows at once.
    const auto look = [&] {
        Seen seen;
        memory.read(cq.prefetcher_noc_x, cq.prefetcher_noc_y, entry_addr, &seen.entry, sizeof(seen.entry));
        memory.fence();
        memory.read(
            cq.prefetcher_noc_x, cq.prefetcher_noc_y, cq.prefetch_q_rd_addr, &seen.read_ptr, sizeof(seen.read_ptr));
        memory.fence();
        return seen;
    };
    // Directly before the answer: everything it relies on is still as it was. Else somebody else uses the queue, for
    // instance a host that has opened the device again meanwhile.
    const auto check_unchanged = [&] {
        for (uint32_t place = 0; place != 2; ++place) {
            const auto now = journal.read(place);
            TT_FATAL(
                now.has_value() == places[place].has_value() &&
                    (!now || (now->number == places[place]->number && now->given_back == places[place]->given_back)),
                "The journal of CQ {} has changed meanwhile: somebody else uses the queue",
                cq.cq_id);
        }
        uint32_t write_ptr_now = 0;
        memory.read(
            cq.dram_noc_x, cq.dram_noc_y, queue.offset + cq.issue_q_wr_addr, &write_ptr_now, sizeof(write_ptr_now));
        TT_FATAL(
            write_ptr_now == queue_write_ptr,
            "The write pointer of CQ {} has moved meanwhile: somebody else uses the queue",
            cq.cq_id);
    };
    const auto start = clock::now();
    const auto wait_for = [&](std::chrono::milliseconds time) {
        const auto until = clock::now() + time;
        do {
            memory.yield();
        } while (clock::now() < until);
    };

    while (true) {
        const Seen seen = look();
        if (seen.entry == 0 && seen.read_ptr == entry_addr) {
            check_unchanged();
            return {.record = last, .last_published = true};
        }
        if (seen.entry == 0 && seen.read_ptr == entry_before) {
            // Never published, or the prefetcher is between its two writes just now
            wait_for(std::chrono::milliseconds(1));
            const Seen again = look();
            if (again.entry == 0 && again.read_ptr == entry_before) {
                TT_FATAL(before.has_value(), "The journal of CQ {} has lost the record that is needed", cq.cq_id);
                check_unchanged();
                return {.record = *before, .last_published = false};
            }
        }
        TT_FATAL(
            clock::now() - start < std::chrono::milliseconds(time_limit_ms),
            "The prefetcher of CQ {} doesn't reach the last entry noted, at {:#x}: its read pointer is {:#x}",
            cq.cq_id,
            entry_addr,
            seen.read_ptr);
        memory.yield();
    }
}

bool is_unused(DeviceMemory& memory, const Handover& handover) {
    const auto& cq = handover.cq;
    TT_FATAL(cq.journal_addr != 0, "The handover of CQ {} has no place for a journal", cq.cq_id);
    std::vector<uint32_t> words(Journal::size_B / sizeof(uint32_t), 1);
    memory.read(cq.dram_noc_x, cq.dram_noc_y, cq.journal_addr, words.data(), Journal::size_B);
    if (std::any_of(words.begin(), words.end(), [](uint32_t word) { return word != 0; })) {
        return false;
    }
    check_queue(memory, handover);
    return true;
}

bool nothing_queued(DeviceMemory& memory, const Handover& handover) {
    if (is_unused(memory, handover)) {
        return true;
    }
    // Record 1 is written before the device learns of the first command, into the other place, clear until then
    const auto& cq = handover.cq;
    std::array<uint32_t, Journal::place_size_B / sizeof(uint32_t)> other{};
    memory.read(cq.dram_noc_x, cq.dram_noc_y, cq.journal_addr + Journal::place_size_B, other.data(), sizeof(other));
    if (std::any_of(other.begin(), other.end(), [](uint32_t word) { return word != 0; })) {
        return false;
    }
    const auto record = Journal(memory, cq, QueueOwner{}).read_of_any_owner(0);
    if (!record || record->number != 0 || record->given_back) {
        return false;
    }
    check_queue(memory, handover);  // the first command moves the queue before its record is written
    return true;
}

void check_given_back(DeviceMemory& memory, const Handover& handed_over, const Handover& back) {
    const auto& cq = handed_over.cq;
    TT_FATAL(same_device(handed_over, back), "What came back is of another device, queue or session");
    check_queue(memory, back);

    // close_journal() notes it in both places. One is enough, but they must not say different things
    const Journal journal(memory, cq, QueueOwner{});
    const auto file = [](const Handover& handover) {
        std::ostringstream out;
        save_handover(handover, out);
        return out.str();
    };
    bool noted = false;
    for (uint32_t place = 0; place != 2; ++place) {
        const auto record = journal.read_of_any_owner(place);
        if (!record) {
            continue;
        }
        TT_FATAL(record->given_back, "The journal of CQ {} doesn't say that it was given back", cq.cq_id);
        Handover on_device = back;
        on_device.cq_state = record->state;
        on_device.workers = record->workers;
        TT_FATAL(
            file(on_device) == file(back),
            "What came back for CQ {} isn't what its journal says: the file is damaged, or of another time",
            cq.cq_id);
        noted = true;
    }
    TT_FATAL(noted, "The journal of CQ {} doesn't say that it was given back", cq.cq_id);
}

}  // namespace tt::tt_metal::replay
