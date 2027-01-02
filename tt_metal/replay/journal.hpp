// SPDX-FileCopyrightText: © 2026 TheHPXProject
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>

#include <tt_stl/span.hpp>

#include "command_queue.hpp"
#include "device_memory.hpp"
#include "device_settings.hpp"
#include "handover.hpp"

// Notes of where a replayer's command queue is, in the DRAM bank of the queue, so that another program can go on with
// the queue if the replayer dies without giving it back. The device must not be opened again for this.
//
// The device learns of a command only by its entry in the prefetcher's fetch queue, a single write. Before each entry
// the queue writes a record with its state as it will be after the entry. Whoever takes over finds out from the fetch
// queue whether the entry of the last record was written, and goes on from that record or from the one before.
//
// Two places are used in turn, record n in place n % 2, so that a record is still there while the next one is written.
namespace tt::tt_metal::replay {

// Where the program runs that writes the queue: the boot of its host, for instance Linux's
// /proc/sys/kernel/random/boot_id, which is a different one on each host and after each boot. A lock that shows that
// this program has ended says so only there, so take_over() refuses any other.
struct QueueOwner {
    std::array<uint32_t, 4> boot_id{};

    bool operator==(const QueueOwner&) const = default;
};

// What a record says.
struct JournalRecord {
    // counts the entries since the handover; record 0 is the state as handed over
    uint32_t number = 0;
    // the queue was given back: nobody may go on from here
    bool given_back = false;
    CommandQueueState state;
    WorkerState workers;
    // the last marker recorded with this queue, if any
    std::optional<uint32_t> last_marker;
};

class Journal {
public:
    // Bytes of each place
    static constexpr uint32_t place_size_B = 256;
    // Behind the two places, room for a note of the program that uses the queue, for whoever takes it over: what it has
    // in the device's memory, for instance. This library never writes there.
    static constexpr uint32_t note_offset_B = 2 * place_size_B;
    static constexpr uint32_t note_size_B = 512;
    // Bytes that the host reserves at CommandQueueSettings::journal_addr, and clears for each handover
    static constexpr uint32_t size_B = note_offset_B + note_size_B;

    Journal(DeviceMemory& memory, const CommandQueueSettings& settings, const QueueOwner& owner);

    // Not fenced: the caller's fence before the entry covers it.
    void write(const JournalRecord& record);

    // The record in a place, if it is whole, and of this session and owner.
    std::optional<JournalRecord> read(uint32_t place) const;
    // The same of any owner: for the host, which doesn't know on which node the queue was used
    std::optional<JournalRecord> read_of_any_owner(uint32_t place) const;

private:
    std::optional<JournalRecord> read(uint32_t place, bool any_owner) const;

    DeviceMemory& memory_;
    CommandQueueSettings settings_;
    QueueOwner owner_;
};

// Where a queue goes on
struct TakenOver {
    JournalRecord record;
    // Whether the last command its writer had noted was published
    bool last_published = false;
};

// Finds out where the program `owner` left the queue of this handover. Only reads. That program must have ended, and
// its writes must have arrived, and the host must not have opened the device again: this can't be checked here, and two
// writers hang the device. After a new opening the records of the last one are still there until hand_over() clears
// them, and the queue can be in the same place.
//
// Waits, in DeviceMemory::yield(), while the prefetcher works. Throws if that takes longer than time_limit_ms, or if
// anything is in doubt. Then nobody may use the queue, and the device has to be opened again.
//
// To go on: CommandQueue(memory, handover.cq, taken.record, owner), then a marker, and nothing else may be written to
// the device until it is reached. Only then has everything run that the earlier program queued.
TakenOver take_over(DeviceMemory& memory, const Handover& handover, const QueueOwner& owner, uint32_t time_limit_ms);

// For the host, before it takes a queue back or closes the device. They only read, and nobody may be using the queue.
//
// Whether nobody has used the queue since it was handed over: the journal is still clear, which its first user writes
// before the first command. Throws if it is clear but the queue has moved.
bool is_unused(DeviceMemory& memory, const Handover& handover);
// Whether no command was queued since the handover, by any program: unused, or only opened, which notes record 0. Then
// nothing runs on the device. Other than the rest here it may be asked while a program has the queue, but the answer
// holds only as long as that program queues nothing. Throws if the queue has moved without a record of it.
bool nothing_queued(DeviceMemory& memory, const Handover& handover);
// Throws unless `back`, which came back for the handover `handed_over`, says what the replayer noted on the device when
// it gave the queue back. The file can be damaged or mixed up on its way, and going on from a wrong place can hang the
// device. A replayer without a journal is refused.
void check_given_back(DeviceMemory& memory, const Handover& handed_over, const Handover& back);

}  // namespace tt::tt_metal::replay
