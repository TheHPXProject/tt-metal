// SPDX-FileCopyrightText: © 2026 TheHPXProject
//
// SPDX-License-Identifier: Apache-2.0

// journal_check: takes a command queue over from a writer that died, after each of the 32-bit words it writes and each
// time it waits, and checks that the device still runs every command once, in order, and whole. The device is a model
// of the part that matters: the prefetcher takes entries from its fetch queue as cq_prefetch.cpp does (it clears the
// entry, then moves its read pointer, as two steps), follows the issue queue by the sizes in the entries, and runs
// commands of two kinds: numbered ones of this test, and the markers of CommandQueue::record_marker().
//
// Needs no device.

#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <exception>
#include <functional>
#include <future>
#include <map>
#include <optional>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "command_queue.hpp"
#include "device_memory.hpp"
#include "handover.hpp"
#include "journal.hpp"

namespace replay = tt::tt_metal::replay;

namespace {

// The writer dies: not a std::exception, as nothing may catch it
struct Died {};

constexpr uint32_t kDramX = 17, kDramY = 12, kPrefetcherX = 1, kPrefetcherY = 2;
constexpr uint32_t kFetchBase = 0x1000, kFetchEntries = 8, kReadPtrAddr = 0x800;
constexpr uint32_t kDramBase = 0x10000;
constexpr uint32_t kNumbered = 0xc0de0000;  // first word of a numbered command

class Device final : public replay::DeviceMemory {
public:
    explicit Device(uint32_t seed) : random_(seed) {}

    void write(uint32_t x, uint32_t, uint64_t address, const void* src, size_t size_B) override {
        for (size_t i = 0; i < size_B; i += 4) {
            die_if_due();
            uint32_t word = 0;
            std::memcpy(&word, static_cast<const char*>(src) + i, 4);
            memory_[{x, address + i}] = word;
            waited_ = 0;
            ++words_written;
        }
        run_some();
    }
    void read(uint32_t x, uint32_t, uint64_t address, void* dst, size_t size_B) override {
        for (size_t i = 0; i < size_B; i += 4) {
            const uint32_t word = at(x, address + i);
            std::memcpy(static_cast<char*>(dst) + i, &word, 4);
        }
        run_some();
    }
    void fence() override {}
    void yield() override {
        die_if_due();  // a writer can die while it waits, too
        ++words_written;
        if (while_waiting) {
            std::exchange(while_waiting, nullptr)();
        }
        if (stuck) {
            return;  // take_over() has a time limit of its own
        }
        // CommandQueue waits for room without a limit
        if (++waited_ == 100000) {
            throw std::runtime_error("a wait that never ends");
        }
        step();
    }

    uint32_t at(uint32_t x, uint64_t address) const {
        const auto it = memory_.find({x, address});
        return it == memory_.end() ? 0 : it->second;
    }
    void set(uint32_t x, uint64_t address, uint32_t word) { memory_[{x, address}] = word; }

    // One step: the dispatcher runs a command that was fetched, now and then, as it may be far behind. Or the
    // prefetcher takes an entry, or moves its read pointer to the one taken and fetches the command
    void step() {
        if (!fetched_.empty() && random_() % 4 == 0) {
            const auto command = std::move(fetched_.front());
            fetched_.pop_front();
            run(command);
            return;
        }
        if (taken_) {
            set(kPrefetcherX, kReadPtrAddr, read_addr_);
            read_addr_ = read_addr_ + 4 == kFetchBase + 4 * kFetchEntries ? kFetchBase : read_addr_ + 4;
            fetch(std::exchange(taken_, 0));
            return;
        }
        taken_ = at(kPrefetcherX, read_addr_) & 0x7fffffffu;
        set(kPrefetcherX, read_addr_, 0);
    }

    std::function<void()> while_waiting;  // what somebody else does meanwhile, once
    std::optional<uint64_t> words_left;   // until the writer dies
    uint64_t words_written = 0;          // and times waited
    bool stuck = false;                  // the prefetcher does nothing
    uint32_t speed = 0;  // steps at each access: 0 none (only in yield()), else up to this many, at random

    uint32_t read_addr_ = kFetchBase;
    uint32_t issue_base = 0, issue_end = 0, issue_read = 0;
    uint32_t marker_addr = 0;
    // of a marker's command: its size, and the words that hold the workers' count and the number
    uint32_t marker_size = 0, count_word = 0, number_word = 0;
    std::vector<uint32_t> executed;  // the numbered commands

private:
    void die_if_due() {
        if (words_left && (*words_left)-- == 0) {
            throw Died{};
        }
    }
    void run_some() {
        if (speed == 0 || stuck) {
            return;
        }
        for (uint32_t n = random_() % (speed + 1); n != 0; --n) {
            step();
        }
    }
    void fetch(uint32_t size_16B) {
        const uint32_t size = size_16B * 16;
        if (issue_read + size > issue_end) {
            issue_read = issue_base;
        }
        std::vector<uint32_t> command(size / 4);
        for (uint32_t i = 0; i < command.size(); ++i) {
            command[i] = at(kDramX, issue_read + 4 * i);
        }
        issue_read += size;
        fetched_.push_back(std::move(command));
    }
    void run(const std::vector<uint32_t>& command) {
        const uint32_t first = command.front();
        if ((first & 0xffff0000u) == kNumbered) {
            for (uint32_t word : command) {
                if (word != first) {
                    throw std::runtime_error("a command that isn't whole");
                }
            }
            executed.push_back(first & 0xffffu);
        } else if (marker_size != 0 && command.size() * 4 == marker_size) {
            if (command[count_word / 4] != executed.size()) {
                throw std::runtime_error("a marker that waits for the wrong number of workers");
            }
            set(kDramX, marker_addr, command[number_word / 4]);
        } else if (marker_size != 0) {
            throw std::runtime_error("the prefetcher read something that is no command");
        }
    }

    std::map<std::pair<uint32_t, uint64_t>, uint32_t> memory_;
    std::minstd_rand random_;
    uint32_t taken_ = 0;
    uint32_t waited_ = 0;  // since the last word written
    std::deque<std::vector<uint32_t>> fetched_;
};

replay::Handover make_handover() {
    replay::Handover handover;
    auto& device = handover.device;
    device.dram_banks = {{.noc_x = kDramX, .noc_y = kDramY, .noc_xy = 5, .offset = 0}};
    device.dram_alignment = 64;
    device.max_prefetch_command_size = 4096;
    device.replay.alignments = {.pcie = 64, .l1 = 16};
    device.replay.num_worker_cores[0] = 1;
    auto& cq = handover.cq;
    cq.dram_noc_x = kDramX;
    cq.dram_noc_y = kDramY;
    cq.cq_size = 4 * 4096 + 512;
    cq.cq_start = 512;
    cq.dram_base = kDramBase;
    cq.issue_alignment = 64;
    cq.issue_q_wr_addr = 64;
    cq.marker_addr = 96;
    cq.prefetcher_noc_x = kPrefetcherX;
    cq.prefetcher_noc_y = kPrefetcherY;
    cq.fetch_queue = {
        .base = kFetchBase, .limit = kFetchBase + 4 * kFetchEntries, .entry_size_B = 4, .max_command_size_B = 4096};
    cq.prefetch_q_rd_addr = kReadPtrAddr;
    // the end of the completion queue, as hand_over() places it
    cq.journal_addr = kDramBase + cq.cq_size - replay::Journal::size_B;
    cq.session = 0x123456789abcull;
    handover.cq_state.issue_fifo_wr_ptr = (kDramBase + cq.cq_start) >> 4;
    handover.cq_state.fetch_queue = {.write_ptr = kFetchBase, .fence = kFetchBase + 4 * kFetchEntries};
    return handover;
}

const replay::QueueOwner owner{.boot_id = {1, 2, 3, 4}};

void wait_for(Device& device, replay::CommandQueue& queue, uint32_t marker) {
    while (!queue.marker_reached(marker)) {
        device.yield();
    }
}

// Where the launch messages are after command number
uint32_t launch_place(uint32_t number) { return (number * 3 + 1) % 8; }

// A command of a size that depends on its number, so that the queue wraps in different places
void put_command(replay::CommandQueue& queue, uint32_t number, replay::WorkerState& workers) {
    const uint32_t size = 64 * (1 + number * 7 % 23);
    std::vector<uint32_t> words(size / 4, kNumbered | number);
    // as a replay does: every command here has one worker to wait for
    replay::WorkerState after = workers;
    ++after.expected_num_workers_completed[0];
    after.launch_message_buffer_state[0].set_mcast_wptr(launch_place(number));
    queue.issue_queue_reserve(size);
    queue.cq_write(words.data(), size, queue.issue_queue_write_ptr());
    queue.set_workers(after);
    queue.publish(size, /*stall_prefetcher=*/true);
    workers = after;
}

constexpr uint32_t kCommands = 40;
constexpr uint32_t kRecordWords = 41;  // of a record in the journal

// Commands first to kCommands - 1, with a marker after every fifth, waited for or not
void put_commands(
    Device& device,
    replay::CommandQueue& queue,
    const replay::Handover& handover,
    uint32_t first,
    replay::WorkerState workers) {
    for (uint32_t i = first; i != kCommands; ++i) {
        put_command(queue, i, workers);
        if (i % 5 == 4) {
            const uint32_t marker = queue.record_marker(handover.device, workers);
            if (i % 10 == 9) {
                wait_for(device, queue, marker);
            }
        }
    }
    wait_for(device, queue, queue.record_marker(handover.device, workers));
}

// A device that was opened and handed over after one command and its marker
struct Run {
    explicit Run(uint32_t seed, uint32_t speed) : handover(make_handover()), device(seed) {
        const auto& cq = handover.cq;
        device.issue_base = device.issue_read = kDramBase + cq.cq_start;
        device.issue_end = kDramBase + cq.cq_start + 3 * 4096;
        device.marker_addr = kDramBase + cq.marker_addr;
        device.set(kPrefetcherX, kReadPtrAddr, kFetchBase + 4 * kFetchEntries);

        // where a marker's command has its number and count, from one with numbers that are nowhere else
        {
            Device scratch(1);
            scratch.set(kDramX, device.marker_addr, 0x7a7a7a00);
            replay::CommandQueue queue(scratch, cq, handover.cq_state);
            replay::WorkerState workers;
            workers.expected_num_workers_completed[0] = 0x5b5b5b;
            queue.record_marker(handover.device, workers);
            device.marker_size = (scratch.at(kPrefetcherX, kFetchBase) & 0x7fffffffu) * 16;
            for (uint32_t i = 0; i < device.marker_size; i += 4) {
                const uint32_t word = scratch.at(kDramX, device.issue_base + i);
                if (word == 0x7a7a7a01) {
                    device.number_word = i;
                }
                if (word == 0x5b5b5b) {
                    device.count_word = i;
                }
            }
            if (device.number_word == 0 || device.count_word == 0) {
                throw std::runtime_error("no marker's number or count found in its command");
            }
        }
        replay::CommandQueue queue(device, cq, handover.cq_state);
        put_command(queue, 0, handover.workers);
        wait_for(device, queue, queue.record_marker(handover.device, handover.workers));
        handover.cq_state = queue.state();
        device.speed = speed;
    }

    void first_writer() {
        replay::CommandQueue queue(
            device, handover.cq, {.state = handover.cq_state, .workers = handover.workers}, owner);
        put_commands(device, queue, handover, 1, handover.workers);
    }
    void next_writer() {
        const auto taken = replay::take_over(device, handover, owner, 1000);
        ++(taken.last_published ? published : not_published);
        replay::CommandQueue queue(device, handover.cq, taken.record, owner);
        wait_for(device, queue, queue.record_marker(handover.device, taken.record.workers));
        // everything that was published has run, and nothing else
        const uint32_t done = taken.record.workers.expected_num_workers_completed[0];
        if (device.executed.size() != done) {
            throw std::runtime_error(
                "taken over with " + std::to_string(done) + " commands, the device has run " +
                std::to_string(device.executed.size()));
        }
        if (taken.record.workers.launch_message_buffer_state[0].get_mcast_wptr() != launch_place(done - 1)) {
            throw std::runtime_error("taken over with the wrong place of the launch messages");
        }
        put_commands(device, queue, handover, done, taken.record.workers);
    }
    void check() const {
        if (device.executed.size() != kCommands) {
            throw std::runtime_error("the device has run " + std::to_string(device.executed.size()) + " commands");
        }
        for (uint32_t i = 0; i != kCommands; ++i) {
            if (device.executed[i] != i) {
                throw std::runtime_error("commands in the wrong order");
            }
        }
    }

    replay::Handover handover;
    Device device;
    static inline std::atomic<size_t> published = 0, not_published = 0;
};

// Runs f, which dies after `words` words. Whether it did
bool dies(Device& device, uint64_t words, const std::function<void()>& f) {
    device.words_left = words;
    bool died = false;
    try {
        f();
    } catch (const Died&) {
        died = true;
    }
    device.words_left.reset();
    return died;
}

std::atomic<int> failures = 0;  // the parts run at the same time

void expect(bool ok, const std::string& what) {
    if (!ok) {
        ++failures;
        std::printf("FAIL: %s\n", what.c_str());
    }
}

// take_over() has to throw, for the reason given
void refused(const std::string& what, const std::string& reason, const std::function<void(Run&)>& change) {
    Run run(1, 0);
    dies(run.device, 3000, [&] { run.first_writer(); });
    change(run);
    replay::QueueOwner who = owner;
    if (what == "another host, or another boot") {
        who.boot_id[3] = 5;
    }
    try {
        replay::take_over(run.device, run.handover, who, 50);
        expect(false, what + ": taken over");
    } catch (const std::exception& e) {
        expect(
            std::string(e.what()).find(reason) != std::string::npos,
            what + ": refused for another reason: " + e.what());
    }
}

// What the host accepts: the state the last writer noted when it gave the queue back, and nothing else
void given_back_to_the_host() {
    const auto throws = [](const std::function<void()>& f) {
        try {
            f();
            return false;
        } catch (const std::exception&) {
            return true;
        }
    };
    Run run(1, 0);
    auto& handover = run.handover;
    for (uint32_t i = 0; i < replay::Journal::size_B; i += 4) {
        run.device.set(kDramX, handover.cq.journal_addr + i, 0);
    }
    const uint32_t write_ptr_address = kDramBase + handover.cq.issue_q_wr_addr;
    run.device.set(kDramX, write_ptr_address, handover.cq_state.issue_fifo_wr_ptr);
    expect(replay::is_unused(run.device, handover), "a queue nobody has used is unused");
    expect(replay::nothing_queued(run.device, handover), "nothing was queued by nobody");
    expect(
        throws([&] { replay::check_given_back(run.device, handover, handover); }), "an unused queue wasn't given back");
    run.device.set(kDramX, write_ptr_address, handover.cq_state.issue_fifo_wr_ptr + 4);
    expect(throws([&] { replay::is_unused(run.device, handover); }), "moved, but without a journal");
    expect(throws([&] { replay::nothing_queued(run.device, handover); }), "moved, without a journal");
    run.device.set(kDramX, write_ptr_address, handover.cq_state.issue_fifo_wr_ptr);

    {
        const replay::JournalRecord start{.state = handover.cq_state, .workers = handover.workers};
        replay::CommandQueue queue(run.device, handover.cq, start, owner);
        expect(!replay::is_unused(run.device, handover), "an opened queue isn't unused");
        expect(replay::nothing_queued(run.device, handover), "nothing was queued by opening it");
        // each word of the two places, damaged
        for (uint32_t i = 0; i < 2 * replay::Journal::place_size_B; i += 4) {
            const uint64_t address = handover.cq.journal_addr + i;
            const uint32_t word = run.device.at(kDramX, address);
            run.device.set(kDramX, address, ~word);
            if (i < 4 * kRecordWords || i >= replay::Journal::place_size_B) {
                expect(!replay::nothing_queued(run.device, handover), "damaged, in byte " + std::to_string(i));
            }
            run.device.set(kDramX, address, word);
        }
        // the first command on its way: the queue has moved, and record 1 isn't there yet
        run.device.set(kDramX, write_ptr_address, handover.cq_state.issue_fifo_wr_ptr + 4);
        expect(throws([&] { replay::nothing_queued(run.device, handover); }), "moved, with record 0");
        run.device.set(kDramX, write_ptr_address, handover.cq_state.issue_fifo_wr_ptr);
        replay::WorkerState workers = handover.workers;
        put_command(queue, 1, workers);
        expect(!replay::nothing_queued(run.device, handover), "one command was queued");
    }
    {
        // given back without a command
        Run idle(1, 0);
        for (uint32_t i = 0; i < replay::Journal::size_B; i += 4) {
            idle.device.set(kDramX, idle.handover.cq.journal_addr + i, 0);
        }
        const replay::JournalRecord start{.state = idle.handover.cq_state, .workers = idle.handover.workers};
        replay::CommandQueue(idle.device, idle.handover.cq, start, owner).close_journal();
        expect(!replay::nothing_queued(idle.device, idle.handover), "given back");
    }
    run = Run(1, 0);
    run.first_writer();
    expect(!replay::is_unused(run.device, handover), "a queue somebody has used isn't unused");
    expect(!replay::nothing_queued(run.device, handover), "commands were queued");
    const auto taken = replay::take_over(run.device, handover, owner, 1000);
    replay::Handover back = handover;
    {
        replay::CommandQueue queue(run.device, handover.cq, taken.record, owner);
        wait_for(run.device, queue, queue.record_marker(handover.device, taken.record.workers));
        back.cq_state = queue.state();
        back.workers = taken.record.workers;
        expect(
            throws([&] { replay::check_given_back(run.device, handover, back); }),
            "the right place, but not given back");
        // Also if the other note, which is of an earlier place, can't be read: the newest one has the right state
        for (uint32_t place = 0; place != 2; ++place) {
            const uint64_t address = handover.cq.journal_addr + place * replay::Journal::place_size_B + 40;
            const uint32_t word = run.device.at(kDramX, address);
            run.device.set(kDramX, address, ~word);
            expect(
                throws([&] { replay::check_given_back(run.device, handover, back); }), "not given back, with one note");
            run.device.set(kDramX, address, word);
        }
        queue.close_journal();
    }
    const auto accepted = [&](const replay::Handover& file) {
        return !throws([&] { replay::check_given_back(run.device, handover, file); });
    };
    expect(accepted(back), "what the writer left");
    // file and notes agree, but somebody has used the queue since
    const uint32_t write_ptr = run.device.at(kDramX, write_ptr_address);
    run.device.set(kDramX, write_ptr_address, write_ptr + 4);
    expect(!accepted(back), "the write pointer has moved since");
    run.device.set(kDramX, write_ptr_address, write_ptr);

    // each part of the state, wrong by one
    std::vector<replay::Handover> wrong(7 + 3 * back.workers.launch_message_buffer_state.size(), back);
    ++wrong[0].cq_state.issue_fifo_wr_ptr;
    wrong[1].cq_state.issue_fifo_wr_toggle = !back.cq_state.issue_fifo_wr_toggle;
    wrong[2].cq_state.fetch_queue.write_ptr ^= 4;
    ++wrong[3].cq_state.fetch_queue.fence;
    wrong[4].cq_state.fetch_queue.phase ^= 1;
    ++wrong[5].cq.session;
    ++wrong[6].device.dram_alignment;
    for (size_t i = 0; i != back.workers.launch_message_buffer_state.size(); ++i) {
        ++wrong[7 + 3 * i].workers.expected_num_workers_completed[i];
        auto& mcast = wrong[8 + 3 * i].workers.launch_message_buffer_state[i];
        mcast.set_mcast_wptr(mcast.get_mcast_wptr() ^ 1);
        auto& unicast = wrong[9 + 3 * i].workers.launch_message_buffer_state[i];
        unicast.set_unicast_wptr(unicast.get_unicast_wptr() ^ 1);
    }
    for (size_t i = 0; i != wrong.size(); ++i) {
        expect(!accepted(wrong[i]), "a file with a wrong state, " + std::to_string(i));
    }
    // A damaged file: each bit of it once. What is accepted has to say the same, as with a bit of the padding
    const auto bytes_of = [](const replay::Handover& handover) {
        std::ostringstream out;
        replay::save_handover(handover, out);
        return out.str();
    };
    const std::string good = bytes_of(back);
    for (size_t bit = 0; bit != 8 * good.size(); ++bit) {
        std::string damaged = good;
        damaged[bit / 8] = static_cast<char>(damaged[bit / 8] ^ (1 << bit % 8));
        std::optional<replay::Handover> file;
        if (!throws([&] {
                file = replay::load_handover({reinterpret_cast<const std::byte*>(damaged.data()), damaged.size()});
            }) &&
            accepted(*file)) {
            expect(bytes_of(*file) == good, "a file with bit " + std::to_string(bit) + " changed");
        }
    }
    // One place written over is enough, none isn't
    const auto spoil = [&](uint32_t place) {
        run.device.set(kDramX, handover.cq.journal_addr + place * replay::Journal::place_size_B + 40, 12345);
    };
    spoil(0);
    expect(accepted(back), "one of the two notes is enough");
    spoil(1);
    expect(!accepted(back), "without a note");
}

// A record can be read by a program built from another version of the library: hold_card on the host, or the next
// replayer. So the checksums of these two must never change; they are from the first version, which computed them bit
// by bit.
void checksums_stay_the_same() {
    const auto handover = make_handover();
    Device device(1);
    replay::Journal journal(device, handover.cq, owner);
    const auto check = [&](const std::string& what, const replay::JournalRecord& record, uint32_t expected) {
        journal.write(record);
        const uint64_t place = handover.cq.journal_addr + (record.number % 2) * replay::Journal::place_size_B;
        const uint32_t checksum = device.at(kDramX, place + 4 * (kRecordWords - 1));
        expect(checksum == expected, "the checksum of " + what + " is " + std::to_string(checksum));
    };

    check("the first record of a handover", {.state = handover.cq_state}, 0xc2e5c948u);

    replay::JournalRecord record{.number = 0xfedcba97u, .state = handover.cq_state, .last_marker = 0x89abcdefu};
    record.state.issue_fifo_wr_toggle = true;
    record.state.fetch_queue.phase = 1;
    for (uint32_t i = 0; i < record.workers.expected_num_workers_completed.size(); ++i) {
        record.workers.expected_num_workers_completed[i] = 0x10203040u * (i + 1);
        record.workers.launch_message_buffer_state[i].set_mcast_wptr(i % 8);
        record.workers.launch_message_buffer_state[i].set_unicast_wptr(7 - i % 8);
    }
    check("a record with other values", record, 0x3708f1d2u);
}

}  // namespace

int main() {
    try {
        // Once without a death, and how many words that takes
        uint64_t words = 0;
        {
            Run run(1, 0);
            const uint64_t before = run.device.words_written;
            run.first_writer();
            run.check();
            words = run.device.words_written - before;
        }

        // Dead after each word, with a prefetcher of this speed. Returns how often
        const auto dead_after_each_word = [words](uint32_t speed) {
            size_t deaths = 0;
            // the first record has to be whole: before that nothing is queued, and the handover is still good
            for (uint64_t n = kRecordWords; n < words && failures <= 10; ++n) {
                Run run(static_cast<uint32_t>(n) + 1, speed);
                if (!dies(run.device, n, [&] { run.first_writer(); })) {
                    continue;
                }
                ++deaths;
                try {
                    run.next_writer();
                    run.check();
                } catch (const std::exception& e) {
                    expect(
                        false,
                        "speed " + std::to_string(speed) + ", dead after " + std::to_string(n) + " words: " + e.what());
                }
            }
            return deaths;
        };
        // Several deaths one after the other, the next ones soon after the takeover. Returns the number of takeovers
        const auto dead_several_times = [words](uint32_t first_round, uint32_t rounds) {
            std::minstd_rand random(first_round + 7);
            size_t takeovers = 0;
            for (uint32_t round = first_round; round != first_round + rounds && failures <= 10; ++round) {
                Run run(round + 1, round % 5);
                uint64_t n = kRecordWords + random() % words;
                bool dead = dies(run.device, n, [&] { run.first_writer(); });
                try {
                    for (int i = 0; dead && i != 4; ++i) {
                        ++takeovers;
                        n = random() % (i % 2 == 0 ? 300 : 3000);
                        dead = dies(run.device, n, [&] { run.next_writer(); });
                    }
                    if (dead) {
                        run.next_writer();
                    }
                    run.check();
                } catch (const std::exception& e) {
                    expect(false, "round " + std::to_string(round) + ": " + e.what());
                }
            }
            return takeovers;
        };
        std::vector<std::future<size_t>> once, several;
        for (uint32_t speed : {0u, 1u, 4u}) {
            once.push_back(std::async(std::launch::async, dead_after_each_word, speed));
        }
        for (uint32_t first_round : {0u, 1000u, 2000u}) {
            several.push_back(std::async(std::launch::async, dead_several_times, first_round, 1000u));
        }
        size_t deaths = 0, takeovers = 0;
        for (auto& part : once) {
            deaths += part.get();
        }
        for (auto& part : several) {
            takeovers += part.get();
        }
        std::printf("dead once: %zu times; dead several times: %zu takeovers\n", deaths, takeovers);
        std::printf(
            "the last command noted was published %zu times, not published %zu times\n",
            Run::published.load(),
            Run::not_published.load());
        expect(Run::published != 0 && Run::not_published != 0, "one of the two cases never came");

        checksums_stay_the_same();

        // What may not be taken over
        refused("another host, or another boot", "no record", [](Run&) {});
        refused("another session", "no record", [](Run& run) { ++run.handover.cq.session; });
        refused("a cleared journal", "no record", [](Run& run) {
            for (uint32_t i = 0; i < replay::Journal::size_B; i += 4) {
                run.device.set(kDramX, run.handover.cq.journal_addr + i, 0);
            }
        });
        refused("a prefetcher that hangs", "doesn't reach", [](Run& run) {
            run.device.stuck = true;
            // an entry that is never taken
            for (uint32_t i = 0; i < kFetchEntries; ++i) {
                run.device.set(kPrefetcherX, kFetchBase + 4 * i, 1);
            }
        });
        refused("a device that was opened again", "opened again", [](Run& run) {
            // the pointer of a queue with other settings
            run.device.set(kDramX, kDramBase + run.handover.cq.issue_q_wr_addr, kDramBase >> 4);
        });
        // The prefetcher has an entry left when the takeover starts, so that it waits
        const auto meanwhile = [](Run& run, const std::function<void(Run&)>& change) {
            const auto taken = replay::take_over(run.device, run.handover, owner, 1000);
            replay::CommandQueue queue(run.device, run.handover.cq, taken.record, owner);
            queue.record_marker(run.handover.device, taken.record.workers);
            run.device.while_waiting = [&run, change] { change(run); };
        };
        refused("a journal that is cleared meanwhile", "changed meanwhile", [&](Run& run) {
            meanwhile(run, [](Run& run) {
                for (uint32_t i = 0; i < replay::Journal::size_B; i += 4) {
                    run.device.set(kDramX, run.handover.cq.journal_addr + i, 0);
                }
            });
        });
        refused("a write pointer that moves meanwhile", "moved meanwhile", [&](Run& run) {
            meanwhile(run, [](Run& run) {
                const uint32_t address = kDramBase + run.handover.cq.issue_q_wr_addr;
                run.device.set(kDramX, address, run.device.at(kDramX, address) + 4);
            });
        });
        for (uint32_t place : {0u, 1u}) {
            refused("a queue that was given back, one place written over", "given back", [place](Run& run) {
                const auto taken = replay::take_over(run.device, run.handover, owner, 1000);
                replay::CommandQueue queue(run.device, run.handover.cq, taken.record, owner);
                wait_for(run.device, queue, queue.record_marker(run.handover.device, taken.record.workers));
                queue.close_journal();
                const uint32_t address = run.handover.cq.journal_addr + place * replay::Journal::place_size_B;
                run.device.set(kDramX, address + 40, 1);
            });
        }
        given_back_to_the_host();
        refused("a queue without a journal", "no place", [](Run& run) { run.handover.cq.journal_addr = 0; });
        refused("a queue that was given back", "given back", [](Run& run) {
            const auto taken = replay::take_over(run.device, run.handover, owner, 1000);
            replay::CommandQueue queue(run.device, run.handover.cq, taken.record, owner);
            wait_for(run.device, queue, queue.record_marker(run.handover.device, taken.record.workers));
            queue.close_journal();
        });
    } catch (const std::exception& e) {
        std::printf("FAIL: %s\n", e.what());
        return 1;
    }
    std::printf("%s\n", failures == 0 ? "passed" : "FAILED");
    return failures == 0 ? 0 : 1;
}
