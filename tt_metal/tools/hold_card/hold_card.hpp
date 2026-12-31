// SPDX-FileCopyrightText: © 2026 TheHPXProject
//
// SPDX-License-Identifier: Apache-2.0

// hold_card (hold_card.cpp) but for main(), so that a test can hold a simulated device with it.

#pragma once

#include <algorithm>
#include <cerrno>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>

#include <fcntl.h>
#include <poll.h>
#include <unistd.h>

#include <tt-metalium/mesh/mesh_device.hpp>

#include "tt_metal/distributed/program_times.hpp"
#include "tt_metal/distributed/replay_handover.hpp"
#include "tt_metal/replay/handover.hpp"
#include "tt_metal/replay/journal.hpp"

#include "card_guard.hpp"
#include "cluster_memory.hpp"
#include "holder_questions.hpp"

namespace hold_card {

namespace fs = std::filesystem;
namespace replay = tt::tt_metal::replay;
using tt::tt_metal::distributed::MeshDevice;

inline void say(const std::string& text) { std::fprintf(stderr, "HOLDER: %s\n", text.c_str()); }

class Card final : public HeldDevice {
public:
    // program_times: the dispatcher notes when programs run, from the first handover on
    Card(MeshDevice& device, fs::path dir, bool program_times) :
        device_(device), memory_(device), dir_(std::move(dir)), program_times_wanted_(program_times) {}

    replay::DeviceMemory& memory() { return memory_; }

    HandedOver hand_over() override {
        handover_ = replay::hand_over(device_, 0);
        replay::check_banks(handover_);
        if (std::exchange(program_times_wanted_, false)) {
            start_program_times();
        }
        handover_.program_times = program_times_;
        if (!fresh()) {
            throw std::runtime_error("there are notes right after the handover");
        }
        const fs::path path = dir_ / ("handover-" + std::to_string(++count_) + ".bin");
        const fs::path part = path.string() + ".part";
        std::ofstream file(part, std::ios::binary | std::ios::trunc);
        replay::save_handover(handover_, file);
        file.close();
        if (!file) {
            throw std::runtime_error("can't write " + part.string());
        }
        fs::rename(part, path);
        std::ostringstream session;
        session << std::hex << handover_.cq.session;
        say("handed over, session " + session.str());
        return {session.str(), path.string()};
    }

    bool fresh() override { return replay::is_unused(memory_, handover_); }

    void take_back_unused() override {
        replay::take_back(device_, 0, handover_.cq_state, handover_.workers);
        say("taken back unused");
    }

    void take_back(const std::string& path) override {
        replay::Handover back;
        try {
            back = replay::read_handover(path);
            // not only the write pointer: all of the state, against what the replayer noted on the device
            replay::check_given_back(memory_, handover_, back);
        } catch (const std::exception& e) {
            throw NotGivenBack(e.what());
        }
        replay::take_back(device_, 0, back.cq_state, back.workers);
        say("taken back");
    }

    void close() override {
        if (program_times_.address != 0) {
            // The queue is the runtime's again, so nothing runs. Without them the device is closed all the same
            try {
                save_program_times();
            } catch (const std::exception& e) {
                say(std::string("no times of the programs: ") + e.what());
            }
        }
        device_.close();
        say("closed");
    }

private:
    // hand_over() has waited for the dispatcher, and nobody knows of the queue yet. A card without the times is as good
    // for the replayers
    void start_program_times() {
        try {
            program_times_ = tt::tt_metal::start_program_times(device_);
            say("the dispatcher notes when programs run");
        } catch (const std::exception& e) {
            say(std::string("no times of the programs: ") + e.what());
        }
    }

    // One line for each command of the dispatcher, the names of the columns in the first one
    void save_program_times() {
        const tt::tt_metal::ProgramTimes times = tt::tt_metal::read_program_times(device_);
        const fs::path path = dir_ / "program-times.txt";
        std::ofstream file(path, std::ios::trunc);
        file << "start end program command dropped\n";
        for (const auto& c : times.commands) {
            file << c.start << ' ' << c.end << ' ' << c.program_id << ' ' << c.command << ' ' << c.dropped << '\n';
        }
        file.close();
        if (!file) {
            throw std::runtime_error("can't write " + path.string());
        }
        say("the times of the last " + std::to_string(times.commands.size()) + " of " + std::to_string(times.recorded) +
            " commands are in " + path.string() + ", " + std::to_string(times.dropped) + " were dropped");
    }

    MeshDevice& device_;
    ClusterMemory memory_;
    fs::path dir_;
    bool program_times_wanted_;
    replay::ProgramTimesPlace program_times_;  // without an address if they aren't noted
    replay::Handover handover_;
    int count_ = 0;
};

// The parent's end of the two pipes
class Parent {
public:
    explicit Parent(int answers) : answers_(answers) {}

    bool gone() const { return gone_; }

    // Waits at most so long for a line. False if there is none (yet)
    bool read_line(std::string& line, int wait_ms) {
        if (take_line(line)) {
            return true;
        }
        pollfd waiting = {STDIN_FILENO, POLLIN, 0};
        if (gone_ || ::poll(&waiting, 1, wait_ms) <= 0) {
            return false;
        }
        char bytes[4096];
        const ssize_t n = ::read(STDIN_FILENO, bytes, sizeof(bytes));
        if (n < 0 && (errno == EINTR || errno == EAGAIN)) {
            return false;
        }
        // An unfinished line at the end is no question
        gone_ = n <= 0 || pending_.size() > longest_line;
        if (!gone_) {
            pending_.append(bytes, static_cast<size_t>(n));
        }
        return take_line(line);
    }

    // meanwhile() is called about once a second while nobody reads. False if nothing of the line reached the parent
    template <typename Meanwhile>
    bool write_line(std::string line, Meanwhile&& meanwhile) {
        line += '\n';
        size_t at = 0;
        while (at != line.size() && !gone_) {
            // A pipe that is ready takes PIPE_BUF bytes without blocking
            pollfd waiting = {answers_, POLLOUT, 0};
            if (::poll(&waiting, 1, 1000) <= 0) {
                meanwhile();
                continue;
            }
            const ssize_t n = ::write(answers_, line.data() + at, std::min<size_t>(line.size() - at, PIPE_BUF));
            if (n > 0) {
                at += static_cast<size_t>(n);
            } else if (errno != EINTR && errno != EAGAIN) {
                gone_ = true;
                // what it still asked: a promise that nobody can end any more would keep the device open for nothing
                pending_.clear();
            }
        }
        return at != 0;
    }

private:
    static constexpr size_t longest_line = 65536;

    bool take_line(std::string& line) {
        const size_t end = pending_.find('\n');
        if (end == std::string::npos) {
            return false;
        }
        line = pending_.substr(0, end);
        pending_.erase(0, end + 1);
        return true;
    }

    int answers_;
    std::string pending_;
    bool gone_ = false;
};

[[noreturn]] inline void leave_open(const std::string& why) {
    say("LEFT OPEN: " + why + ". Let the chip finish before anything opens the device again.");
    std::fflush(stdout);  // tt-metal's log
    std::_Exit(3);
}

// Returns once the device is closed. ready: the first line for the parent. idle: what to do between two looks at the
// questions, and how long to wait for one
template <typename Idle>
void hold(
    Holder& holder, Parent& parent, const InUse& in_use, const fs::path& dir, const std::string& ready, Idle&& idle) {
    // also while an answer waits for a parent that doesn't read
    const auto look_around = [&] {
        in_use.refresh();
        std::error_code error;
        if (fs::exists(dir / "give-up", error)) {
            leave_open("told to give up");
        }
    };
    parent.write_line(ready, look_around);
    bool told = false;
    while (holder.state() != Holder::State::closed) {
        look_around();
        const int wait_ms = idle();
        std::string question;
        if (parent.read_line(question, wait_ms)) {
            const std::string answer = holder.answer(question);
            say("\"" + question + "\": \"" + answer + "\"");
            if (!parent.write_line(answer, look_around)) {
                holder.undelivered();
            }
        } else if (parent.gone() && !told) {
            told = true;
            // Refused unless the queue is the runtime's or unused, with no promise out
            const std::string answer = holder.answer("1 close");
            say("the parent is gone; close: " + answer);
            if (holder.state() != Holder::State::closed) {
                say("the device stays open, also for a replayer that is still at work, until there is a file " +
                    (dir / "give-up").string());
            }
        } else if (parent.gone()) {
            ::poll(nullptr, 0, wait_ms);
        }
    }
}

// The settings that recordings for the replayer are made with: other ones move the dispatcher or the L1 they rely on
inline std::shared_ptr<MeshDevice> open_device() {
    constexpr size_t l1_small_size = 0;
    constexpr size_t trace_region_size = size_t{64} << 20;
    constexpr size_t num_command_queues = 1;
    return MeshDevice::create_unit_mesh(
        /*device_id=*/0,
        l1_small_size,
        trace_region_size,
        num_command_queues,
        tt::tt_metal::DispatchCoreConfig(tt::tt_metal::DispatchCoreType::WORKER, tt::tt_metal::DispatchCoreAxis::COL));
}

// All of the program. make_idle(memory, dir) gives hold()'s idle: a simulator has to serve its device there.
template <typename MakeIdle>
int run(int argc, char** argv, bool simulator, MakeIdle&& make_idle) {
    const bool program_times = argc == 3 && std::string_view(argv[1]) == "--program-times";
    if ((argc != 2 && !program_times) || argv[argc - 1][0] == '-') {
        std::fputs("usage: hold_card [--program-times] DIR\n", stderr);
        return 1;
    }
    // Before anything of tt-metal can write there. The copy isn't passed on to programs it starts (compilers). With a
    // standard stream closed, the next file opened would take its place
    const bool all_open = ::fcntl(STDIN_FILENO, F_GETFD) >= 0 && ::fcntl(STDERR_FILENO, F_GETFD) >= 0;
    const int answers = all_open ? ::fcntl(STDOUT_FILENO, F_DUPFD_CLOEXEC, 3) : -1;
    if (answers < 0 || ::dup2(STDERR_FILENO, STDOUT_FILENO) < 0) {
        std::fputs("stdin, stdout and stderr have to be open\n", stderr);
        return 1;
    }
    Parent parent(answers);
    // Never destroyed: the destructor of the last pointer closes the device
    auto& device = *new std::shared_ptr<MeshDevice>();
    std::optional<InUse> in_use;
    // Static, for the exit handler: whether a replayer may have the queue
    static bool handed_over = false;
    bool known = false;  // whether the chip has finished what opening it has queued
    try {
        check_environment(simulator);
        fs::create_directories(argv[argc - 1]);
        const fs::path dir = fs::canonical(argv[argc - 1]);
        if (!fs::is_empty(dir)) {
            throw std::runtime_error(dir.string() + " isn't empty: each start needs a directory of its own");
        }
        ignore_signals();
        in_use.emplace(simulator, dir);
        device = open_device();
        // tt-metal closes a device that is still open when the process exits, whoever calls exit(). Registered after
        // tt-metal's handler, so it runs before
        if (std::atexit([] {
                if (handed_over) {
                    std::_Exit(3);
                }
            }) != 0) {
            throw std::runtime_error("can't register an exit handler");
        }
        auto& card = *new Card(*device, dir, program_times);  // stays, as the device
        HandedOver first = card.hand_over();
        known = true;
        const std::string ready = "0 ready 1 " + first.session;
        Holder holder(card, std::move(first));
        auto idle = make_idle(card.memory(), dir);
        handed_over = true;
        hold(holder, parent, *in_use, dir, ready, idle);
        handed_over = false;
        in_use->remove();
        std::fflush(nullptr);
        return 0;
    } catch (const std::exception& e) {
        if (handed_over) {
            leave_open(e.what());
        }
        std::string why = e.what();
        for (char& c : why) {
            c = c == '\n' || c == '\r' ? ' ' : c;
        }
        say("FAILED: " + why);
        // Nobody else knows of the queue yet: the device can be closed
        device.reset();
        if (known) {
            in_use->remove();
        } else if (in_use) {
            say("opening the device or the first handover failed, so nobody knows how the chip is. This file stays: " +
                in_use->path().string());
        }
        parent.write_line("0 failed " + why, [] {});
        return 1;
    }
}

}  // namespace hold_card
