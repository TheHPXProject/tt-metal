// SPDX-FileCopyrightText: © 2026 TheHPXProject
//
// SPDX-License-Identifier: Apache-2.0
//
// The questions that the parent of hold_card asks, and what it may answer: one line of text each, words separated by
// one space, a path or a reason last. The parent numbers its questions, and the answer starts with the same number.
//
//   N promise SESSION       N yes LEASE fresh|take-over PATH   a replayer may use the queue now, PATH is the handover
//   N returned LEASE PATH   N ok                               it gave the queue back with the file PATH, and has ended
//   N ended LEASE           N ok                               it has ended without that
//   N weights LEASE PATH    N ok                               the weights of the list (weights_list.hpp) are there
//   N hand-over             N ready SESSION                    the queue is handed over again, as a new session
//   N close                 N ok                               the device is closed, and hold_card ends
//
// Everything else, and whatever isn't allowed, is answered with "N no REASON". After "returned" with a wrong file the
// lease has ended, and the queue counts as not given back; with a new lease, the right file can still be returned.
// "weights" is for the model that has the lease. Only as long as nothing was queued since the handover, also not by an
// earlier model. The model opens the queue before the question or after the answer, and must not queue anything before
// the answer: who doesn't want to wait any longer has to end the model. After a "no" a beginning of the list may be on
// the device, and nothing else was touched. The next question is answered only when the writing is over, so nothing is
// written after the "ok" to "ended", unless the "no" says that the weights haven't arrived.
//
// After the "ok" to "close", wait for the process to end before starting another one.
//
// Without tt-metal, so that it can be tested without a device: what the answers do to it is behind HeldDevice.
//
// The rule behind all of it: while a lease is out, and as long as the queue wasn't given back, the device is neither
// closed nor handed over again.

#pragma once

#include <charconv>
#include <cstdint>
#include <exception>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>

namespace hold_card {

// The queue that came back isn't the one handed over, or isn't where the file says. Nothing was changed: the queue is
// as the model left it.
struct NotGivenBack : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct HandedOver {
    std::string session;  // one word
    std::string path;     // the handover file
};

class HeldDevice {
public:
    virtual ~HeldDevice() = default;
    // Whether nobody has used the queue since it was handed over: the place of the notes is still clear, as the engine
    // writes the first one before its first command. Only reads. Asked only when no model has the queue.
    virtual bool fresh() = 0;
    // Takes back a queue that is fresh, as it was handed over
    virtual void take_back_unused() = 0;
    // Throws NotGivenBack if the check fails. After any other exception nobody knows whose the queue is.
    virtual void take_back(const std::string& path) = 0;
    virtual HandedOver hand_over() = 0;
    // Writes the weights of a list, beside the queue and without using it. If it throws, the queue is as it was
    virtual void write_weights(const std::string& path) = 0;
    virtual void close() = 0;
};

class Holder {
public:
    enum class State {
        handed_over,  // a model may ask for the promise, also to take over from one that died
        leased,       // the promise is out
        taken_back,   // the queue is the runtime's
        closed,       // the process can end
        unusable      // an operation on the device failed halfway: only the way out by hand is left
    };

    Holder(HeldDevice& device, HandedOver first) : device_(device), handed_over_(std::move(first)) {}

    State state() const { return state_; }

    // The last answer reached nobody. If it was a promise, no model can have been started with it: it isn't out
    void undelivered() {
        if (just_promised_ && state_ == State::leased) {
            state_ = State::handed_over;
        }
        just_promised_ = false;
    }

    // The answer to one line, without its line end. Never throws for what the line says or for what the device does.
    std::string answer(std::string_view line) {
        just_promised_ = false;
        const std::string_view number = next_word(line);
        uint64_t n = 0;
        if (!parse(number, n) || n == 0) {
            return "0 no a question starts with its number, from 1";
        }
        try {
            return std::string(number) + " " + one_line(answer_to(line));
        } catch (const std::exception& e) {
            return std::string(number) + " no " + one_line(e.what());
        } catch (...) {
            return std::string(number) + " no unknown error";
        }
    }

private:
    std::string answer_to(std::string_view rest) {
        const std::string_view what = next_word(rest);
        if (what == "promise") {
            return promise(rest);
        }
        if (what == "returned") {
            const std::string_view lease = next_word(rest);
            return returned(lease, rest);
        }
        if (what == "ended") {
            check_lease(rest);
            // Without the queue: the device stays as it is, for a model that takes over
            state_ = State::handed_over;
            return "ok";
        }
        if (what == "weights") {
            check_lease(next_word(rest));
            if (rest.empty()) {
                throw std::runtime_error("the list of the weights is missing");
            }
            device_.write_weights(std::string(rest));
            return "ok";
        }
        if (what == "hand-over" && rest.empty()) {
            check_taken_back();
            state_ = State::unusable;  // unless it succeeds
            handed_over_ = device_.hand_over();
            state_ = State::handed_over;
            return "ready " + handed_over_.session;
        }
        if (what == "close" && rest.empty()) {
            // a queue nobody has used can be taken back as it is, or the device would stay open for nothing
            const bool unused = state_ == State::handed_over && device_.fresh();
            if (!unused) {
                check_taken_back();
            }
            state_ = State::unusable;
            if (unused) {
                device_.take_back_unused();
            }
            device_.close();
            state_ = State::closed;
            return "ok";
        }
        throw std::runtime_error("unknown question");
    }

    std::string promise(std::string_view session) {
        if (state_ == State::leased) {
            throw std::runtime_error("the promise is out already");
        }
        if (state_ != State::handed_over) {
            throw std::runtime_error("the queue isn't handed over");
        }
        if (session != handed_over_.session) {
            throw std::runtime_error("another session is open");
        }
        // Read from the card, not remembered: a wrong answer here could hang the chip. No promise if this throws
        const char* how = device_.fresh() ? " fresh " : " take-over ";
        state_ = State::leased;
        just_promised_ = true;
        return "yes " + std::to_string(++lease_) + how + handed_over_.path;
    }

    std::string returned(std::string_view lease, std::string_view path) {
        check_lease(lease);
        if (path.empty()) {
            throw std::runtime_error("the file of the queue that came back is missing");
        }
        state_ = State::unusable;
        try {
            device_.take_back(std::string(path));
        } catch (const NotGivenBack&) {
            // the lease has ended all the same
            state_ = State::handed_over;
            throw;
        }
        state_ = State::taken_back;
        return "ok";
    }

    // An old lease's number is refused: a late message must not end the lease of the next model
    void check_lease(std::string_view lease) const {
        uint64_t n = 0;
        if (state_ != State::leased || !parse(lease, n) || n != lease_) {
            throw std::runtime_error("this lease isn't out");
        }
    }

    void check_taken_back() const {
        if (state_ != State::taken_back) {
            throw std::runtime_error("the queue wasn't taken back");
        }
    }

    static bool parse(std::string_view text, uint64_t& n) {
        const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), n);
        return error == std::errc() && end == text.data() + text.size();
    }

    // Takes the first word and the space behind it off the line
    static std::string_view next_word(std::string_view& line) {
        const size_t end = line.find(' ');
        const std::string_view word = line.substr(0, end);
        line = end == std::string_view::npos ? std::string_view() : line.substr(end + 1);
        return word;
    }

    // tt-metal's errors have several lines, but an answer is one
    static std::string one_line(std::string text) {
        for (char& c : text) {
            if (c == '\n' || c == '\r') {
                c = ' ';
            }
        }
        return text;
    }

    HeldDevice& device_;
    HandedOver handed_over_;
    uint64_t lease_ = 0;          // the last one given out
    bool just_promised_ = false;  // by the last answer
    State state_ = State::handed_over;
};

}  // namespace hold_card
