// SPDX-FileCopyrightText: © 2027 TheHPXProject
//
// SPDX-License-Identifier: Apache-2.0
//
// Weights that hold_card writes into the card's DRAM for the model that has the lease. The host reaches the DRAM much
// faster than the model on its node gets the same bytes through a network. The parent gives the places in a file:
//
//   weights 1 SESSION                      the version of the list, and the session of the handover
//   free FIRST END                         what the model uses for its buffers in each bank: [FIRST, END)
//   file PATH                              the pages, as the device keeps them
//   OFFSET PAGE_SIZE PAGES ADDRESS...      a weight: where its pages are in the file, and the address of its first page
//   ...                                    in each bank, in the handover's order. Page i is in bank i % banks, and the
//                                          pages of a bank follow one another
//   end                                    or the list isn't complete
//
// One line each, decimal numbers, words separated by one space. An address is the one on the bank's core, as the
// replayer uses it.
//
// The command queue and recorded programs are in the same DRAM, and a write to them can hang the card. So all of the
// list is checked before the first byte is written: every page inside of what the runtime gives to buffers, which the
// queue and the trace region aren't part of, none in the command queue, no two in the same place. The model may have
// programs of its own among the buffers. Only it knows where, so every page has to be inside of "free" as well.
//
// Without tt-metal, so that it can be tested without a device.

#pragma once

#include <algorithm>
#include <cerrno>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace hold_card {

using AddressRange = std::pair<uint64_t, uint64_t>;  // [first, second)

// What the holder knows of the device's DRAM
struct WeightsSpace {
    std::string session;
    uint32_t banks = 0;
    AddressRange buffers;  // the same in each bank
    uint32_t queue_bank = 0;
    AddressRange queue;
    uint32_t alignment = 0;
};

struct WeightsPiece {
    uint64_t offset = 0;  // in the file
    uint64_t page_size = 0;
    uint64_t pages = 0;
    std::vector<uint64_t> addresses;  // one for each bank

    uint64_t size() const { return pages * page_size; }
    uint64_t pages_in(uint32_t bank) const { return pages / addresses.size() + (bank < pages % addresses.size()); }
};

// A regular file, only to read
class InputFile {
public:
    explicit InputFile(const std::string& path) :
        // O_NONBLOCK: a pipe of that name must not block the holder. It means nothing for a regular file
        file_(::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK)) {
        struct stat status = {};
        if (file_ < 0 || ::fstat(file_, &status) != 0 || !S_ISREG(status.st_mode)) {
            const int error = errno;
            if (file_ >= 0) {
                ::close(file_);
                throw std::runtime_error(path + " is no regular file");
            }
            throw std::runtime_error("can't open " + path + ": " + std::strerror(error));
        }
        size_ = static_cast<uint64_t>(status.st_size);
    }
    ~InputFile() { ::close(file_); }
    InputFile(const InputFile&) = delete;
    InputFile& operator=(const InputFile&) = delete;

    uint64_t size() const { return size_; }

    void read(uint64_t offset, std::byte* to, size_t size) const {
        while (size != 0) {
            const ssize_t n = ::pread(file_, to, size, static_cast<off_t>(offset));
            if (n < 0 && errno == EINTR) {
                continue;
            }
            if (n <= 0) {
                throw std::runtime_error("a file can't be read, or has become shorter");
            }
            to += n;
            offset += static_cast<uint64_t>(n);
            size -= static_cast<size_t>(n);
        }
    }

private:
    int file_;
    uint64_t size_ = 0;
};

class WeightsList {
public:
    // Reads and checks the list; throws if anything is wrong with it. The device isn't touched
    WeightsList(const std::string& path, const WeightsSpace& space) : WeightsList(Lines(path), space) {}

    uint64_t size() const { return size_; }

    // Calls write(bank, address, data, size) for all of it, in the list's order, so that after an exception what was
    // written is a beginning of the list. Every few MB it calls between(), which may throw to stop: after reading them,
    // which can take long, and directly before writing them.
    template <typename Write, typename Between>
    void write(Write&& write, Between&& between, size_t step_B = size_t{4} << 20) const {
        std::vector<std::byte> from_file, for_bank;
        for (const WeightsPiece& piece : pieces_) {
            const uint64_t banks = piece.addresses.size();
            // whole rounds over the banks
            const uint64_t step = std::max<uint64_t>(1, step_B / (piece.page_size * banks)) * banks;
            for (uint64_t first = 0; first < piece.pages; first += step) {
                const uint64_t pages = std::min(step, piece.pages - first);
                from_file.resize(pages * piece.page_size);
                file_.read(piece.offset + first * piece.page_size, from_file.data(), from_file.size());
                between();
                for (uint64_t bank = 0; bank < std::min(banks, pages); ++bank) {
                    for_bank.clear();
                    for (uint64_t page = bank; page < pages; page += banks) {
                        const auto at = from_file.begin() + static_cast<std::ptrdiff_t>(page * piece.page_size);
                        for_bank.insert(for_bank.end(), at, at + static_cast<std::ptrdiff_t>(piece.page_size));
                    }
                    write(
                        static_cast<uint32_t>(bank),
                        piece.addresses[bank] + first / banks * piece.page_size,
                        for_bank.data(),
                        for_bank.size());
                }
            }
        }
    }

private:
    class Lines {
    public:
        explicit Lines(const std::string& path) {
            const InputFile file(path);
            // a model has some hundred weights, with a line of about 100 bytes each
            if (file.size() > (size_t{16} << 20)) {
                throw std::runtime_error("the list of the weights is too long");
            }
            text_.resize(file.size());
            file.read(0, reinterpret_cast<std::byte*>(text_.data()), text_.size());
        }

        std::string next() {
            const size_t end = text_.find('\n', at_);
            // a last line without its end may be cut off
            if (end == std::string::npos) {
                throw std::runtime_error("the list of the weights isn't complete");
            }
            const std::string line = text_.substr(at_, end - at_);
            at_ = end + 1;
            ++number_;
            return line;
        }

        bool at_end() const { return at_ == text_.size(); }

        std::string after(std::string_view word) {
            std::string line = next();
            if (line.size() <= word.size() || line.compare(0, word.size(), word) != 0 || line[word.size()] != ' ') {
                fail("\"" + std::string(word) + "\" is missing");
            }
            return line.substr(word.size() + 1);
        }

        std::vector<uint64_t> numbers(std::string_view line, size_t count) const {
            std::vector<uint64_t> found;
            const char *at = line.data(), *const end = at + line.size();
            while (true) {
                uint64_t n = 0;
                const auto [stop, error] = std::from_chars(at, end, n);
                if (error != std::errc() || (stop != end && *stop != ' ')) {
                    fail("no number");
                }
                found.push_back(n);
                if (stop == end) {
                    break;
                }
                at = stop + 1;
            }
            if (found.size() != count) {
                fail("not " + std::to_string(count) + " numbers");
            }
            return found;
        }

        [[noreturn]] void fail(const std::string& why) const {
            throw std::runtime_error("the list of the weights, line " + std::to_string(number_) + ": " + why);
        }

    private:
        std::string text_;
        size_t at_ = 0;
        size_t number_ = 0;
    };

    WeightsList(Lines lines, const WeightsSpace& space) : file_(open_file(lines, space)) {
        // what is taken in each bank. The queue is one of them, so that a page there is refused like one on another
        std::vector<std::vector<AddressRange>> taken(space.banks);
        taken.at(space.queue_bank).push_back(space.queue);
        for (std::string line = lines.next(); line != "end"; line = lines.next()) {
            const std::vector<uint64_t> n = lines.numbers(line, 3 + space.banks);
            WeightsPiece piece{n[0], n[1], n[2], {n.begin() + 3, n.end()}};
            // the largest tile has 4 KB; this keeps a step of the writing small
            if (piece.page_size == 0 || piece.page_size > (1 << 20) || piece.page_size % space.alignment != 0) {
                lines.fail("pages of " + std::to_string(piece.page_size) + " bytes");
            }
            if (piece.pages == 0 || piece.pages > file_.size() / piece.page_size ||
                piece.offset > file_.size() - piece.size()) {
                lines.fail("the file doesn't have these pages");
            }
            for (uint32_t bank = 0; bank < space.banks; ++bank) {
                const uint64_t address = piece.addresses[bank], bytes = piece.pages_in(bank) * piece.page_size;
                if (bytes == 0) {
                    continue;
                }
                if (address % space.alignment != 0 || address < buffers_.first || address > buffers_.second ||
                    bytes > buffers_.second - address) {
                    lines.fail("address " + std::to_string(address) + " isn't in the memory for buffers");
                }
                taken[bank].emplace_back(address, address + bytes);
            }
            size_ += piece.size();
            pieces_.push_back(std::move(piece));
        }
        if (!lines.at_end()) {
            lines.fail("more after the end");
        }
        for (auto& bank : taken) {
            std::sort(bank.begin(), bank.end());
            const auto two = std::adjacent_find(
                bank.begin(), bank.end(), [](const auto& a, const auto& b) { return b.first < a.second; });
            if (two != bank.end()) {
                throw std::runtime_error(
                    "the list of the weights: two in the same place, or one in the command queue, at address " +
                    std::to_string((two + 1)->first));
            }
        }
    }

    // The lines before the weights. Also sets buffers_, which is initialized before
    InputFile open_file(Lines& lines, const WeightsSpace& space) {
        if (space.banks == 0 || space.alignment == 0 || space.queue.first >= space.queue.second) {
            throw std::runtime_error("the device's memory isn't known");
        }
        if (lines.after("weights") != "1 " + space.session) {
            lines.fail("another version, or of another session");
        }
        const std::vector<uint64_t> free = lines.numbers(lines.after("free"), 2);
        buffers_ = {std::max(free[0], space.buffers.first), std::min(free[1], space.buffers.second)};
        if (buffers_.first >= buffers_.second) {
            lines.fail("nothing of that is free for buffers");
        }
        return InputFile(lines.after("file"));
    }

    AddressRange buffers_;  // both say that they are for buffers
    InputFile file_;
    std::vector<WeightsPiece> pieces_;
    uint64_t size_ = 0;
};

}  // namespace hold_card
