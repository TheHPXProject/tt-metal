// SPDX-FileCopyrightText: © 2027 TheHPXProject
//
// SPDX-License-Identifier: Apache-2.0
//
// Tests weights_list.hpp without a chip: lists that are right are written to a pretended DRAM and compared page by
// page; everything that is wrong with a list has to be found before the first write.
//
//   g++ -std=c++20 -Wall -Wextra -Werror weights_list_check.cpp -o weights_list_check

#include "weights_list.hpp"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <random>
#include <sstream>

using namespace hold_card;
namespace fs = std::filesystem;

namespace {

int failures = 0;

void check(bool good, const std::string& what) {
    if (!good) {
        std::printf("FAILED: %s\n", what.c_str());
        ++failures;
    }
}

constexpr uint64_t file_size = 3'000'000;

// Four banks, as on the card; the runtime gives [64 KB, 4 MB) to buffers, the queue is in there, in bank 1
WeightsSpace space() {
    WeightsSpace s;
    s.session = "abc1";
    s.banks = 4;
    s.buffers = {0x10000, 0x400000};
    s.queue_bank = 1;
    s.queue = {0x200000, 0x240000};
    s.alignment = 64;
    return s;
}

class Folder {
public:
    Folder() {
        std::string name = (fs::temp_directory_path() / "weights_list_check-XXXXXX").string();
        if (::mkdtemp(name.data()) == nullptr) {
            std::perror("mkdtemp");
            std::exit(1);
        }
        path = name;
        std::mt19937 random(1);
        bytes.resize(file_size);
        for (auto& b : bytes) {
            b = static_cast<std::byte>(random());
        }
        std::ofstream(pages(), std::ios::binary).write(reinterpret_cast<const char*>(bytes.data()), file_size);
    }
    ~Folder() {
        std::error_code ignored;
        fs::remove_all(path, ignored);
    }

    std::string pages() const { return (path / "the pages").string(); }  // with a space
    std::string list(const std::string& text) const {
        const std::string name = (path / "list").string();
        std::ofstream(name, std::ios::binary) << text;
        return name;
    }

    fs::path path;
    std::vector<std::byte> bytes;
};

std::string head(const Folder& folder, const std::string& free = "65536 4194304") {
    return "weights 1 abc1\nfree " + free + "\nfile " + folder.pages() + "\n";
}

// What is written where, bank by bank; refuses what the list should have refused
struct Dram {
    std::vector<std::map<uint64_t, std::byte>> banks{4};
    uint64_t written = 0;

    void write(uint32_t bank, uint64_t address, const std::byte* data, size_t size) {
        const WeightsSpace s = space();
        const uint64_t end = address + size;
        check(bank < s.banks && address >= s.buffers.first && end <= s.buffers.second, "written outside of the space");
        check(bank != s.queue_bank || end <= s.queue.first || address >= s.queue.second, "written into the queue");
        for (size_t i = 0; i < size; ++i) {
            check(banks[bank].emplace(address + i, data[i]).second, "written twice");
        }
        written += size;
    }
};

void right_lists(const Folder& folder) {
    struct Piece {
        uint64_t offset, page_size, pages;
        uint64_t at[4];
    };
    const std::vector<Piece> pieces = {
        {0, 1088, 1000, {0x10000, 0x10000, 0x10000, 0x10000}},
        {1'088'000, 2048, 5, {0x80000, 0x81000, 0x82000, 0x83000}},     // ends in bank 0, each elsewhere
        {1'100'001, 1088, 3, {0x90000, 0x90000, 0x90000, 7}},           // no page in bank 3: its address means nothing
        {file_size - 64, 64, 1, {0x400000 - 64, 1, 2, 3}},              // the last bytes of the file and of the bank
        {64, 64, 4, {0x200000, 0x200000 - 64, 0x200000, 0x200000}},     // right before the queue, and beside its bank
        {64, 64, 4, {0x240000, 0x240000, 0x240000, 0x240000}}};         // right behind it, the same bytes again
    std::ostringstream text;
    text << head(folder);
    uint64_t size = 0;
    for (const auto& p : pieces) {
        text << p.offset << ' ' << p.page_size << ' ' << p.pages;
        for (const uint64_t a : p.at) {
            text << ' ' << a;
        }
        text << '\n';
        size += p.page_size * p.pages;
    }
    text << "end\n";
    const WeightsList list(folder.list(text.str()), space());
    check(list.size() == size, "the size of a list");
    // in steps of one round over the banks, of some, and in one
    for (const size_t step : {size_t{1}, size_t{10'000}, size_t{100'000'000}}) {
        Dram dram;
        int between = 0;
        list.write(
            [&](uint32_t bank, uint64_t at, const std::byte* data, size_t n) { dram.write(bank, at, data, n); },
            [&] { ++between; },
            step);
        check(dram.written == size, "all of a list is written");
        check(between >= static_cast<int>(pieces.size()), "between() is called");
        for (const auto& p : pieces) {
            for (uint64_t i = 0; i < p.pages * p.page_size; ++i) {
                const uint64_t page = i / p.page_size;
                const auto& bank = dram.banks[page % 4];
                const auto at = bank.find(p.at[page % 4] + page / 4 * p.page_size + i % p.page_size);
                if (at == bank.end() || at->second != folder.bytes[p.offset + i]) {
                    check(false, "the byte " + std::to_string(i) + " of the weight at " + std::to_string(p.offset));
                    break;
                }
            }
        }
    }
    // stopped: what was written is a beginning of the list
    Dram dram;
    int left = 3;
    try {
        list.write(
            [&](uint32_t bank, uint64_t at, const std::byte* data, size_t n) { dram.write(bank, at, data, n); },
            [&] {
                if (left-- == 0) {
                    throw std::runtime_error("stop");
                }
            },
            10'000);
        check(false, "a stop isn't passed on");
    } catch (const std::runtime_error& e) {
        check(std::string(e.what()) == "stop", "a stop is passed on");
    }
    // three steps of two rounds over four banks
    check(dram.written == 3 * 8 * 1088 && dram.banks[3].count(0x10000 + 6 * 1088 - 1) == 1, "a beginning is written");

    // between() comes after the reading: with a file that has become shorter it isn't reached
    const std::string shorter = (folder.path / "shorter").string();
    fs::copy_file(folder.pages(), shorter);
    const WeightsList cut(
        folder.list("weights 1 abc1\nfree 65536 4194304\nfile " + shorter + "\n0 64 4 65536 65536 65536 65536\nend\n"),
        space());
    fs::resize_file(shorter, 100);
    try {
        cut.write([](auto&&...) { check(false, "written"); }, [] { check(false, "between() before the reading"); });
        check(false, "a shorter file is read");
    } catch (const std::runtime_error& e) {
        check(std::string(e.what()).find("shorter") != std::string::npos, "a shorter file is refused");
    }

    WeightsList none(folder.list(head(folder) + "end\n"), space());
    none.write([](auto&&...) { check(false, "an empty list writes"); }, [] {});
}

void wrong_lists(const Folder& folder) {
    const auto refused = [&](const std::string& text, const std::string& why, WeightsSpace s = space()) {
        try {
            const WeightsList list(folder.list(text), s);
            check(false, "taken, but should be refused for \"" + why + "\":\n" + text);
        } catch (const std::runtime_error& e) {
            check(
                std::string(e.what()).find(why) != std::string::npos,
                "refused for \"" + std::string(e.what()) + "\" instead of \"" + why + "\"");
        }
    };
    const std::string h = head(folder), good = "0 1088 8 65536 65536 65536 65536\n";
    { const WeightsList list(folder.list(h + good + "end\n"), space()); }  // else the ones below say nothing

    // the whole list
    refused("", "isn't complete");
    refused(h + good, "isn't complete");
    refused(h + good + "end", "isn't complete");  // cut off in the last line
    refused(h + good + "\nend\n", "no number");
    refused(h + good + "end\n" + h + good + "end\n", "more after the end");
    refused(h + good + "end\n\n", "more after the end");
    refused("weights 2 abc1\n" + h.substr(h.find("free")) + good + "end\n", "another version");
    refused("weights 1 abc2\n" + h.substr(h.find("free")) + good + "end\n", "another session");
    refused("weights 1 abc1\nfile x\n", "\"free\" is missing");
    refused("weights 1 abc1\nfree 65536 4194304\nfile " + folder.path.string() + "\nend\n", "no regular file");
    refused("weights 1 abc1\nfree 65536 4194304\nfile /nowhere/at all\nend\n", "can't open");
    refused(head(folder, "5 5") + good + "end\n", "nothing of that is free");
    refused(head(folder, "4194304 9999999999") + good + "end\n", "nothing of that is free");
    refused(head(folder, "65536") + good + "end\n", "not 2 numbers");

    const auto piece = [&](const std::string& line, const std::string& why) {
        refused(h + line + "\nend\n", why);
        refused(h + "2048 64 4 3000000 3000000 3000000 3000000\n" + line + "\nend\n", why);  // also as a later one
    };
    // numbers
    piece("0 1088 8 65536 65536 65536", "not 7 numbers");
    piece("0 1088 8 65536 65536 65536 65536 65536", "not 7 numbers");
    piece("0 1088 8 65536 65536 65536 -65536", "no number");
    piece("0 1088 8 65536 65536 65536 0x10000", "no number");
    piece("0 1088 8 65536  65536 65536 65536", "no number");
    piece("0 1088 8 65536 65536 65536 65536 ", "no number");
    piece("0 1088 8 65536 65536 65536 99999999999999999999", "no number");
    // the file, also where a sum or a product doesn't fit into 64 bits
    piece("0 0 8 65536 65536 65536 65536", "pages of 0 bytes");
    piece("0 100 8 65536 65536 65536 65536", "pages of 100 bytes");
    piece("0 1048640 1 65536 65536 65536 65536", "pages of 1048640 bytes");
    piece("0 1088 0 65536 65536 65536 65536", "doesn't have these pages");
    piece("2999937 64 1 65536 65536 65536 65536", "doesn't have these pages");
    piece("18446744073709551615 64 1 65536 65536 65536 65536", "doesn't have these pages");
    piece("0 64 288230376151711745 65536 65536 65536 65536", "doesn't have these pages");
    // the addresses
    piece("0 1088 8 65536 65536 65536 65537", "isn't in the memory for buffers");
    piece("0 1088 8 65536 65536 65536 65472", "isn't in the memory for buffers");
    piece("0 1088 8 65536 65536 4194304 65536", "isn't in the memory for buffers");
    piece("0 1088 8 65536 4192192 65536 65536", "isn't in the memory for buffers");  // the second page is half out
    piece("0 64 1 18446744073709551552 65536 65536 65536", "isn't in the memory for buffers");
    // the command queue in bank 1, [2097152, 2359296): its first and last page, around it, and its middle
    piece("0 64 4 65536 2097152 65536 65536", "in the command queue");
    piece("0 64 4 65536 2359232 65536 65536", "in the command queue");
    piece("0 64 8 65536 2097088 65536 65536", "in the command queue");
    piece("0 64 2 65536 2200000 65536 65536", "in the command queue");
    piece("0 1088 1200 2097152 2000000 2097152 2097152", "in the command queue");
    // two in one place
    piece("0 1088 8 65536 65536 65536 65536\n9000 64 4 131072 131072 131072 67648", "two in the same place");
    piece("0 64 4 65536 65536 65536 65536\n0 64 4 131072 131072 65536 131072", "two in the same place");

    // what the model says is free counts as well
    refused(head(folder, "65536 69632") + "0 1088 16 65536 65536 65536 65536\nend\n", "isn't in the memory for");
    refused(head(folder, "70016 4194304") + good + "end\n", "isn't in the memory for buffers");
    // a model can't make the runtime's part larger
    refused(head(folder, "0 99999999999") + "0 1088 8 0 65536 65536 65536\nend\n", "isn't in the memory for buffers");

    // a list that is no file of its own, and one without an end
    const auto not_read = [&](const std::string& path, const std::string& why) {
        try {
            const WeightsList list(path, space());
            check(false, path + " is taken as a list");
        } catch (const std::runtime_error& e) {
            check(std::string(e.what()).find(why) != std::string::npos, path + ": " + e.what());
        }
    };
    const std::string pipe = (folder.path / "pipe").string(), large = (folder.path / "large").string();
    check(::mkfifo(pipe.c_str(), 0600) == 0, "mkfifo");
    std::ofstream(large).close();
    fs::resize_file(large, (uint64_t{16} << 20) + 1);
    not_read(pipe, "no regular file");  // and doesn't block
    not_read("/dev/zero", "no regular file");
    not_read(folder.path.string(), "no regular file");
    not_read("/nowhere/at all", "can't open");
    not_read(large, "too long");

    WeightsSpace unknown = space();
    unknown.queue = {0, 0};
    refused(h + good + "end\n", "isn't known", unknown);
}

}  // namespace

int main() {
    const Folder folder;
    right_lists(folder);
    wrong_lists(folder);
    std::printf("%d failures\n", failures);
    return failures == 0 ? 0 : 1;
}
