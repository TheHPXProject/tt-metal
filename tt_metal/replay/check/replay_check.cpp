// SPDX-FileCopyrightText: © 2026 TheHPXProject
//
// SPDX-License-Identifier: Apache-2.0

// replay_check <directory>: checks a tt_metal_replay built for another host, such as the X280 cores of a Blackhole
// card, against a run on a device. The directory holds what CommandListTest.ReplaysASavedListWithoutTheRuntime saves
// with TT_METAL_REPLAY_SAVE_DIR: a saved command list, the handover of a command queue, the words that patch the
// list's tensor parameter "input", and the number and checksum of the writes its second round made to the device.
// This program repeats that round against a memory that only takes note of the writes, and compares.
//
// It needs no device: the round writes the patches and the replay into the command queue, and the queue reads the
// device only when its fetch queue is full, which a handover after Finish() never is. A read fails here.

#include <cstdint>
#include <cstdio>
#include <exception>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

#include "command_list.hpp"
#include "command_queue.hpp"
#include "device_memory.hpp"
#include "handover.hpp"

namespace replay = tt::tt_metal::replay;

namespace {

// The checksum of the test's ChecksummedMemory: FNV-1a over the coordinates, the address, the size and the bytes of
// each write, in this order and little-endian.
class ChecksumMemory final : public replay::DeviceMemory {
public:
    void write(uint32_t noc_x, uint32_t noc_y, uint64_t address, const void* src, size_t size_B) override {
        const uint64_t size = size_B;
        add(&noc_x, sizeof(noc_x));
        add(&noc_y, sizeof(noc_y));
        add(&address, sizeof(address));
        add(&size, sizeof(size));
        add(src, size_B);
        ++num_writes_;
    }

    void read(uint32_t, uint32_t, uint64_t address, void*, size_t) override {
        throw std::runtime_error("replay_check reads no device, but was asked to read address " + std::to_string(address));
    }

    void fence() override {}
    void yield() override {}

    uint64_t checksum() const { return checksum_; }
    size_t num_writes() const { return num_writes_; }

private:
    void add(const void* data, size_t size_B) {
        for (size_t i = 0; i < size_B; ++i) {
            checksum_ = (checksum_ ^ static_cast<const uint8_t*>(data)[i]) * 0x100000001b3ull;
        }
    }

    uint64_t checksum_ = 0xcbf29ce484222325ull;
    size_t num_writes_ = 0;
};

std::vector<std::byte> read_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("cannot open " + path);
    }
    std::vector<char> data{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
    std::vector<std::byte> bytes(data.size());
    for (size_t i = 0; i < data.size(); ++i) {
        bytes[i] = static_cast<std::byte>(data[i]);
    }
    return bytes;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s <directory saved with TT_METAL_REPLAY_SAVE_DIR>\n", argv[0]);
        return 2;
    }
    const std::string dir = argv[1];
    try {
        const auto image = read_file(dir + "/command_list.bin");
        const auto handover_file = read_file(dir + "/handover.bin");
        std::vector<uint32_t> words_b;
        std::ifstream words(dir + "/input_b.txt");
        for (uint32_t word = 0; words >> std::hex >> word;) {
            words_b.push_back(word);
        }
        size_t expected_writes = 0;
        uint64_t expected_checksum = 0;
        std::ifstream(dir + "/writes.txt") >> expected_writes >> std::hex >> expected_checksum;

        // The second round of the test: from the handover, patch the input to B and replay.
        auto handover = replay::load_handover(handover_file);
        replay::CommandList list(image, handover.device);
        ChecksumMemory memory;
        replay::CommandQueue cq(memory, handover.cq, handover.cq_state);
        list.update_args(cq, {.tensor_args = {{"input", words_b}}});
        list.replay(cq, handover.workers);

        std::printf(
            "writes %zu, checksum %016llx; on the device: writes %zu, checksum %016llx\n",
            memory.num_writes(),
            static_cast<unsigned long long>(memory.checksum()),
            expected_writes,
            static_cast<unsigned long long>(expected_checksum));
        if (memory.num_writes() != expected_writes || memory.checksum() != expected_checksum) {
            std::printf("DIFFERENT\n");
            return 1;
        }
        std::printf("same\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "replay_check: %s\n", e.what());
        return 1;
    }
}
