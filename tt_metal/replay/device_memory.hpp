// SPDX-FileCopyrightText: © 2026 TheHPXProject
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <thread>

// tt_metal_replay replays command lists saved by CommandList::save() without tt-metal's host runtime, on a host that
// reaches the chip some other way, such as the X280 cores of a Blackhole card through their windows into the chip's
// network. It builds its commands with tt-metal's own code (DeviceCommand, write_replay_commands(),
// write_patch_commands()); all it needs from its host is DeviceMemory.
namespace tt::tt_metal::replay {

// Reads and writes on the chip's network. Coordinates are translated NOC coordinates, as tt-metal uses them in its
// commands and as CommandList::save() records them. Everything the replayer writes goes to L1 of the dispatch cores
// and to the DRAM cores.
class DeviceMemory {
public:
    virtual ~DeviceMemory() = default;

    // Writes size_B bytes from src to address on the core at (noc_x, noc_y).
    virtual void write(uint32_t noc_x, uint32_t noc_y, uint64_t address, const void* src, size_t size_B) = 0;

    // Reads size_B bytes at address on the core at (noc_x, noc_y) into dst.
    virtual void read(uint32_t noc_x, uint32_t noc_y, uint64_t address, void* dst, size_t size_B) = 0;

    // Writes issued before have arrived before any write issued after. The replayer calls it where tt-metal's host
    // runtime orders its writes (tt_driver_atomics::sfence() before a fetch-queue entry): the prefetcher must not see
    // an entry before the commands it points to.
    virtual void fence() = 0;

    // Called while the replayer waits for the device, such as for room in the fetch queue. A host with a scheduler of
    // its own, such as HPX, runs other work here.
    virtual void yield() { std::this_thread::yield(); }

protected:
    DeviceMemory() = default;
    DeviceMemory(const DeviceMemory&) = default;
    DeviceMemory& operator=(const DeviceMemory&) = default;
    DeviceMemory(DeviceMemory&&) = default;
    DeviceMemory& operator=(DeviceMemory&&) = default;
};

}  // namespace tt::tt_metal::replay
