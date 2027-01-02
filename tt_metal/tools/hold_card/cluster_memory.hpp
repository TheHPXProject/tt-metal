// SPDX-FileCopyrightText: © 2026 TheHPXProject
//
// SPDX-License-Identifier: Apache-2.0

// The replayer's DeviceMemory over the cluster of tt-metal in this process. hold_card only reads the queue with it, and
// writes weights; the simulated device of a test is written through it as well.

#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include <llrt/tt_cluster.hpp>

#include "distributed/mesh_device_impl.hpp"
#include "tt_metal/impl/context/metal_context.hpp"
#include "tt_metal/replay/device_memory.hpp"

namespace hold_card {

class ClusterMemory final : public tt::tt_metal::replay::DeviceMemory {
public:
    explicit ClusterMemory(tt::tt_metal::distributed::MeshDevice& mesh_device) :
        cluster_(tt::tt_metal::MetalContext::instance(mesh_device.impl().get_context_id()).get_cluster()),
        chip_(mesh_device.get_devices().front()->id()) {}

    void write(uint32_t noc_x, uint32_t noc_y, uint64_t address, const void* src, size_t size_B) override {
        check(address, size_B);
        cluster_.write_core(src, static_cast<uint32_t>(size_B), tt_cxy_pair(chip_, noc_x, noc_y), address);
    }
    void read(uint32_t noc_x, uint32_t noc_y, uint64_t address, void* dst, size_t size_B) override {
        check(address, size_B);
        cluster_.read_core(dst, static_cast<uint32_t>(size_B), tt_cxy_pair(chip_, noc_x, noc_y), address);
    }
    void fence() override {
        cluster_.dram_barrier(chip_);
        cluster_.l1_barrier(chip_);
    }
    // fence() for writes to the DRAM alone. Doesn't touch the worker cores, which may be a replayer's
    void dram_fence() { cluster_.dram_barrier(chip_); }
    void yield() override { cluster_.advance_device_execution(chip_); }

private:
    // as chip_memory on a node, so that a test here finds what it would refuse
    static void check(uint64_t address, size_t size_B) {
        if (address % 4 != 0 || size_B % 4 != 0) {
            throw std::runtime_error("ClusterMemory: addresses and sizes must be multiples of 4, as on a node");
        }
    }

    const tt::Cluster& cluster_;
    int chip_;
};

}  // namespace hold_card
