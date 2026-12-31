// SPDX-FileCopyrightText: © 2026 TheHPXProject
//
// SPDX-License-Identifier: Apache-2.0

#include "program_times.hpp"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <span>
#include <string>
#include <utility>

#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt_stl/assert.hpp>

#include "context/metal_context.hpp"
#include "device/device_manager.hpp"
#include "dispatch/command_queue_common.hpp"
#include "dispatch/dispatch_core_manager.hpp"
#include "dispatch/dispatch_mem_map.hpp"
#include "dispatch/host_cq.hpp"
#include "dispatch/kernels/cq_commands.hpp"
#include "distributed/fd_mesh_command_queue.hpp"
#include "distributed/mesh_device_impl.hpp"
#include "distributed/mesh_workload_utils.hpp"
#include "llrt/hal.hpp"
#include "llrt/tt_cluster.hpp"
#include "program/program_impl.hpp"
#include "program/slow_dispatch.hpp"
#include "tt_metal/impl/dispatch/kernels/program_times_ring.hpp"

namespace tt::tt_metal {

namespace {

using Message = realtime_profiler_msgs::realtime_profiler_msg_t;

// Where everything is. The reserved core isn't in the L1 allocator's table, so nothing else is ever put there.
struct Places {
    MetalContext& context;
    IDevice& device;
    CoreCoord collector;   // logical, the core reserved for the real-time profiler
    CoreCoord dispatcher;  // logical, dispatch_s
    uint32_t message = 0;  // realtime_profiler_msg_t, on both cores
    uint32_t ring = 0;     // ProgramTimesRing, on the collector

    uint32_t field(Message::Field which) const {
        return message + context.hal()
                             .get_realtime_profiler_msgs_factory(HalProgrammableCoreType::TENSIX)
                             .offset_of<Message>(which);
    }

    tt_cxy_pair on_chip(const CoreCoord& core) const {
        return {static_cast<size_t>(device.id()), device.virtual_core_from_logical_core(core, CoreType::WORKER)};
    }

    void write(const CoreCoord& core, uint32_t address, std::span<const uint32_t> words) const {
        context.get_cluster().write_core(words.data(), words.size_bytes(), on_chip(core), address);
    }

    void read(const CoreCoord& core, uint32_t address, std::span<uint32_t> words) const {
        context.get_cluster().read_core(words.data(), words.size_bytes(), on_chip(core), address);
    }
};

Places places_of(distributed::MeshDevice& mesh_device) {
    const auto devices = mesh_device.get_devices();
    TT_FATAL(devices.size() == 1, "The times of programs are recorded on one device, the mesh has {}", devices.size());
    IDevice& device = *devices.front();
    auto& context = MetalContext::instance(mesh_device.impl().get_context_id());
    auto& cores = context.get_dispatch_core_manager();
    const auto collector = cores.get_reserved_realtime_profiler_core(device.id());
    TT_FATAL(
        collector.has_value(),
        "No core is reserved for the real-time profiler: is the dispatcher on Tensix cores?");
    TT_FATAL(cores.is_dispatcher_s_core_allocated(device.id(), 0, 0), "The device has no dispatch_s");
    const tt_cxy_pair& dispatcher = cores.dispatcher_s_core(device.id(), 0, 0);
    const auto& map = context.dispatch_mem_map();
    return {
        .context = context,
        .device = device,
        .collector = CoreCoord(collector->x, collector->y),
        .dispatcher = CoreCoord(dispatcher.x, dispatcher.y),
        .message = map.get_device_command_queue_addr(CommandQueueDeviceAddrType::REALTIME_PROFILER_MSG, 0),
        .ring = map.get_device_command_queue_addr(CommandQueueDeviceAddrType::UNRESERVED, 0),
    };
}

}  // namespace

replay::ProgramTimesPlace start_program_times(distributed::MeshDevice& mesh_device) {
    const Places places = places_of(mesh_device);
    const auto& hal = places.context.hal();

    uint32_t reader = 0;
    places.read(places.dispatcher, places.field(Message::Field::realtime_profiler_core_noc_xy), {&reader, 1});
    TT_FATAL(
        reader == 0,
        "The dispatcher's records have a reader already, tt-metal's real-time profiler or this one");
    const uint32_t end = places.ring + static_cast<uint32_t>(sizeof(ProgramTimesRing));
    const uint32_t l1_end = hal.get_dev_addr(HalProgrammableCoreType::TENSIX, HalL1MemAddrType::BASE) +
                            hal.get_dev_size(HalProgrammableCoreType::TENSIX, HalL1MemAddrType::BASE);
    TT_FATAL(end <= l1_end, "The records end at {:#x}, but L1 at {:#x}", end, l1_end);

    // The collector starts from its own zeroed copy of the message, dispatch_s from the one that tt-metal has zeroed
    const auto& factory = hal.get_realtime_profiler_msgs_factory(HalProgrammableCoreType::TENSIX);
    const std::vector<uint32_t> zeros(
        std::max<size_t>(factory.size_of<Message>(), offsetof(ProgramTimesRing, records)) / sizeof(uint32_t), 0);
    places.write(
        places.collector, places.message, std::span(zeros).first(factory.size_of<Message>() / sizeof(uint32_t)));
    places.write(
        places.collector, places.ring, std::span(zeros).first(offsetof(ProgramTimesRing, records) / sizeof(uint32_t)));

    const CoreCoord dispatcher = places.device.virtual_core_from_logical_core(places.dispatcher, CoreType::WORKER);
    DataMovementConfig config;
    config.processor = DataMovementProcessor::RISCV_0;
    config.noc = NOC::RISCV_0_default;
    config.defines["DISPATCH_CORE_NOC_X"] = std::to_string(dispatcher.x);
    config.defines["DISPATCH_CORE_NOC_Y"] = std::to_string(dispatcher.y);
    config.defines["REALTIME_PROFILER_MSG_ADDR"] = std::to_string(places.message);
    config.defines["PROGRAM_TIMES_ADDR"] = std::to_string(places.ring);

    // The program's code is on the device once it is launched, nothing needs the host's copy after that
    Program program = CreateProgram(mesh_device);
    CreateKernel(program, "tt_metal/impl/dispatch/kernels/cq_program_times.cpp", places.collector, config);
    program.impl().compile(&places.device, /*force_slow_dispatch=*/true);
    {
        // A launch past the command queue is checked against this mark, as for tt-metal's own profiler
        auto& manager = *places.context.device_manager();
        const auto id = places.device.id();
        const struct Unmarked {
            DeviceManager& manager;
            ChipId id;
            ~Unmarked() { manager.mark_rt_profiler_device_init_complete(id); }
        } unmarked{manager, id};
        manager.clear_rt_profiler_device_init_complete(id);
        slow_dispatch::WriteRuntimeArgsToDevice(places.device, program, /*force_slow_dispatch=*/true);
        slow_dispatch::LaunchProgramAsync(places.device, program, /*force_slow_dispatch=*/true);
    }

    // Without a collector that runs there would be no times, but nobody would notice before the end
    const uint32_t running_at = places.ring + static_cast<uint32_t>(offsetof(ProgramTimesRing, running));
    const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    for (uint32_t running = 0; running != 1;) {
        TT_FATAL(std::chrono::steady_clock::now() < until, "The kernel that collects the times doesn't start");
        places.context.get_cluster().advance_device_execution(places.device.id());  // only a simulator needs it
        places.read(places.collector, running_at, {&running, 1});
    }

    // Only now, and the address first: dispatch_s records as soon as it finds the core
    const uint32_t core_field = places.field(Message::Field::realtime_profiler_core_noc_xy);
    const uint32_t index_field = places.field(Message::Field::realtime_profiler_remote_wr_idx_addr);
    const uint32_t index = places.field(Message::Field::record_wr_idx) | REALTIME_PROFILER_NEVER_WAIT;
    places.write(places.dispatcher, index_field, {&index, 1});
    places.context.get_cluster().l1_barrier(places.device.id());
    const CoreCoord collector = places.device.virtual_core_from_logical_core(places.collector, CoreType::WORKER);
    const uint32_t noc_xy = hal.noc_xy_encoding(collector.x, collector.y);
    places.write(places.dispatcher, core_field, {&noc_xy, 1});
    places.context.get_cluster().l1_barrier(places.device.id());

    // The dispatch kernels clear both when they start
    uint32_t core_there = 0;
    uint32_t index_there = 0;
    places.read(places.dispatcher, core_field, {&core_there, 1});
    places.read(places.dispatcher, index_field, {&index_there, 1});
    if (core_there != noc_xy || index_there != index) {
        const uint32_t off = 0;
        places.write(places.dispatcher, core_field, {&off, 1});
        TT_THROW("The dispatcher didn't keep where its records go: its kernels were still starting");
    }
    return {
        .noc_x = static_cast<uint32_t>(collector.x),
        .noc_y = static_cast<uint32_t>(collector.y),
        .address = places.ring,
    };
}

ProgramTimes read_program_times(distributed::MeshDevice& mesh_device) {
    const Places places = places_of(mesh_device);
    auto* queue = dynamic_cast<distributed::FDMeshCommandQueue*>(&mesh_device.mesh_command_queue(0));
    TT_FATAL(queue != nullptr, "The times of programs come from a fast-dispatch command queue");

    // The last program is in the record that the next command ends. finish() sends such a command only for tt-metal's
    // own profiler
    const auto workers = queue->expected_num_workers_completed();
    for (const auto& sub_device : mesh_device.impl().get_sub_device_ids()) {
        distributed::write_rt_profiler_flush(host_cq(places.device, 0), sub_device, workers[*sub_device]);
    }
    queue->finish();
    // dispatch_s and the collector may be a little behind dispatch_d, which finish() waits for. Without a collector
    // that works this is given up, the records are read all the same
    const auto written = places.ring + static_cast<uint32_t>(offsetof(ProgramTimesRing, written));
    constexpr uint32_t record_size = sizeof(realtime_profiler_record_t);
    const auto command_field = places.ring + static_cast<uint32_t>(
                                                 offsetof(ProgramTimesRing, records) +
                                                 offsetof(realtime_profiler_record_t, kernel_start) +
                                                 offsetof(realtime_profiler_timestamp_t, header));
    const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(1);
    for (uint32_t count = 0, command = 0; std::chrono::steady_clock::now() < until;) {
        places.read(places.collector, written, {&count, 1});
        if (count != 0) {
            const uint32_t last = (count - 1) % PROGRAM_TIMES_CAPACITY * record_size;
            places.read(places.collector, command_field + last, {&command, 1});
            if (command == CQ_DISPATCH_CMD_RT_PROFILER_FLUSH) {
                break;
            }
        }
        places.context.get_cluster().advance_device_execution(places.device.id());  // only a simulator needs it
    }

    ProgramTimes times;
    places.read(places.dispatcher, places.field(Message::Field::record_full_wait_count), {&times.dropped, 1});
    places.read(places.collector, written, {&times.recorded, 1});

    constexpr uint32_t words = sizeof(realtime_profiler_record_t) / sizeof(uint32_t);
    const uint32_t kept = std::min(times.recorded, PROGRAM_TIMES_CAPACITY);
    std::vector<uint32_t> records(size_t{kept} * words);
    if (kept != 0) {
        places.read(places.collector, places.ring + offsetof(ProgramTimesRing, records), records);
    }
    times.commands.reserve(kept);
    const auto time = [](const uint32_t* stamp) { return (uint64_t{stamp[0]} << 32) | stamp[1]; };
    // A record in which no program was seen to complete still has the end of the one that was in its slot before
    uint64_t end = 0;
    for (uint32_t n = times.recorded - kept; n != times.recorded; ++n) {
        const uint32_t* record = records.data() + size_t{n % PROGRAM_TIMES_CAPACITY} * words;
        end = std::max(end, time(record + 4));
        times.commands.push_back({
            .start = time(record),
            .end = end,
            .program_id = record[2],
            .command = record[3],
            .dropped = record[7],
        });
    }
    return times;
}

}  // namespace tt::tt_metal
