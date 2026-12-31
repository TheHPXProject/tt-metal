// SPDX-FileCopyrightText: © 2026 TheHPXProject
//
// SPDX-License-Identifier: Apache-2.0

// Collects dispatch_s's records of when programs ran, on the BRISC of the core reserved for the real-time profiler. In
// place of cq_realtime_profiler.cpp, which hands them on to the host: here the last ones stay in L1, and the host reads
// them when the queue is idle. So nothing has to read along while programs run, and nobody waits for anybody:
// dispatch_s has REALTIME_PROFILER_NEVER_WAIT, and here the oldest records are overwritten.
//
// Ends when dispatch_s does. Defines of the host: DISPATCH_CORE_NOC_X, DISPATCH_CORE_NOC_Y, REALTIME_PROFILER_MSG_ADDR
// (the same address on both cores), PROGRAM_TIMES_ADDR.

#include <cstddef>
#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "hostdev/realtime_profiler_msgs.h"
#include "risc_common.h"
#include "tt_metal/impl/dispatch/kernels/program_times_ring.hpp"

static_assert(offsetof(realtime_profiler_msg_t, records) % 16 == 0, "records are read over the NOC into aligned L1");

void kernel_main() {
    // dispatch_s writes its index into this core's copy of the message, which the host has zeroed
    auto* msg = reinterpret_cast<volatile tt_l1_ptr realtime_profiler_msg_t*>(REALTIME_PROFILER_MSG_ADDR);
    auto* ring = reinterpret_cast<volatile tt_l1_ptr ProgramTimesRing*>(PROGRAM_TIMES_ADDR);
    constexpr uint32_t records = PROGRAM_TIMES_ADDR + offsetof(ProgramTimesRing, records);
    constexpr uint32_t dispatch_records = REALTIME_PROFILER_MSG_ADDR + offsetof(realtime_profiler_msg_t, records);
    const uint64_t dispatch_rd_idx = get_noc_addr(
        DISPATCH_CORE_NOC_X,
        DISPATCH_CORE_NOC_Y,
        REALTIME_PROFILER_MSG_ADDR + offsetof(realtime_profiler_msg_t, record_rd_idx));

    uint32_t rd_idx = 0;   // of dispatch_s's ring
    uint32_t written = 0;  // of the ring here
    ring->running = 1;
    while (true) {
        invalidate_l1_cache();
        const uint32_t published = msg->record_wr_idx;
        const uint32_t wr_idx = published & REALTIME_PROFILER_RECORD_WR_IDX_MASK;
        if (rd_idx != wr_idx) {
            // dispatch_s never has more than its slots published and not read
            while (rd_idx != wr_idx) {
                const uint32_t from =
                    (rd_idx & (REALTIME_PROFILER_RECORD_SLOTS - 1)) * sizeof(realtime_profiler_record_t);
                const uint32_t to = (written & (PROGRAM_TIMES_CAPACITY - 1)) * sizeof(realtime_profiler_record_t);
                noc_async_read(
                    get_noc_addr(DISPATCH_CORE_NOC_X, DISPATCH_CORE_NOC_Y, dispatch_records + from),
                    records + to,
                    sizeof(realtime_profiler_record_t));
                rd_idx = (rd_idx + 1) & REALTIME_PROFILER_RECORD_WR_IDX_MASK;
                ++written;
            }
            noc_async_read_barrier();
            ring->written = written;
            // The slots are free again only now that they are read
            noc_inline_dw_write(dispatch_rd_idx, rd_idx);
        }
        if ((published & REALTIME_PROFILER_RECORD_WR_IDX_TERMINATE) != 0) {
            noc_async_write_barrier();
            ring->running = 2;
            return;
        }
    }
}
