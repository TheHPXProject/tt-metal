// SPDX-FileCopyrightText: © 2026 TheHPXProject
//
// SPDX-License-Identifier: Apache-2.0

// What cq_program_times.cpp keeps in the L1 of the core reserved for the real-time profiler, at the start of what the
// dispatcher leaves free there. Shared with the host, which reads it (tt_metal/distributed/program_times.cpp).

#pragma once

#include <cstddef>
#include <cstdint>

#include "hostdev/realtime_profiler_msgs.h"

constexpr uint32_t PROGRAM_TIMES_CAPACITY = 32768;  // a power of 2; 1 MiB of records

struct ProgramTimesRing {
    // Records written since the start. Record n is in slot n % PROGRAM_TIMES_CAPACITY: the oldest ones are overwritten
    volatile uint32_t written;
    volatile uint32_t running;  // 1 while the kernel runs, 2 once dispatch_s has ended and all is written
    uint32_t unused[14];
    realtime_profiler_record_t records[PROGRAM_TIMES_CAPACITY];
};

static_assert(sizeof(realtime_profiler_record_t) == 32);
static_assert(offsetof(ProgramTimesRing, records) == 64);
