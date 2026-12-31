// SPDX-FileCopyrightText: © 2026 TheHPXProject
//
// SPDX-License-Identifier: Apache-2.0

// What cq_program_times.cpp keeps in the L1 of the core reserved for the real-time profiler, at the start of what the
// dispatcher leaves free there. Shared with those who read it: a replayer while programs run
// (tt_metal/replay/program_times.cpp), and the host at the end (tt_metal/distributed/program_times.cpp).

#pragma once

#include <cstddef>
#include <cstdint>

#include "hostdev/realtime_profiler_msgs.h"

constexpr uint32_t PROGRAM_TIMES_CAPACITY = 32768;  // a power of 2; 1 MiB of records

struct ProgramTimesRing {
    // Records written since the start. Record n is in slot n % PROGRAM_TIMES_CAPACITY: the oldest ones are overwritten
    volatile uint32_t written;
    volatile uint32_t running;  // 1 while the kernel runs, 2 once dispatch_s has ended and all is written
    // The core's wall clock, written again and again while the kernel runs, in this order: the upper half, the lower
    // one, and the upper one again. Somebody who reads all three at once has a time if both upper halves are the same
    volatile uint32_t clock_hi;
    volatile uint32_t clock_lo;
    volatile uint32_t clock_hi_again;
    uint32_t unused[11];
    realtime_profiler_record_t records[PROGRAM_TIMES_CAPACITY];
};

static_assert(sizeof(realtime_profiler_record_t) == 32);
static_assert(offsetof(ProgramTimesRing, records) == 64);
