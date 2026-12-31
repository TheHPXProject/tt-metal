// SPDX-FileCopyrightText: © 2026 TheHPXProject
//
// SPDX-License-Identifier: Apache-2.0

// hold_card [--program-times] DIR: holds a Blackhole card for replayers on its nodes (tt_metal/replay). Opens the
// device, hands command queue 0 over, and promises each replayer to leave the device as it is, so that the next one can
// take the queue over if it dies. Started by the program that runs the replayers, on the card's host: that asks through
// stdin and gets the answers from stdout (holder_questions.hpp). First comes one line without a question:
//
//   0 ready 1 SESSION       the device is open, 1 is the version of the questions
//   0 failed REASON         nothing was handed over
//
// DIR must not exist or be empty. The handovers are written there, handover-1.bin and so on.
//
// With --program-times the dispatcher notes when programs start and end (tt_metal/distributed/program_times.hpp). It
// never waits for that. Its last 32768 commands are written to DIR/program-times.txt before the device is closed, in
// cycles of the device's clock. If the device is left open, nobody reads them. The handovers say where the records are,
// so that a replayer can read them while programs run (tt_metal/replay/program_times.hpp).
//
// While a replayer may use the queue, and as long as it wasn't given back, nothing here closes the device: tt-metal
// would write into the queue from the wrong place, which can hang the card. Nor does the end of the parent. Then the
// device is closed if the queue is the runtime's or unused, and otherwise stays open until somebody creates DIR/give-up
// by hand. Whoever starts this must not end it, and must not run it where something else does so with SIGKILL, such as
// a container that stops.
//
// Messages go to stderr, also tt-metal's log, which it writes to stdout. That should be a file: a pipe that nobody
// reads blocks this program.
//
// The environment has to have TT_METAL_DRAM_BACKED_CQ=1, TT_METAL_RESERVED_DRAM_CHANNELS=4,5,6,7,
// TT_METAL_ENABLE_BLACKHOLE_DRAM_PROGRAMMABLE_CORES=0 and TT_METAL_DISABLE_DMA_OPS=1, and nothing of an MPI job. This
// is checked before the device is opened: opening alone already writes to the channels that aren't reserved, which are
// the memory of the nodes' Linux.
//
// Exit codes: 0 the device is closed; 1 failed before the handover; 3 left without closing the device. Any other end
// (abort, a signal) means the same as 3. After 3 nothing may open the device before the chip is known to have finished.
// /var/tmp/hand_over_card.in-use stays then, which keeps this program from starting, and others that look for the same
// file. It also stays after 1 if nobody knows how the chip is. A system that deletes old files there does so with this
// one once the program has ended.

#include "hold_card.hpp"

int main(int argc, char** argv) {
    return hold_card::run(
        argc, argv, /*simulator=*/false, [](auto& /*memory*/, const auto& /*dir*/) { return [] { return 1000; }; });
}
