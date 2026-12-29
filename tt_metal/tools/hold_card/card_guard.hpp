// SPDX-FileCopyrightText: © 2026 TheHPXProject
//
// SPDX-License-Identifier: Apache-2.0
//
// What hold_card does before it opens the card.
//
// It says explicitly whether it is meant for the simulator or for the card, and check_environment() refuses if that
// isn't what tt-metal would open. Opening the card alone already writes to the DRAM channels that aren't reserved,
// which are the nodes' memory, and nothing in tt-metal notices.

#pragma once

#include <cerrno>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace hold_card {

inline std::string environment(const char* name) {
    const char* value = std::getenv(name);
    return value != nullptr ? value : "";
}

// Throws if the environment isn't right for the simulator (or for the card, if not simulator)
inline void check_environment(bool simulator) {
    // tt-metal takes the simulator for any value, even an empty one
    if (simulator && environment("TT_METAL_SIMULATOR").empty()) {
        throw std::runtime_error(
            "this run is for the simulator, but TT_METAL_SIMULATOR isn't set: tt-metal would open the card");
    }
    if (!simulator && std::getenv("TT_METAL_SIMULATOR") != nullptr) {
        throw std::runtime_error("this run is for the card, but TT_METAL_SIMULATOR is set");
    }
    if (environment("TT_METAL_RESERVED_DRAM_CHANNELS") != "4,5,6,7") {
        throw std::runtime_error(
            "TT_METAL_RESERVED_DRAM_CHANNELS must be 4,5,6,7: the nodes' Linux is in these channels");
    }
    if (environment("TT_METAL_DRAM_BACKED_CQ") != "1") {
        throw std::runtime_error("TT_METAL_DRAM_BACKED_CQ must be 1: a node reaches only a queue in DRAM");
    }
    // the DRAM tiles' own processors are the nodes'
    if (!simulator && environment("TT_METAL_ENABLE_BLACKHOLE_DRAM_PROGRAMMABLE_CORES") != "0") {
        throw std::runtime_error("TT_METAL_ENABLE_BLACKHOLE_DRAM_PROGRAMMABLE_CORES must be 0 on the card");
    }
    // A DMA write of tt-metal's right after opening the card once never completed, and the program had to leave the
    // card open. Without DMA tt-metal writes through its windows, which is slower.
    if (!simulator && environment("TT_METAL_DISABLE_DMA_OPS") != "1") {
        throw std::runtime_error("TT_METAL_DISABLE_DMA_OPS must be 1 on the card: a DMA transfer has hung");
    }
    // tt-metal would call MPI_Init as one more process of the job this was started in, whose end would end this program
    for (const char* name : {"OMPI_COMM_WORLD_SIZE", "PMIX_RANK"}) {
        if (std::getenv(name) != nullptr) {
            throw std::runtime_error(std::string(name) + " must not be set: this program is no part of an MPI job");
        }
    }
    // Nothing else. Many of tt-metal's settings read from the device in the background, build other kernels (which
    // would then be in the recordings), run commands when an operation takes long, or change the card itself, and there
    // are more with every version.
    for (char** entry = environ; *entry != nullptr; ++entry) {
        const std::string_view all(*entry);
        const std::string_view name = all.substr(0, all.find('='));
        if (!name.starts_with("TT_") && !name.starts_with("TTNN_")) {
            continue;
        }
        bool known = false;
        for (const std::string_view allowed :
             {"TT_METAL_RUNTIME_ROOT",
              "TT_METAL_HOME",
              "TT_METAL_CACHE",
              "TT_METAL_LOGS_PATH",
              "TT_METAL_DRAM_BACKED_CQ",
              "TT_METAL_RESERVED_DRAM_CHANNELS",
              "TT_METAL_ENABLE_BLACKHOLE_DRAM_PROGRAMMABLE_CORES",
              "TT_METAL_DISABLE_DMA_OPS"}) {
            known = known || name == allowed;
        }
        // the simulator lacks the instruction
        known = known || (simulator && (name == "TT_METAL_SIMULATOR" || name == "TT_METAL_DISABLE_SFPLOADMACRO"));
        if (!known) {
            throw std::runtime_error(std::string(name) + " must not be set");
        }
    }
}

// From before the device is opened: not even a closed terminal, or a pipe nobody reads any more, may end the process
// while the chip is at work. When the last process closes a Blackhole, the driver may lower its clocks
inline void ignore_signals() {
    for (const int signal :
         {SIGHUP,
          SIGINT,
          SIGQUIT,
          SIGTERM,
          SIGPIPE,
          SIGALRM,
          SIGVTALRM,
          SIGPROF,
          SIGUSR1,
          SIGUSR2,
          SIGXCPU,
          SIGXFSZ,
          SIGIO,
          SIGPWR,
          SIGSTKFLT}) {
        if (std::signal(signal, SIG_IGN) == SIG_ERR) {
            throw std::runtime_error("can't ignore signals");
        }
    }
}

// The file that says that a program holds the card, or has left it open. Create it before the device is opened: a
// second program must not wait for the device, and get it when this one leaves it open. Whoever holds this object
// removes the file when the device is closed. A process that ends without that (std::_Exit(), a signal) leaves it
// behind, on purpose. It also has to stay if opening the device failed: nobody knows then how the chip is.
class InUse {
public:
    // simulated chips are one per process, so there the file is in a folder of the run's
    InUse(bool simulator, const std::filesystem::path& folder_of_simulator) :
        path_((simulator ? folder_of_simulator : std::filesystem::path("/var/tmp")) / "hand_over_card.in-use") {
        // "x" fails if the file is there
        std::FILE* file = std::fopen(path_.c_str(), "wx");
        if (file == nullptr) {
            const std::string why = std::error_code(errno, std::generic_category()).message();
            throw std::runtime_error(
                "can't create " + path_.string() + " (" + why +
                "). If it exists, a run holds the card, or left it open: remove it once the chip has finished");
        }
        std::fclose(file);
    }
    InUse(const InUse&) = delete;
    InUse& operator=(const InUse&) = delete;

    const std::filesystem::path& path() const noexcept { return path_; }

    // To be called now and then: many systems delete old files in /var/tmp, after 30 days for instance. Creates the
    // file again if somebody has removed it
    void refresh() const noexcept {
        const int file = ::open(path_.c_str(), O_WRONLY | O_CREAT | O_CLOEXEC, 0644);
        if (file >= 0) {
            ::futimens(file, nullptr);
            ::close(file);
        }
    }

    // The device is closed, or can be opened anew
    void remove() const noexcept {
        std::error_code error;
        if (!std::filesystem::remove(path_, error)) {
            std::printf("Remove %s by hand\n", path_.c_str());
        }
    }

private:
    std::filesystem::path path_;
};

}  // namespace hold_card
