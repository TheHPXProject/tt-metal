// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "system_memory_cq_interface.hpp"

#include <tt-metalium/utils/math.hpp>
#include <tt_stl/assert.hpp>
#include "command_queue_common.hpp"
#include "dispatch_settings.hpp"

namespace tt::tt_metal {

SystemMemoryCQInterface::SystemMemoryCQInterface(
    uint16_t channel, uint8_t cq_id, uint32_t cq_size, uint32_t cq_start, uint32_t alignment, uint32_t base) :
    cq_start(cq_start),
    command_completion_region_size(
        (((cq_size - cq_start) / DispatchSettings::TRANSFER_PAGE_SIZE) / 4) * DispatchSettings::TRANSFER_PAGE_SIZE),
    command_issue_region_size((cq_size - cq_start) - this->command_completion_region_size),
    id(cq_id),
    issue_fifo_size(command_issue_region_size >> 4),
    issue_fifo_limit(
        ((cq_start + this->command_issue_region_size) + get_absolute_cq_offset(channel, cq_id, cq_size, base)) >> 4),
    offset(get_absolute_cq_offset(channel, cq_id, cq_size, base)),
    completion_fifo_size(command_completion_region_size >> 4),
    completion_fifo_limit(issue_fifo_limit + completion_fifo_size) {
    TT_ASSERT(
        this->command_completion_region_size % alignment == 0 and this->command_issue_region_size % alignment == 0,
        "Issue queue and completion queue need to be {}B aligned!",
        alignment);
    TT_ASSERT(this->issue_fifo_limit != 0, "Cannot have a 0 fifo limit");
    // Currently read / write pointers on host and device assumes contiguous ranges for each channel
    // Device needs absolute offset of a hugepage to access the region of sysmem that holds a particular command
    // queue
    //  but on host, we access a region of sysmem using addresses relative to a particular channel
    this->issue_fifo_wr_ptr = (this->cq_start + this->offset) >> 4;  // In 16B words
    this->issue_fifo_wr_toggle = false;

    this->completion_fifo_rd_ptr = this->issue_fifo_limit;
    this->completion_fifo_rd_toggle = false;
}

SystemMemoryCQInterface::SystemMemoryCQInterface(
    uint8_t cq_id, uint32_t region_offset, uint32_t issue_size_B, uint32_t completion_size_B) :
    command_completion_region_size(completion_size_B),
    command_issue_region_size(issue_size_B),
    id(cq_id),
    issue_fifo_size(issue_size_B >> 4),
    issue_fifo_limit((region_offset + issue_size_B) >> 4),
    offset(region_offset),
    completion_fifo_size(completion_size_B >> 4),
    completion_fifo_limit(issue_fifo_limit + completion_fifo_size) {
    TT_ASSERT(issue_size_B > 0 and completion_size_B > 0, "CQ {} needs issue and completion queue space", cq_id);
    this->issue_fifo_wr_ptr = this->offset >> 4;  // In 16B words
    this->completion_fifo_rd_ptr = this->issue_fifo_limit;
}

uint32_t SystemMemoryCQInterface::issue_queue_reserve(uint32_t cmd_size_B, uint32_t alignment) {
    if ((this->issue_fifo_wr_ptr << 4) + align(cmd_size_B, alignment) > (this->issue_fifo_limit << 4)) {
        this->wrap_issue_queue_wr_ptr();
    }
    return this->issue_fifo_wr_ptr << 4;
}

uint32_t SystemMemoryCQInterface::issue_queue_push_back(uint32_t push_size_B, uint32_t alignment) {
    const uint32_t push_size_16B = align(push_size_B, alignment) >> 4;
    const uint32_t start_addr = this->issue_fifo_wr_ptr << 4;
    if (this->issue_fifo_wr_ptr + push_size_16B >= this->issue_fifo_limit) {
        this->wrap_issue_queue_wr_ptr();
    } else {
        this->issue_fifo_wr_ptr += push_size_16B;
    }
    return start_addr;
}

void SystemMemoryCQInterface::wrap_issue_queue_wr_ptr() {
    this->issue_fifo_wr_ptr = this->issue_queue_base_16B();
    this->issue_fifo_wr_toggle = not this->issue_fifo_wr_toggle;
}

}  // namespace tt::tt_metal
