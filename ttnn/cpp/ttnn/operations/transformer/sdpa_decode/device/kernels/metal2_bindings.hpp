// SPDX-FileCopyrightText: © 2026 TheHPXProject
//
// SPDX-License-Identifier: Apache-2.0

// The bindings of sdpa_decode's Metal 2.0 program, in the form its kernels used before as a ProgramDescriptor program.
//
// The kernels were written for circular buffers by index, accessor arguments at compile-time argument offsets and
// buffer addresses in runtime arguments. The Metal 2.0 program gives them dataflow buffers and tensors by name instead
// (dfb::<name>, tensor::<name>), and binds only what the configuration needs: the attention sink, the page table, the
// row-major Q staging and the like exist only in some configurations, as their circular buffers and tensors did. The
// kernels still name all of them, and code that uses an absent one is never reached (it is compiled out or skipped at
// run time, as before). These helpers turn a binding into what the kernels used, and an absent one into a placeholder.

#pragma once

#include <cstdint>

#include "api/circular_buffer_constants.h"

namespace sdpa_decode_bindings {

// What SDPA_DFB gives for a dataflow buffer the host didn't bind: an index no buffer of this program has (it has
// fewer than 32), within the bounds of the per-buffer tables the generated headers hold
inline constexpr uint32_t kAbsentDfb = NUM_CIRCULAR_BUFFERS - 1;

// The index of a bound dataflow buffer (its binding token converts to it), or kAbsentDfb for none
template <typename Token>
constexpr uint32_t dfb_index(const Token* token) {
    return token != nullptr ? static_cast<uint32_t>(*token) : kAbsentDfb;
}

}  // namespace sdpa_decode_bindings

// The index of the dataflow buffer the host bound to this kernel under `name` (the old circular buffer's variable name
// without "cb_"), usable where the kernels used a circular buffer index, also as a template argument
#define SDPA_DFB(name) ::sdpa_decode_bindings::dfb_index(dfb::get_token_if_present<#name>())

#ifndef COMPILE_FOR_TRISC

#include "api/tensor/tensor_accessor.h"

namespace sdpa_decode_bindings {

// What SDPA_TENSOR_ARGS gives for a tensor the host didn't bind: the placeholder distribution spec of an absent
// binding. TensorAccessor(args, address[, page_size]) accepts it like accessor arguments, so the kernels build their
// accessors as before; code reading through such an accessor is never reached.
using AbsentTensorArgs = tensor_accessor::NullDSpec;

// The TensorAccessorArgs of a bound tensor, as TensorAccessor(token) makes them: the binding's compile-time arguments
// start at CTA, its common runtime arguments at word ADDR / 4 with the base address, the accessor's own after it
template <uint32_t CTA, uint32_t ADDR>
constexpr auto tensor_args(const tensor_accessor::TensorBindingToken<CTA, ADDR>*) {
    return TensorAccessorArgs<CTA, 1 + ADDR / sizeof(uint32_t)>{};
}
constexpr AbsentTensorArgs tensor_args(const tensor_accessor::NullTensorBindingToken*) { return AbsentTensorArgs{}; }

// The base address of a bound tensor (the word TensorAccessor(token) reads it from), 0 for none
template <uint32_t CTA, uint32_t ADDR>
uint32_t tensor_address(const tensor_accessor::TensorBindingToken<CTA, ADDR>*) {
    return get_common_arg_val<uint32_t>(ADDR / sizeof(uint32_t));
}
inline uint32_t tensor_address(const tensor_accessor::NullTensorBindingToken*) { return 0; }

}  // namespace sdpa_decode_bindings

// TensorAccessor(dspec, address, page_size) is deduced from the distribution spec (tensor_accessor.h); this adds the
// form without the page size, which the kernels use with accessor arguments: TensorAccessor(args, address)
TensorAccessor(const sdpa_decode_bindings::AbsentTensorArgs&, size_t)
    -> TensorAccessor<sdpa_decode_bindings::AbsentTensorArgs>;

// The accessor arguments and the base address of the tensor the host bound to this kernel under `name`, as the
// descriptor version passed them in compile-time and runtime arguments
#define SDPA_TENSOR_ARGS(name) ::sdpa_decode_bindings::tensor_args(tensor::get_token_if_present<#name>())
#define SDPA_TENSOR_ADDRESS(name) ::sdpa_decode_bindings::tensor_address(tensor::get_token_if_present<#name>())

#endif  // COMPILE_FOR_TRISC
