// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "sdpa_decode_device_operation.hpp"

#include <bit>
#include <climits>
#include <cmath>
#include <cstdint>
#include <map>
#include <numeric>
#include <filesystem>
#include <initializer_list>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

#include <tt-metalium/mesh/allocator.hpp>
#include <tt-metalium/memory/buffer/buffer.hpp>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/vocabulary/hal_types.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt-logger/tt-logger.hpp>
#include "ttnn/operation.hpp"
#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"
#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"

using namespace tt;
using namespace tt::constants;
using namespace tt::tt_metal;

namespace ttnn::prim {

ttnn::device_operation::ProgramArtifacts SdpaDecodeDeviceOperation::SdpaDecodeProgramFactory::create_program_artifacts(
    const operation_attributes_t& operation_attributes,
    const tensor_args_t& tensor_args,
    tensor_return_value_t& tensor_return_value) {
    // ========== Input Tensors ==========
    const auto& input_tensor_q = tensor_args.q;
    const auto& input_tensor_k = tensor_args.k;
    const auto& cur_pos_tensor = tensor_args.cur_pos_tensor;
    const auto& page_table_tensor = tensor_args.page_table_tensor;
    const auto& attn_mask = tensor_args.attn_mask;
    const auto& attention_sink = tensor_args.attention_sink;
    const auto& output_tensor = tensor_return_value;

    // ========== Operation Attributes ==========
    const bool use_mla = operation_attributes.use_mla.value_or(false);
    const bool is_causal = operation_attributes.is_causal;
    const auto& compute_kernel_config = operation_attributes.compute_kernel_config;
    const auto& program_config = operation_attributes.program_config;
    const uint32_t k_chunk_size = operation_attributes.k_chunk_size;
    const uint32_t head_dim_v = operation_attributes.head_dim_v.value_or(0);
    const auto& cur_pos_ids = operation_attributes.cur_pos;
    const float scale =
        operation_attributes.scale.value_or(1.0f / std::sqrt(static_cast<float>(input_tensor_q.padded_shape()[-1])));
    const uint32_t sliding_window_size = operation_attributes.sliding_window_size.value_or(0);
    // capacity_t is in TILE rows (= cache_position_modulo / TILE_HEIGHT); 0 = unbounded.
    // Validator enforces cache_position_modulo % effective_block_size == 0, so the
    // tile-aligned divide is exact. Sets the kernel's compile-time wrap modulus on
    // every page_table lookup so a bounded sliding-window cache can be indexed by
    // absolute positions.
    const uint32_t cache_position_modulo = operation_attributes.cache_position_modulo.value_or(0);
    const uint32_t capacity_t = cache_position_modulo / TILE_HEIGHT;
    const bool share_cache = operation_attributes.share_cache.value_or(false);
    // Speculative multi-position mode: Tg candidates per batch row (PNHt == Tg), each
    // row-tile carrying its own causal bound from cur_pos[cur_batch*Tg + j]. 0 = off. See
    // SdpaDecodeParams::spec_multi_pos_tiles.
    const uint32_t spec_multi_pos_tiles = operation_attributes.spec_multi_pos_tiles;
    const bool spec_multi_pos = spec_multi_pos_tiles > 0;
    // Packed spec mode (SdpaDecodeParams::spec_pack_heads): the group's Tg candidates x
    // spec_pack_heads q rows share ONE q tile, candidate j on rows [j*S, j*S + heads). The
    // compute then runs a single row-tile (PNHt = 1 below) and the reader / writer gather and
    // scatter the rows (kernel defines SPEC_PACK_HEADS / SPEC_PACK_STRIDE, set only here).
    const uint32_t spec_pack_heads = spec_multi_pos ? operation_attributes.spec_pack_heads : 0;
    const bool spec_packed = spec_pack_heads > 0;
    const uint32_t spec_pack_stride = spec_pack_heads + (spec_pack_heads % 2);

    // V tensor: use K if MLA (V is subset of K), otherwise require explicit V
    TT_FATAL(use_mla || tensor_args.v.has_value(), "V tensor must be provided when MLA is disabled.");
    const auto& input_tensor_v = tensor_args.v.value_or(input_tensor_k);

    // ========== Device ==========
    MeshDevice* device = input_tensor_q.device();

    // ========== Feature Flags ==========
    const bool is_paged_attention = page_table_tensor.has_value();
    const bool is_q_sharded = input_tensor_q.is_sharded();
    const bool is_output_sharded = output_tensor.is_sharded();
    const bool tilize_q = input_tensor_q.layout() == Layout::ROW_MAJOR;
    const bool use_cur_pos_tensor = cur_pos_tensor.has_value();
    const bool use_attention_mask = attn_mask.has_value();
    const bool use_attention_sink = attention_sink.has_value();
    // ========== Tensor Shapes ==========
    auto q_shape = input_tensor_q.padded_shape();
    q_shape[2] = tt::round_up(q_shape[2], tt::constants::TILE_HEIGHT);
    const auto& q_shape_unpadded = input_tensor_q.logical_shape();
    const auto& k_shape = input_tensor_k.padded_shape();
    const auto& v_shape = input_tensor_v.padded_shape();

    // ========== Core Dimensions ==========
    // B = batch size, PNH = padded num Q heads, S = sequence length, DH = head dim
    //
    // With an active PagedCacheGeometryOverride, this call reads a K/V cache allocated
    // for a different layer's shape; Q's last dim drives DH. Without it, k_shape[3] is used
    // and the strict q.head_dim == k.head_dim check in validate keeps legacy callers
    // byte-identical. Overrides are rejected under MLA in validate; do not apply them when
    // use_mla is true (same asymmetry fix as chunked prefill).
    const auto& geo = operation_attributes.paged_cache_geometry;
    const bool apply_geometry_override = !use_mla && geo.active();
    uint32_t B = q_shape[1];
    uint32_t PNH = q_shape[2];
    uint32_t S = k_shape[2];
    uint32_t DH = apply_geometry_override ? q_shape[3] : k_shape[3];
    uint32_t vDH = use_mla ? head_dim_v : (apply_geometry_override ? q_shape[3] : v_shape[3]);
    uint32_t Bkv = k_shape[0];
    const uint32_t Bmask = attn_mask.has_value() ? attn_mask->padded_shape()[0] : Bkv;
    // num_kv_heads from the cache view by default, or from the explicit override
    // when an HMA cross-group caller is reading a buffer allocated for a different
    // layer's spec (e.g. Gemma4-26B-A4B sliding kv=8 cache read by a full kv=2
    // layer). The override drives the kernel's per-block stride and head-parallel
    // reduction grid the same way the legacy cache shape did.
    uint32_t num_kv_heads = apply_geometry_override ? geo.num_kv_heads : k_shape[1];
    TT_FATAL(num_kv_heads > 0, "num_kv_heads must be > 0");
    uint32_t num_q_heads = q_shape_unpadded[2];
    uint32_t page_block_size_t = 0;
    uint32_t q_heads_parallel_factor = 1;
    uint32_t original_block_size = 0;
    bool has_block_padding = false;

    // Handle paged attention sequence length
    if (is_paged_attention) {
        B = page_table_tensor->is_sharded() ? page_table_tensor->padded_shape()[0] /
                                                  page_table_tensor->memory_config().shard_spec()->grid.num_cores()
                                            : page_table_tensor->padded_shape()[0];
        uint32_t block_size = apply_geometry_override ? geo.block_size : k_shape[2];
        // original_block_size gates the sub-tile padding mask. With an override active,
        // validate already enforces it's a multiple of TILE_HEIGHT (no padding path).
        original_block_size = apply_geometry_override ? block_size : input_tensor_k.logical_shape()[2];
        page_block_size_t = block_size / TILE_HEIGHT;
        // kv_seq_len = max_num_blocks_per_seq * effective block_size.
        S = page_table_tensor.value().padded_shape()[-1] * block_size;
        has_block_padding = original_block_size < TILE_HEIGHT;
    }
    TT_FATAL(B > 0, "SDPA decode batch size must be > 0");

    // ========== Q Sharding & MLA Parallelization ==========
    // Q is "locally available" when sharded for MLA with data replicated across all worker cores.
    //   Replicated layout:   Q shape = (1, 1, B * num_q_heads * num_cores_per_head, D) — batch folded into dim 2.
    //   Non-replicated layout: Q shape = (1, B, num_q_heads, D) — batch in dim 1.
    bool q_locally_available = false;
    if (is_q_sharded && use_mla) {
        const uint32_t q_shard_height = input_tensor_q.memory_config().shard_spec()->shape[0];
        const uint32_t max_cores = program_config.has_value() ? program_config->max_cores_per_head_batch : 16;
        const uint32_t num_q_shards = input_tensor_q.memory_config().shard_spec()->grid.num_cores();
        const uint32_t num_groups = num_q_shards / max_cores;
        q_heads_parallel_factor = num_groups / B;
        q_locally_available = (q_shape[2] == B * q_shard_height * q_heads_parallel_factor * max_cores);
        if (q_locally_available) {
            num_q_heads = q_heads_parallel_factor * q_shard_height;
            PNH = num_q_heads;
        } else {
            q_heads_parallel_factor = std::max(1u, (num_q_heads + q_shard_height - 1) / q_shard_height);
        }
        B *= q_heads_parallel_factor;
        TT_FATAL(
            q_heads_parallel_factor == 1 || num_kv_heads == 1,
            "Q head parallelization (factor={}) requires num_kv_heads=1, got {}",
            q_heads_parallel_factor,
            num_kv_heads);
    }
    if (share_cache) {
        TT_FATAL(B % Bkv == 0, "Batch dim in Q must be divisible by batch dim in KV if sharing cache");
    }

    // ========== Tile Dimensions ==========
    const uint32_t St = S / TILE_HEIGHT;
    const uint32_t DHt = DH / TILE_WIDTH;
    const uint32_t vDHt = vDH / TILE_WIDTH;
    // Q row-tiles per batch row. In packed spec mode the compute works on one packed row-tile.
    const uint32_t PNHt_q = PNH / q_heads_parallel_factor / TILE_HEIGHT;
    const uint32_t PNHt = spec_packed ? 1u : PNHt_q;
    const uint32_t Sk_chunk_t = k_chunk_size / TILE_HEIGHT;

    // ========== Grid & Core Configuration ==========
    CoreCoord grid_size = program_config.has_value() ? program_config->compute_with_storage_grid_size
                                                     : device->compute_with_storage_grid_size();
    const uint32_t num_cores_available = grid_size.x * grid_size.y;
    const uint32_t num_cores_in_grid =
        device->compute_with_storage_grid_size().x * device->compute_with_storage_grid_size().y;

    bool on_subcoregrid = false;
    CoreRangeSet core_grid;
    if (program_config.has_value() && program_config->sub_core_grids.has_value()) {
        core_grid = program_config->sub_core_grids.value();
        TT_FATAL(
            core_grid.num_cores() == num_cores_available,
            "sub_core_grids cores ({}) must match compute_with_storage_grid_size ({})",
            core_grid.num_cores(),
            num_cores_available);
        on_subcoregrid = true;
    } else {
        core_grid = CoreRangeSet(std::vector{CoreRange({0, 0}, {grid_size.x - 1, grid_size.y - 1})});
    }

    TT_FATAL(
        num_cores_available <= num_cores_in_grid,
        "Cores available ({}) exceeds grid size ({})",
        num_cores_available,
        num_cores_in_grid);
    TT_FATAL(num_cores_available >= B, "Cores available ({}) must be >= batch size ({})", num_cores_available, B);

    // ========== Core Allocation ==========
    const uint32_t max_cores_per_head = program_config.has_value()
                                            ? program_config->max_cores_per_head_batch
                                            : std::min<uint32_t>(num_cores_available, 1u << MAX_TREE_REDUCTION_ROUNDS);
    TT_FATAL(max_cores_per_head > 0, "max_cores_per_head_batch must be > 0");
    const uint32_t max_num_cores_for_compute = max_cores_per_head * B * num_kv_heads;
    const uint32_t num_cores_per_batch_uncapped = std::min(num_cores_available, max_num_cores_for_compute) / B;
    const uint32_t num_cores_per_head = std::max(1u, num_cores_per_batch_uncapped / num_kv_heads);
    uint32_t num_heads_per_core =
        std::max(1u, static_cast<uint32_t>(std::ceil(static_cast<float>(num_kv_heads) / num_cores_per_batch_uncapped)));
    while (num_kv_heads % num_heads_per_core != 0) {
        num_heads_per_core++;
    }
    const uint32_t num_cores_per_batch = num_cores_per_head * num_kv_heads / num_heads_per_core;
    const uint32_t num_reducer_cores = num_kv_heads * B / num_heads_per_core;
    const uint32_t num_output_cores = B;
    const uint32_t num_active_cores = num_cores_per_head * num_kv_heads * B / num_heads_per_core;

    // ========== Compute Kernel Config ==========
    auto [math_fidelity, math_approx_mode, fp32_dest_acc_en, packer_l1_acc, dst_full_sync_en] =
        get_compute_kernel_config_args(device->arch(), compute_kernel_config);
    const bool exp_approx_mode = program_config.has_value() && program_config->exp_approx_mode.has_value()
                                     ? program_config->exp_approx_mode.value()
                                     : true;

    // ========== Optional Tensor Metadata ==========
    Buffer* cur_pos_buffer = use_cur_pos_tensor ? cur_pos_tensor.value().buffer() : nullptr;
    Buffer* page_table_buffer = is_paged_attention ? page_table_tensor.value().buffer() : nullptr;
    const bool is_cur_pos_tensor_sharded = use_cur_pos_tensor && cur_pos_tensor.value().is_sharded();
    const bool is_page_table_sharded = is_paged_attention && page_table_tensor.value().is_sharded();
    const uint32_t cur_pos_stick_size = cur_pos_buffer ? cur_pos_buffer->aligned_page_size() : 0;
    const uint32_t page_table_stick_size = page_table_buffer ? page_table_buffer->aligned_page_size() : 0;
    const tt::DataFormat cur_pos_df = use_cur_pos_tensor
                                          ? tt_metal::datatype_to_dataformat_converter(cur_pos_tensor.value().dtype())
                                          : tt::DataFormat::Invalid;
    const tt::DataFormat page_table_df =
        is_paged_attention ? tt_metal::datatype_to_dataformat_converter(page_table_tensor.value().dtype())
                           : tt::DataFormat::Invalid;

    // ========== Tree Reduction Setup ==========
    // For n cores, need ceil(log2(n)) rounds
    const uint32_t num_tree_reduction_rounds = num_cores_per_head > 1 ? 32 - __builtin_clz(num_cores_per_head - 1) : 0;
    TT_FATAL(
        num_tree_reduction_rounds <= MAX_TREE_REDUCTION_ROUNDS,
        "Tree reduction max {} rounds ({} cores/head), got {} cores/head",
        MAX_TREE_REDUCTION_ROUNDS,
        1 << MAX_TREE_REDUCTION_ROUNDS,
        num_cores_per_head);
    TT_FATAL(
        (num_cores_per_head >= 1 && num_heads_per_core == 1) || (num_cores_per_head == 1 && num_heads_per_core >= 1),
        "Invalid core assignment: cores_per_head={}, heads_per_core={}",
        num_cores_per_head,
        num_heads_per_core);

    // ========== Group Indexing Mode ==========
    // A core group can be laid out in either row-major or column-major order on the core grid.
    // By default core groups are laid out in row-major order. But when Q heads is parallelized,
    // column-major group indexing is used to keep batch groups spatially close for efficient K multicast along columns.
    // Without replicated Q the reader fetches Q from the group's output core, so Q shards must already sit there.
    auto col_major_layout_possible = [&]() -> bool {
        if (q_heads_parallel_factor <= 1 || grid_size.y < num_cores_per_head || on_subcoregrid) {
            return false;
        }
        if (q_locally_available) {
            return true;
        }
        if (!is_q_sharded || num_heads_per_core != 1 || grid_size.x % num_cores_per_head != 0 ||
            num_active_cores % num_cores_per_head != 0) {
            return false;
        }
        const uint32_t groups = num_active_cores / num_cores_per_head;
        const uint32_t groups_per_row = grid_size.x / num_cores_per_head;
        if (groups != B || groups % groups_per_row != 0) {
            return false;
        }
        const uint32_t rows = groups / groups_per_row;
        if (rows % q_heads_parallel_factor != 0) {
            return false;
        }
        const auto& shard_spec = input_tensor_q.memory_config().shard_spec().value();
        const auto shard_cores =
            corerange_to_cores(shard_spec.grid, B, shard_spec.orientation == tt::tt_metal::ShardOrientation::ROW_MAJOR);
        if (shard_cores.size() != B) {
            return false;
        }
        for (uint32_t cb = 0; cb < B; ++cb) {
            if (shard_cores[cb] != CoreCoord{(cb / rows) * num_cores_per_head, cb % rows}) {
                return false;
            }
        }
        return true;
    };
    const bool use_col_major_group_indexing = col_major_layout_possible();
    uint32_t num_group_rows = 0;
    uint32_t num_group_cols = 0;
    uint32_t num_groups_total = 0;
    if (use_col_major_group_indexing) {
        num_groups_total = num_active_cores / num_cores_per_head;
        num_group_rows = grid_size.x / num_cores_per_head;
        TT_FATAL(
            num_group_rows > 0,
            "grid_size.x ({}) must be at least num_cores_per_head ({}) for column major core groups",
            grid_size.x,
            num_cores_per_head);
        num_group_cols = num_groups_total / num_group_rows;
        TT_FATAL(
            num_group_cols % q_heads_parallel_factor == 0,
            "num_group_cols must be divisible by q_heads_parallel_factor");
        TT_FATAL(
            num_heads_per_core == 1, "Column major allocation of core groups is only supported for num kv heads = 1");
        TT_FATAL(
            num_active_cores % num_cores_per_head == 0,
            "num_active_cores must be divisible by num_cores_per_head for even distribution.");
        TT_FATAL(grid_size.x % num_cores_per_head == 0, "grid_size.x must be divisible by num_cores_per_head");
        TT_FATAL(
            num_groups_total == B,
            "num_groups_total must be equal to B (for q heads parallel factor > 1, B is number of virtual batches)");
        TT_FATAL(
            num_group_cols * num_group_rows == num_groups_total,
            "num_group_cols * num_group_rows must be equal to num_groups_total");
    }

    // ========== Core Group Assignment ==========
    // Core layout depends on sharding and indexing mode:
    // - Spatial indexing: simple linear order, spatial index computes batch/head from 2D position
    // - Q-sharded (no spatial): reorder so reducers at i % num_cores_per_batch == 0
    // - Neither: simple linear order with linear indexing
    std::vector<CoreCoord> core_group;
    std::vector<CoreCoord> core_group_idle;
    core_group.reserve(num_active_cores);
    core_group_idle.reserve(num_cores_available - num_active_cores);

    if (on_subcoregrid) {
        TT_FATAL(is_q_sharded || is_output_sharded, "Subcoregrids require sharded Q or output");
        auto cores_vec = corerange_to_cores(core_grid, num_cores_available, true);
        uint32_t reducer_idx = 0, worker_idx = num_output_cores;
        for (uint32_t i = 0; i < num_cores_available; ++i) {
            bool is_reducer = (i % num_cores_per_batch == 0) && (reducer_idx < num_output_cores);
            CoreCoord core = is_reducer ? cores_vec[reducer_idx++] : cores_vec[worker_idx++];
            (i < num_active_cores ? core_group : core_group_idle).push_back(core);
        }
    } else if ((is_q_sharded || is_output_sharded) && !use_col_major_group_indexing) {
        // Q/output sharded without row major group assignment: reorder cores so reducers are at batch boundaries
        // This ensures i % num_cores_per_batch == 0 identifies output/reducer cores
        uint32_t reducer_idx = 0, worker_idx = num_output_cores;
        for (uint32_t i = 0; i < num_cores_available; ++i) {
            CoreCoord core;
            if ((i % num_cores_per_batch == 0) && (reducer_idx < num_output_cores)) {
                core = {reducer_idx % grid_size.x, reducer_idx / grid_size.x};
                reducer_idx++;
            } else {
                core = {worker_idx % grid_size.x, worker_idx / grid_size.x};
                worker_idx++;
            }
            (i < num_active_cores ? core_group : core_group_idle).push_back(core);
        }
    } else {
        // Q in DRAM, no sharding: simple linear assignment
        for (uint32_t i = 0; i < num_cores_available; ++i) {
            CoreCoord core = {i % grid_size.x, i / grid_size.x};
            (i < num_active_cores ? core_group : core_group_idle).push_back(core);
        }
    }

    // ========== Physical Core Coordinate Maps ==========
    // Col-major group index for reducer/output cores
    // Guard: if num_cores_per_head > grid_size.x, groups don't fit in a row, so clamp to 1
    auto get_col_major_group_idx = [&](uint32_t row_major_idx) -> uint32_t {
        uint32_t group_row = row_major_idx / num_group_rows;
        uint32_t group_col = row_major_idx % num_group_rows;
        return (group_col * num_group_cols) + group_row;
    };

    // Reducer cores (one per KV head group)
    // With num_kv_heads=1, num_reducer_cores = B = num_output_cores (one reducer per batch)
    std::vector<uint32_t> reduce_core_physical_xs(num_reducer_cores);
    std::vector<uint32_t> reduce_core_physical_ys(num_reducer_cores);
    uint32_t reducer_count = 0;
    for (uint32_t i = 0; i < num_active_cores; ++i) {
        if (i % num_cores_per_head != 0) {
            continue;
        }
        auto physical = device->worker_core_from_logical_core(core_group[i]);
        // Reducer index: for single KV head case, reducer index = batch index
        // For multi KV head, would need: batch * num_kv_heads + head_within_batch
        uint32_t idx = use_col_major_group_indexing ? get_col_major_group_idx(reducer_count) : reducer_count;
        TT_FATAL(idx < num_reducer_cores, "Reducer spatial index {} out of bounds (max {})", idx, num_reducer_cores);
        reduce_core_physical_xs[idx] = physical.x;
        reduce_core_physical_ys[idx] = physical.y;
        reducer_count++;
    }

    // Output cores (one per batch)
    std::vector<uint32_t> output_core_physical_xs(num_output_cores);
    std::vector<uint32_t> output_core_physical_ys(num_output_cores);
    uint32_t output_count = 0;
    for (uint32_t i = 0; i < num_active_cores; ++i) {
        if (i % num_cores_per_batch != 0) {
            continue;
        }
        auto physical = device->worker_core_from_logical_core(core_group[i]);
        uint32_t idx = use_col_major_group_indexing ? get_col_major_group_idx(output_count) : output_count;
        TT_FATAL(idx < num_output_cores, "Output spatial index {} out of bounds (max {})", idx, num_output_cores);
        output_core_physical_xs[idx] = physical.x;
        output_core_physical_ys[idx] = physical.y;
        output_count++;
    }

    // All active cores (for tree reduction lookups)
    std::vector<uint32_t> reduction_group_core_xs;
    std::vector<uint32_t> reduction_group_core_ys;
    reduction_group_core_xs.reserve(num_active_cores);
    reduction_group_core_ys.reserve(num_active_cores);
    for (uint32_t i = 0; i < num_active_cores; ++i) {
        auto physical = device->worker_core_from_logical_core(core_group[i]);
        reduction_group_core_xs.push_back(physical.x);
        reduction_group_core_ys.push_back(physical.y);
    }

    log_debug(
        tt::LogOp,
        "Column-major group indexing: enabled={}, cores_per_head={}, groups_per_row={}",
        use_col_major_group_indexing,
        num_cores_per_head,
        num_group_rows);

    // ========== Compute Configuration ==========
    const uint32_t dst_size = fp32_dest_acc_en ? 4 : 8;
    // Spec mode multiplies every Q-shaped CB (q, qk_im, out_im, out_accumulate, mask, ...)
    // by PNHt == T, so the K/V/mask/qk CBs — the only ones that scale with the chunk size —
    // are capped to keep the per-core L1 footprint in range. 4 tiles = 128 KV positions per
    // chunk; the hard L1 check after CB creation reports the exact numbers if T and
    // max_cores_per_head_batch still push the total over budget.
    constexpr uint32_t kSpecMaxDynamicChunkTiles = 4;
    const uint32_t max_dynamic_chunk_size = spec_multi_pos ? std::min(dst_size, kSpecMaxDynamicChunkTiles) : dst_size;
    const uint32_t Sk_chunk_t_cb_size = Sk_chunk_t == 0 ? max_dynamic_chunk_size : Sk_chunk_t;

    // Matmul block/subblock configuration for QK
    const uint32_t qk_in0_block_w = DHt;
    uint32_t qk_out_subblock_w = 0, qk_out_subblock_h = 0, qk_in0_num_subblocks = 0, qk_in1_num_subblocks = 0;
    // matmul_blocks() walks in0 as in0_num_subblocks blocks of subblock_h row-tiles, so the
    // subblock height MUST divide PNHt — otherwise PNHt / subblock_h truncates and the tail
    // row-tiles are never produced (the output CB is reserved for M*N tiles but only
    // in0_num_subblocks*subblock_h*N are pushed). Every configuration that reaches here today
    // has a power-of-2 PNHt, for which the divisor search below exits immediately and the
    // values are unchanged; spec multi-position mode makes PNHt == T, which is 7 or 11 as
    // often as not.
    auto largest_divisor_at_most = [](uint32_t n, uint32_t cap) {
        uint32_t h = std::min(n, cap);
        while (h > 1 && n % h != 0) {
            h--;
        }
        return h;
    };
    if (Sk_chunk_t > 0) {
        qk_out_subblock_w = std::min(Sk_chunk_t, dst_size);
        qk_out_subblock_h =
            (qk_out_subblock_w == Sk_chunk_t) ? largest_divisor_at_most(PNHt, dst_size / qk_out_subblock_w) : 1;
        qk_in0_num_subblocks = PNHt / qk_out_subblock_h;
        qk_in1_num_subblocks = Sk_chunk_t / qk_out_subblock_w;
    }

    // Matmul block/subblock configuration for output (QK * V)
    uint32_t out_in0_block_w = Sk_chunk_t > 0 ? Sk_chunk_t : 0;
    // The subblock width must divide vDHt for the same reason: vDHt / subblock_w truncates otherwise.
    const uint32_t out_out_subblock_w = largest_divisor_at_most(vDHt, dst_size);
    // Same divisibility requirement as the QK subblock height above.
    const uint32_t out_out_subblock_h =
        (out_out_subblock_w == vDHt) ? largest_divisor_at_most(PNHt, dst_size / out_out_subblock_w) : 1;
    const uint32_t out_in0_num_subblocks = PNHt / out_out_subblock_h;
    const uint32_t out_in1_num_subblocks = vDHt / out_out_subblock_w;

    // DHT_GRANULARITY chunks the vDHt-wide normalisation loops, so it must divide vDHt (and DHt).
    const uint32_t dht_granularity = largest_divisor_at_most(std::gcd(DHt, vDHt), dst_size);

    // ========== Tile Counts for Circular Buffers ==========
    const uint32_t q_tiles = PNHt * DHt;
    const uint32_t k_tiles = Sk_chunk_t_cb_size * DHt * 2;   // double buffer
    const uint32_t v_tiles = Sk_chunk_t_cb_size * vDHt * 2;  // double buffer
    const uint32_t qk_tiles = PNHt * Sk_chunk_t_cb_size;
    const uint32_t out_tiles = PNHt * vDHt;
    const uint32_t scale_tiles = 1;
    const uint32_t statistics_tiles = PNHt;
    // c_19 staging for the tree reduction is indexed by ROUND (block_offset =
    // round * (out_chunk_tiles + 2*PNHt)), so only num_tree_reduction_rounds blocks are
    // ever addressed; the (num_cores_per_head - 1) sizing is legacy over-provisioning from
    // the pre-tree-reduction flat gather. Legacy sizing is kept verbatim off the spec path;
    // in spec mode each block is T times larger and the over-provisioning alone would blow
    // L1 (110 tiles/block * 63 blocks = 14 MB at T=11, 64 cores/head).
    const uint32_t intermed_output_blocks =
        spec_multi_pos ? std::min(num_cores_per_head - 1, num_tree_reduction_rounds) : (num_cores_per_head - 1);
    const uint32_t intermed_output_tiles = (out_tiles + 2 * PNHt) * intermed_output_blocks;

    // ========== Data Formats ==========
    const tt::DataFormat q_df = tt_metal::datatype_to_dataformat_converter(input_tensor_q.dtype());
    const tt::DataFormat k_df = tt_metal::datatype_to_dataformat_converter(input_tensor_k.dtype());
    const tt::DataFormat v_df = tt_metal::datatype_to_dataformat_converter(input_tensor_v.dtype());
    const tt::DataFormat out_df = tt_metal::datatype_to_dataformat_converter(output_tensor.dtype());
    const tt::DataFormat mask_df = use_attention_mask
                                       ? tt_metal::datatype_to_dataformat_converter(attn_mask.value().dtype())
                                       : tt::DataFormat::Float16_b;
    const tt::DataFormat scalar_df =
        (input_tensor_q.dtype() == DataType::FLOAT32) ? tt::DataFormat::Float32 : tt::DataFormat::Float16_b;
    const tt::DataFormat im_df = tt::DataFormat::Float16_b;
    const tt::DataFormat stats_df = tt::DataFormat::Float16_b;

    // ========== Tile Configurations ==========
    const auto half_tile = tt::tt_metal::Tile({16, 32});
    const auto full_tile = tt::tt_metal::Tile({32, 32});
    const bool use_half_tile = is_causal && num_q_heads <= 16 && q_df == tt::DataFormat::Float16_b;
    if (spec_multi_pos) {
        // The mask generator writes one full 32x32 tile per (candidate, k-column) pair and
        // the writer's MQA full-tile output branch assumes full tiles, so half tiles must be
        // off. num_q_heads = T*32 > 16 already forces this; assert rather than assume.
        TT_FATAL(!use_half_tile, "spec_multi_pos_tiles requires full 32x32 tiles, but use_half_tile was selected");
        TT_FATAL(B >= 1, "spec_multi_pos_tiles requires B >= 1, got {}", B);
        TT_FATAL(num_kv_heads == 1, "spec_multi_pos_tiles requires num_kv_heads == 1, got {}", num_kv_heads);
        TT_FATAL(is_causal, "spec_multi_pos_tiles requires is_causal");
        TT_FATAL(is_paged_attention, "spec_multi_pos_tiles requires paged attention");
        TT_FATAL(use_cur_pos_tensor, "spec_multi_pos_tiles requires a cur_pos tensor");
        TT_FATAL(!is_q_sharded, "spec_multi_pos_tiles requires an unsharded Q tensor");
        TT_FATAL(sliding_window_size == 0, "spec_multi_pos_tiles is not supported with a sliding window");
        TT_FATAL(!use_mla, "spec_multi_pos_tiles is not supported with MLA");
        TT_FATAL(!use_attention_mask, "spec_multi_pos_tiles is not supported with an explicit attention mask");
        TT_FATAL(
            PNHt_q == spec_multi_pos_tiles,
            "spec_multi_pos_tiles={} must equal PNHt={} (one 32-row Q tile per candidate)",
            spec_multi_pos_tiles,
            PNHt_q);
        TT_FATAL(q_heads_parallel_factor == 1, "spec_multi_pos_tiles requires q_heads_parallel_factor == 1");
        TT_FATAL(num_heads_per_core == 1, "spec_multi_pos_tiles requires num_heads_per_core == 1");
        // The mask CB is now push/pop cycled (one block per masked chunk) instead of pushed
        // once, so its write pointer wraps. A power-of-2 capacity guarantees every possible
        // dynamic chunk size (also a power of 2, capped at Sk_chunk_t_cb_size) divides the
        // capacity exactly, so no mask block ever straddles the wrap point.
        TT_FATAL(
            (Sk_chunk_t_cb_size & (Sk_chunk_t_cb_size - 1)) == 0,
            "spec_multi_pos_tiles requires a power-of-2 k chunk size in tiles, got {}",
            Sk_chunk_t_cb_size);
    }
    const auto q_tile = use_half_tile ? half_tile : full_tile;
    const auto k_tile = full_tile;
    const auto v_tile = full_tile;
    const auto mask_tile = use_half_tile ? half_tile : full_tile;
    const auto out_tile = full_tile;
    const auto scalar_tile = use_half_tile ? half_tile : full_tile;
    const auto im_tile = use_half_tile ? half_tile : full_tile;
    const auto stats_tile = use_half_tile ? half_tile : full_tile;
    const uint32_t q_tile_size = q_tile.get_tile_size(q_df);
    const uint32_t k_tile_size = k_tile.get_tile_size(k_df);
    const uint32_t v_tile_size = v_tile.get_tile_size(v_df);
    const uint32_t mask_tile_size = mask_tile.get_tile_size(mask_df);
    const uint32_t out_tile_size = out_tile.get_tile_size(out_df);
    const uint32_t scalar_tile_size = scalar_tile.get_tile_size(scalar_df);
    const uint32_t im_tile_size = im_tile.get_tile_size(im_df);
    const uint32_t stats_tile_size = stats_tile.get_tile_size(stats_df);

    // ========== Debug Logging ==========
    log_debug(tt::LogOp, "Dimensions: B={}, PNH={}, S={}, DH={}, vDH={}, Bkv={}", B, PNH, S, DH, vDH, Bkv);
    log_debug(tt::LogOp, "Tiles: St={}, DHt={}, vDHt={}, PNHt={}, Sk_chunk_t={}", St, DHt, vDHt, PNHt, Sk_chunk_t);
    log_debug(
        tt::LogOp, "Heads: kv={}, q={}, q_parallel_factor={}", num_kv_heads, num_q_heads, q_heads_parallel_factor);
    log_debug(
        tt::LogOp,
        "Cores: available={}, active={}, per_batch={}, per_head={}, reducers={}, outputs={}",
        num_cores_available,
        num_active_cores,
        num_cores_per_batch,
        num_cores_per_head,
        num_reducer_cores,
        num_output_cores);
    log_debug(tt::LogOp, "Tree reduction: {} rounds", num_tree_reduction_rounds);
    log_debug(
        tt::LogOp,
        "Flags: paged={}, q_sharded={}, q_local={}, mask={}, sink={}, half_tile={}",
        is_paged_attention,
        is_q_sharded,
        q_locally_available,
        use_attention_mask,
        use_attention_sink,
        use_half_tile);

    // Print reducer core coordinates
    log_debug(tt::LogOp, "Reducer cores ({}):", num_reducer_cores);
    for (uint32_t i = 0; i < num_reducer_cores; ++i) {
        log_debug(
            tt::LogOp, "  reducer[{}]: physical=({}, {})", i, reduce_core_physical_xs[i], reduce_core_physical_ys[i]);
    }

    // Print output core coordinates
    log_debug(tt::LogOp, "Output cores ({}):", num_output_cores);
    for (uint32_t i = 0; i < num_output_cores; ++i) {
        log_debug(
            tt::LogOp, "  output[{}]: physical=({}, {})", i, output_core_physical_xs[i], output_core_physical_ys[i]);
    }

    // Print reduction group core coordinates
    log_debug(tt::LogOp, "Reduction group cores ({}):", num_active_cores);
    for (uint32_t i = 0; i < num_active_cores; ++i) {
        log_debug(
            tt::LogOp, "  group[{}]: physical=({}, {})", i, reduction_group_core_xs[i], reduction_group_core_ys[i]);
    }

    // ========== Metal 2.0 program ==========
    // What follows was a ProgramDescriptor (circular buffers by index, positional kernel arguments, buffer addresses
    // in runtime arguments). It is now a ProgramSpec with the same buffers, kernels and argument values: dataflow
    // buffers (DFBs) by name, named compile-time and runtime arguments, and the tensors as tensor parameters bound to
    // the kernels, which is what tt-metal's command lists need to record the program and patch its tensors.
    //
    // The program runs on the active cores only. The descriptor version placed its buffers and kernels on the whole
    // grid and gave the idle cores arguments that made every kernel return at once (an address of 0, or 65 as
    // do_reduce); the active cores, their order and what each of them computes are unchanged.
    const KernelSpecName READER{"reader"};
    const KernelSpecName WRITER{"writer"};
    const KernelSpecName COMPUTE{"compute"};

    const TensorParamName Q{"q"};
    const TensorParamName K{"k"};
    const TensorParamName V{"v"};
    const TensorParamName CUR_POS{"cur_pos"};
    const TensorParamName PAGE_TABLE{"page_table"};
    const TensorParamName ATTN_MASK{"attn_mask"};
    const TensorParamName ATTENTION_SINK{"attention_sink"};
    const TensorParamName OUT{"out"};

    const SemaphoreSpecName REDUCER_SEM{"reducer"};
    const SemaphoreSpecName OUTPUT_SEM{"output"};
    const SemaphoreSpecName K_MCAST_SEM{"k_mcast"};

    CoreRangeSet active_cores;
    for (const CoreCoord& core : core_group) {
        active_cores = active_cores.merge(CoreRangeSet(CoreRange(core)));
    }

    // ========== Dataflow Buffers ==========
    // One DFB per circular buffer of the descriptor version (its index in the comments), with the same size, page
    // size, data format and tile shape. Each kernel binds the DFBs it uses, as producer and/or consumer; the kernels
    // refer to a DFB by the name of their old circular buffer variable without "cb_" (dfb::q_in for cb_q_in).
    Group<DataflowBufferSpec> dfbs;
    Group<DFBBinding> reader_dfbs;
    Group<DFBBinding> writer_dfbs;
    Group<DFBBinding> compute_dfbs;
    auto add_dfb = [&](const char* name,
                       uint32_t total_size,
                       tt::DataFormat df,
                       uint32_t page_size,
                       const tt::tt_metal::Tile* tile = nullptr,
                       std::optional<TensorParamName> borrowed_from = std::nullopt) {
        dfbs.push_back(DataflowBufferSpec{
            .unique_id = DFBSpecName{name},
            .entry_size = page_size,
            .num_entries = total_size / page_size,
            .data_format_metadata = df,
            .tile_format_metadata = tile != nullptr ? std::optional<tt::tt_metal::Tile>(*tile) : std::nullopt,
            // In L1 of a sharded tensor, where the descriptor version gave the circular buffer that tensor's buffer
            .borrowed_from = std::move(borrowed_from),
        });
    };
    auto bind = [](Group<DFBBinding>& kernel_dfbs, const char* name, DFBEndpointType role) {
        kernel_dfbs.push_back(
            DFBBinding{.dfb_spec_name = DFBSpecName{name}, .accessor_name = name, .endpoint_type = role});
    };
    // The common case: one kernel fills the buffer, another one empties it (the same kernel for a buffer a kernel
    // keeps for itself, such as compute's intermediates and the reader's page table)
    auto flow = [&](const char* name, Group<DFBBinding>& producer, Group<DFBBinding>& consumer) {
        bind(producer, name, DFBEndpointType::PRODUCER);
        bind(consumer, name, DFBEndpointType::CONSUMER);
    };
    const auto Q_BORROWED = q_locally_available ? std::optional<TensorParamName>(Q) : std::nullopt;

    // Input DFBs
    add_dfb("q_in", q_tiles * q_tile_size, q_df, q_tile_size, &q_tile, Q_BORROWED);  // c_0
    if (tilize_q) {
        // The reader fills q_rm with row-major Q, compute tilizes it into q_in and reads it from there
        flow("q_in", compute_dfbs, compute_dfbs);
    } else {
        flow("q_in", reader_dfbs, compute_dfbs);
    }
    add_dfb("k_in", k_tiles * k_tile_size, k_df, k_tile_size);  // c_1
    flow("k_in", reader_dfbs, compute_dfbs);
    add_dfb("v_in", v_tiles * v_tile_size, v_df, v_tile_size);  // c_2
    flow("v_in", reader_dfbs, compute_dfbs);
    add_dfb("mask_in", qk_tiles * mask_tile_size, mask_df, mask_tile_size, &mask_tile);  // c_3
    if (is_causal) {
        flow("mask_in", writer_dfbs, compute_dfbs);  // the causal mask, generated by the writer
    } else if (use_attention_mask) {
        flow("mask_in", reader_dfbs, compute_dfbs);  // the mask tensor, read by the reader
    } else {
        flow("mask_in", compute_dfbs, compute_dfbs);  // no mask: compute only names it in its matmul calls
    }
    if (use_attention_sink) {
        add_dfb("attention_sink", statistics_tiles * stats_tile_size, stats_df, stats_tile_size, &stats_tile);  // c_4
        flow("attention_sink", reader_dfbs, compute_dfbs);
    }
    add_dfb("identity_scale_in", scale_tiles * scalar_tile_size, scalar_df, scalar_tile_size, &scalar_tile);  // c_5
    flow("identity_scale_in", writer_dfbs, compute_dfbs);
    add_dfb("m_in", statistics_tiles * stats_tile_size, stats_df, stats_tile_size, &stats_tile);  // c_6
    flow("m_in", writer_dfbs, compute_dfbs);
    add_dfb("l_in", statistics_tiles * stats_tile_size, stats_df, stats_tile_size, &stats_tile);  // c_7
    flow("l_in", writer_dfbs, compute_dfbs);

    // Optional input DFBs (cur_pos and page_table - raw data, no tile dims)
    if (use_cur_pos_tensor) {
        // #44366: cur_pos is consumed by both the writer and compute kernels. A single shared buffer races: whichever
        // consumer pops first drains the count and the other hangs waiting for tiles. Use one per consumer —
        // writer_cur_pos (c_8) for the writer, compute_cur_pos (c_15) for compute — each with capacity 1. The reader
        // fills writer_cur_pos (from DRAM, or via the borrowed sharded tensor) then does an L1->L1 copy into
        // compute_cur_pos.
        add_dfb(
            "writer_cur_pos",
            cur_pos_stick_size,
            cur_pos_df,
            cur_pos_stick_size,
            nullptr,
            is_cur_pos_tensor_sharded ? std::optional<TensorParamName>(CUR_POS) : std::nullopt);  // c_8
        flow("writer_cur_pos", reader_dfbs, writer_dfbs);
        add_dfb("compute_cur_pos", cur_pos_stick_size, cur_pos_df, cur_pos_stick_size);  // c_15
        flow("compute_cur_pos", reader_dfbs, compute_dfbs);
    }
    if (is_paged_attention) {
        uint32_t page_table_cb_size = is_page_table_sharded ? B * page_table_stick_size : page_table_stick_size;
        add_dfb(
            "page_table",
            page_table_cb_size,
            page_table_df,
            page_table_stick_size,
            nullptr,
            is_page_table_sharded ? std::optional<TensorParamName>(PAGE_TABLE) : std::nullopt);  // c_9
        flow("page_table", reader_dfbs, reader_dfbs);  // the reader fills it and reads its entries itself
    }
    if (tilize_q) {
        // c_10, row-major Q staging: only ever written and read when tilize_q is set, so only created then
        add_dfb("q_rm", q_tiles * q_tile_size, q_df, q_tile_size, &q_tile);
        flow("q_rm", reader_dfbs, compute_dfbs);
    }

    // Scalar/identity DFBs
    const uint32_t col_identity_tile_size = full_tile.get_tile_size(scalar_df);
    add_dfb(
        "col_identity", scale_tiles * col_identity_tile_size, scalar_df, col_identity_tile_size, &full_tile);  // c_11
    flow("col_identity", writer_dfbs, writer_dfbs);  // the writer generates it; no kernel reads it
    add_dfb("zero_in", scale_tiles * scalar_tile_size, scalar_df, scalar_tile_size, &scalar_tile);  // c_12
    flow("zero_in", writer_dfbs, compute_dfbs);
    if (sliding_window_size > 0) {
        add_dfb("sliding_window_mask_in", qk_tiles * mask_tile_size, mask_df, mask_tile_size, &mask_tile);  // c_13
        flow("sliding_window_mask_in", writer_dfbs, compute_dfbs);
    }
    // Block padding mask (when block_size < TILE_HEIGHT, masks zero-padded rows in each K tile)
    if (has_block_padding) {
        add_dfb("block_pad_mask", qk_tiles * mask_tile_size, mask_df, mask_tile_size, &mask_tile);  // c_14
        flow("block_pad_mask", writer_dfbs, compute_dfbs);
    }

    // Intermediate DFBs, compute's own (the statistics ones in the statistics format, the others in im_df)
    for (const auto& [name, tiles, is_statistics] : std::initializer_list<std::tuple<const char*, uint32_t, bool>>{
             {"qk_im", qk_tiles, false},                    // c_24
             {"out_im", out_tiles, false},                  // c_25
             {"out_accumulate_im", out_tiles, false},       // c_26
             {"max_1", statistics_tiles, true},             // c_27
             {"max_2", statistics_tiles, true},             // c_28
             {"sum_1", statistics_tiles, true},             // c_29
             {"sum_2", statistics_tiles, true},             // c_30
             {"exp_max_diff", statistics_tiles, true},      // c_31
             {"prev_sum_2", statistics_tiles, true},        // c_21
             {"exp_max_diff_2", statistics_tiles, true},    // c_22
             {"out_accumulate_im_2", out_tiles, false}}) {  // c_23
        if (is_statistics) {
            add_dfb(name, tiles * stats_tile_size, stats_df, stats_tile_size, &stats_tile);
        } else {
            add_dfb(name, tiles * im_tile_size, im_df, im_tile_size, &im_tile);
        }
        flow(name, compute_dfbs, compute_dfbs);
    }

    // Output DFBs
    // c_16 goes both ways: the writer fills it with a child's O for compute to combine (tree reduction), and compute
    // fills it with this core's O for the writer to send to the parent. Both kernels produce and consume it, as with
    // the circular buffer before, which takes a DFB bound more than once per core (allowed on Wormhole and Blackhole).
    add_dfb("out_o", out_tiles * stats_tile_size, stats_df, stats_tile_size, &stats_tile);  // c_16
    dfbs.back().advanced_options.allow_instance_multi_binding = true;
    flow("out_o", writer_dfbs, compute_dfbs);
    flow("out_o", compute_dfbs, writer_dfbs);
    add_dfb("out_m", statistics_tiles * stats_tile_size, stats_df, stats_tile_size, &stats_tile);  // c_17
    flow("out_m", compute_dfbs, writer_dfbs);
    add_dfb("out_l", statistics_tiles * stats_tile_size, stats_df, stats_tile_size, &stats_tile);  // c_18
    flow("out_l", compute_dfbs, writer_dfbs);
    if (intermed_output_tiles > 0) {
        // c_19: the children write their l, m, o into their parent's copy over the NoC; the writer reads them
        add_dfb("intermed_out", intermed_output_tiles * stats_tile_size, stats_df, stats_tile_size, &stats_tile);
        flow("intermed_out", writer_dfbs, writer_dfbs);
    }
    add_dfb(
        "out",
        out_tiles * out_tile_size,
        out_df,
        out_tile_size,
        &out_tile,
        is_output_sharded ? std::optional<TensorParamName>(OUT) : std::nullopt);  // c_20
    flow("out", compute_dfbs, writer_dfbs);

    if (spec_multi_pos) {
        // Every Q-shaped buffer scales with PNHt == T here, so an otherwise legal (T,
        // max_cores_per_head_batch) pair can exceed L1. Fail with the numbers and the two
        // knobs that fix it, instead of the generic "circular buffers grow to N B" error
        // raised later during program compile.
        uint64_t total_cb_bytes = 0;
        for (const auto& dfb : dfbs) {
            total_cb_bytes += uint64_t{dfb.entry_size} * dfb.num_entries;
        }
        const uint64_t l1_budget =
            device->l1_size_per_core() - device->allocator()->get_base_allocator_addr(HalMemType::L1);
        log_debug(
            tt::LogOp,
            "spec_multi_pos: Tg={}, packed heads={}, B={}, Sk_chunk_t_cb={}, cores/head={}, active cores={}, "
            "tree rounds={}, intermed blocks={}, CB total={} B of {} B",
            spec_multi_pos_tiles,
            spec_pack_heads,
            B,
            Sk_chunk_t_cb_size,
            num_cores_per_head,
            num_active_cores,
            num_tree_reduction_rounds,
            intermed_output_blocks,
            total_cb_bytes,
            l1_budget);
        TT_FATAL(
            total_cb_bytes <= l1_budget,
            "spec_multi_pos_tiles={}: circular buffers need {} B per core but only {} B of L1 are available "
            "(Sk_chunk_t={}, cores_per_head={}, intermed_blocks={}). Reduce spec_multi_pos_tiles or "
            "program_config.max_cores_per_head_batch.",
            spec_multi_pos_tiles,
            total_cb_bytes,
            l1_budget,
            Sk_chunk_t_cb_size,
            num_cores_per_head,
            intermed_output_blocks);
    }

    // ========== Kernel Scalars ==========
    const bfloat16 bfloat_identity_scalar(1.0f);
    const uint32_t packed_identity_scalar =
        pack_two_bfloat16_into_uint32({bfloat_identity_scalar, bfloat_identity_scalar});

    const uint32_t scale_packed = std::bit_cast<uint32_t>(scale);

    // ========== Semaphores ==========
    // The kernels take them by name: the writer the reducer's and the output core's, the reader K's multicast
    // semaphore. All start at 0, as before.
    Group<SemaphoreSpec> semaphores = {
        SemaphoreSpec{.unique_id = REDUCER_SEM, .target_nodes = active_cores},
        SemaphoreSpec{.unique_id = OUTPUT_SEM, .target_nodes = active_cores},
        SemaphoreSpec{.unique_id = K_MCAST_SEM, .target_nodes = active_cores},
    };

    // If q is sharded, directly read in q_chunk_size_bytes if q is row major or tilized but with full tiles
    // If q is tilized and want to use tiny tiles, this is ignored since we need to skip bottom half of tiles
    const uint32_t q_chunk_size_bytes =
        q_tiles * (tilize_q ? num_q_heads * TILE_WIDTH * input_tensor_q.element_size() : q_tile_size);
    const uint32_t reuse_k = (tensor_args.v.has_value() ? 0 : 1);

    // ========== Tensor Parameters ==========
    // Each kernel reads a tensor through the binding of its name (tensor::<name>), which brings the tensor's
    // accessor arguments and its address; the descriptor version passed both as compile-time and runtime arguments.
    // A tensor that lives in a DFB's L1 (sharded Q read in place, sharded cur_pos, page table or output) is only
    // borrowed by that DFB. Absent optional tensors aren't parameters; the kernels then get no binding of that name.
    Group<TensorParameter> tensor_parameters;
    Group<TensorBinding> reader_tensors;
    Group<TensorBinding> writer_tensors;
    ProgramRunArgs run_args;
    auto add_tensor = [&](const TensorParamName& name, const Tensor& tensor, Group<TensorBinding>* bound_by) {
        tensor_parameters.push_back(TensorParameter{.unique_id = name, .spec = tensor.tensor_spec()});
        run_args.tensor_args.insert({name, TensorArgument{tensor.mesh_tensor()}});
        if (bound_by != nullptr) {
            bound_by->push_back(TensorBinding{.tensor_parameter_name = name, .accessor_name = *name});
        }
    };
    add_tensor(Q, input_tensor_q, q_locally_available ? nullptr : &reader_tensors);
    add_tensor(K, input_tensor_k, &reader_tensors);
    if (tensor_args.v.has_value()) {
        // The caller's V itself, not the copy in input_tensor_v: the framework finds a tensor argument by identity
        add_tensor(V, tensor_args.v.value(), &reader_tensors);
    } else {
        // MLA: V is part of K. The reader still takes a V accessor (the descriptor version passed K's buffer as V's),
        // so K is bound a second time under the name v.
        reader_tensors.push_back(TensorBinding{.tensor_parameter_name = K, .accessor_name = "v"});
    }
    if (use_cur_pos_tensor) {
        add_tensor(CUR_POS, cur_pos_tensor.value(), is_cur_pos_tensor_sharded ? nullptr : &reader_tensors);
    }
    if (is_paged_attention) {
        add_tensor(PAGE_TABLE, page_table_tensor.value(), is_page_table_sharded ? nullptr : &reader_tensors);
    }
    if (use_attention_mask) {
        add_tensor(ATTN_MASK, attn_mask.value(), &reader_tensors);
    }
    if (use_attention_sink) {
        add_tensor(ATTENTION_SINK, attention_sink.value(), &reader_tensors);
    }
    add_tensor(OUT, output_tensor, is_output_sharded ? nullptr : &writer_tensors);

    // ========== Compile Time Arguments ==========
    // The descriptor version's compile-time arguments, by the names of the kernels' variables. The semaphore ids
    // and the tensor accessor arguments are gone: they come with the semaphore and tensor bindings.
    KernelSpec::CompileTimeArgs reader_compile_time_args = {
        {"B", B},
        {"PNHt", PNHt},
        {"St", St},
        {"DHt", DHt},
        {"vDHt", vDHt},
        {"Sk_chunk_t", Sk_chunk_t},
        {"num_cores", num_active_cores},
        {"is_q_sharded", static_cast<uint32_t>(is_q_sharded)},
        {"index_stick_size_B", cur_pos_stick_size},
        {"is_paged_attention", static_cast<uint32_t>(is_paged_attention)},
        {"num_kv_heads", num_kv_heads},
        {"block_size_t", page_block_size_t},
        {"Bkv", Bkv},
        {"q_heads_parallel_factor", q_heads_parallel_factor},
        {"num_cores_per_head", num_cores_per_head},
        {"num_heads_per_core", num_heads_per_core},
        {"num_output_cores", num_output_cores},
        {"is_causal", static_cast<uint32_t>(is_causal)},
        {"use_attention_mask", static_cast<uint32_t>(use_attention_mask)},
        {"use_attention_sink", static_cast<uint32_t>(use_attention_sink)},
        {"max_dynamic_chunk_size", max_dynamic_chunk_size},
        {"tilize_q", static_cast<uint32_t>(tilize_q)},
        {"reuse_k", reuse_k},
        {"use_half_tile", static_cast<uint32_t>(use_half_tile)},
        {"q_chunk_size_bytes", q_chunk_size_bytes},
        {"is_cur_pos_tensor_sharded", static_cast<uint32_t>(is_cur_pos_tensor_sharded)},
        {"is_page_table_sharded", static_cast<uint32_t>(is_page_table_sharded)},
        {"q_page_size_bytes", full_tile.get_tile_size(q_df)},
        {"sliding_window_size", sliding_window_size},
        {"original_block_size", original_block_size},
        {"q_locally_available", static_cast<uint32_t>(q_locally_available)},
        {"use_k_mcast", static_cast<uint32_t>(use_col_major_group_indexing)},
        {"Bmask", Bmask},
        {"capacity_t", capacity_t},
        {"spec_multi_pos_T", spec_multi_pos_tiles},
    };

    KernelSpec::CompileTimeArgs writer_compile_time_args = {
        {"PNHt", PNHt},
        {"St", St},
        {"vDHt", vDHt},
        {"Sk_chunk_t", Sk_chunk_t},
        {"identity_scalar_packed", packed_identity_scalar},
        {"num_cores_per_batch", num_cores_per_batch},
        {"num_cores", num_active_cores},
        {"is_out_sharded", static_cast<uint32_t>(is_output_sharded)},
        {"num_q_heads", num_q_heads},
        {"num_kv_heads", num_kv_heads},
        {"num_cores_per_head", num_cores_per_head},
        {"num_heads_per_core", num_heads_per_core},
        {"num_reducer_cores", num_reducer_cores},
        {"num_output_cores", num_output_cores},
        {"ELEMENT_SIZE", static_cast<uint32_t>(output_tensor.element_size())},
        {"is_causal", static_cast<uint32_t>(is_causal)},
        {"max_dynamic_chunk_size", max_dynamic_chunk_size},
        {"q_heads_parallel_factor", q_heads_parallel_factor},
        {"sliding_window_size", sliding_window_size},
        {"original_block_size", original_block_size},
        {"spec_multi_pos_T", spec_multi_pos_tiles},
    };

    KernelSpec::CompileTimeArgs compute_compile_time_args = {
        {"St", St},
        {"DHt", DHt},
        {"vDHt", vDHt},
        {"Sq_chunk_t", PNHt},
        {"Sk_chunk_t", Sk_chunk_t},
        {"qk_in0_block_w", qk_in0_block_w},
        {"qk_subblock_w", qk_out_subblock_w},
        {"qk_subblock_h", qk_out_subblock_h},
        {"qk_in0_num_subblocks", qk_in0_num_subblocks},
        {"qk_in1_num_subblocks", qk_in1_num_subblocks},
        {"out_in0_block_w", out_in0_block_w},
        {"out_subblock_w", out_out_subblock_w},
        {"out_subblock_h", out_out_subblock_h},
        {"out_in0_num_subblocks", out_in0_num_subblocks},
        {"out_in1_num_subblocks", out_in1_num_subblocks},
        {"num_cores_per_head", num_cores_per_head},
        {"num_heads_per_core", num_heads_per_core},
        {"is_causal", static_cast<uint32_t>(is_causal)},
        {"use_attention_mask", static_cast<uint32_t>(use_attention_mask)},
        {"use_attention_sink", static_cast<uint32_t>(use_attention_sink)},
        {"max_dynamic_chunk_size", max_dynamic_chunk_size},
        {"tilize_q", static_cast<uint32_t>(tilize_q)},
        {"q_heads_parallel_factor", q_heads_parallel_factor},
        {"use_half_tile", static_cast<uint32_t>(use_half_tile)},
        {"scale_fp32", scale_packed},
        {"sliding_window_size", sliding_window_size},
        {"original_block_size", original_block_size},
        {"spec_multi_pos_T", spec_multi_pos_tiles},
    };

    // ========== Compute Defines ==========
    KernelSpec::CompilerOptions::Defines compute_defines;
    compute_defines.emplace("EXP_APPROX_MODE", std::to_string(exp_approx_mode));
    compute_defines.emplace("DHT_GRANULARITY", std::to_string(dht_granularity));

    if (Sk_chunk_t > 0) {
        auto add_granularity = [&](const char* name, uint32_t value) {
            uint32_t log2_val = static_cast<uint32_t>(std::log2(value));
            TT_FATAL(value == (1u << log2_val), "{} ({}) must be power of 2", name, value);
            compute_defines.emplace(name, std::to_string(value));
        };
        add_granularity("SUB_EXP_GRANULARITY", std::min(Sk_chunk_t, dst_size));
        // Preserve the shape validation even though no kernel consumes this granularity define.
        const uint32_t mul_bcast_granularity = std::min(PNHt * Sk_chunk_t, dst_size);
        TT_FATAL(
            std::has_single_bit(mul_bcast_granularity),
            "MUL_BCAST_GRANULARITY ({}) must be power of 2",
            mul_bcast_granularity);
        add_granularity("STATS_GRANULARITY", std::min(Sk_chunk_t, dst_size));
    } else {
        compute_defines.emplace("DYNAMIC_CHUNK_SIZE", "1");
    }

    KernelSpec::CompilerOptions::Defines dataflow_defines;
    if (spec_packed) {
        // Defines (not compile-time args) so the unpacked kernels build exactly as before.
        dataflow_defines.emplace("SPEC_PACK_HEADS", std::to_string(spec_pack_heads));
        dataflow_defines.emplace("SPEC_PACK_STRIDE", std::to_string(spec_pack_stride));
    }

    // ========== Compute Hardware Configuration ==========
    // The descriptor version's compute config (fidelity, fp32 dest, dst sync, approximate SFPU). With fp32 dest,
    // Metal 2.0 wants the unpack mode of every Float32 DFB compute reads; the descriptor version left all of them at
    // the default, unpacking to the source registers.
    auto compute_hw = ttnn::to_compute_hardware_config(ttnn::ComputeKernelConfig{
        .math_fidelity = math_fidelity,
        .math_approx_mode = math_approx_mode,
        .fp32_dest_acc_en = fp32_dest_acc_en,
        .packer_l1_acc = packer_l1_acc,
        .dst_full_sync_en = dst_full_sync_en,
    });
    if (fp32_dest_acc_en) {
        for (const auto& binding : compute_dfbs) {
            for (const auto& dfb : dfbs) {
                if (dfb.unique_id == binding.dfb_spec_name && binding.endpoint_type == DFBEndpointType::CONSUMER &&
                    dfb.data_format_metadata == tt::DataFormat::Float32) {
                    compute_hw.unpack_modes.emplace(dfb.unique_id, tt::tt_metal::UnpackMode::UnpackToSrc);
                }
            }
        }
    }

    // ========== Kernel Specs ==========
    const std::string kernel_path = "ttnn/cpp/ttnn/operations/transformer/sdpa_decode/device/kernels/";

    // The runtime arguments, by the names of the kernels' variables; the lists of core coordinates that followed
    // them are array arguments of a fixed length now.
    KernelSpec reader{
        .unique_id = READER,
        .source = std::filesystem::path(kernel_path + "dataflow/reader_decode_all.cpp"),
        .compiler_options = {.defines = dataflow_defines},
        .dfb_bindings = std::move(reader_dfbs),
        .semaphore_bindings = {SemaphoreBinding{.semaphore_spec_name = K_MCAST_SEM, .accessor_name = "k_mcast"}},
        .tensor_bindings = std::move(reader_tensors),
        .compile_time_args = std::move(reader_compile_time_args),
        .runtime_arg_schema =
            {.runtime_arg_names =
                 {"page_table_page_size",
                  "is_output_core",
                  "cur_head_group",
                  "cur_batch",
                  "core_num_in_reduce",
                  "cur_pos_arg",
                  "do_k_mcast",
                  "mcast_x",
                  "mcast_y0",
                  "mcast_y1",
                  "num_dests"},
             .runtime_array_args =
                 {ArrayArgDecl{.name = "all_output_noc_x", .size = num_output_cores},
                  ArrayArgDecl{.name = "all_output_noc_y", .size = num_output_cores}}},
        .hw_config = ttnn::create_reader_datamovement_config(),
    };

    KernelSpec writer{
        .unique_id = WRITER,
        .source = std::filesystem::path(kernel_path + "dataflow/writer_decode_all.cpp"),
        .compiler_options = {.defines = dataflow_defines},
        .dfb_bindings = std::move(writer_dfbs),
        .semaphore_bindings =
            {SemaphoreBinding{.semaphore_spec_name = REDUCER_SEM, .accessor_name = "reducer"},
             SemaphoreBinding{.semaphore_spec_name = OUTPUT_SEM, .accessor_name = "output"}},
        .tensor_bindings = std::move(writer_tensors),
        .compile_time_args = std::move(writer_compile_time_args),
        .runtime_arg_schema =
            {.runtime_arg_names =
                 {"do_output",
                  "cur_head_group",
                  "cur_batch",
                  "core_num_in_reduce",
                  "cur_pos_arg",
                  "is_tree_root",
                  "parent_core_in_group",
                  "send_at_round"},
             .runtime_array_args =
                 {ArrayArgDecl{.name = "children_per_round", .size = MAX_TREE_REDUCTION_ROUNDS},
                  ArrayArgDecl{.name = "reduction_group_core_xs", .size = num_cores_per_head},
                  ArrayArgDecl{.name = "reduction_group_core_ys", .size = num_cores_per_head},
                  ArrayArgDecl{.name = "all_reducer_noc_x", .size = num_reducer_cores},
                  ArrayArgDecl{.name = "all_reducer_noc_y", .size = num_reducer_cores},
                  ArrayArgDecl{.name = "all_output_noc_x", .size = num_output_cores},
                  ArrayArgDecl{.name = "all_output_noc_y", .size = num_output_cores}}},
        .hw_config = ttnn::create_writer_datamovement_config(),
    };

    KernelSpec compute{
        .unique_id = COMPUTE,
        .source = std::filesystem::path(kernel_path + "compute/sdpa_flash_decode.cpp"),
        // Legacy compute kernels were built with O3; Metal 2.0 defaults to O2
        .compiler_options = {.defines = std::move(compute_defines), .opt_level = tt::tt_metal::KernelBuildOptLevel::O3},
        .dfb_bindings = std::move(compute_dfbs),
        .compile_time_args = std::move(compute_compile_time_args),
        .runtime_arg_schema =
            {.runtime_arg_names =
                 {"do_reduce",
                  "cur_batch",
                  "core_num_in_reduce",
                  "cur_pos_arg",
                  "is_tree_root",
                  "parent_core_in_group"},
             .runtime_array_args = {ArrayArgDecl{.name = "children_per_round", .size = MAX_TREE_REDUCTION_ROUNDS}}},
        .hw_config = std::move(compute_hw),
    };

    // ========== Runtime Arguments ==========
    // The values are those of the descriptor version; the buffer addresses among them are now the tensor bindings.
    // Every one is a function of hashed attributes: cur_pos comes from the cur_pos tensor (UINT32_MAX here, the
    // position is read on the device) or from the hashed cur_pos vector, so a program cache hit only rebinds tensors.
    KernelRunArgs reader_run_args{.kernel = READER};
    KernelRunArgs writer_run_args{.kernel = WRITER};
    KernelRunArgs compute_run_args{.kernel = COMPUTE};
    for (uint32_t i = 0; i < num_active_cores; ++i) {
        CoreCoord core = core_group[i];
        bool do_k_mcast = false;
        uint32_t mcast_x = 0, mcast_y0 = 0, mcast_y1 = 0, num_dests = 0;
        uint32_t cur_batch = 0, cur_head = 0, core_num_in_reduce = 0;
        if (use_col_major_group_indexing) {
            uint32_t group_idx = i / num_cores_per_head;          // row-major group index
            uint32_t group_row = group_idx / num_group_rows;      // which row of groups (0 to grid_size.y-1)
            uint32_t group_col = group_idx % num_group_rows;      // which column of groups
            cur_batch = group_col * num_group_cols + group_row;   // column-major: batches go down columns first
            cur_head = 0;                                         // single KV head when using this indexing
            core_num_in_reduce =
                i % num_cores_per_head;  // position within the reduction group (0 to num_cores_per_head-1)
            do_k_mcast = (core.y % q_heads_parallel_factor == 0);
            num_dests = q_heads_parallel_factor - 1;
            if (do_k_mcast && num_dests > 0) {
                auto phys_start = device->worker_core_from_logical_core(CoreCoord{core.x, core.y + 1});
                auto phys_end = device->worker_core_from_logical_core(CoreCoord{core.x, core.y + num_dests});
                mcast_x = phys_start.x;
                mcast_y0 = phys_start.y;
                mcast_y1 = phys_end.y;
            }
        } else {
            cur_head = (i % num_cores_per_batch) / num_cores_per_head;
            cur_batch = i / num_cores_per_batch;
            core_num_in_reduce = i % num_cores_per_head;
        }
        const bool do_reduce = core_num_in_reduce == 0;
        const bool do_output = use_col_major_group_indexing ? do_reduce : i % num_cores_per_batch == 0;
        uint32_t cur_pos = (use_cur_pos_tensor || !is_causal)
                               ? UINT32_MAX
                               : cur_pos_ids.at(static_cast<uint32_t>(cur_batch / q_heads_parallel_factor));

        // Compute tree reduction parameters for this core
        TreeReductionParams tree_params = get_tree_reduction_params(core_num_in_reduce, num_cores_per_head);
        const std::vector<uint32_t> children_per_round(
            std::begin(tree_params.children_per_round), std::end(tree_params.children_per_round));

        log_debug(tt::LogOp, "---- core_id: {}, coord: {} ----", i, core);
        log_debug(tt::LogOp, "do_reduce: {}", do_reduce);
        log_debug(tt::LogOp, "do_output: {}", do_output);
        log_debug(tt::LogOp, "cur_head: {}", cur_head);
        log_debug(tt::LogOp, "cur_batch: {}", cur_batch);
        log_debug(tt::LogOp, "core_num_in_reduce: {}", core_num_in_reduce);
        log_debug(tt::LogOp, "cur_pos: {}", cur_pos);
        log_debug(tt::LogOp, "tree_params.is_root: {}", tree_params.is_root);
        log_debug(tt::LogOp, "tree_params.parent_core_in_group: {}", tree_params.parent_core_in_group);
        log_debug(tt::LogOp, "tree_params.send_at_round: {}", tree_params.send_at_round);
        log_debug(tt::LogOp, "do_k_mcast: {}", do_k_mcast);
        log_debug(tt::LogOp, "mcast_x: {}", mcast_x);
        log_debug(tt::LogOp, "mcast_y0: {}", mcast_y0);
        log_debug(tt::LogOp, "mcast_y1: {}", mcast_y1);
        log_debug(tt::LogOp, "num_dests: {}", num_dests);

        // Calculate base index for this reduction group's cores in the physical coordinate arrays
        // reduction_group_core_xs/ys are populated in row-major order (by linear index i)
        // So we use 'i' directly to find the start of this core's reduction group
        uint32_t reduction_group_base_idx = 0;
        if (use_col_major_group_indexing) {
            // For column-major indexing: the group starts at (i / num_cores_per_head) * num_cores_per_head
            reduction_group_base_idx = (i / num_cores_per_head) * num_cores_per_head;
        } else {
            reduction_group_base_idx = (cur_batch * num_cores_per_batch) + (cur_head * num_cores_per_head);
        }
        log_debug(tt::LogOp, "reduction_group_base_idx: {}", reduction_group_base_idx);

        // reader runtime args
        AddRuntimeArgsForNode(
            reader_run_args.runtime_arg_values,
            core,
            {{"page_table_page_size", page_table_stick_size},
             {"is_output_core", static_cast<uint32_t>(do_output)},
             {"cur_head_group", cur_head},
             {"cur_batch", cur_batch},
             {"core_num_in_reduce", core_num_in_reduce},
             {"cur_pos_arg", cur_pos},
             {"do_k_mcast", static_cast<uint32_t>(do_k_mcast)},
             {"mcast_x", mcast_x},
             {"mcast_y0", mcast_y0},
             {"mcast_y1", mcast_y1},
             {"num_dests", num_dests}});
        reader_run_args.runtime_array_arg_values["all_output_noc_x"][core] = output_core_physical_xs;
        reader_run_args.runtime_array_arg_values["all_output_noc_y"][core] = output_core_physical_ys;

        // writer runtime args (do_reduce is NOT included — writer doesn't use it)
        AddRuntimeArgsForNode(
            writer_run_args.runtime_arg_values,
            core,
            {{"do_output", static_cast<uint32_t>(do_output)},
             {"cur_head_group", cur_head},
             {"cur_batch", cur_batch},
             {"core_num_in_reduce", core_num_in_reduce},
             {"cur_pos_arg", cur_pos},
             // Tree reduction parameters
             {"is_tree_root", tree_params.is_root ? 1u : 0u},
             {"parent_core_in_group", tree_params.parent_core_in_group},
             {"send_at_round", tree_params.send_at_round}});
        auto& writer_arrays = writer_run_args.runtime_array_arg_values;
        writer_arrays["children_per_round"][core] = children_per_round;
        // The physical coordinates of the cores in this reduction group, then those of all reducer and output cores
        writer_arrays["reduction_group_core_xs"][core] = std::vector<uint32_t>(
            reduction_group_core_xs.begin() + reduction_group_base_idx,
            reduction_group_core_xs.begin() + reduction_group_base_idx + num_cores_per_head);
        writer_arrays["reduction_group_core_ys"][core] = std::vector<uint32_t>(
            reduction_group_core_ys.begin() + reduction_group_base_idx,
            reduction_group_core_ys.begin() + reduction_group_base_idx + num_cores_per_head);
        writer_arrays["all_reducer_noc_x"][core] = reduce_core_physical_xs;
        writer_arrays["all_reducer_noc_y"][core] = reduce_core_physical_ys;
        writer_arrays["all_output_noc_x"][core] = output_core_physical_xs;
        writer_arrays["all_output_noc_y"][core] = output_core_physical_ys;

        // compute runtime args
        AddRuntimeArgsForNode(
            compute_run_args.runtime_arg_values,
            core,
            {{"do_reduce", static_cast<uint32_t>(do_reduce)},
             {"cur_batch", cur_batch},
             {"core_num_in_reduce", core_num_in_reduce},
             {"cur_pos_arg", cur_pos},
             // Tree reduction parameters for compute
             {"is_tree_root", tree_params.is_root ? 1u : 0u},
             {"parent_core_in_group", tree_params.parent_core_in_group}});
        compute_run_args.runtime_array_arg_values["children_per_round"][core] = children_per_round;
    }
    run_args.kernel_run_args = {std::move(reader_run_args), std::move(writer_run_args), std::move(compute_run_args)};

    ProgramSpec spec{
        .name = "sdpa_decode",
        .kernels = {std::move(reader), std::move(writer), std::move(compute)},
        .dataflow_buffers = std::move(dfbs),
        .semaphores = std::move(semaphores),
        .tensor_parameters = std::move(tensor_parameters),
        .work_units = {WorkUnitSpec{
            .name = "sdpa_decode", .kernels = {READER, WRITER, COMPUTE}, .target_nodes = active_cores}},
    };

    return ttnn::device_operation::ProgramArtifacts{.spec = std::move(spec), .run_params = std::move(run_args)};
}

}  // namespace ttnn::prim
