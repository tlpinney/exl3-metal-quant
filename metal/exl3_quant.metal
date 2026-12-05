#include <metal_stdlib>
using namespace metal;

// Bit-exact Metal port of MiaAI-Lab/exl3-fast-quant (ExLlamaV3 Viterbi trellis quantizer).
// Supports K = 1..8 and cb = 1 (mcg), cb = 2 (mul1).
//
// Memory layout:
//   - K >= 4: temp_costs + temp_costs_inc (<= 16 KB) live 100% in threadgroup memory.
//   - K <= 3: temp_costs + temp_costs_inc (32-128 KB) live in device memory (hot in Apple GPU L2).
//   - temp_edges is bit-packed (2 bits/edge for K<=2, 4 bits/edge for K<=4, 8 bits/edge for K>=5).

constant half H_INF = as_type<half>(ushort(0x7c00));

static inline half decode_mcg_1(uint idx) {
    uint x = idx * 0xCBAC1FEDu;
    x = (x & 0x8fff8fffu) ^ 0x3b603b60u;
    half2 h = as_type<half2>(x);
    return h.x + h.y;
}

static inline half2 decode_mcg_product_2(uint p0, uint p1) {
    uint x0 = (p0 & 0x8fff8fffu) ^ 0x3b603b60u;
    uint x1 = (p1 & 0x8fff8fffu) ^ 0x3b603b60u;
    half2 h0 = as_type<half2>(x0);
    half2 h1 = as_type<half2>(x1);
    return half2(h0.x + h0.y, h1.x + h1.y);
}

static inline uint sum_u8_bytes(uint x) {
    return (x & 0xffu) + ((x >> 8) & 0xffu) + ((x >> 16) & 0xffu) + (x >> 24);
}

static inline half decode_mul1_1(uint idx) {
    uint x = idx * 0x83DCD12Du;
    uint sum = sum_u8_bytes(x) + 0x6400u;
    half h = as_type<half>(ushort(sum));
    half k_inv = as_type<half>(ushort(0x1eee));
    half k_bias = as_type<half>(ushort(0xc931));
    return fma(h, k_inv, k_bias);
}

static inline half2 decode_mul1_product_2(uint p0, uint p1) {
    uint s0 = sum_u8_bytes(p0) + 0x6400u;
    uint s1 = sum_u8_bytes(p1) + 0x6400u;
    half2 h01 = half2(as_type<half>(ushort(s0)), as_type<half>(ushort(s1)));
    half2 k_inv = half2(as_type<half>(ushort(0x1eee)));
    half2 k_bias = half2(as_type<half>(ushort(0xc931)));
    return fma(h01, k_inv, k_bias);
}

template <int cb>
static inline half decode_3inst(uint idx) {
    if constexpr (cb == 1) return decode_mcg_1(idx);
    else return decode_mul1_1(idx);
}

template <int cb>
static inline void decode_init_4(
    uint out_edge_idx,
    thread uint& p0, thread uint& p1, thread uint& p2, thread uint& p3,
    thread half2& dec_a, thread half2& dec_b
) {
    if constexpr (cb == 1) {
        p0 = out_edge_idx * 0xCBAC1FEDu;
        p1 = p0 + 0xCBAC1FEDu;
        p2 = p1 + 0xCBAC1FEDu;
        p3 = p2 + 0xCBAC1FEDu;
        dec_a = decode_mcg_product_2(p0, p1);
        dec_b = decode_mcg_product_2(p2, p3);
    } else {
        p0 = out_edge_idx * 0x83DCD12Du;
        p1 = p0 + 0x83DCD12Du;
        p2 = p1 + 0x83DCD12Du;
        p3 = p2 + 0x83DCD12Du;
        dec_a = decode_mul1_product_2(p0, p1);
        dec_b = decode_mul1_product_2(p2, p3);
    }
}

template <int cb, int Kr>
static inline void decode_step_4(
    thread uint& p0, thread uint& p1, thread uint& p2, thread uint& p3,
    thread half2& dec_a, thread half2& dec_b
) {
    if constexpr (cb == 1) {
        constexpr uint step = 0xCBAC1FEDu << Kr;
        p0 += step; p1 += step; p2 += step; p3 += step;
        dec_a = decode_mcg_product_2(p0, p1);
        dec_b = decode_mcg_product_2(p2, p3);
    } else {
        constexpr uint step = 0x83DCD12Du << Kr;
        p0 += step; p1 += step; p2 += step; p3 += step;
        dec_a = decode_mul1_product_2(p0, p1);
        dec_b = decode_mul1_product_2(p2, p3);
    }
}

static inline void update_min_h2(
    half2 err2, ushort2 k2,
    thread half2& min_err2, thread ushort2& min_k2
) {
    bool2 lt = err2 < min_err2;
    min_err2 = select(min_err2, err2, lt);
    min_k2 = select(min_k2, k2, lt);
}

template <int K>
constexpr int edges_bytes_for_k() {
    constexpr int edges = 65536 >> K;
    if constexpr (K <= 2) return edges >> 2;
    else if constexpr (K <= 4) return edges >> 1;
    else return edges;
}

template <int K>
static inline void store_packed_edges_4(
    device uchar* temp_edges, uint ri, uint out_edge_idx,
    ushort2 min_k_a, ushort2 min_k_b
) {
    constexpr uint edges_bytes = uint(edges_bytes_for_k<K>());
    device uchar* row_ptr = temp_edges + size_t(edges_bytes) * ri;
    uint k0 = min_k_a.x;
    uint k1 = min_k_a.y;
    uint k2 = min_k_b.x;
    uint k3 = min_k_b.y;
    if constexpr (K <= 2) {
        row_ptr[out_edge_idx >> 2] = uchar(k0 | (k1 << 2) | (k2 << 4) | (k3 << 6));
    } else if constexpr (K <= 4) {
        ushort packed = ushort((k0 | (k1 << 4)) | ((k2 | (k3 << 4)) << 8));
        ((device ushort*)row_ptr)[out_edge_idx >> 2] = packed;
    } else {
        uint packed = k0 | (k1 << 8) | (k2 << 16) | (k3 << 24);
        ((device uint*)row_ptr)[out_edge_idx >> 2] = packed;
    }
}

// ============================================================================
// Device-memory cost-buffer path (K = 1, 2, 3) — stays hot in Apple GPU L2
// ============================================================================
template <int K, int cb, uint NUM_THREADS>
static inline void quantize_tiles_dev_impl(
    device const float* input_tiles_ptr,
    device float* output_tiles_ptr,
    device ushort* output_indices_ptr,
    device half* temp_costs_ptr,
    device uchar* temp_edges_ptr,
    threadgroup half* sh_input_tile,
    threadgroup ushort* sh_encoded,
    threadgroup half* sh_min,
    threadgroup int* sh_idx,
    threadgroup int* sh_end_state,
    uint tile_idx,
    uint tid,
    uint lane_id,
    uint simd_id
) {
    constexpr int Kr = 16 - K;
    constexpr int max_q = 1 << K;
    constexpr uint edges = 65536u >> K;
    constexpr uint edges_bytes = uint(edges_bytes_for_k<K>());
    constexpr uint in_edge_step = edges >> K;
    constexpr uint NUM_SIMDS = NUM_THREADS >> 5;

    device const float* input_tile = input_tiles_ptr + size_t(256) * tile_idx;
    device float* output_tile = output_tiles_ptr + size_t(256) * tile_idx;
    device ushort* output_indices = output_indices_ptr + size_t(256) * tile_idx;
    device uchar* temp_edges = temp_edges_ptr + size_t(256) * size_t(edges_bytes) * tile_idx;
    device half* temp_costs = temp_costs_ptr + size_t(2) * size_t(edges) * tile_idx;
    device half* temp_costs_inc = temp_costs + edges;

    for (uint t = tid; t < 256; t += NUM_THREADS) sh_input_tile[t] = half(input_tile[t]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Two passes: pass 0 = roll 128, pre_state -1, skip first 128 edge rows;
    //             pass 1 = roll 0, pre_state end_state, write all edge rows + decode.
    for (int pass = 0; pass < 2; ++pass) {
        int roll = (pass == 0) ? 128 : 0;
        int pre_state = (pass == 0) ? -1 : sh_end_state[0];
        bool skip_first_half = (pass == 0);

        // --- Forward step i = 0 ---
        {
            uint ri = uint(roll) & 255u;
            device half* t = temp_costs; temp_costs = temp_costs_inc; temp_costs_inc = t;
            half2 w2 = half2(sh_input_tile[ri]);
            for (uint out_edge_idx = 4u * tid; out_edge_idx < edges; out_edge_idx += 4u * NUM_THREADS) {
                uint in_edge_a = out_edge_idx >> K;
                uint in_edge_b = (K == 1) ? (in_edge_a + 1u) : in_edge_a;
                uint p0, p1, p2, p3;
                half2 dec_a, dec_b;
                decode_init_4<cb>(out_edge_idx, p0, p1, p2, p3, dec_a, dec_b);

                half2 dh_a = dec_a - w2;
                half2 dh_b = dec_b - w2;
                half2 min_err_a = dh_a * dh_a;
                half2 min_err_b = dh_b * dh_b;
                if (pre_state >= 0) {
                    if (int(in_edge_a) != pre_state) min_err_a = half2(H_INF);
                    if (int(in_edge_b) != pre_state) min_err_b = half2(H_INF);
                }
                ushort2 min_k_a = ushort2(0);
                ushort2 min_k_b = ushort2(0);

                for (int k = 1; k < max_q; ++k) {
                    in_edge_a += in_edge_step;
                    if constexpr (K == 1) in_edge_b += in_edge_step;
                    else in_edge_b = in_edge_a;

                    decode_step_4<cb, Kr>(p0, p1, p2, p3, dec_a, dec_b);
                    dh_a = dec_a - w2;
                    dh_b = dec_b - w2;
                    half2 err_a = dh_a * dh_a;
                    half2 err_b = dh_b * dh_b;
                    if (pre_state >= 0) {
                        if (int(in_edge_a) != pre_state) err_a = half2(H_INF);
                        if (int(in_edge_b) != pre_state) err_b = half2(H_INF);
                    }
                    ushort2 kv = ushort2(ushort(k));
                    update_min_h2(err_a, kv, min_err_a, min_k_a);
                    update_min_h2(err_b, kv, min_err_b, min_k_b);
                }

                ((device half2*)temp_costs)[out_edge_idx >> 1] = min_err_a;
                ((device half2*)temp_costs)[(out_edge_idx >> 1) + 1u] = min_err_b;
                if (!skip_first_half) {
                    store_packed_edges_4<K>(temp_edges, ri, out_edge_idx, min_k_a, min_k_b);
                }
            }
            threadgroup_barrier(mem_flags::mem_device);
        }

        // --- Forward steps i = 1..255 ---
        for (int i = 1; i < 256; ++i) {
            uint ri = uint(i + roll) & 255u;
            device half* t = temp_costs; temp_costs = temp_costs_inc; temp_costs_inc = t;
            half2 w2 = half2(sh_input_tile[ri]);
            bool write_edges = (!skip_first_half) || (i >= 128);

            for (uint out_edge_idx = 4u * tid; out_edge_idx < edges; out_edge_idx += 4u * NUM_THREADS) {
                uint in_edge_a = out_edge_idx >> K;
                uint in_edge_b = (K == 1) ? (in_edge_a + 1u) : in_edge_a;
                uint p0, p1, p2, p3;
                half2 dec_a, dec_b;
                decode_init_4<cb>(out_edge_idx, p0, p1, p2, p3, dec_a, dec_b);

                half2 dh_a = dec_a - w2;
                half2 dh_b = dec_b - w2;
                half2 inc_a = half2(temp_costs_inc[in_edge_a]);
                half2 inc_b = (K == 1) ? half2(temp_costs_inc[in_edge_b]) : inc_a;
                half2 min_err_a = fma(dh_a, dh_a, inc_a);
                half2 min_err_b = fma(dh_b, dh_b, inc_b);
                ushort2 min_k_a = ushort2(0);
                ushort2 min_k_b = ushort2(0);

                for (int k = 1; k < max_q; ++k) {
                    in_edge_a += in_edge_step;
                    if constexpr (K == 1) in_edge_b += in_edge_step;
                    else in_edge_b = in_edge_a;

                    decode_step_4<cb, Kr>(p0, p1, p2, p3, dec_a, dec_b);
                    dh_a = dec_a - w2;
                    dh_b = dec_b - w2;
                    inc_a = half2(temp_costs_inc[in_edge_a]);
                    inc_b = (K == 1) ? half2(temp_costs_inc[in_edge_b]) : inc_a;
                    half2 err_a = fma(dh_a, dh_a, inc_a);
                    half2 err_b = fma(dh_b, dh_b, inc_b);
                    ushort2 kv = ushort2(ushort(k));
                    update_min_h2(err_a, kv, min_err_a, min_k_a);
                    update_min_h2(err_b, kv, min_err_b, min_k_b);
                }

                ((device half2*)temp_costs)[out_edge_idx >> 1] = min_err_a;
                ((device half2*)temp_costs)[(out_edge_idx >> 1) + 1u] = min_err_b;
                if (write_edges) {
                    store_packed_edges_4<K>(temp_edges, ri, out_edge_idx, min_k_a, min_k_b);
                }
            }
            threadgroup_barrier(mem_flags::mem_device);
        }

        // --- Pass 0: argmin_cost() + backward(128, false) ---
        int start_edge = sh_end_state[0];
        if (pass == 0) {
            half local_min = H_INF;
            int local_idx = -1;
            for (uint e = tid; e < edges; e += NUM_THREADS) {
                half v = temp_costs[e];
                if (v < local_min) { local_min = v; local_idx = int(e); }
            }
            for (ushort offset = 16; offset > 0; offset >>= 1) {
                half other_min = simd_shuffle_down(local_min, offset);
                int other_idx = simd_shuffle_down(local_idx, offset);
                if (other_min < local_min) { local_min = other_min; local_idx = other_idx; }
            }
            if (lane_id == 0) {
                sh_min[simd_id] = local_min;
                sh_idx[simd_id] = local_idx;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (simd_id == 0) {
                half s_min = (lane_id < NUM_SIMDS) ? sh_min[lane_id] : H_INF;
                int s_idx = (lane_id < NUM_SIMDS) ? sh_idx[lane_id] : -1;
                for (ushort offset = 16; offset > 0; offset >>= 1) {
                    half o_min = simd_shuffle_down(s_min, offset);
                    int o_idx = simd_shuffle_down(s_idx, offset);
                    if (o_min < s_min) { s_min = o_min; s_idx = o_idx; }
                }
                if (lane_id == 0) sh_end_state[0] = (s_idx < 0) ? 0 : s_idx;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            start_edge = sh_end_state[0];
        }

        // --- Backward pass ---
        if (tid == 0) {
            uint edge = uint(start_edge);
            for (int i = 255; i >= 0; --i) {
                uint ri = uint(i + roll) & 255u;
                device const uchar* row_ptr = temp_edges + size_t(edges_bytes) * ri;
                uint k;
                if constexpr (K <= 2) {
                    k = (uint(row_ptr[edge >> 2]) >> ((edge & 3u) * 2u)) & 3u;
                } else if constexpr (K <= 4) {
                    k = (uint(row_ptr[edge >> 1]) >> ((edge & 1u) * 4u)) & 15u;
                } else {
                    k = uint(row_ptr[edge]);
                }
                uint prev_edge = (k << (16 - 2 * K)) | (edge >> K);
                uint encoded = (k << Kr) | edge;
                edge = prev_edge;
                if (pass == 1) {
                    sh_encoded[ri] = ushort(encoded);
                } else if (ri == 0) {
                    break;
                }
            }
            sh_end_state[0] = int(edge);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (pass == 1) {
            for (uint t = tid; t < 256; t += NUM_THREADS) {
                ushort enc = sh_encoded[t];
                output_indices[t] = enc;
                output_tile[t] = float(decode_3inst<cb>(uint(enc)));
            }
        }
    }
}

// ============================================================================
// Threadgroup-memory cost-buffer path (K = 4..8) — <= 16 KB threadgroup mem!
// ============================================================================
template <int K, int cb, uint NUM_THREADS>
static inline void quantize_tiles_tg_impl(
    device const float* input_tiles_ptr,
    device float* output_tiles_ptr,
    device ushort* output_indices_ptr,
    device uchar* temp_edges_ptr,
    threadgroup half* sh_input_tile,
    threadgroup ushort* sh_encoded,
    threadgroup half* sh_min,
    threadgroup int* sh_idx,
    threadgroup int* sh_end_state,
    threadgroup half* tg_costs_buf,
    uint tile_idx,
    uint tid,
    uint lane_id,
    uint simd_id
) {
    constexpr int Kr = 16 - K;
    constexpr int max_q = 1 << K;
    constexpr uint edges = 65536u >> K;
    constexpr uint edges_bytes = uint(edges_bytes_for_k<K>());
    constexpr uint in_edge_step = edges >> K;
    constexpr uint NUM_SIMDS = NUM_THREADS >> 5;

    device const float* input_tile = input_tiles_ptr + size_t(256) * tile_idx;
    device float* output_tile = output_tiles_ptr + size_t(256) * tile_idx;
    device ushort* output_indices = output_indices_ptr + size_t(256) * tile_idx;
    device uchar* temp_edges = temp_edges_ptr + size_t(256) * size_t(edges_bytes) * tile_idx;

    threadgroup half* temp_costs = tg_costs_buf;
    threadgroup half* temp_costs_inc = tg_costs_buf + edges;

    for (uint t = tid; t < 256; t += NUM_THREADS) sh_input_tile[t] = half(input_tile[t]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int pass = 0; pass < 2; ++pass) {
        int roll = (pass == 0) ? 128 : 0;
        int pre_state = (pass == 0) ? -1 : sh_end_state[0];
        bool skip_first_half = (pass == 0);

        {
            uint ri = uint(roll) & 255u;
            threadgroup half* t = temp_costs; temp_costs = temp_costs_inc; temp_costs_inc = t;
            half2 w2 = half2(sh_input_tile[ri]);
            for (uint out_edge_idx = 4u * tid; out_edge_idx < edges; out_edge_idx += 4u * NUM_THREADS) {
                uint in_edge = out_edge_idx >> K;
                uint p0, p1, p2, p3;
                half2 dec_a, dec_b;
                decode_init_4<cb>(out_edge_idx, p0, p1, p2, p3, dec_a, dec_b);

                half2 dh_a = dec_a - w2;
                half2 dh_b = dec_b - w2;
                half2 min_err_a = dh_a * dh_a;
                half2 min_err_b = dh_b * dh_b;
                if (pre_state >= 0 && int(in_edge) != pre_state) {
                    min_err_a = half2(H_INF);
                    min_err_b = half2(H_INF);
                }
                ushort2 min_k_a = ushort2(0);
                ushort2 min_k_b = ushort2(0);

                for (int k = 1; k < max_q; ++k) {
                    in_edge += in_edge_step;
                    decode_step_4<cb, Kr>(p0, p1, p2, p3, dec_a, dec_b);
                    dh_a = dec_a - w2;
                    dh_b = dec_b - w2;
                    half2 err_a = dh_a * dh_a;
                    half2 err_b = dh_b * dh_b;
                    if (pre_state >= 0 && int(in_edge) != pre_state) {
                        err_a = half2(H_INF);
                        err_b = half2(H_INF);
                    }
                    ushort2 kv = ushort2(ushort(k));
                    update_min_h2(err_a, kv, min_err_a, min_k_a);
                    update_min_h2(err_b, kv, min_err_b, min_k_b);
                }

                ((threadgroup half2*)temp_costs)[out_edge_idx >> 1] = min_err_a;
                ((threadgroup half2*)temp_costs)[(out_edge_idx >> 1) + 1u] = min_err_b;
                if (!skip_first_half) {
                    store_packed_edges_4<K>(temp_edges, ri, out_edge_idx, min_k_a, min_k_b);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        for (int i = 1; i < 256; ++i) {
            uint ri = uint(i + roll) & 255u;
            threadgroup half* t = temp_costs; temp_costs = temp_costs_inc; temp_costs_inc = t;
            half2 w2 = half2(sh_input_tile[ri]);
            bool write_edges = (!skip_first_half) || (i >= 128);

            for (uint out_edge_idx = 4u * tid; out_edge_idx < edges; out_edge_idx += 4u * NUM_THREADS) {
                uint in_edge = out_edge_idx >> K;
                uint p0, p1, p2, p3;
                half2 dec_a, dec_b;
                decode_init_4<cb>(out_edge_idx, p0, p1, p2, p3, dec_a, dec_b);

                half2 dh_a = dec_a - w2;
                half2 dh_b = dec_b - w2;
                half2 inc = half2(temp_costs_inc[in_edge]);
                half2 min_err_a = fma(dh_a, dh_a, inc);
                half2 min_err_b = fma(dh_b, dh_b, inc);
                ushort2 min_k_a = ushort2(0);
                ushort2 min_k_b = ushort2(0);

                for (int k = 1; k < max_q; ++k) {
                    in_edge += in_edge_step;
                    decode_step_4<cb, Kr>(p0, p1, p2, p3, dec_a, dec_b);
                    dh_a = dec_a - w2;
                    dh_b = dec_b - w2;
                    inc = half2(temp_costs_inc[in_edge]);
                    half2 err_a = fma(dh_a, dh_a, inc);
                    half2 err_b = fma(dh_b, dh_b, inc);
                    ushort2 kv = ushort2(ushort(k));
                    update_min_h2(err_a, kv, min_err_a, min_k_a);
                    update_min_h2(err_b, kv, min_err_b, min_k_b);
                }

                ((threadgroup half2*)temp_costs)[out_edge_idx >> 1] = min_err_a;
                ((threadgroup half2*)temp_costs)[(out_edge_idx >> 1) + 1u] = min_err_b;
                if (write_edges) {
                    store_packed_edges_4<K>(temp_edges, ri, out_edge_idx, min_k_a, min_k_b);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        int start_edge = sh_end_state[0];
        if (pass == 0) {
            half local_min = H_INF;
            int local_idx = -1;
            for (uint e = tid; e < edges; e += NUM_THREADS) {
                half v = temp_costs[e];
                if (v < local_min) { local_min = v; local_idx = int(e); }
            }
            for (ushort offset = 16; offset > 0; offset >>= 1) {
                half other_min = simd_shuffle_down(local_min, offset);
                int other_idx = simd_shuffle_down(local_idx, offset);
                if (other_min < local_min) { local_min = other_min; local_idx = other_idx; }
            }
            if (lane_id == 0) {
                sh_min[simd_id] = local_min;
                sh_idx[simd_id] = local_idx;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (simd_id == 0) {
                half s_min = (lane_id < NUM_SIMDS) ? sh_min[lane_id] : H_INF;
                int s_idx = (lane_id < NUM_SIMDS) ? sh_idx[lane_id] : -1;
                for (ushort offset = 16; offset > 0; offset >>= 1) {
                    half o_min = simd_shuffle_down(s_min, offset);
                    int o_idx = simd_shuffle_down(s_idx, offset);
                    if (o_min < s_min) { s_min = o_min; s_idx = o_idx; }
                }
                if (lane_id == 0) sh_end_state[0] = (s_idx < 0) ? 0 : s_idx;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            start_edge = sh_end_state[0];
        }

        if (tid == 0) {
            uint edge = uint(start_edge);
            for (int i = 255; i >= 0; --i) {
                uint ri = uint(i + roll) & 255u;
                device const uchar* row_ptr = temp_edges + size_t(edges_bytes) * ri;
                uint k;
                if constexpr (K <= 4) {
                    k = (uint(row_ptr[edge >> 1]) >> ((edge & 1u) * 4u)) & 15u;
                } else {
                    k = uint(row_ptr[edge]);
                }
                uint prev_edge = (k << (16 - 2 * K)) | (edge >> K);
                uint encoded = (k << Kr) | edge;
                edge = prev_edge;
                if (pass == 1) {
                    sh_encoded[ri] = ushort(encoded);
                } else if (ri == 0) {
                    break;
                }
            }
            sh_end_state[0] = int(edge);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (pass == 1) {
            for (uint t = tid; t < 256; t += NUM_THREADS) {
                ushort enc = sh_encoded[t];
                output_indices[t] = enc;
                output_tile[t] = float(decode_3inst<cb>(uint(enc)));
            }
        }
    }
}

#define DEFINE_DEV_KERNEL(K, CB, NT) \
kernel void quantize_tiles_k##K##_cb##CB( \
    device const float* input_tiles [[buffer(0)]], \
    device float* output_tiles [[buffer(1)]], \
    device ushort* output_indices [[buffer(2)]], \
    device half* temp_costs [[buffer(3)]], \
    device uchar* temp_edges [[buffer(4)]], \
    uint tile_idx [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]], \
    uint lane_id [[thread_index_in_simdgroup]], \
    uint simd_id [[simdgroup_index_in_threadgroup]] \
) { \
    threadgroup half sh_input_tile[256]; \
    threadgroup ushort sh_encoded[256]; \
    threadgroup half sh_min[32]; \
    threadgroup int sh_idx[32]; \
    threadgroup int sh_end_state[1]; \
    quantize_tiles_dev_impl<K, CB, NT>( \
        input_tiles, output_tiles, output_indices, temp_costs, temp_edges, \
        sh_input_tile, sh_encoded, sh_min, sh_idx, sh_end_state, \
        tile_idx, tid, lane_id, simd_id); \
}

#define DEFINE_TG_KERNEL(K, CB, NT) \
kernel void quantize_tiles_k##K##_cb##CB( \
    device const float* input_tiles [[buffer(0)]], \
    device float* output_tiles [[buffer(1)]], \
    device ushort* output_indices [[buffer(2)]], \
    device half* temp_costs [[buffer(3)]], \
    device uchar* temp_edges [[buffer(4)]], \
    uint tile_idx [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]], \
    uint lane_id [[thread_index_in_simdgroup]], \
    uint simd_id [[simdgroup_index_in_threadgroup]] \
) { \
    (void)temp_costs; \
    threadgroup half sh_input_tile[256]; \
    threadgroup ushort sh_encoded[256]; \
    threadgroup half sh_min[32]; \
    threadgroup int sh_idx[32]; \
    threadgroup int sh_end_state[1]; \
    threadgroup half tg_costs_buf[2 * (65536 >> K)]; \
    quantize_tiles_tg_impl<K, CB, NT>( \
        input_tiles, output_tiles, output_indices, temp_edges, \
        sh_input_tile, sh_encoded, sh_min, sh_idx, sh_end_state, tg_costs_buf, \
        tile_idx, tid, lane_id, simd_id); \
}

// cb=1 (mcg)
DEFINE_DEV_KERNEL(1, 1, 512)
DEFINE_DEV_KERNEL(2, 1, 512)
DEFINE_DEV_KERNEL(3, 1, 512)
DEFINE_TG_KERNEL(4, 1, 512)
DEFINE_TG_KERNEL(5, 1, 256)
DEFINE_TG_KERNEL(6, 1, 256)
DEFINE_TG_KERNEL(7, 1, 128)
DEFINE_TG_KERNEL(8, 1, 64)

// cb=2 (mul1)
DEFINE_DEV_KERNEL(1, 2, 512)
DEFINE_DEV_KERNEL(2, 2, 512)
DEFINE_DEV_KERNEL(3, 2, 512)
DEFINE_TG_KERNEL(4, 2, 512)
DEFINE_TG_KERNEL(5, 2, 256)
DEFINE_TG_KERNEL(6, 2, 256)
DEFINE_TG_KERNEL(7, 2, 128)
DEFINE_TG_KERNEL(8, 2, 64)
