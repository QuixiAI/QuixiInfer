// CatTrellis (`mul1`, `u8_msb`, 1.5 / 2.0 / 2.5 / 3.0 bpw) CUDA kernels:
// - Outer input rotation: x_rot = H_{B_outer}(x * s_seed0)
// - Fused clamped SwiGLU + outer H_256 rotation for MoE hidden activations
// - Resident / staged MoE gate/up and down GEMV (1-token decode, T-token windows, and chunk _sel)
// - Tile dequantization to FP16 for tensor-core prefill GEMM
#include "qx_common.cuh"
#include "qx_math.cuh"

#define F(i) reinterpret_cast<float*>(info[i])
#define CF(i) reinterpret_cast<const float*>(info[i])
#define U(i) ((u32)info[i])
#define QX_SLOT_MASK 0x0000ffffffffffffull

// Exact `mul1` codebook decode: two 16-bit states -> two floats via one unsigned __dp4a + PTX fma.rn.f16x2.
QX_DEV float2 trellis_mul1_f2(u32 s0, u32 s1) {
    const u32 a = __dp4a(s0 * 0x83DCD12Du, 0x01010101u, 0x6400u);
    const u32 b = __dp4a(s1 * 0x83DCD12Du, 0x01010101u, 0x6400u);
    const u32 h = (a & 0xffffu) | (b << 16);
    u32 r;
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(h), "r"(0x1eee1eeeu), "r"(0xc931c931u));
    return make_float2(f16_to_f32((u16)(r & 0xffffu)), f16_to_f32((u16)(r >> 16)));
}

// Read 16-bit big-endian tail-biting window ending at bit `end_bit` from `tile` (`TB` bytes in shared memory).
template <int TB>
QX_DEV u32 read_state_msb(const u8* tile, int end_bit) {
    constexpr int NBITS = TB * 8;
    int start = end_bit - 16;
    if (start < 0) start += NBITS;
    const int b0 = start >> 3;
    const int sh = start & 7;
    const int b1 = (b0 + 1 < TB) ? (b0 + 1) : 0;
    const int b2 = (b1 + 1 < TB) ? (b1 + 1) : 0;
    const u32 w = ((u32)tile[b0] << 16) | ((u32)tile[b1] << 8) | (u32)tile[b2];
    return (w >> (8 - sh)) & 0xffffu;
}

// Step `p` in 0..255 -> cumulative end bit S(p) for tile bytes TB in {48, 64, 80, 96}.
template <int TB>
QX_DEV int end_bit_of(int p) {
    if constexpr (TB == 64) {
        return (p + 1) * 2;
    } else if constexpr (TB == 96) {
        return (p + 1) * 3;
    } else if constexpr (TB == 48) {
        // KA = 1, MASK = 0xAAAA (odd j adds 2, even j adds 1): S(p) = (p + 1) + ((p + 1) >> 1)
        return (p + 1) + ((p + 1) >> 1);
    } else {
        // TB == 80: KA = 2, MASK = 0xAAAA (odd j adds 3, even j adds 2): S(p) = 2*(p + 1) + ((p + 1) >> 1)
        return 2 * (p + 1) + ((p + 1) >> 1);
    }
}

// In-block normalized Sylvester WHT over 128 floats in shared memory (`blockDim.x == 128`).
QX_DEV void wht128_smem(float* s, u32 tid) {
    __syncthreads();
#pragma unroll
    for (u32 h = 1; h < 128; h <<= 1) {
        const u32 partner = tid ^ h;
        const float a = s[tid];
        const float b = s[partner];
        __syncthreads();
        s[tid] = (tid < partner) ? (a + b) : (b - a);
        __syncthreads();
    }
    s[tid] *= 0.08838834764831845f; // 1 / sqrt(128)
    __syncthreads();
}

// In-block normalized Sylvester WHT over 256 floats in shared memory (`blockDim.x == 256`).
QX_DEV void wht256_smem(float* s, u32 tid) {
    __syncthreads();
#pragma unroll
    for (u32 h = 1; h < 256; h <<= 1) {
        const u32 partner = tid ^ h;
        const float a = s[tid];
        const float b = s[partner];
        __syncthreads();
        s[tid] = (tid < partner) ? (a + b) : (b - a);
        __syncthreads();
    }
    s[tid] *= 0.0625f; // 1 / sqrt(256)
    __syncthreads();
}

/// Outer CatTrellis input rotation: out[t, :] = H_{B_outer}(x[t, :] * s_seed0).
/// Supports B_outer = 256 or 1024. Grid: (K / B_outer, T, 1), 256 threads per block.
/// info: [0] x (T x K f32), [1] s_seed0 (K f32), [2] out (T x K f32), [3] K, [4] B_outer.
extern "C" __global__ void qx_trellis_rot_in(const u64* info) {
    __shared__ float s[1024];
    const u32 blk = blockIdx.x, t = blockIdx.y, tid = threadIdx.x;
    const u32 K = U(3), B = U(4);
    const u32 base = blk * B;
    const float* x = CF(0) + (u64)t * K + base;
    const float* sgn = CF(1) + base;
    float* out = F(2) + (u64)t * K + base;

    if (B == 256) {
        s[tid] = x[tid] * sgn[tid];
        wht256_smem(s, tid);
        out[tid] = s[tid];
        return;
    }
    // B == 1024: 4 elements per thread
#pragma unroll
    for (u32 k = 0; k < 4; ++k) {
        const u32 i = k * 256 + tid;
        s[i] = x[i] * sgn[i];
    }
    __syncthreads();
#pragma unroll
    for (u32 h = 1; h < 1024; h <<= 1) {
        float v[4];
#pragma unroll
        for (u32 k = 0; k < 4; ++k) {
            const u32 i = k * 256 + tid;
            const u32 p = i ^ h;
            const float a = s[i], b = s[p];
            v[k] = (i < p) ? (a + b) : (b - a);
        }
        __syncthreads();
#pragma unroll
        for (u32 k = 0; k < 4; ++k) s[k * 256 + tid] = v[k];
        __syncthreads();
    }
    const float scale = 0.03125f; // 1 / sqrt(1024)
#pragma unroll
    for (u32 k = 0; k < 4; ++k) {
        const u32 i = k * 256 + tid;
        out[i] = s[i] * scale;
    }
}

/// Fused clamped SwiGLU + outer H_256 rotation for MoE hidden activations (ff must be a multiple of 256).
/// Grid: (ff / 256, k * t, 1), 256 threads per block.
/// info: [0] slots (or slot word if SEL), [1] gu (k*t x 2*ff f32), [2] clamp bits, [3] s_seed0 (ff f32),
///       [4] h_rot out (k*t x ff f32), [5] ff, [6] sel (0 for non-SEL).
template <bool SEL>
QX_DEV void swiglu_rot_t(const u64* info) {
    __shared__ float s[256];
    const u32 kk = SEL ? reinterpret_cast<const u32*>(info[6])[blockIdx.y] : blockIdx.y;
    const u64 slot = SEL ? (*reinterpret_cast<const volatile u64*>(info[0]) & QX_SLOT_MASK)
                         : reinterpret_cast<const u64*>(info[0])[kk];
    if (slot == 0) return;
    const u32 ff = U(5), base = blockIdx.x * 256, tid = threadIdx.x;
    const u32 i = base + tid;
    const float* gu = CF(1) + (u64)kk * 2 * ff;
    const float c = __uint_as_float((u32)info[2]);
    const float g = gu[i], u = gu[ff + i];
    const float h = c > 0.f ? qx_silu_mul(fminf(g, c), fminf(fmaxf(u, -c), c)) : qx_silu_mul(g, u);
    s[tid] = h * CF(3)[i];
    wht256_smem(s, tid);
    F(4)[(u64)kk * ff + i] = s[tid];
}

extern "C" __global__ void qx_trellis_swiglu_rot(const u64* info) { swiglu_rot_t<false>(info); }
extern "C" __global__ void qx_trellis_swiglu_rot_sel(const u64* info) { swiglu_rot_t<true>(info); }

/// Core CatTrellis GEMV for one 128-output-column block (`blk128`) of one expert matrix `[K/16, N/16, TB]`.
/// 128 threads (4 warps); each warp handles 2 of the 8 output tiles in the 128-column block.
template <int TB>
QX_DEV void trellis_gemv_blk128(
    const u8* mat,
    const u16* su,
    const u16* sv_blk,
    const float* x_rot,
    float* y_blk,
    u32 K,
    u32 N,
    u32 blk128)
{
    __shared__ float xs[128];
    __shared__ float ys[128];
    __shared__ u8 tbuf[4][96]; // one tile per warp (max 96 B)

    const u32 tid = threadIdx.x;
    const u32 warp = tid >> 5;
    const u32 lane = tid & 31;
    const u32 nt = N >> 4;
    const u32 tn0 = blk128 << 3;
    const int p0 = (int)(lane << 3);

    float acc0_lo = 0.f, acc0_hi = 0.f;
    float acc1_lo = 0.f, acc1_hi = 0.f;

    for (u32 c0 = 0; c0 < K; c0 += 128) {
        // Load & inner-rotate 128-element chunk of x_rot * su
        xs[tid] = x_rot[c0 + tid] * f16_to_f32(su[c0 + tid]);
        wht128_smem(xs, tid);

        const u32 tk0 = c0 >> 4;
#pragma unroll
        for (u32 dtk = 0; dtk < 8; ++dtk) {
            const u32 tk = tk0 + dtk;
            const float* xr = xs + (dtk << 4);
            const u32 r_base = (lane & 3) * 2;
            const float xr0 = xr[r_base];
            const float xr1 = xr[r_base + 1];
            const float xr2 = xr[r_base + 8];
            const float xr3 = xr[r_base + 9];

#pragma unroll
            for (u32 d = 0; d < 2; ++d) {
                const u32 dt = warp * 2 + d;
                const u8* gptr = mat + ((u64)(tk * nt + tn0 + dt)) * TB;
                u8* tb = tbuf[warp];
                // Coalesced load of TB bytes by 32 lanes
                for (u32 b = lane; b < TB; b += 32) tb[b] = gptr[b];
                __syncwarp();

                u32 st[8];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    st[j] = read_state_msb<TB>(tb, end_bit_of<TB>(p0 + j));
                }
                const float2 w01 = trellis_mul1_f2(st[0], st[1]);
                const float2 w23 = trellis_mul1_f2(st[2], st[3]);
                const float2 w45 = trellis_mul1_f2(st[4], st[5]);
                const float2 w67 = trellis_mul1_f2(st[6], st[7]);

                const float slo = xr0 * w01.x + xr1 * w01.y + xr2 * w23.x + xr3 * w23.y;
                const float shi = xr0 * w45.x + xr1 * w45.y + xr2 * w67.x + xr3 * w67.y;
                if (d == 0) {
                    acc0_lo += slo;
                    acc0_hi += shi;
                } else {
                    acc1_lo += slo;
                    acc1_hi += shi;
                }
            }
        }
        __syncthreads();
    }

    // Reduce across the 4 lanes (lane & 3 = 0..3) sharing each output column
    acc0_lo += __shfl_xor_sync(0xffffffffu, acc0_lo, 1);
    acc0_lo += __shfl_xor_sync(0xffffffffu, acc0_lo, 2);
    acc0_hi += __shfl_xor_sync(0xffffffffu, acc0_hi, 1);
    acc0_hi += __shfl_xor_sync(0xffffffffu, acc0_hi, 2);
    acc1_lo += __shfl_xor_sync(0xffffffffu, acc1_lo, 1);
    acc1_lo += __shfl_xor_sync(0xffffffffu, acc1_lo, 2);
    acc1_hi += __shfl_xor_sync(0xffffffffu, acc1_hi, 1);
    acc1_hi += __shfl_xor_sync(0xffffffffu, acc1_hi, 2);

    if ((lane & 3) == 0) {
        const u32 col = lane >> 2;
        const u32 base0 = (warp * 2) * 16;
        const u32 base1 = (warp * 2 + 1) * 16;
        ys[base0 + col] = acc0_lo;
        ys[base0 + col + 8] = acc0_hi;
        ys[base1 + col] = acc1_lo;
        ys[base1 + col + 8] = acc1_hi;
    }

    wht128_smem(ys, tid);
    y_blk[tid] = ys[tid] * f16_to_f32(sv_blk[tid]);
}

/// MoE gate + up CatTrellis GEMV.
/// Grid: (2 * (ff / 128), k * t, 1), 128 threads per block.
/// Record layout at `slot`: [gate (gate_bytes) | up (gate_bytes) | down (down_bytes) | tail].
/// `tail` = [gu_su (E f16) | gu_sv (2*ff f16) | down_su (ff f16) | down_sv (E f16)].
/// info: [0] slots (or slot word if SEL), [1] x_rot (T x E f32), [2] k (0 -> tok 0), [3] gu out (k*t x 2*ff f32),
///       [4] ff, [5] E, [6] gate_bytes, [7] tail_off (= 2*gate_bytes + down_bytes), [8] sel (0 for non-SEL).
template <int TB, bool SEL>
QX_DEV void moe_gateup_trellis_t(const u64* info) {
    const u32 kk = SEL ? reinterpret_cast<const u32*>(info[8])[blockIdx.y] : blockIdx.y;
    const u64 slot = SEL ? (*reinterpret_cast<const volatile u64*>(info[0]) & QX_SLOT_MASK)
                         : reinterpret_cast<const u64*>(info[0])[kk];
    if (slot == 0) return;

    const u32 ff = U(4), E = U(5);
    const u32 blks_half = ff >> 7;
    const bool is_up = blockIdx.x >= blks_half;
    const u32 blk128 = is_up ? (blockIdx.x - blks_half) : blockIdx.x;
    const u32 tok = U(2) ? (kk / U(2)) : 0;

    const u8* base = reinterpret_cast<const u8*>(slot);
    const u8* mat = base + (is_up ? info[6] : 0ull);
    const u16* tail = reinterpret_cast<const u16*>(base + info[7]);
    const u16* su = tail;
    const u16* sv_blk = tail + E + (is_up ? ff : 0) + (blk128 << 7);

    const float* x_rot = CF(1) + (u64)tok * E;
    float* y_blk = F(3) + (u64)kk * (2 * ff) + (is_up ? ff : 0) + (blk128 << 7);

    trellis_gemv_blk128<TB>(mat, su, sv_blk, x_rot, y_blk, E, ff, blk128);
}

/// MoE down CatTrellis GEMV.
/// Grid: (E / 128, k * t, 1), 128 threads per block.
/// info: [0] slots (or slot word if SEL), [1] h_rot (k*t x ff f32), [2] out (k*t x E f32),
///       [3] ff, [4] E, [5] down_off (= 2*gate_bytes), [6] tail_off (= 2*gate_bytes + down_bytes), [7] sel.
template <int TB, bool SEL>
QX_DEV void moe_down_trellis_t(const u64* info) {
    const u32 kk = SEL ? reinterpret_cast<const u32*>(info[7])[blockIdx.y] : blockIdx.y;
    const u64 slot = SEL ? (*reinterpret_cast<const volatile u64*>(info[0]) & QX_SLOT_MASK)
                         : reinterpret_cast<const u64*>(info[0])[kk];
    if (slot == 0) return;

    const u32 ff = U(3), E = U(4);
    const u32 blk128 = blockIdx.x;

    const u8* base = reinterpret_cast<const u8*>(slot);
    const u8* mat = base + info[5];
    const u16* tail = reinterpret_cast<const u16*>(base + info[6]);
    const u16* su = tail + E + 2 * ff;
    const u16* sv_blk = tail + E + 3 * ff + (blk128 << 7);

    const float* h_rot = CF(1) + (u64)kk * ff;
    float* y_blk = F(2) + (u64)kk * E + (blk128 << 7);

    trellis_gemv_blk128<TB>(mat, su, sv_blk, h_rot, y_blk, ff, E, blk128);
}

extern "C" __global__ void qx_moe_gateup_trellis_15(const u64* info) { moe_gateup_trellis_t<48, false>(info); }
extern "C" __global__ void qx_moe_gateup_trellis_2(const u64* info) { moe_gateup_trellis_t<64, false>(info); }
extern "C" __global__ void qx_moe_gateup_trellis_25(const u64* info) { moe_gateup_trellis_t<80, false>(info); }
extern "C" __global__ void qx_moe_gateup_trellis_3(const u64* info) { moe_gateup_trellis_t<96, false>(info); }

extern "C" __global__ void qx_moe_gateup_trellis_15_sel(const u64* info) { moe_gateup_trellis_t<48, true>(info); }
extern "C" __global__ void qx_moe_gateup_trellis_2_sel(const u64* info) { moe_gateup_trellis_t<64, true>(info); }
extern "C" __global__ void qx_moe_gateup_trellis_25_sel(const u64* info) { moe_gateup_trellis_t<80, true>(info); }
extern "C" __global__ void qx_moe_gateup_trellis_3_sel(const u64* info) { moe_gateup_trellis_t<96, true>(info); }

extern "C" __global__ void qx_moe_down_trellis_15(const u64* info) { moe_down_trellis_t<48, false>(info); }
extern "C" __global__ void qx_moe_down_trellis_2(const u64* info) { moe_down_trellis_t<64, false>(info); }
extern "C" __global__ void qx_moe_down_trellis_25(const u64* info) { moe_down_trellis_t<80, false>(info); }
extern "C" __global__ void qx_moe_down_trellis_3(const u64* info) { moe_down_trellis_t<96, false>(info); }

extern "C" __global__ void qx_moe_down_trellis_15_sel(const u64* info) { moe_down_trellis_t<48, true>(info); }
extern "C" __global__ void qx_moe_down_trellis_2_sel(const u64* info) { moe_down_trellis_t<64, true>(info); }
extern "C" __global__ void qx_moe_down_trellis_25_sel(const u64* info) { moe_down_trellis_t<80, true>(info); }
extern "C" __global__ void qx_moe_down_trellis_3_sel(const u64* info) { moe_down_trellis_t<96, true>(info); }
