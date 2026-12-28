//! AVX-512 VBMI + FMA CatTrellis (`mul1`, `u8_msb`, 1.5 / 2.0 / 2.5 / 3.0 bpw) expert matvec kernels.
//!
//! Computes `y[blk128*128 .. blk128*128 + 128] = H_128(x2 @ M[:, blk128*128..]) * sv[blk128*128..]`
//! for a `[K/16, N/16]` CatTrellis matrix `trellis` and already-inner-rotated input `x2 = H_128(x_rot * su)`.

use half::f16;
use qx_quant::trellis::{wht_inplace, TrellisRate, MUL1_CONST, MUL1_KBIAS_BITS, MUL1_KINV_BITS};
use std::sync::OnceLock;

/// Precomputed AVX-512 VBMI byte-gather (`vpermt2b`) and bit-extract (`vpmultishiftqb`) tables
/// for the 4 expert trellis rates: 0 = 1.5b (48 B), 1 = 2.0b (64 B), 2 = 2.5b (80 B), 3 = 3.0b (96 B).
///
/// For each step `c` in `0..8` (32 weights = 4 trellis groups of 8, covering 2 tile rows x 16 cols?):
/// Wait: we map directly to the 256 steps `p = 0..256` grouped in 8 chunks of 32 steps (`c = 0..8`,
/// `p = 32*c .. 32*c + 32`).
/// Each 64-byte ZMM holds 8 qwords; qword `m` (`0..8`) extracts 4 consecutive 16-bit states
/// `p = 32*c + 4*m + {0, 1, 2, 3}` (so 32 states per `c`, 8 `c` steps = all 256 weights of a tile!).
///
/// Notice for `p = 32*c + 4*m + k` (k = 0..4):
/// - `col = (p / 32) + 8 * ((p / 4) & 1)` = `c + 8 * (m & 1)` (CONSTANT across all 4 weights in qword `m`!!)
/// - `row = ((p / 8) % 4) * 2 + (p & 1) + 8 * ((p / 2) & 1)`:
///   let `r0 = ((m / 2) * 2)` (`0, 2, 4, 6`):
///   - `k = 0`: `row = r0`
///   - `k = 1`: `row = r0 + 1`
///   - `k = 2`: `row = r0 + 8`
///   - `k = 3`: `row = r0 + 9`
/// Look how clean that is:
/// - Even `m` (`0, 2, 4, 6`) all hit column `c` (`0..7`), rows `{0,1,8,9}`, `{2,3,10,11}`, `{4,5,12,13}`, `{6,7,14,15}` — ALL 16 ROWS OF COLUMN `c`!
/// - Odd `m` (`1, 3, 5, 7`) all hit column `c + 8` (`8..15`), ALL 16 ROWS OF COLUMN `c + 8`!
/// So ONE ZMM `c` computes the ENTIRE dot product for columns `c` and `c + 8` across ALL 16 rows of the tile!
struct VbmiTables {
    /// `[rate_idx][c][64]`: byte indices into the `tb`-byte tile (0..tb) for `vpermt2b`.
    pidx: [[[u8; 64]; 8]; 4],
    /// `[rate_idx][c][64]`: bit offsets for `vpmultishiftqb` to extract the 4x 16-bit states per qword.
    msh: [[[u8; 64]; 8]; 4],
}

const RATES: [TrellisRate; 4] = [
    TrellisRate::B1_5,
    TrellisRate::B2,
    TrellisRate::B2_5,
    TrellisRate::B3,
];

#[inline]
pub fn rate_idx(rate: TrellisRate) -> usize {
    match rate {
        TrellisRate::B1_5 => 0,
        TrellisRate::B2 => 1,
        TrellisRate::B2_5 => 2,
        TrellisRate::B3 => 3,
        _ => panic!("unsupported expert trellis rate {rate:?}"),
    }
}

fn vbmi_tables() -> &'static VbmiTables {
    static TBL: OnceLock<VbmiTables> = OnceLock::new();
    TBL.get_or_init(|| {
        let mut pidx = [[[0u8; 64]; 8]; 4];
        let mut msh = [[[0u8; 64]; 8]; 4];
        for (ri, &rate) in RATES.iter().enumerate() {
            let tb = rate.tile_bytes() as i32;
            let nbits = tb * 8;
            let (ka, mask) = rate.ka_mask();
            // Prefix sums S(p) for p = 0..256
            let mut s_arr = [0i32; 256];
            let mut acc = 0i32;
            for p in 0..256 {
                acc += ka as i32 + (((mask >> (p & 15)) & 1) as i32);
                s_arr[p] = acc;
            }
            for c in 0..8 {
                for m in 0..8 {
                    let p0 = 32 * c + 4 * m;
                    // Span of bits needed for p0..p0+4: [S(p0) - 16, S(p0 + 3))
                    let lo = s_arr[p0] - 16;
                    let qs = lo.div_euclid(8);
                    // Put stream bytes qs .. qs+7 into qword m in big-endian byte order
                    // (byte qs at MSB = lane byte 7, byte qs+7 at LSB = lane byte 0)
                    for i in 0..8 {
                        let stream_byte = (qs + 7 - i).rem_euclid(tb);
                        pidx[ri][c][8 * m + i as usize] = stream_byte as u8;
                    }
                    // In this 64-bit big-endian qword, bit `b` (relative to `8*qs`) sits at bit `63 - (b - 8*qs)`.
                    // A 16-bit window `[st_lo, st_lo + 16)` with `r = st_lo - 8*qs` sits at bits `[48 - r, 64 - r)`:
                    //   low byte  (bits 0..8  of u16) starts at bit `48 - r`
                    //   high byte (bits 8..16 of u16) starts at bit `56 - r`
                    for k in 0..4 {
                        let st_lo = s_arr[p0 + k] - 16;
                        let r = st_lo - 8 * qs;
                        assert!((0..=48).contains(&r), "vbmi span overflow ri={ri} c={c} m={m} k={k} r={r} nbits={nbits}");
                        msh[ri][c][8 * m + 2 * k] = (48 - r) as u8;
                        msh[ri][c][8 * m + 2 * k + 1] = (56 - r) as u8;
                    }
                }
            }
        }
        VbmiTables { pidx, msh }
    })
}

/// Prepare 16-element x2 slice for one `tk` tile row into the exact order matching qwords `m = 0..8`:
/// - `x_even` (16 f32s for `m = 0, 2, 4, 6`, column `c`): `[x0, x1, x8, x9, x2, x3, x10, x11, x4, x5, x12, x13, x6, x7, x14, x15]`
/// Notice `m = 0, 2, 4, 6` and `m = 1, 3, 5, 7` both use the EXACT SAME 16-element row permutation!
#[inline]
fn permute_x16(xr: &[f32]) -> [f32; 16] {
    [
        xr[0], xr[1], xr[8], xr[9],
        xr[2], xr[3], xr[10], xr[11],
        xr[4], xr[5], xr[12], xr[13],
        xr[6], xr[7], xr[14], xr[15],
    ]
}

/// Compute one 128-output-column block (`blk128` in `0..(N/128)`) for one `(trellis, sv)` matrix and
/// `xs2` (one or more already-inner-rotated inputs `H_128(x_rot * su)` of length `K`).
/// Writes `H_128(y) * sv` into `outs[t][0..128]`.
pub fn matvec_blk128(
    trellis: &[u8],
    sv_blk: &[u16],
    k: usize,
    n: usize,
    blk128: usize,
    rate: TrellisRate,
    xs2: &[&[f32]],
    outs: &mut [&mut [f32]],
) {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx512vbmi")
        && is_x86_feature_detected!("avx512bw")
        && is_x86_feature_detected!("avx512vl")
        && is_x86_feature_detected!("f16c")
    {
        unsafe {
            matvec_blk128_avx512(trellis, sv_blk, k, n, blk128, rate, xs2, outs);
            return;
        }
    }
    matvec_blk128_scalar(trellis, sv_blk, k, n, blk128, rate, xs2, outs);
}

fn matvec_blk128_scalar(
    trellis: &[u8],
    sv_blk: &[u16],
    k: usize,
    n: usize,
    blk128: usize,
    rate: TrellisRate,
    xs2: &[&[f32]],
    outs: &mut [&mut [f32]],
) {
    let tb = rate.tile_bytes();
    let kt = k / 16;
    let nt = n / 16;
    let tn0 = blk128 * 8;
    let ntok = xs2.len();
    for o in outs.iter_mut() {
        o[..128].fill(0.0);
    }
    let mut tile = [0.0f32; 256];
    for tk in 0..kt {
        for dt in 0..8 {
            let idx = tk * nt + tn0 + dt;
            qx_quant::trellis::decode_tile(&trellis[idx * tb..(idx + 1) * tb], rate, &mut tile);
            for t in 0..ntok {
                let xr = &xs2[t][tk * 16..tk * 16 + 16];
                let yc = &mut outs[t][dt * 16..dt * 16 + 16];
                for r in 0..16 {
                    let xv = xr[r];
                    let tr = &tile[r * 16..r * 16 + 16];
                    for c in 0..16 {
                        yc[c] += xv * tr[c];
                    }
                }
            }
        }
    }
    for t in 0..ntok {
        wht_inplace(&mut outs[t][..128], 128);
        for i in 0..128 {
            outs[t][i] *= f16::from_bits(sv_blk[i]).to_f32();
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,f16c,fma")]
unsafe fn matvec_blk128_avx512(
    trellis: &[u8],
    sv_blk: &[u16],
    k: usize,
    n: usize,
    blk128: usize,
    rate: TrellisRate,
    xs2: &[&[f32]],
    outs: &mut [&mut [f32]],
) {
    use std::arch::x86_64::*;

    let ri = rate_idx(rate);
    let tb = rate.tile_bytes();
    let tbl = vbmi_tables();
    let kt = k / 16;
    let nt = n / 16;
    let tn0 = blk128 * 8;
    let ntok = xs2.len();

    let mul_c = _mm512_set1_epi32(MUL1_CONST as i32);
    let mask_ff = _mm512_set1_epi32(0xff);
    let base_6400 = _mm512_set1_epi32(0x6400);
    // Exact FP16 FMA constants: k_inv = fp16(0x1eee), k_bias = fp16(0xc931)
    let k_inv = _mm512_set1_ps(f16::from_bits(MUL1_KINV_BITS).to_f32());
    let k_bias = _mm512_set1_ps(f16::from_bits(MUL1_KBIAS_BITS).to_f32());
    // Deinterleave 32 u16 states (qwords 0..8, 4 u16s per qword) into:
    //   even qwords (m = 0, 2, 4, 6) -> 16 u16s (column c, 16 rows)
    //   odd  qwords (m = 1, 3, 5, 7) -> 16 u16s (column c + 8, 16 rows)
    let even_idx = _mm256_setr_epi16(
        0, 1, 2, 3, 8, 9, 10, 11, 16, 17, 18, 19, 24, 25, 26, 27,
    );
    let odd_idx = _mm256_setr_epi16(
        4, 5, 6, 7, 12, 13, 14, 15, 20, 21, 22, 23, 28, 29, 30, 31,
    );
    let even_idx512 = _mm512_castsi256_si512(even_idx);
    let odd_idx512 = _mm512_castsi256_si512(odd_idx);

    for o in outs.iter_mut() {
        o[..128].fill(0.0);
    }

    // Helper: decode 16 u16 states (in low 256 bits) -> 16 f32 weights (matching mul1 FP16 FMA)
    #[inline(always)]
    unsafe fn decode16(
        st16: __m256i,
        mul_c: __m512i,
        mask_ff: __m512i,
        base_6400: __m512i,
        k_inv: __m512,
        k_bias: __m512,
    ) -> __m512 {
        let s32 = _mm512_cvtepu16_epi32(st16);
        let prod = _mm512_mullo_epi32(s32, mul_c);
        let b0 = _mm512_and_si512(prod, mask_ff);
        let b1 = _mm512_and_si512(_mm512_srli_epi32(prod, 8), mask_ff);
        let b2 = _mm512_and_si512(_mm512_srli_epi32(prod, 16), mask_ff);
        let b3 = _mm512_srli_epi32(prod, 24);
        let bsum = _mm512_add_epi32(_mm512_add_epi32(b0, b1), _mm512_add_epi32(b2, b3));
        let hbits32 = _mm512_add_epi32(bsum, base_6400);
        let hbits16 = _mm512_cvtepi32_epi16(hbits32);
        let hf = _mm512_cvtph_ps(hbits16);
        let w = _mm512_fmadd_ps(hf, k_inv, k_bias);
        // Round once to fp16 to match exact mul1 codebook
        _mm512_cvtph_ps(_mm512_cvtps_ph(w, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC))
    }

    let mut x_perm_buf = vec![[0.0f32; 16]; ntok];
    let hi_mask: u64 = if tb > 64 { (1u64 << (tb - 64)) - 1 } else { 0 };

    for tk in 0..kt {
        for t in 0..ntok {
            x_perm_buf[t] = permute_x16(&xs2[t][tk * 16..tk * 16 + 16]);
        }
        for dt in 0..8 {
            let idx = tk * nt + tn0 + dt;
            let ptr = trellis.as_ptr().add(idx * tb);
            let (lo, hi) = if tb == 48 {
                let m48: u64 = (1u64 << 48) - 1;
                (_mm512_maskz_loadu_epi8(m48, ptr as *const i8), _mm512_setzero_si512())
            } else if tb == 64 {
                (_mm512_loadu_si512(ptr as *const __m512i), _mm512_setzero_si512())
            } else {
                (
                    _mm512_loadu_si512(ptr as *const __m512i),
                    _mm512_maskz_loadu_epi8(hi_mask, ptr.add(64) as *const i8),
                )
            };

            for c in 0..8 {
                let p_idx = _mm512_loadu_si512(tbl.pidx[ri][c].as_ptr() as *const __m512i);
                let m_sh = _mm512_loadu_si512(tbl.msh[ri][c].as_ptr() as *const __m512i);
                let gathered = _mm512_permutex2var_epi8(lo, p_idx, hi);
                let states = _mm512_multishift_epi64_epi8(m_sh, gathered);

                let st_even = _mm512_castsi512_si256(_mm512_permutexvar_epi16(even_idx512, states));
                let st_odd = _mm512_castsi512_si256(_mm512_permutexvar_epi16(odd_idx512, states));

                let w_even = decode16(st_even, mul_c, mask_ff, base_6400, k_inv, k_bias);
                let w_odd = decode16(st_odd, mul_c, mask_ff, base_6400, k_inv, k_bias);

                for t in 0..ntok {
                    let xv = _mm512_loadu_ps(x_perm_buf[t].as_ptr());
                    let pe = _mm512_mul_ps(w_even, xv);
                    let po = _mm512_mul_ps(w_odd, xv);
                    outs[t][dt * 16 + c] += _mm512_reduce_add_ps(pe);
                    outs[t][dt * 16 + c + 8] += _mm512_reduce_add_ps(po);
                }
            }
        }
    }

    for t in 0..ntok {
        wht_inplace(&mut outs[t][..128], 128);
        for i in 0..128 {
            outs[t][i] *= f16::from_bits(sv_blk[i]).to_f32();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use qx_quant::trellis::{rotate_input, trellis_matvec_rotated};

    #[test]
    fn avx512_matches_scalar_all_expert_rates() {
        let (k, n) = (512, 256);
        let mut su = vec![0u16; k];
        let mut sv = vec![0u16; n];
        for i in 0..k {
            su[i] = f16::from_f32(if i % 3 == 0 { -0.029 } else { 0.031 }).to_bits();
        }
        for i in 0..n {
            sv[i] = f16::from_f32(if i % 5 == 0 { -1.04 } else { 0.97 }).to_bits();
        }
        let x: Vec<f32> = (0..k).map(|i| ((i as f32) * 0.037).cos()).collect();
        let mut x_rot = vec![0.0f32; k];
        rotate_input(&x, &mut x_rot);
        let mut x2 = vec![0.0f32; k];
        for i in 0..k {
            x2[i] = x_rot[i] * f16::from_bits(su[i]).to_f32();
        }
        wht_inplace(&mut x2, 128);

        for &rate in &RATES {
            let tb = rate.tile_bytes();
            let nt = (k / 16) * (n / 16);
            let tr: Vec<u8> = (0..nt * tb).map(|i| ((i.wrapping_mul(73) + 29) & 0xff) as u8).collect();

            let mut y_ref = vec![0.0f32; n];
            trellis_matvec_rotated(&x_rot, &tr, &su, &sv, k, n, rate, &mut y_ref);

            let mut y_got = vec![0.0f32; n];
            for b in 0..(n / 128) {
                let slice = &mut y_got[b * 128..(b + 1) * 128];
                matvec_blk128(&tr, &sv[b * 128..(b + 1) * 128], k, n, b, rate, &[&x2], &mut [slice]);
            }
            let max_err = y_ref.iter().zip(&y_got).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(max_err < 1e-5, "rate={rate:?} max_err={max_err}");
        }
    }
}
