//! CatTrellis (`mul1` codebook, `u8_msb` big-endian byte stream, double Hadamard) and FP8 E4M3 + UE8M0 decoders.
//!
//! Format (verified against `casperhansen/DeepSeek-V4.1-Flash-1017-CatTrellis` 2.25bpw):
//! - A weight matrix `W_orig` of shape `[N, K]` (PyTorch `[out, in]`) is represented as `[K, N]` in tile order
//!   `[K/16, N/16]`, where each 16x16 tile is `32 * bits` bytes (`48, 64, 80, 96, 160, 192` for
//!   `1.5, 2.0, 2.5, 3.0, 5.0, 6.0` bpw).
//! - Bitstream: pure big-endian byte stream (`u8_msb`: bit 0 = MSB of byte 0).
//! - Step `p` in `0..256` adds `d(p) = ka + ((mask >> (p & 15)) & 1)` bits (`mask = 0` for integer rates,
//!   `0xAAAA` for half-integer rates `1.5`, `2.5`). Its 16-bit state is the MSB-first tail-biting window
//!   `[S(p) - 16, S(p)) mod (8 * tile_bytes)` where `S(p) = sum_{j=0..=p} d(j)`.
//! - `mul1` codebook: `fp16(1024 + bytesum(state * 0x83DCD12D)) * fp16(0x1eee) + fp16(0xc931)`.
//! - In-tile element order (EXL3 MMA fragment order):
//!   `row = ((p / 8) % 4) * 2 + (p & 1) + 8 * ((p / 2) & 1)`
//!   `col = (p / 32) + 8 * ((p / 4) & 1)`.
//! - Forward pass `y = x @ W_orig^T`:
//!   1. `x1 = H_{B_outer}(x * s_seed0)` where `B_outer = gcd(K, 1024)` and `s_seed0` is `np.random.seed(0)`
//!      `randint(0, 2, K) * 2 - 1` (MT19937 seed 0).
//!   2. `x2 = H_128(x1 * su)`
//!   3. `y1 = x2 @ M`
//!   4. `y  = H_128(y1) * sv`

use half::f16;
use std::sync::OnceLock;

pub const MUL1_CONST: u32 = 0x83DCD12D;
pub const MUL1_KINV_BITS: u16 = 0x1eee;
pub const MUL1_KBIAS_BITS: u16 = 0xc931;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TrellisRate {
    B1_5,
    B2,
    B2_5,
    B3,
    B5,
    B6,
}

impl TrellisRate {
    pub fn from_tile_bytes(tb: usize) -> Option<Self> {
        Some(match tb {
            48 => Self::B1_5,
            64 => Self::B2,
            80 => Self::B2_5,
            96 => Self::B3,
            160 => Self::B5,
            192 => Self::B6,
            _ => return None,
        })
    }

    pub const fn tile_bytes(self) -> usize {
        match self {
            Self::B1_5 => 48,
            Self::B2 => 64,
            Self::B2_5 => 80,
            Self::B3 => 96,
            Self::B5 => 160,
            Self::B6 => 192,
        }
    }

    pub const fn ka_mask(self) -> (usize, u16) {
        match self {
            Self::B1_5 => (1, 0xAAAA),
            Self::B2 => (2, 0x0000),
            Self::B2_5 => (2, 0xAAAA),
            Self::B3 => (3, 0x0000),
            Self::B5 => (5, 0x0000),
            Self::B6 => (6, 0x0000),
        }
    }
}

/// Largest power of two dividing `k`, capped at 1024 (`gcd(k, 1024)`).
#[inline]
pub const fn outer_hadamard_block(k: usize) -> usize {
    let p2 = k & k.wrapping_neg();
    if p2 > 1024 { 1024 } else { p2 }
}

/// MT19937 matching NumPy's legacy `np.random.seed(0); np.random.randint(0, 2, n) * 2 - 1`.
pub fn seed0_signs(n: usize) -> Vec<f32> {
    const N: usize = 624;
    const M: usize = 397;
    const MATRIX_A: u32 = 0x9908_b0df;
    const UPPER_MASK: u32 = 0x8000_0000;
    const LOWER_MASK: u32 = 0x7fff_ffff;

    let mut mt = [0u32; N];
    mt[0] = 0; // seed = 0
    for i in 1..N {
        mt[i] = 1812433253u32
            .wrapping_mul(mt[i - 1] ^ (mt[i - 1] >> 30))
            .wrapping_add(i as u32);
    }
    let mut mti = N;
    let mut next_u32 = || -> u32 {
        if mti >= N {
            for kk in 0..(N - M) {
                let y = (mt[kk] & UPPER_MASK) | (mt[kk + 1] & LOWER_MASK);
                mt[kk] = mt[kk + M] ^ (y >> 1) ^ if (y & 1) != 0 { MATRIX_A } else { 0 };
            }
            for kk in (N - M)..(N - 1) {
                let y = (mt[kk] & UPPER_MASK) | (mt[kk + 1] & LOWER_MASK);
                mt[kk] = mt[kk + M - N] ^ (y >> 1) ^ if (y & 1) != 0 { MATRIX_A } else { 0 };
            }
            let y = (mt[N - 1] & UPPER_MASK) | (mt[0] & LOWER_MASK);
            mt[N - 1] = mt[M - 1] ^ (y >> 1) ^ if (y & 1) != 0 { MATRIX_A } else { 0 };
            mti = 0;
        }
        let mut y = mt[mti];
        mti += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c_5680;
        y ^= (y << 15) & 0xefc6_0000;
        y ^= y >> 18;
        y
    };

    // NumPy legacy `randint(0, 2)` uses `rk_random_uint64(off=0, rng=1)` -> `next_u32() & 1`
    // (specifically `rk_interval(1, state)` masks with `mask = 1`, drawing one u32 per value).
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let bit = next_u32() & 1;
        out.push(if bit != 0 { 1.0 } else { -1.0 });
    }
    out
}

/// Exact `mul1` codebook decode for one 16-bit trellis state (one FP16 FMA).
#[inline]
pub fn mul1_decode_f32(state: u16) -> f32 {
    let x = (state as u32).wrapping_mul(MUL1_CONST);
    let bsum = (x & 0xff) + ((x >> 8) & 0xff) + ((x >> 16) & 0xff) + (x >> 24);
    let h = f16::from_bits((0x6400u32 + bsum) as u16); // exact fp16(1024 + bsum)
    let k_inv = f16::from_bits(MUL1_KINV_BITS);
    let k_bias = f16::from_bits(MUL1_KBIAS_BITS);
    f16::from_f32(h.to_f32().mul_add(k_inv.to_f32(), k_bias.to_f32())).to_f32()
}

pub fn mul1_table() -> &'static [f32; 65536] {
    static LUT: OnceLock<Box<[f32; 65536]>> = OnceLock::new();
    LUT.get_or_init(|| {
        let mut v = vec![0.0f32; 65536];
        for s in 0..65536 {
            v[s] = mul1_decode_f32(s as u16);
        }
        v.into_boxed_slice().try_into().unwrap()
    })
}

/// Normalized in-place Sylvester Walsh-Hadamard Transform in contiguous blocks of `block` (power of 2).
pub fn wht_inplace(x: &mut [f32], block: usize) {
    debug_assert!(block.is_power_of_two() && x.len() % block == 0);
    if block <= 1 {
        return;
    }
    let scale = 1.0 / (block as f32).sqrt();
    for chunk in x.chunks_exact_mut(block) {
        let mut h = 1;
        while h < block {
            let step = h * 2;
            for base in (0..block).step_by(step) {
                for j in 0..h {
                    let a = chunk[base + j];
                    let b = chunk[base + j + h];
                    chunk[base + j] = a + b;
                    chunk[base + j + h] = a - b;
                }
            }
            h = step;
        }
        for v in chunk.iter_mut() {
            *v *= scale;
        }
    }
}

/// Extract the 16-bit big-endian tail-biting window ending at bit `end_bit` from `src` (`tb` bytes).
#[inline]
fn read_state_msb(src: &[u8], tb: usize, end_bit: usize) -> u16 {
    let nbits = tb * 8;
    let start = (end_bit + nbits - 16) % nbits;
    let b0 = start / 8;
    let shift = start % 8;
    let byte0 = src[b0] as u32;
    let byte1 = src[(b0 + 1) % tb] as u32;
    let byte2 = src[(b0 + 2) % tb] as u32;
    let w = (byte0 << 16) | (byte1 << 8) | byte2;
    ((w >> (8 - shift)) & 0xffff) as u16
}

/// Decode one 16x16 CatTrellis tile into row-major `[k_local * 16 + n_local]` (256 floats).
pub fn decode_tile(src: &[u8], rate: TrellisRate, out: &mut [f32; 256]) {
    let tb = rate.tile_bytes();
    debug_assert_eq!(src.len(), tb);
    let (ka, mask) = rate.ka_mask();
    let lut = mul1_table();
    let mut s = 0usize;
    for p in 0..256usize {
        s += ka + (((mask >> (p & 15)) & 1) as usize);
        let st = read_state_msb(src, tb, s);
        let r = ((p / 8) % 4) * 2 + (p & 1) + 8 * ((p / 2) & 1);
        let c = (p / 32) + 8 * ((p / 4) & 1);
        out[r * 16 + c] = lut[st as usize];
    }
}

/// Full dense reconstruction of a CatTrellis weight matrix into `[N, K]` row-major (`W_orig[out * K + in]`).
/// `trellis` has shape `[K/16 * N/16, tile_bytes]`, `su` is `[K]` FP16 bits, `sv` is `[N]` FP16 bits.
pub fn dequant_trellis_matrix(
    trellis: &[u8],
    su: &[u16],
    sv: &[u16],
    k: usize,
    n: usize,
    rate: TrellisRate,
) -> Vec<f32> {
    assert!(k % 128 == 0 && n % 128 == 0);
    let tb = rate.tile_bytes();
    let kt = k / 16;
    let nt = n / 16;
    assert_eq!(trellis.len(), kt * nt * tb);
    assert_eq!(su.len(), k);
    assert_eq!(sv.len(), n);

    // 1. Decode tiles into M [K, N]
    let mut m = vec![0.0f32; k * n];
    let mut tile = [0.0f32; 256];
    for tk in 0..kt {
        for tn in 0..nt {
            let idx = tk * nt + tn;
            decode_tile(&trellis[idx * tb..(idx + 1) * tb], rate, &mut tile);
            for r in 0..16 {
                let dst = &mut m[(tk * 16 + r) * n + tn * 16..(tk * 16 + r) * n + tn * 16 + 16];
                dst.copy_from_slice(&tile[r * 16..r * 16 + 16]);
            }
        }
    }

    // 2. Right H_128 and * sv on each row of M [K, N]
    let sv_f: Vec<f32> = sv.iter().map(|&b| f16::from_bits(b).to_f32()).collect();
    for row in m.chunks_exact_mut(n) {
        wht_inplace(row, 128);
        for (v, &s) in row.iter_mut().zip(&sv_f) {
            *v *= s;
        }
    }

    // 3. Transpose to [N, K] so left transforms (H_128, * su, H_{B_outer}, * s_seed0) are contiguous!
    let mut w = vec![0.0f32; n * k];
    for r in 0..k {
        for c in 0..n {
            w[c * k + r] = m[r * n + c];
        }
    }

    let su_f: Vec<f32> = su.iter().map(|&b| f16::from_bits(b).to_f32()).collect();
    let b_outer = outer_hadamard_block(k);
    let s0 = seed0_signs(k);
    for row in w.chunks_exact_mut(k) {
        wht_inplace(row, 128);
        for (v, &s) in row.iter_mut().zip(&su_f) {
            *v *= s;
        }
        wht_inplace(row, b_outer);
        for (v, &s) in row.iter_mut().zip(&s0) {
            *v *= s;
        }
    }
    w
}

/// Exact f32 matvec `y[0..n] = x[0..k] @ W_orig^T` for a CatTrellis matrix without materializing `[N, K]`.
/// `x_rot` is `H_{B_outer}(x * s_seed0)` (pre-rotated once per layer/input!).
pub fn trellis_matvec_rotated(
    x_rot: &[f32],
    trellis: &[u8],
    su: &[u16],
    sv: &[u16],
    k: usize,
    n: usize,
    rate: TrellisRate,
    y: &mut [f32],
) {
    assert_eq!(x_rot.len(), k);
    assert_eq!(y.len(), n);
    let tb = rate.tile_bytes();
    let kt = k / 16;
    let nt = n / 16;

    // x2 = H_128(x_rot * su)
    let mut x2 = vec![0.0f32; k];
    for i in 0..k {
        x2[i] = x_rot[i] * f16::from_bits(su[i]).to_f32();
    }
    wht_inplace(&mut x2, 128);

    y.fill(0.0);
    let mut tile = [0.0f32; 256];
    for tk in 0..kt {
        let xr = &x2[tk * 16..tk * 16 + 16];
        for tn in 0..nt {
            let idx = tk * nt + tn;
            decode_tile(&trellis[idx * tb..(idx + 1) * tb], rate, &mut tile);
            let yc = &mut y[tn * 16..tn * 16 + 16];
            for r in 0..16 {
                let xv = xr[r];
                let tr = &tile[r * 16..r * 16 + 16];
                for c in 0..16 {
                    yc[c] += xv * tr[c];
                }
            }
        }
    }

    // y = H_128(y) * sv
    wht_inplace(y, 128);
    for i in 0..n {
        y[i] *= f16::from_bits(sv[i]).to_f32();
    }
}

/// Apply the outer CatTrellis input rotation: `out = H_{gcd(k, 1024)}(x * s_seed0)`.
pub fn rotate_input(x: &[f32], out: &mut [f32]) {
    let k = x.len();
    assert_eq!(out.len(), k);
    let s0 = seed0_signs(k);
    for i in 0..k {
        out[i] = x[i] * s0[i];
    }
    wht_inplace(out, outer_hadamard_block(k));
}

/// Decode one IEEE/OCP FP8 E4M3FN byte to f32 (bias 7, 0x7f/0xff are NaN -> 0.0).
#[inline]
pub const fn fp8_e4m3_to_f32(b: u8) -> f32 {
    let sign = ((b >> 7) as u32) << 31;
    let exp = ((b >> 3) & 0xf) as u32;
    let man = (b & 0x7) as u32;
    if exp == 0xf && man == 0x7 {
        return 0.0;
    }
    if exp == 0 {
        if man == 0 {
            return f32::from_bits(sign);
        }
        // subnormal: (-1)^s * man * 2^-9
        let v = (man as f32) * (1.0 / 512.0);
        return if sign != 0 { -v } else { v };
    }
    // normal: (-1)^s * (1 + man/8) * 2^(exp - 7) -> f32 exp = exp - 7 + 127 = exp + 120
    f32::from_bits(sign | ((exp + 120) << 23) | (man << 20))
}

/// Decode one UE8M0 scale byte to f32 (`2^(b - 127)`, 0xff -> 0.0).
#[inline]
pub const fn ue8m0_to_f32(b: u8) -> f32 {
    if b == 0xff {
        return 0.0;
    }
    if b == 0 {
        return f32::from_bits(0x0040_0000); // 2^-127
    }
    f32::from_bits((b as u32) << 23)
}

/// Dequantize `Fp8E4m3Ue8m0` blocks: each 264-byte block holds 256 FP8 E4M3 bytes followed by 8 UE8M0 scales
/// (one scale per 32 elements).
pub fn dequant_fp8_e4m3_ue8m0(src: &[u8], out: &mut [f32]) {
    for (b, o) in src.chunks_exact(264).zip(out.chunks_exact_mut(256)) {
        let (ws, scs) = b.split_at(256);
        for g in 0..8 {
            let sc = ue8m0_to_f32(scs[g]);
            for j in 0..32 {
                o[g * 32 + j] = fp8_e4m3_to_f32(ws[g * 32 + j]) * sc;
            }
        }
    }
}

/// Dequantize a 2D FP8 E4M3 matrix `[rows, cols]` with 32x32 UE8M0 block scales `[rows/32, cols/32]`.
pub fn dequant_fp8_block32x32(weight: &[u8], scale: &[u8], rows: usize, cols: usize) -> Vec<f32> {
    assert_eq!(weight.len(), rows * cols);
    let sr = rows / 32;
    let sc_cols = cols / 32;
    assert_eq!(scale.len(), sr * sc_cols);
    let mut out = vec![0.0f32; rows * cols];
    for r in 0..rows {
        let br = r / 32;
        for c in 0..cols {
            let s = ue8m0_to_f32(scale[br * sc_cols + c / 32]);
            out[r * cols + c] = fp8_e4m3_to_f32(weight[r * cols + c]) * s;
        }
    }
    out
}

/// Quantize `src` (multiple of 32 f32s) into ggml Q8_0 blocks (34 bytes per 32: f16 d + 32 i8).
pub fn quantize_q8_0(src: &[f32], dst: &mut [u8]) {
    assert!(src.len() % 32 == 0);
    assert_eq!(dst.len(), src.len() / 32 * 34);
    for (x, b) in src.chunks_exact(32).zip(dst.chunks_exact_mut(34)) {
        let mut amax = 0.0f32;
        for &v in x {
            amax = amax.max(v.abs());
        }
        let d = amax / 127.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        b[0..2].copy_from_slice(&f16::from_f32(d).to_le_bytes());
        for i in 0..32 {
            b[2 + i] = (x[i] * id).round().clamp(-127.0, 127.0) as i8 as u8;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seed0_matches_numpy() {
        let s = seed0_signs(16);
        let expected = [-1.0, 1.0, 1.0, -1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, -1.0, -1.0, 1.0, -1.0, -1.0];
        assert_eq!(&s[..16], &expected);
    }

    #[test]
    fn matvec_matches_dense_all_rates() {
        for rate in [
            TrellisRate::B1_5,
            TrellisRate::B2,
            TrellisRate::B2_5,
            TrellisRate::B3,
            TrellisRate::B5,
            TrellisRate::B6,
        ] {
            let (k, n) = (256, 128);
            let tb = rate.tile_bytes();
            let nt = (k / 16) * (n / 16);
            let mut tr = vec![0u8; nt * tb];
            for (i, b) in tr.iter_mut().enumerate() {
                *b = ((i.wrapping_mul(131) + 17) & 0xff) as u8;
            }
            let su: Vec<u16> = (0..k)
                .map(|i| f16::from_f32(if i % 3 == 0 { -0.03 } else { 0.03 }).to_bits())
                .collect();
            let sv: Vec<u16> = (0..n)
                .map(|i| f16::from_f32(if i % 2 == 0 { 1.1 } else { -0.9 }).to_bits())
                .collect();
            let x: Vec<f32> = (0..k).map(|i| ((i as f32) * 0.013).sin()).collect();

            let w = dequant_trellis_matrix(&tr, &su, &sv, k, n, rate);
            let mut y_ref = vec![0.0f32; n];
            for r in 0..n {
                let mut acc = 0.0f32;
                for c in 0..k {
                    acc += w[r * k + c] * x[c];
                }
                y_ref[r] = acc;
            }

            let mut x_rot = vec![0.0f32; k];
            rotate_input(&x, &mut x_rot);
            let mut y_mv = vec![0.0f32; n];
            trellis_matvec_rotated(&x_rot, &tr, &su, &sv, k, n, rate, &mut y_mv);

            let max_err = y_ref.iter().zip(&y_mv).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(max_err < 1e-4, "rate={rate:?} max_err={max_err}");
        }
    }

    #[test]
    fn fp8_e4m3_ue8m0_roundtrip() {
        assert_eq!(fp8_e4m3_to_f32(0x38), 1.0); // exp=7, man=0 -> 1.0
        assert_eq!(fp8_e4m3_to_f32(0xb8), -1.0);
        assert_eq!(fp8_e4m3_to_f32(0x40), 2.0);
        assert_eq!(ue8m0_to_f32(127), 1.0);
        assert_eq!(ue8m0_to_f32(128), 2.0);
        assert_eq!(ue8m0_to_f32(126), 0.5);
    }
}
