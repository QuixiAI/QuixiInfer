//! End-to-end verification of CatTrellis CPU reference, AVX-512 VBMI pool, and CUDA kernels
//! across all four expert rates (1.5, 2.0, 2.5, 3.0 bpw) for single-token and multi-token windows.

use cubecl::prelude::CubeDim;
use half::f16;
use qx_cpu::pool::{Expert, ExpertFmt, Pool, WType};
use qx_gpu::kernel::modules::TRELLIS;
use qx_gpu::mem::DeviceBuf;
use qx_gpu::Gpu;
use qx_quant::trellis::{outer_hadamard_block, rotate_input, seed0_signs, trellis_matvec_rotated, TrellisRate};

fn make_expert_record(e: usize, ff: usize, rate_gu: TrellisRate, rate_dn: TrellisRate, seed: u64) -> (Vec<u8>, usize, usize) {
    let tb_gu = rate_gu.tile_bytes();
    let tb_dn = rate_dn.tile_bytes();
    let gate_bytes = (e / 16) * (ff / 16) * tb_gu;
    let down_bytes = (ff / 16) * (e / 16) * tb_dn;
    let tail_bytes = (e + 2 * ff + ff + e) * 2;
    let rec_bytes = (2 * gate_bytes + down_bytes + tail_bytes).next_multiple_of(4096);
    let mut rec = vec![0u8; rec_bytes];

    let mut s = seed;
    let mut next_u8 = || -> u8 {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s & 0xff) as u8
    };
    for b in &mut rec[..2 * gate_bytes + down_bytes] {
        *b = next_u8();
    }
    // Tail: [gu_su (e) | gu_sv (2*ff) | dn_su (ff) | dn_sv (e)]
    let tail_off = 2 * gate_bytes + down_bytes;
    let mut pos = tail_off;
    for i in 0..e {
        let v = f16::from_f32(if (i + (seed as usize)) % 3 == 0 { -0.029 } else { 0.031 }).to_bits();
        rec[pos..pos + 2].copy_from_slice(&v.to_le_bytes());
        pos += 2;
    }
    for i in 0..(2 * ff) {
        let v = f16::from_f32(if (i + (seed as usize)) % 5 == 0 { -1.03 } else { 0.98 }).to_bits();
        rec[pos..pos + 2].copy_from_slice(&v.to_le_bytes());
        pos += 2;
    }
    for i in 0..ff {
        let v = f16::from_f32(if (i + (seed as usize)) % 2 == 0 { -0.035 } else { 0.033 }).to_bits();
        rec[pos..pos + 2].copy_from_slice(&v.to_le_bytes());
        pos += 2;
    }
    for i in 0..e {
        let v = f16::from_f32(if (i + (seed as usize)) % 7 == 0 { -1.07 } else { 0.94 }).to_bits();
        rec[pos..pos + 2].copy_from_slice(&v.to_le_bytes());
        pos += 2;
    }
    (rec, gate_bytes, down_bytes)
}

fn u16_slice(b: &[u8]) -> Vec<u16> {
    b.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect()
}

fn main() {
    qx_gpu::init();
    let gpu = Gpu::new();
    let pool = Pool::new(&[0, 1, 2, 3]);
    let (e, ff, k, t) = (5120usize, 2304usize, 2usize, 3usize);
    let clamp = 10.0f32;

    let s0_e = DeviceBuf::from_slice(&seed0_signs(e));
    let s0_ff = DeviceBuf::from_slice(&seed0_signs(ff));

    let xs: Vec<Vec<f32>> = (0..t)
        .map(|ti| (0..e).map(|i| (((ti * 997 + i * 31) as f32) * 0.017).sin() * 0.5).collect())
        .collect();
    let x_flat: Vec<f32> = xs.iter().flatten().copied().collect();
    let x_dev = DeviceBuf::from_slice(&x_flat);
    let xrot_dev = DeviceBuf::new(t * e * 4);
    let gu_dev = DeviceBuf::new(k * t * 2 * ff * 4);
    let hrot_dev = DeviceBuf::new(k * t * ff * 4);
    let out_dev = DeviceBuf::new(k * t * e * 4);

    let cases = [
        ("15", WType::Trellis15, TrellisRate::B1_5, "15", WType::Trellis15, TrellisRate::B1_5),
        ("2", WType::Trellis2, TrellisRate::B2, "25", WType::Trellis25, TrellisRate::B2_5),
        ("25", WType::Trellis25, TrellisRate::B2_5, "3", WType::Trellis3, TrellisRate::B3),
        ("15", WType::Trellis15, TrellisRate::B1_5, "3", WType::Trellis3, TrellisRate::B3),
    ];

    for (gsuf, gw, gr, dsuf, dw, dr) in cases {
        let (rec0, gb, db) = make_expert_record(e, ff, gr, dr, 0x1234_5678_9abc_def0);
        let (rec1, _, _) = make_expert_record(e, ff, gr, dr, 0xfedc_ba98_7654_3210);
        let d_rec0 = DeviceBuf::from_slice(&rec0);
        let d_rec1 = DeviceBuf::from_slice(&rec1);

        let mut slots_host = Vec::with_capacity(k * t);
        let mut cpu_experts = Vec::with_capacity(k * t);
        for ti in 0..t {
            for ki in 0..k {
                let rec = if (ti + ki) % 2 == 0 { &rec0 } else { &rec1 };
                let dptr = if (ti + ki) % 2 == 0 { d_rec0.ptr } else { d_rec1.ptr };
                slots_host.push(dptr);
                cpu_experts.push(Expert {
                    gate: rec.as_ptr(),
                    up: unsafe { rec.as_ptr().add(gb) },
                    down: unsafe { rec.as_ptr().add(2 * gb) },
                    out: ti * k + ki,
                    tok: ti,
                    scale: [1.0; 3],
                });
            }
        }
        let slots_dev = DeviceBuf::from_slice(&slots_host);
        let tail_off = (2 * gb + db) as u64;
        let b_outer = outer_hadamard_block(e) as u64;

        // 1. GPU forward
        let kg: &'static str = Box::leak(format!("qx_moe_gateup_trellis_{gsuf}").into_boxed_str());
        let kd: &'static str = Box::leak(format!("qx_moe_down_trellis_{dsuf}").into_boxed_str());
        gpu.run(
            TRELLIS.kernel("qx_trellis_rot_in", CubeDim::new_1d(256)),
            ((e as u64 / b_outer) as u32, t as u32, 1),
            &[x_dev.ptr, s0_e.ptr, xrot_dev.ptr, e as u64, b_outer],
        );
        gpu.run(
            TRELLIS.kernel(kg, CubeDim::new_1d(128)),
            ((2 * (ff / 128)) as u32, (k * t) as u32, 1),
            &[slots_dev.ptr, xrot_dev.ptr, k as u64, gu_dev.ptr, ff as u64, e as u64, gb as u64, tail_off, 0],
        );
        gpu.run(
            TRELLIS.kernel("qx_trellis_swiglu_rot", CubeDim::new_1d(256)),
            ((ff / 256) as u32, (k * t) as u32, 1),
            &[slots_dev.ptr, gu_dev.ptr, clamp.to_bits() as u64, s0_ff.ptr, hrot_dev.ptr, ff as u64, 0],
        );
        gpu.run(
            TRELLIS.kernel(kd, CubeDim::new_1d(128)),
            ((e / 128) as u32, (k * t) as u32, 1),
            &[slots_dev.ptr, hrot_dev.ptr, out_dev.ptr, ff as u64, e as u64, (2 * gb) as u64, tail_off, 0],
        );
        gpu.sync();
        let y_gpu: Vec<f32> = out_dev.download(k * t * e);

        // 2. CPU AVX-512 pool forward
        let mut y_cpu = vec![0.0f32; k * t * e];
        let x_refs: Vec<&[f32]> = xs.iter().map(|v| v.as_slice()).collect();
        let fmt = ExpertFmt { gate: gw, down: dw, clamp };
        pool.run_multi(fmt, &x_refs, ff, gb / ff, db / e, &cpu_experts, &mut y_cpu);

        // 3. Exact f32 scalar reference
        let mut y_ref = vec![0.0f32; k * t * e];
        for ti in 0..t {
            let mut x_rot = vec![0.0f32; e];
            rotate_input(&xs[ti], &mut x_rot);
            for ki in 0..k {
                let rec = if (ti + ki) % 2 == 0 { &rec0 } else { &rec1 };
                let tail = &rec[2 * gb + db..];
                let gu_su = u16_slice(&tail[0..2 * e]);
                let gu_sv = u16_slice(&tail[2 * e..2 * e + 4 * ff]);
                let dn_su = u16_slice(&tail[2 * e + 4 * ff..2 * e + 6 * ff]);
                let dn_sv = u16_slice(&tail[2 * e + 6 * ff..4 * e + 6 * ff]);
                let mut g = vec![0.0f32; ff];
                let mut u = vec![0.0f32; ff];
                trellis_matvec_rotated(&x_rot, &rec[..gb], &gu_su, &gu_sv[..ff], e, ff, gr, &mut g);
                trellis_matvec_rotated(&x_rot, &rec[gb..2 * gb], &gu_su, &gu_sv[ff..], e, ff, gr, &mut u);
                let h: Vec<f32> = (0..ff)
                    .map(|i| qx_cpu::math::qx_silu_mul(g[i].min(clamp), u[i].clamp(-clamp, clamp)))
                    .collect();
                let mut h_rot = vec![0.0f32; ff];
                rotate_input(&h, &mut h_rot);
                let kk = ti * k + ki;
                trellis_matvec_rotated(&h_rot, &rec[2 * gb..2 * gb + db], &dn_su, &dn_sv, ff, e, dr, &mut y_ref[kk * e..(kk + 1) * e]);
            }
        }

        let err_cpu = y_ref.iter().zip(&y_cpu).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let err_gpu = y_ref.iter().zip(&y_gpu).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let err_cg = y_cpu.iter().zip(&y_gpu).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        println!("trellis ({gsuf}/{dsuf}): max|ref-cpu|={err_cpu:.2e}  max|ref-gpu|={err_gpu:.2e}  max|cpu-gpu|={err_cg:.2e}");
        assert!(err_cpu < 1e-4, "CPU error too high: {err_cpu}");
        assert!(err_gpu < 1e-4, "GPU error too high: {err_gpu}");
        assert!(err_cg < 1e-4, "CPU-GPU diff too high: {err_cg}");
    }
    println!("ALL CatTrellis CPU/GPU/Ref checks PASSED!");
}
