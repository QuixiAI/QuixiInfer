//! Pack a CatTrellis HuggingFace safetensors directory (`casperhansen/DeepSeek-V4.1-Flash-1017-CatTrellis`)
//! into a single QuixiInfer `.qxp` file.
//!
//! - Dense 5/6-bit trellis matrices, FP8 indexer `wq_b`, and BF16 projections are reconstructed and quantized to Q8_0
//!   under the exact GGUF tensor names `dsv41` expects, so all dense GPU kernels run unchanged.
//! - Routed experts stay native CatTrellis (`Trellis15` / `Trellis2` / `Trellis25` / `Trellis3`): each 4 KiB-aligned
//!   record holds `[gate_trellis | up_trellis | down_trellis | tail_scales]`, where `tail_scales` is
//!   `[gu_su (5120 f16) | gu_sv (4608 f16) | down_su (2304 f16) | down_sv (5120 f16)]` = 34,304 bytes.
//! - Engram tables (`layers.{1,14}.engram.embed.{weight,scale}`) are interleaved row-by-row into native
//!   `Fp8E4m3Ue8m0` (264 bytes/row, 15 rows per 4 KiB page) in the `ple` section.

use crate::ggml::GgmlType;
use crate::gguf::Gguf;
use crate::pack::{ExpertLayout, PleLayout, PACKED, PAGE, PIECE, SECTION_ALIGN, SECTIONS, VERSION};
use anyhow::{anyhow, bail, Context, Result};
use half::{bf16, f16};
use qx_quant::trellis::{dequant_fp8_block32x32, dequant_trellis_matrix, quantize_q8_0, TrellisRate};
use rayon::prelude::*;
use serde_json::Value as Json;
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

/// Tail bytes in a CatTrellis routed-expert record:
/// `gu_su [5120 f16] + gu_sv [4608 f16] + down_su [2304 f16] + down_sv [5120 f16]`.
pub const TRELLIS_TAIL_BYTES: usize = (5120 + 4608 + 2304 + 5120) * 2; // 34,304

#[derive(Clone, Debug)]
struct StEntry {
    shard_idx: usize,
    dtype: String,
    shape: Vec<usize>,
    data_start: u64,
    offset: u64,
    len: usize,
}

struct SafetensorsRepo {
    files: Vec<File>,
    entries: HashMap<String, StEntry>,
}

impl SafetensorsRepo {
    fn open(dir: &Path) -> Result<Self> {
        let idx_path = dir.join("model.safetensors.index.json");
        let idx_text = std::fs::read_to_string(&idx_path)
            .with_context(|| format!("reading {}", idx_path.display()))?;
        let idx: Json = serde_json::from_str(&idx_text)?;
        let wm = idx
            .get("weight_map")
            .and_then(|v| v.as_object())
            .ok_or_else(|| anyhow!("model.safetensors.index.json missing weight_map"))?;

        let mut shard_names: Vec<String> = wm
            .values()
            .filter_map(|v| v.as_str().map(str::to_string))
            .collect();
        shard_names.sort();
        shard_names.dedup();

        let mut files = Vec::with_capacity(shard_names.len());
        let mut entries = HashMap::new();
        for (si, sname) in shard_names.iter().enumerate() {
            let p = dir.join(sname);
            let f = File::open(&p).with_context(|| format!("opening {}", p.display()))?;
            let mut lb = [0u8; 8];
            f.read_exact_at(&mut lb, 0)?;
            let hlen = u64::from_le_bytes(lb);
            let mut hb = vec![0u8; hlen as usize];
            f.read_exact_at(&mut hb, 8)?;
            let hdr: Json = serde_json::from_slice(&hb)?;
            let obj = hdr.as_object().ok_or_else(|| anyhow!("{sname}: bad safetensors header"))?;
            let data_start = 8 + hlen;
            for (k, v) in obj {
                if k == "__metadata__" {
                    continue;
                }
                let dtype = v["dtype"].as_str().unwrap_or("").to_string();
                let shape: Vec<usize> = v["shape"]
                    .as_array()
                    .ok_or_else(|| anyhow!("{k}: missing shape"))?
                    .iter()
                    .map(|d| d.as_u64().unwrap_or(0) as usize)
                    .collect();
                let offs = v["data_offsets"]
                    .as_array()
                    .ok_or_else(|| anyhow!("{k}: missing data_offsets"))?;
                let a = offs[0].as_u64().unwrap();
                let b = offs[1].as_u64().unwrap();
                entries.insert(
                    k.clone(),
                    StEntry {
                        shard_idx: si,
                        dtype,
                        shape,
                        data_start,
                        offset: a,
                        len: (b - a) as usize,
                    },
                );
            }
            files.push(f);
        }
        Ok(Self { files, entries })
    }

    fn get(&self, name: &str) -> Result<&StEntry> {
        self.entries
            .get(name)
            .ok_or_else(|| anyhow!("missing safetensors entry {name}"))
    }

    fn read_bytes(&self, name: &str) -> Result<Vec<u8>> {
        let e = self.get(name)?;
        let mut buf = vec![0u8; e.len];
        self.files[e.shard_idx].read_exact_at(&mut buf, e.data_start + e.offset)?;
        Ok(buf)
    }

    fn read_slice(&self, name: &str, byte_off: u64, dst: &mut [u8]) -> Result<()> {
        let e = self.get(name)?;
        self.files[e.shard_idx].read_exact_at(dst, e.data_start + e.offset + byte_off)?;
        Ok(())
    }

    fn read_u16(&self, name: &str) -> Result<Vec<u16>> {
        let raw = self.read_bytes(name)?;
        Ok(raw
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect())
    }

    fn read_f32(&self, name: &str) -> Result<Vec<f32>> {
        let e = self.get(name)?;
        let raw = self.read_bytes(name)?;
        match e.dtype.as_str() {
            "F32" => Ok(raw
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()),
            "BF16" => Ok(raw
                .chunks_exact(2)
                .map(|c| bf16::from_le_bytes([c[0], c[1]]).to_f32())
                .collect()),
            "F16" => Ok(raw
                .chunks_exact(2)
                .map(|c| f16::from_le_bytes([c[0], c[1]]).to_f32())
                .collect()),
            d => bail!("{name}: unsupported float dtype {d}"),
        }
    }
}

fn trellis_rate_to_ggml(tb: usize) -> Result<GgmlType> {
    Ok(match tb {
        48 => GgmlType::Trellis15,
        64 => GgmlType::Trellis2,
        80 => GgmlType::Trellis25,
        96 => GgmlType::Trellis3,
        _ => bail!("unsupported expert trellis tile_bytes={tb}"),
    })
}

fn decode_trellis_to_q8_0(repo: &SafetensorsRepo, prefix: &str, k: usize, n: usize) -> Result<Vec<u8>> {
    let tr_e = repo.get(&format!("{prefix}.trellis"))?;
    let tb = *tr_e.shape.last().ok_or_else(|| anyhow!("{prefix}.trellis: bad shape"))?;
    let rate = TrellisRate::from_tile_bytes(tb)
        .ok_or_else(|| anyhow!("{prefix}: unsupported tile_bytes={tb}"))?;
    let tr = repo.read_bytes(&format!("{prefix}.trellis"))?;
    let su = repo.read_u16(&format!("{prefix}.su"))?;
    let sv = repo.read_u16(&format!("{prefix}.sv"))?;
    let w = dequant_trellis_matrix(&tr, &su, &sv, k, n, rate);
    let mut q = vec![0u8; w.len() / 32 * 34];
    quantize_q8_0(&w, &mut q);
    Ok(q)
}

enum DenseSource {
    F32Copy(String),
    Bf16ToQ8(String),
    TrellisToQ8 { prefix: String, k: usize, n: usize },
    WoAStackToQ8 { layer: usize },
    Fp8Block32ToQ8 { prefix: String, rows: usize, cols: usize },
    EngramGateFused { layer: usize },
}

struct TensorSpec {
    name: String,
    shape: Vec<u64>, // ggml order: [ne0, ne1, ...]
    ty: GgmlType,
    bytes: u64,
    src: Option<DenseSource>, // None for sectioned (experts / ple)
}

fn put_str(b: &mut Vec<u8>, s: &str) {
    b.extend((s.len() as u64).to_le_bytes());
    b.extend(s.as_bytes());
}
fn kv_u64(b: &mut Vec<u8>, k: &str, v: u64) {
    put_str(b, k);
    b.extend(10u32.to_le_bytes());
    b.extend(v.to_le_bytes());
}
fn kv_u32(b: &mut Vec<u8>, k: &str, v: u32) {
    put_str(b, k);
    b.extend(4u32.to_le_bytes());
    b.extend(v.to_le_bytes());
}
fn kv_str(b: &mut Vec<u8>, k: &str, v: &str) {
    put_str(b, k);
    b.extend(8u32.to_le_bytes());
    put_str(b, v);
}
fn kv_arr_u64(b: &mut Vec<u8>, k: &str, v: &[u64]) {
    put_str(b, k);
    b.extend(9u32.to_le_bytes());
    b.extend(10u32.to_le_bytes());
    b.extend((v.len() as u64).to_le_bytes());
    v.iter().for_each(|x| b.extend(x.to_le_bytes()));
}
fn kv_arr_u32(b: &mut Vec<u8>, k: &str, v: &[u32]) {
    put_str(b, k);
    b.extend(9u32.to_le_bytes());
    b.extend(4u32.to_le_bytes());
    b.extend((v.len() as u64).to_le_bytes());
    v.iter().for_each(|x| b.extend(x.to_le_bytes()));
}

fn hash_file_section(f: &File, offset: u64, bytes: u64) -> Result<String> {
    let n_pieces = (bytes as usize).div_ceil(PIECE);
    let hashes: Result<Vec<[u8; 32]>> = (0..n_pieces)
        .into_par_iter()
        .map(|i| -> Result<[u8; 32]> {
            let o = i * PIECE;
            let len = PIECE.min(bytes as usize - o);
            let mut buf = vec![0u8; len];
            f.read_exact_at(&mut buf, offset + o as u64)?;
            Ok(Sha256::digest(&buf).into())
        })
        .collect();
    let mut top = Sha256::new();
    for h in hashes? {
        top.update(h);
    }
    Ok(top.finalize().iter().map(|b| format!("{b:02x}")).collect())
}

#[allow(clippy::too_many_arguments)]
fn build_header(
    meta_gguf: &Gguf,
    source_name: &str,
    specs: &[TensorSpec],
    tensor_offset: &[Option<u64>],
    offset: &[u64; 3],
    bytes: &[u64; 3],
    sha: &[String; 3],
    experts: &ExpertLayout,
    ple: &PleLayout,
    routing: Option<&[u32]>,
) -> Result<Vec<u8>> {
    let kvs: Vec<_> = meta_gguf
        .raw_kvs()?
        .into_iter()
        .filter(|(k, _)| !k.starts_with("split.") && k != "general.alignment" && !k.starts_with("quixi."))
        .collect();
    let mut kv = Vec::new();
    let mut n_kv = kvs.len();
    for (k, raw) in &kvs {
        put_str(&mut kv, k);
        kv.extend_from_slice(raw);
    }
    let mut add = |f: &mut dyn FnMut(&mut Vec<u8>)| {
        f(&mut kv);
        n_kv += 1;
    };
    add(&mut |b| kv_u32(b, "general.alignment", PAGE as u32));
    add(&mut |b| kv_u64(b, "quixi.pack.version", VERSION));
    add(&mut |b| kv_str(b, "quixi.source", source_name));
    add(&mut |b| kv_str(b, "quixi.quant", "cattrellis"));
    for (i, n) in SECTIONS.iter().enumerate() {
        add(&mut |b| kv_u64(b, &format!("quixi.{n}.offset"), offset[i]));
        add(&mut |b| kv_u64(b, &format!("quixi.{n}.bytes"), bytes[i]));
        add(&mut |b| kv_str(b, &format!("quixi.sha256.{n}"), &sha[i]));
    }
    add(&mut |b| kv_u64(b, "quixi.experts.n_expert", experts.n_expert as u64));
    add(&mut |b| kv_arr_u64(b, "quixi.experts.layer_offset", &experts.layer_offset));
    add(&mut |b| kv_arr_u64(b, "quixi.experts.record_bytes", &experts.record));
    add(&mut |b| kv_arr_u64(b, "quixi.experts.gate_bytes", &experts.gate));
    add(&mut |b| kv_arr_u64(b, "quixi.experts.down_bytes", &experts.down));
    add(&mut |b| kv_arr_u64(b, "quixi.experts.tail_bytes", &experts.tail));
    add(&mut |b| kv_u64(b, "quixi.ple.rows", ple.rows));
    add(&mut |b| kv_u64(b, "quixi.ple.row_bytes", ple.row_bytes));
    add(&mut |b| kv_u64(b, "quixi.ple.rows_per_page", ple.rows_per_page));
    if let Some(r) = routing {
        add(&mut |b| kv_arr_u32(b, "quixi.routing", r));
    }

    let mut h = Vec::new();
    h.extend(b"GGUF");
    h.extend(3u32.to_le_bytes());
    h.extend((specs.len() as u64).to_le_bytes());
    h.extend((n_kv as u64).to_le_bytes());
    h.extend(kv);
    for (t, off) in specs.iter().zip(tensor_offset) {
        put_str(&mut h, &t.name);
        h.extend((t.shape.len() as u32).to_le_bytes());
        t.shape.iter().for_each(|d| h.extend(d.to_le_bytes()));
        h.extend(t.ty.id().to_le_bytes());
        h.extend(off.unwrap_or(PACKED).to_le_bytes());
    }
    Ok(h)
}

/// Convert a CatTrellis HuggingFace checkpoint directory into a `.qxp` pack.
pub fn write_cattrellis(dir: &Path, out: &Path, meta_gguf_path: &Path, routing: Option<&[u32]>) -> Result<()> {
    let repo = SafetensorsRepo::open(dir)?;
    let meta_gguf = Gguf::open(meta_gguf_path)?;
    let cfg_text = std::fs::read_to_string(dir.join("config.json"))?;
    let cfg: Json = serde_json::from_str(&cfg_text)?;
    let tc = &cfg["text_config"];
    let n_layers = tc["num_hidden_layers"].as_u64().unwrap_or(40) as usize;
    let n_embd = tc["hidden_size"].as_u64().unwrap_or(5120) as usize;
    let ff = tc["moe_intermediate_size"].as_u64().unwrap_or(2304) as usize;
    let n_expert = tc["n_routed_experts"].as_u64().unwrap_or(384) as usize;
    let vocab = tc["vocab_size"].as_u64().unwrap_or(129280) as usize;
    let engram_layers: Vec<usize> = tc["engram_layer_ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as usize)
        .collect();
    let kv_src_layers: Vec<usize> = tc["kv_source_layer_ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as usize)
        .collect();
    let idx_src_layers: Vec<usize> = tc["index_source_layer_ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as usize)
        .collect();

    let mut specs: Vec<TensorSpec> = Vec::new();
    fn push_dense(specs: &mut Vec<TensorSpec>, name: String, shape: Vec<u64>, ty: GgmlType, src: DenseSource) {
        let nel: usize = shape.iter().map(|&d| d as usize).product();
        let bytes = ty.bytes(nel) as u64;
        specs.push(TensorSpec { name, shape, ty, bytes, src: Some(src) });
    }

    // Global dense tensors
    push_dense(
        &mut specs,
        "token_embd.weight".into(),
        vec![n_embd as u64, vocab as u64],
        GgmlType::Q8_0,
        DenseSource::Bf16ToQ8("embed.weight".into()),
    );
    push_dense(
        &mut specs,
        "output_norm.weight".into(),
        vec![n_embd as u64],
        GgmlType::F32,
        DenseSource::F32Copy("norm.weight".into()),
    );
    push_dense(
        &mut specs,
        "output.weight".into(),
        vec![n_embd as u64, vocab as u64],
        GgmlType::Q8_0,
        DenseSource::TrellisToQ8 { prefix: "head".into(), k: n_embd, n: vocab },
    );

    // Engram table (PLE section)
    let mut engram_rows = 0u64;
    for &l in &engram_layers {
        let e = repo.get(&format!("layers.{l}.engram.embed.weight"))?;
        engram_rows += e.shape[0] as u64;
    }
    let ple_ty = GgmlType::Fp8E4m3Ue8m0;
    let ple_row_bytes = ple_ty.bytes(256) as u64; // 264
    let ple_rows_per_page = PAGE as u64 / ple_row_bytes; // 15
    let ple = PleLayout {
        rows: engram_rows,
        row_bytes: ple_row_bytes,
        rows_per_page: ple_rows_per_page,
        bytes: (engram_rows.div_ceil(ple_rows_per_page) * PAGE as u64).next_multiple_of(SECTION_ALIGN),
    };
    specs.push(TensorSpec {
        name: "per_layer_token_embd.weight".into(),
        shape: vec![256, engram_rows],
        ty: ple_ty,
        bytes: engram_rows * ple_row_bytes,
        src: None,
    });

    // Per-layer tensors
    let mut expert_parts: Vec<(u64, u64, u64)> = Vec::with_capacity(n_layers);
    let mut expert_tb: Vec<(usize, usize)> = Vec::with_capacity(n_layers);
    for l in 0..n_layers {
        let p = |s: &str| format!("layers.{l}.{s}");
        let b = |s: &str| format!("blk.{l}.{s}");

        // F32 vectors & small matrices
        push_dense(&mut specs, b("attn_norm.weight"), vec![n_embd as u64], GgmlType::F32, DenseSource::F32Copy(p("attn_norm.weight")));
        push_dense(&mut specs, b("ffn_norm.weight"), vec![n_embd as u64], GgmlType::F32, DenseSource::F32Copy(p("ffn_norm.weight")));
        push_dense(&mut specs, b("attn_q_a_norm.weight"), vec![1280], GgmlType::F32, DenseSource::F32Copy(p("attn.q_norm.weight")));
        push_dense(&mut specs, b("attn_kv_a_norm.weight"), vec![512], GgmlType::F32, DenseSource::F32Copy(p("attn.kv_norm.weight")));
        push_dense(&mut specs, b("attn_sinks.weight"), vec![64], GgmlType::F32, DenseSource::F32Copy(p("attn.attn_sink")));
        push_dense(&mut specs, b("hc_attn_fn.weight"), vec![20480, 24], GgmlType::F32, DenseSource::F32Copy(p("hc_attn_fn")));
        push_dense(&mut specs, b("hc_attn_scale.weight"), vec![3], GgmlType::F32, DenseSource::F32Copy(p("hc_attn_scale")));
        push_dense(&mut specs, b("hc_attn_base.weight"), vec![24], GgmlType::F32, DenseSource::F32Copy(p("hc_attn_base")));
        push_dense(&mut specs, b("hc_ffn_fn.weight"), vec![20480, 24], GgmlType::F32, DenseSource::F32Copy(p("hc_ffn_fn")));
        push_dense(&mut specs, b("hc_ffn_scale.weight"), vec![3], GgmlType::F32, DenseSource::F32Copy(p("hc_ffn_scale")));
        push_dense(&mut specs, b("hc_ffn_base.weight"), vec![24], GgmlType::F32, DenseSource::F32Copy(p("hc_ffn_base")));
        push_dense(&mut specs, b("ffn_gate_inp.weight"), vec![n_embd as u64, n_expert as u64], GgmlType::F32, DenseSource::F32Copy(p("ffn.gate.weight")));
        push_dense(&mut specs, b("exp_probs_b.bias"), vec![n_expert as u64], GgmlType::F32, DenseSource::F32Copy(p("ffn.gate.bias")));
        push_dense(&mut specs, b("exp_probs_b_vl.bias"), vec![n_expert as u64], GgmlType::F32, DenseSource::F32Copy(p("ffn.gate.bias_vl")));

        // Dense trellis -> Q8_0
        push_dense(&mut specs, b("attn_q_a.weight"), vec![5120, 1280], GgmlType::Q8_0, DenseSource::TrellisToQ8 { prefix: p("attn.wq_a"), k: 5120, n: 1280 });
        push_dense(&mut specs, b("attn_q_b.weight"), vec![1280, 32768], GgmlType::Q8_0, DenseSource::TrellisToQ8 { prefix: p("attn.wq_b"), k: 1280, n: 32768 });
        push_dense(&mut specs, b("attn_kv.weight"), vec![5120, 512], GgmlType::Q8_0, DenseSource::TrellisToQ8 { prefix: p("attn.wkv"), k: 5120, n: 512 });
        push_dense(&mut specs, b("attn_output_a.weight"), vec![4096, 8192], GgmlType::Q8_0, DenseSource::WoAStackToQ8 { layer: l });
        push_dense(&mut specs, b("attn_output_b.weight"), vec![8192, 5120], GgmlType::Q8_0, DenseSource::TrellisToQ8 { prefix: p("attn.wo_b"), k: 8192, n: 5120 });
        push_dense(&mut specs, b("ffn_gate_shexp.weight"), vec![5120, ff as u64], GgmlType::Q8_0, DenseSource::TrellisToQ8 { prefix: p("ffn.shared_experts.w1"), k: 5120, n: ff });
        push_dense(&mut specs, b("ffn_up_shexp.weight"), vec![5120, ff as u64], GgmlType::Q8_0, DenseSource::TrellisToQ8 { prefix: p("ffn.shared_experts.w3"), k: 5120, n: ff });
        push_dense(&mut specs, b("ffn_down_shexp.weight"), vec![ff as u64, 5120], GgmlType::Q8_0, DenseSource::TrellisToQ8 { prefix: p("ffn.shared_experts.w2"), k: ff, n: 5120 });

        // Compressor & Indexer
        if kv_src_layers.contains(&l) {
            push_dense(&mut specs, b("attn_compressor_norm.weight"), vec![512], GgmlType::F32, DenseSource::F32Copy(p("attn.compressor.norm.weight")));
            push_dense(&mut specs, b("attn_compressor_kv.weight"), vec![5120, 512], GgmlType::Q8_0, DenseSource::Bf16ToQ8(p("attn.compressor.wkv.weight")));
            if repo.entries.contains_key(&p("attn.compressor.wgate.weight")) {
                push_dense(&mut specs, b("attn_compressor_gate.weight"), vec![5120, 512], GgmlType::Q8_0, DenseSource::Bf16ToQ8(p("attn.compressor.wgate.weight")));
            }
            push_dense(&mut specs, b("indexer.attn_k.weight"), vec![512, 128], GgmlType::Q8_0, DenseSource::Bf16ToQ8(p("attn.indexer.wk.weight")));
            push_dense(&mut specs, b("indexer.k_norm.weight"), vec![128], GgmlType::F32, DenseSource::F32Copy(p("attn.indexer.k_norm.weight")));
        }
        if idx_src_layers.contains(&l) {
            push_dense(
                &mut specs,
                b("indexer.attn_q_b.weight"),
                vec![1280, 4096],
                GgmlType::Q8_0,
                DenseSource::Fp8Block32ToQ8 { prefix: p("attn.indexer.wq_b"), rows: 4096, cols: 1280 },
            );
            push_dense(&mut specs, b("indexer.proj.weight"), vec![5120, 32], GgmlType::Q8_0, DenseSource::Bf16ToQ8(p("attn.indexer.weights_proj.weight")));
        }
        if engram_layers.contains(&l) {
            push_dense(&mut specs, b("engram_kv.weight"), vec![6144, 25600], GgmlType::Q8_0, DenseSource::TrellisToQ8 { prefix: p("engram.wkv"), k: 6144, n: 25600 });
            push_dense(&mut specs, b("engram_gate.weight"), vec![n_embd as u64, 4], GgmlType::F32, DenseSource::EngramGateFused { layer: l });
        }

        // Routed experts (native CatTrellis)
        let gu_e = repo.get(&p("ffn.experts.gate_up_proj.trellis"))?;
        let dn_e = repo.get(&p("ffn.experts.down_proj.trellis"))?;
        let tb_gu = *gu_e.shape.last().unwrap();
        let tb_dn = *dn_e.shape.last().unwrap();
        let ty_gu = trellis_rate_to_ggml(tb_gu)?;
        let ty_dn = trellis_rate_to_ggml(tb_dn)?;
        let gate_bytes = ((n_embd / 16) * (ff / 16) * tb_gu) as u64;
        let down_bytes = ((ff / 16) * (n_embd / 16) * tb_dn) as u64;
        expert_parts.push((gate_bytes, down_bytes, TRELLIS_TAIL_BYTES as u64));
        expert_tb.push((tb_gu, tb_dn));

        specs.push(TensorSpec {
            name: b("ffn_gate_exps.weight"),
            shape: vec![n_embd as u64, ff as u64, n_expert as u64],
            ty: ty_gu,
            bytes: gate_bytes * n_expert as u64,
            src: None,
        });
        specs.push(TensorSpec {
            name: b("ffn_up_exps.weight"),
            shape: vec![n_embd as u64, ff as u64, n_expert as u64],
            ty: ty_gu,
            bytes: gate_bytes * n_expert as u64,
            src: None,
        });
        specs.push(TensorSpec {
            name: b("ffn_down_exps.weight"),
            shape: vec![ff as u64, n_embd as u64, n_expert as u64],
            ty: ty_dn,
            bytes: down_bytes * n_expert as u64,
            src: None,
        });
    }

    let experts = ExpertLayout::new(n_expert, &expert_parts);

    // Plan dense offsets
    let mut cur = 0u64;
    let tensor_offset: Vec<Option<u64>> = specs
        .iter()
        .map(|t| {
            t.src.is_some().then(|| {
                let o = cur.next_multiple_of(PAGE as u64);
                cur = o + t.bytes;
                o
            })
        })
        .collect();

    let zero_sha: [String; 3] = std::array::from_fn(|_| "0".repeat(64));
    let source_name = dir
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "cattrellis".into());
    let dummy_hdr = build_header(
        &meta_gguf,
        &source_name,
        &specs,
        &tensor_offset,
        &[0; 3],
        &[0; 3],
        &zero_sha,
        &experts,
        &ple,
        routing,
    )?;
    let data_start = (dummy_hdr.len() as u64).next_multiple_of(PAGE as u64);
    let offset = [
        data_start,
        (data_start + cur).next_multiple_of(SECTION_ALIGN),
        (data_start + cur).next_multiple_of(SECTION_ALIGN) + experts.bytes,
    ];
    let bytes = [offset[1] - offset[0], experts.bytes, ple.bytes];
    let total_size = offset[2] + bytes[2];

    eprintln!(
        "cattrellis pack -> {}: dense {:.2} GiB, experts {:.2} GiB, ple {:.2} GiB (total {:.2} GiB)",
        out.display(),
        bytes[0] as f64 / (1u64 << 30) as f64,
        bytes[1] as f64 / (1u64 << 30) as f64,
        bytes[2] as f64 / (1u64 << 30) as f64,
        total_size as f64 / (1u64 << 30) as f64,
    );

    let tmp = PathBuf::from(format!("{}.tmp", out.display()));
    let f = OpenOptions::new().create(true).truncate(true).read(true).write(true).open(&tmp)?;
    f.set_len(total_size)?;

    // 1. Write dense section in parallel
    eprintln!("packing dense section...");
    let dense_jobs: Vec<(usize, u64)> = specs
        .iter()
        .enumerate()
        .filter_map(|(i, _)| tensor_offset[i].map(|o| (i, o)))
        .collect();
    dense_jobs.par_iter().try_for_each(|&(i, rel_off)| -> Result<()> {
        let sp = &specs[i];
        let src = sp.src.as_ref().unwrap();
        let data: Vec<u8> = match src {
            DenseSource::F32Copy(name) => {
                let v = repo.read_f32(name)?;
                v.iter().flat_map(|x| x.to_le_bytes()).collect()
            }
            DenseSource::Bf16ToQ8(name) => {
                let v = repo.read_f32(name)?;
                let mut q = vec![0u8; v.len() / 32 * 34];
                quantize_q8_0(&v, &mut q);
                q
            }
            DenseSource::TrellisToQ8 { prefix, k, n } => decode_trellis_to_q8_0(&repo, prefix, *k, *n)?,
            DenseSource::WoAStackToQ8 { layer } => {
                let mut all = Vec::with_capacity(sp.bytes as usize);
                for g in 0..8 {
                    let q = decode_trellis_to_q8_0(&repo, &format!("layers.{layer}.attn.wo_a.{g}"), 4096, 1024)?;
                    all.extend_from_slice(&q);
                }
                all
            }
            DenseSource::Fp8Block32ToQ8 { prefix, rows, cols } => {
                let w = repo.read_bytes(&format!("{prefix}.weight"))?;
                let sc = repo.read_bytes(&format!("{prefix}.scale"))?;
                let wf = dequant_fp8_block32x32(&w, &sc, *rows, *cols);
                let mut q = vec![0u8; wf.len() / 32 * 34];
                quantize_q8_0(&wf, &mut q);
                q
            }
            DenseSource::EngramGateFused { layer } => {
                let qw = repo.read_f32(&format!("layers.{layer}.engram.q_weight"))?;
                let kw = repo.read_f32(&format!("layers.{layer}.engram.k_weight"))?;
                anyhow::ensure!(qw.len() == kw.len());
                qw.iter()
                    .zip(&kw)
                    .flat_map(|(a, b)| (a * b).to_le_bytes())
                    .collect()
            }
        };
        anyhow::ensure!(data.len() as u64 == sp.bytes, "{}: wrote {} B, expected {} B", sp.name, data.len(), sp.bytes);
        f.write_all_at(&data, offset[0] + rel_off)?;
        Ok(())
    })?;

    // 2. Write experts section layer by layer (parallel across experts within each layer)
    eprintln!("packing experts section ({n_layers} layers x {n_expert} experts)...");
    for l in 0..n_layers {
        let (tb_gu, _tb_dn) = expert_tb[l];
        let gu_tr_name = format!("layers.{l}.ffn.experts.gate_up_proj.trellis");
        let gu_su_name = format!("layers.{l}.ffn.experts.gate_up_proj.su");
        let gu_sv_name = format!("layers.{l}.ffn.experts.gate_up_proj.sv");
        let dn_tr_name = format!("layers.{l}.ffn.experts.down_proj.trellis");
        let dn_su_name = format!("layers.{l}.ffn.experts.down_proj.su");
        let dn_sv_name = format!("layers.{l}.ffn.experts.down_proj.sv");

        let gu_su_all = repo.read_bytes(&gu_su_name)?;
        let gu_sv_all = repo.read_bytes(&gu_sv_name)?;
        let dn_su_all = repo.read_bytes(&dn_su_name)?;
        let dn_sv_all = repo.read_bytes(&dn_sv_name)?;

        let kt_gu = n_embd / 16; // 320
        let nt_half = ff / 16; // 144
        let gu_exp_bytes = kt_gu * (2 * nt_half) * tb_gu;
        let dn_exp_bytes = experts.down[l] as usize;
        let rec_bytes = experts.record[l] as usize;
        let layer_base = offset[1] + experts.layer_offset[l];

        (0..n_expert).into_par_iter().try_for_each(|e| -> Result<()> {
            let mut gu_raw = vec![0u8; gu_exp_bytes];
            repo.read_slice(&gu_tr_name, (e * gu_exp_bytes) as u64, &mut gu_raw)?;

            let mut rec = vec![0u8; rec_bytes];
            let gate_b = experts.gate[l] as usize;
            let row_half = nt_half * tb_gu;
            let row_full = 2 * row_half;
            // Split gate_up_proj [kt_gu, 2*nt_half, tb_gu] into gate [kt_gu, nt_half, tb_gu] and up [kt_gu, nt_half, tb_gu]
            for tk in 0..kt_gu {
                let src_row = &gu_raw[tk * row_full..(tk + 1) * row_full];
                rec[tk * row_half..(tk + 1) * row_half].copy_from_slice(&src_row[..row_half]);
                rec[gate_b + tk * row_half..gate_b + (tk + 1) * row_half].copy_from_slice(&src_row[row_half..]);
            }
            // Down trellis
            repo.read_slice(&dn_tr_name, (e * dn_exp_bytes) as u64, &mut rec[2 * gate_b..2 * gate_b + dn_exp_bytes])?;
            // Tail scales: [gu_su | gu_sv | down_su | down_sv]
            let mut pos = 2 * gate_b + dn_exp_bytes;
            let s1 = n_embd * 2;
            let s2 = 2 * ff * 2;
            let s3 = ff * 2;
            let s4 = n_embd * 2;
            rec[pos..pos + s1].copy_from_slice(&gu_su_all[e * s1..(e + 1) * s1]);
            pos += s1;
            rec[pos..pos + s2].copy_from_slice(&gu_sv_all[e * s2..(e + 1) * s2]);
            pos += s2;
            rec[pos..pos + s3].copy_from_slice(&dn_su_all[e * s3..(e + 1) * s3]);
            pos += s3;
            rec[pos..pos + s4].copy_from_slice(&dn_sv_all[e * s4..(e + 1) * s4]);

            f.write_all_at(&rec, layer_base + (e * rec_bytes) as u64)?;
            Ok(())
        })?;
        if (l + 1) % 8 == 0 || l + 1 == n_layers {
            eprintln!("  experts layer {}/{n_layers}", l + 1);
        }
    }

    // 3. Write PLE (Engram) section: 15 rows of 264 bytes (256 FP8 E4M3 + 8 UE8M0) per 4 KiB page
    eprintln!("packing engram section ({engram_rows} rows)...");
    let mut global_row = 0u64;
    let pages_per_batch = 16384usize; // 64 MiB of pages per batch
    let rows_per_batch = pages_per_batch * ple_rows_per_page as usize;
    let mut w_buf = vec![0u8; rows_per_batch * 256];
    let mut s_buf = vec![0u8; rows_per_batch * 8];
    let mut page_buf = vec![0u8; pages_per_batch * PAGE];
    let mut cur_page_rows = 0usize;
    let mut cur_page = [0u8; PAGE];

    for &l in &engram_layers {
        let w_name = format!("layers.{l}.engram.embed.weight");
        let s_name = format!("layers.{l}.engram.embed.scale");
        let n_rows = repo.get(&w_name)?.shape[0];
        let mut r0 = 0usize;
        while r0 < n_rows {
            let take = rows_per_batch.min(n_rows - r0);
            repo.read_slice(&w_name, (r0 * 256) as u64, &mut w_buf[..take * 256])?;
            repo.read_slice(&s_name, (r0 * 8) as u64, &mut s_buf[..take * 8])?;

            let mut out_pages = 0usize;
            let first_page_idx = global_row / ple_rows_per_page;
            for i in 0..take {
                let off = cur_page_rows * 264;
                cur_page[off..off + 256].copy_from_slice(&w_buf[i * 256..(i + 1) * 256]);
                cur_page[off + 256..off + 264].copy_from_slice(&s_buf[i * 8..(i + 1) * 8]);
                cur_page_rows += 1;
                if cur_page_rows == ple_rows_per_page as usize {
                    page_buf[out_pages * PAGE..(out_pages + 1) * PAGE].copy_from_slice(&cur_page);
                    out_pages += 1;
                    cur_page_rows = 0;
                    cur_page.fill(0);
                }
            }
            if out_pages > 0 {
                f.write_all_at(&page_buf[..out_pages * PAGE], offset[2] + first_page_idx * PAGE as u64)?;
            }
            global_row += take as u64;
            r0 += take;
            if r0 % (rows_per_batch * 8) == 0 || r0 == n_rows {
                eprintln!("  engram layer {l}: {r0}/{n_rows} rows");
            }
        }
    }
    if cur_page_rows > 0 {
        let last_page_idx = global_row / ple_rows_per_page;
        f.write_all_at(&cur_page, offset[2] + last_page_idx * PAGE as u64)?;
    }

    // 4. Hash sections and write final header
    eprintln!("hashing sections...");
    let sha = [
        hash_file_section(&f, offset[0], bytes[0])?,
        hash_file_section(&f, offset[1], bytes[1])?,
        hash_file_section(&f, offset[2], bytes[2])?,
    ];
    let hdr = build_header(&meta_gguf, &source_name, &specs, &tensor_offset, &offset, &bytes, &sha, &experts, &ple, routing)?;
    anyhow::ensure!(hdr.len() as u64 <= data_start);
    let mut f = f;
    f.write_all_at(&hdr, 0)?;
    f.flush()?;
    f.sync_all()?;
    std::fs::rename(&tmp, out)?;
    eprintln!("done: {}", out.display());
    Ok(())
}
