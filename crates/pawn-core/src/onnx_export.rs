//! Pure-Rust exporter from Pawn safetensors weights to optimized ONNX graphs.

use crate::onnx_proto::{Attribute, Dim, GraphBuilder, ONNX_FLOAT, ONNX_INT64, ValueInfo};
use crate::weights::{PawnWeights, TensorF32};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GeluMode {
    /// Exact GELU: 0.5 * x * (1 + Erf(x / sqrt(2)))
    ExactErf,
    /// Quick sigmoid approx: x * Sigmoid(1.702 * x)
    QuickSigmoid,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlockPrecision {
    /// Standard FP32 storage and FP32 compute (~3.72 MB ONNX)
    F32,
    /// FP16 storage for block weights, cast to FP32 (constant-folded at load time by tract!)
    /// -> ~1.99 MB ONNX (nearly 2x smaller for WASM!) at full FP32 speed & exact accuracy.
    F16Storage,
    /// FP16 weights and FP16 compute in transformer blocks
    F16Compute,
    /// Dynamic INT8 quantization (DynamicQuantizeLinear + MatMulInteger)
    Int8Dynamic,
}

#[derive(Debug, Clone, Copy)]
pub struct ExportOptions {
    /// Fixed batch size or None for dynamic batch "B".
    /// NOTE: On x86_64 AVX2+FMA, dynamic "B" lets tract select `fma_mmm_f32_16x6` instead of `8x8`
    /// for `n=64`, making dynamic `B` ~20% faster than static `B=1`!
    pub batch_size: Option<usize>,
    /// Exact algebraic folding of RMSNorm weights (n1, n2, kn, norm) and attention/policy scales
    /// into downstream Linear weights / qn weight. Eliminates 26 elementwise Mul ops with zero error!
    pub fold_weights: bool,
    /// Flatten QK scaling multiply to 2D [B*64, 96] * [1, 96] instead of 5D broadcast.
    pub flat_qk_mul: bool,
    /// Keep SwiGLU `up` as a single [64*B, 384] GEMM via Reshape+Gather instead of Split.
    pub fuse_up_gemm: bool,
    /// Use MatMul with block-averaging matrix [96, 4] for GAB pooling (enables folding n1.weight!).
    pub gab_matmul_pool: bool,
    /// Keep the residual stream, SwiGLU, and attention-bias Add in flat 2D shapes `[B*64, D]` / `[B*4, 4096]`
    /// so tract uses fast AVX2 unicast kernels and eliminates ~100 Reshapes.
    pub flat_2d_stream: bool,
    /// GELU implementation.
    pub gelu: GeluMode,
    /// Precision of transformer blocks (embeddings and output heads always stay F32).
    pub block_precision: BlockPrecision,
    /// Apply sigmoid to value output inside ONNX graph (outputs win prob in [0, 1]) vs raw logit.
    pub value_sigmoid: bool,
}

impl Default for ExportOptions {
    fn default() -> Self {
        Self {
            batch_size: None,
            fold_weights: true,
            flat_qk_mul: true,
            fuse_up_gemm: true,
            gab_matmul_pool: true,
            flat_2d_stream: true,
            gelu: GeluMode::ExactErf,
            block_precision: BlockPrecision::F32,
            value_sigmoid: false,
        }
    }
}

/// Scale each column `c` of a `[out_dim, in_dim]` weight matrix by `scale[c]`.
/// Mathematically: `(x * scale) @ W^T == x @ (W * scale[None, :])^T`.
fn fold_input_scale(w: &TensorF32, scale: &[f32]) -> TensorF32 {
    assert_eq!(w.shape.len(), 2);
    let (out_dim, in_dim) = (w.shape[0], w.shape[1]);
    assert_eq!(scale.len(), in_dim);
    let mut data = Vec::with_capacity(w.data.len());
    for o in 0..out_dim {
        let row = &w.data[o * in_dim..(o + 1) * in_dim];
        for i in 0..in_dim {
            data.push(row[i] * scale[i]);
        }
    }
    TensorF32 {
        shape: w.shape.clone(),
        data,
    }
}

pub fn export_onnx(w: &PawnWeights, opts: ExportOptions) -> Vec<u8> {
    let mut g = GraphBuilder::new("pawn");
    let cfg = &w.cfg;
    let d = cfg.dim as i64;
    let h = cfg.heads as i64;
    let hd = cfg.head_dim() as i64;
    let hid = cfg.mlp_hidden() as i64;
    let b_dim = match opts.batch_size {
        Some(b) => Dim::Static(b as i64),
        None => Dim::Sym("B".to_string()),
    };
    let b_i64: i64 = opts.batch_size.map(|b| b as i64).unwrap_or(-1);

    // Graph inputs: boards [B, 64] int64, aux [B, 2] int64
    g.inputs.push(ValueInfo {
        name: "boards".to_string(),
        elem_type: ONNX_INT64,
        dims: vec![b_dim.clone(), Dim::Static(64)],
    });
    g.inputs.push(ValueInfo {
        name: "aux".to_string(),
        elem_type: ONNX_INT64,
        dims: vec![b_dim.clone(), Dim::Static(2)],
    });

    // Graph outputs: policy [B, 4096] f32, value [B] f32
    g.outputs.push(ValueInfo {
        name: "policy".to_string(),
        elem_type: ONNX_FLOAT,
        dims: vec![b_dim.clone(), Dim::Static(4096)],
    });
    g.outputs.push(ValueInfo {
        name: "value".to_string(),
        elem_type: ONNX_FLOAT,
        dims: vec![b_dim],
    });

    // Shared scalar constants
    let eps_f32 = g.add_f32("eps", vec![], &[1e-5]);
    let half_f32 = g.add_f32("half", vec![], &[0.5]);
    let one_f32 = g.add_f32("one", vec![], &[1.0]);
    let inv_sqrt2_f32 = g.add_f32("inv_sqrt2", vec![], &[std::f32::consts::FRAC_1_SQRT_2]);
    let gelu_quick_k = g.add_f32("gelu_quick_k", vec![], &[1.702]);

    // Embeddings (always F32)
    let piece_w = g.add_f32("piece_w", vec![13, d], &w.piece_w.data);
    let square_c = g.add_f32("square", vec![1, 64, d], &w.square.data);
    let castle_w = g.add_f32("castle_w", vec![16, d], &w.castle_w.data);
    let ep_w = g.add_f32("ep_w", vec![9, d], &w.ep_w.data);

    let x_piece = g.node("Gather", vec![piece_w, "boards".into()], vec![Attribute::int("axis", 0)], "x_piece");
    let x_sq = g.node("Add", vec![x_piece, square_c], vec![], "x_sq");

    let idx0 = g.add_i64("idx0", vec![], &[0]);
    let idx1 = g.add_i64("idx1", vec![], &[1]);
    let idx2 = g.add_i64("idx2", vec![], &[2]);
    let aux0 = g.node("Gather", vec!["aux".into(), idx0.clone()], vec![Attribute::int("axis", 1)], "aux0");
    let aux1 = g.node("Gather", vec!["aux".into(), idx1.clone()], vec![Attribute::int("axis", 1)], "aux1");
    let c_emb = g.node("Gather", vec![castle_w, aux0], vec![Attribute::int("axis", 0)], "c_emb");
    let e_emb = g.node("Gather", vec![ep_w, aux1], vec![Attribute::int("axis", 0)], "e_emb");
    let aux_emb = g.node("Add", vec![c_emb, e_emb], vec![], "aux_emb");
    let shape_b_1_d = g.add_i64("s_b_1_d", vec![3], &[b_i64, 1, d]);
    let aux_emb_bc = g.node("Reshape", vec![aux_emb, shape_b_1_d], vec![], "aux_bc");
    let mut x = g.node("Add", vec![x_sq, aux_emb_bc], vec![], "x_init");

    let s_b64_d = g.add_i64("s_b64_d", vec![2], &[-1, d]);
    if opts.flat_2d_stream {
        // Keep residual stream 2D [B*64, 96] across all 8 layers!
        x = g.node("Reshape", vec![x, s_b64_d.clone()], vec![], "x_2d");
    }

    let use_f16_compute = opts.block_precision == BlockPrecision::F16Compute;
    if use_f16_compute {
        x = g.node("Cast", vec![x], vec![Attribute::int("to", crate::onnx_proto::ONNX_FLOAT16 as i64)], "x_f16");
    }

    let blk_eps = if use_f16_compute { g.add_f16("eps16", vec![], &[1e-5]) } else { eps_f32.clone() };
    let blk_half = if use_f16_compute { g.add_f16("half16", vec![], &[0.5]) } else { half_f32.clone() };
    let blk_one = if use_f16_compute { g.add_f16("one16", vec![], &[1.0]) } else { one_f32.clone() };
    let blk_inv_sqrt2 = if use_f16_compute {
        g.add_f16("inv_sqrt2_16", vec![], &[std::f32::consts::FRAC_1_SQRT_2])
    } else {
        inv_sqrt2_f32.clone()
    };
    let blk_gelu_k = if use_f16_compute { g.add_f16("gelu_k16", vec![], &[1.702]) } else { gelu_quick_k.clone() };

    // Shared GAB templates weights [16, 4096] + bias [4096]
    let (tmpl_w, tmpl_b) = if let (Some(tw), Some(tb)) = (&w.templates_w, &w.templates_b) {
        let tw_t = tw.transpose_2d();
        let wt_name = add_weight_tensor(
            &mut g,
            "templates_wt",
            vec![cfg.gab_templates as i64, 4096],
            &tw_t.data,
            opts.block_precision,
        );
        let b_name = add_weight_tensor(&mut g, "templates_b", vec![4096], &tb.data, opts.block_precision);
        (Some(wt_name), Some(b_name))
    } else {
        (None, None)
    };

    let shared_gab_pool_mat = if cfg.gab && opts.gab_matmul_pool && !opts.fold_weights {
        let pool = cfg.gab_pool;
        let chunk = cfg.dim / pool;
        let mut mat = vec![0.0f32; cfg.dim * pool];
        let val = 1.0 / (chunk as f32);
        for p in 0..pool {
            for c in 0..chunk {
                mat[(p * chunk + c) * pool + p] = val;
            }
        }
        Some(add_weight_tensor(&mut g, "gab_pool_mat", vec![d, pool as i64], &mat, opts.block_precision))
    } else {
        None
    };

    let attn_scale_scalar = if !opts.fold_weights {
        Some(add_block_const(&mut g, "attn_scale", vec![], &[(cfg.head_dim() as f32).powf(-0.5)], use_f16_compute))
    } else {
        None
    };

    // Reusable shape tensors
    let s_mlp_split = g.add_i64("split_mlp", vec![2], &[hid, hid]);
    let s_b_64_d = g.add_i64("s_b_64_d", vec![3], &[b_i64, 64, d]);
    let s_b_64_3_h_hd = g.add_i64("s_b_64_3_h_hd", vec![5], &[b_i64, 64, 3, h, hd]);
    let s_b64_3_d = g.add_i64("s_b64_3_d", vec![3], &[-1, 3, d]);
    let s_b_64_3_d = g.add_i64("s_b_64_3_d", vec![4], &[b_i64, 64, 3, d]);
    let s_b_64_h_hd = g.add_i64("s_b_64_h_hd", vec![4], &[b_i64, 64, h, hd]);
    let s_b64_h_hd = g.add_i64("s_b64_h_hd", vec![3], &[-1, h, hd]);
    let s_b64_2_hid = g.add_i64("s_b64_2_hid", vec![3], &[-1, 2, hid]);
    let s_b_64_2_hid = g.add_i64("s_b_64_2_hid", vec![4], &[b_i64, 64, 2, hid]);
    let s_gab_pool_in = g.add_i64("s_b_64_p_c", vec![4], &[b_i64, 64, cfg.gab_pool as i64, (cfg.dim / cfg.gab_pool) as i64]);
    let s_gab_flat = g.add_i64("s_b_256", vec![2], &[b_i64, (64 * cfg.gab_pool) as i64]);
    let s_gab_mix_2d = g.add_i64("s_bh_t", vec![2], &[-1, cfg.gab_templates as i64]);
    let s_gab_mix = g.add_i64("s_b_h_t", vec![3], &[b_i64, h, cfg.gab_templates as i64]);
    let s_gab_bias = g.add_i64("s_b_h_64_64", vec![4], &[b_i64, h, 64, 64]);
    let s_bh_4096 = g.add_i64("s_bh_4096", vec![2], &[-1, 4096]);
    let s_b_64_pd = g.add_i64("s_b_64_pd", vec![3], &[b_i64, 64, cfg.policy_dim as i64]);

    // Transformer blocks
    for (bi, blk) in w.blocks.iter().enumerate() {
        let p = format!("b{bi}");

        // 1. Pre-attention RMSNorm (on 2D [B*64, 96] if flat_2d_stream!)
        let fold_n1 = opts.fold_weights && (opts.gab_matmul_pool || !cfg.gab);
        let y = if fold_n1 {
            emit_rmsnorm_unit(&mut g, &x, &blk_eps, &format!("{p}_y"))
        } else {
            let n1_w = add_block_const(&mut g, &format!("{p}_n1"), vec![d], &blk.n1_w.data, use_f16_compute);
            emit_rmsnorm(&mut g, &x, &n1_w, &blk_eps, &format!("{p}_y"))
        };

        let qkv_w_eff = if fold_n1 {
            fold_input_scale(&blk.qkv_w, &blk.n1_w.data)
        } else {
            blk.qkv_w.clone()
        };
        let qkv = emit_linear(&mut g, &y, &qkv_w_eff, None, opts.block_precision, &format!("{p}_qkv"));

        // Q, K, V extraction + QK-norm
        let (q, k_t, v) = if opts.flat_qk_mul && opts.fold_weights {
            let (q_96, k_96, v_96) = if opts.flat_2d_stream {
                // [B*64, 288] -> [B*64, 3, 96] -> Gather(axis=1) -> [B*64, 96]
                let r3 = g.node("Reshape", vec![qkv, s_b64_3_d.clone()], vec![], &format!("{p}_r3"));
                let q9 = g.node("Gather", vec![r3.clone(), idx0.clone()], vec![Attribute::int("axis", 1)], &format!("{p}_q96"));
                let k9 = g.node("Gather", vec![r3.clone(), idx1.clone()], vec![Attribute::int("axis", 1)], &format!("{p}_k96"));
                let v9 = g.node("Gather", vec![r3, idx2.clone()], vec![Attribute::int("axis", 1)], &format!("{p}_v96"));
                (q9, k9, v9)
            } else {
                let r4 = g.node("Reshape", vec![qkv, s_b_64_3_d.clone()], vec![], &format!("{p}_r4"));
                let q9 = g.node("Gather", vec![r4.clone(), idx0.clone()], vec![Attribute::int("axis", 2)], &format!("{p}_q96"));
                let k9 = g.node("Gather", vec![r4.clone(), idx1.clone()], vec![Attribute::int("axis", 2)], &format!("{p}_k96"));
                let v9 = g.node("Gather", vec![r4, idx2.clone()], vec![Attribute::int("axis", 2)], &format!("{p}_v96"));
                (q9, k9, v9)
            };

            // Q: RMSNorm_unit over head_dim=24 -> 2D Mul [B*64, 96] * [1, 96] -> [B, 4, 64, 24]
            let q_3d = g.node("Reshape", vec![q_96, s_b64_h_hd.clone()], vec![], &format!("{p}_q3d"));
            let q_u = emit_rmsnorm_unit(&mut g, &q_3d, &blk_eps, &format!("{p}_qu"));
            let q_2d = g.node("Reshape", vec![q_u, s_b64_d.clone()], vec![], &format!("{p}_q2d"));
            let scale = (cfg.head_dim() as f32).powf(-0.5);
            let mut qk_tiled = Vec::with_capacity(cfg.dim);
            for _ in 0..cfg.heads {
                for (&qw, &kw) in blk.qn_w.data.iter().zip(blk.kn_w.data.iter()) {
                    qk_tiled.push(qw * kw * scale);
                }
            }
            let qk_w96 = add_block_const(&mut g, &format!("{p}_qkw96"), vec![1, d], &qk_tiled, use_f16_compute);
            let q_s2d = g.node("Mul", vec![q_2d, qk_w96], vec![], &format!("{p}_qs2d"));
            let q_s4d = g.node("Reshape", vec![q_s2d, s_b_64_h_hd.clone()], vec![], &format!("{p}_qs4d"));
            let q_t = g.node("Transpose", vec![q_s4d], vec![Attribute::ints("perm", vec![0, 2, 1, 3])], &format!("{p}_qt"));

            // K: RMSNorm_unit over head_dim=24 -> [B, 4, 24, 64]
            let k_4d = g.node("Reshape", vec![k_96, s_b_64_h_hd.clone()], vec![], &format!("{p}_k4d"));
            let k_u = emit_rmsnorm_unit(&mut g, &k_4d, &blk_eps, &format!("{p}_ku"));
            let k_t = g.node("Transpose", vec![k_u], vec![Attribute::ints("perm", vec![0, 2, 3, 1])], &format!("{p}_kt"));

            // V: [B, 4, 64, 24]
            let v_4d = g.node("Reshape", vec![v_96, s_b_64_h_hd.clone()], vec![], &format!("{p}_v4d"));
            let v_t = g.node("Transpose", vec![v_4d], vec![Attribute::ints("perm", vec![0, 2, 1, 3])], &format!("{p}_vt"));
            (q_t, k_t, v_t)
        } else {
            let r5 = g.node("Reshape", vec![qkv, s_b_64_3_h_hd.clone()], vec![], &format!("{p}_r5"));
            let t5 = g.node("Transpose", vec![r5], vec![Attribute::ints("perm", vec![2, 0, 3, 1, 4])], &format!("{p}_t5"));
            let q_r = g.node("Gather", vec![t5.clone(), idx0.clone()], vec![Attribute::int("axis", 0)], &format!("{p}_qraw"));
            let k_r = g.node("Gather", vec![t5.clone(), idx1.clone()], vec![Attribute::int("axis", 0)], &format!("{p}_kraw"));
            let v_r = g.node("Gather", vec![t5, idx2.clone()], vec![Attribute::int("axis", 0)], &format!("{p}_vraw"));
            if opts.fold_weights {
                let scale = (cfg.head_dim() as f32).powf(-0.5);
                let qk_combined: Vec<f32> = blk
                    .qn_w
                    .data
                    .iter()
                    .zip(blk.kn_w.data.iter())
                    .map(|(&q_w, &k_w)| q_w * k_w * scale)
                    .collect();
                let qk_w = add_block_const(&mut g, &format!("{p}_qkw"), vec![hd], &qk_combined, use_f16_compute);
                let q_n = emit_rmsnorm(&mut g, &q_r, &qk_w, &blk_eps, &format!("{p}_qn"));
                let k_u = emit_rmsnorm_unit(&mut g, &k_r, &blk_eps, &format!("{p}_kn"));
                let kt = g.node("Transpose", vec![k_u], vec![Attribute::ints("perm", vec![0, 1, 3, 2])], &format!("{p}_kt"));
                (q_n, kt, v_r)
            } else {
                let qn_w = add_block_const(&mut g, &format!("{p}_qn"), vec![hd], &blk.qn_w.data, use_f16_compute);
                let kn_w = add_block_const(&mut g, &format!("{p}_kn"), vec![hd], &blk.kn_w.data, use_f16_compute);
                let q_n = emit_rmsnorm(&mut g, &q_r, &qn_w, &blk_eps, &format!("{p}_qn"));
                let k_n = emit_rmsnorm(&mut g, &k_r, &kn_w, &blk_eps, &format!("{p}_kn"));
                let kt = g.node("Transpose", vec![k_n], vec![Attribute::ints("perm", vec![0, 1, 3, 2])], &format!("{p}_kt"));
                (q_n, kt, v_r)
            }
        };

        // Attention scores = q @ k^T (* scale if not folded) + bias
        let mut scores = g.node("MatMul", vec![q, k_t], vec![], &format!("{p}_qk"));
        if let Some(sc) = &attn_scale_scalar {
            scores = g.node("Mul", vec![scores, sc.clone()], vec![], &format!("{p}_qks"));
        }

        if let (Some(gab), Some(tw), Some(tb)) = (&blk.gab, &tmpl_w, &tmpl_b) {
            let z_pooled = if opts.gab_matmul_pool {
                let pmat = if fold_n1 {
                    let pool = cfg.gab_pool;
                    let chunk = cfg.dim / pool;
                    let mut mat = vec![0.0f32; cfg.dim * pool];
                    let inv_chunk = 1.0 / (chunk as f32);
                    for pp in 0..pool {
                        for c in 0..chunk {
                            let idx = pp * chunk + c;
                            mat[idx * pool + pp] = blk.n1_w.data[idx] * inv_chunk;
                        }
                    }
                    add_weight_tensor(&mut g, &format!("{p}_gpmat"), vec![d, pool as i64], &mat, opts.block_precision)
                } else {
                    shared_gab_pool_mat.clone().unwrap()
                };
                let zp = g.node("MatMul", vec![y.clone(), pmat], vec![], &format!("{p}_gp"));
                g.node("Reshape", vec![zp, s_gab_flat.clone()], vec![], &format!("{p}_gf"))
            } else {
                let zr = g.node("Reshape", vec![y.clone(), s_gab_pool_in.clone()], vec![], &format!("{p}_gr"));
                let zm = g.node(
                    "ReduceMean",
                    vec![zr],
                    vec![Attribute::ints("axes", vec![-1]), Attribute::int("keepdims", 0)],
                    &format!("{p}_gm"),
                );
                g.node("Reshape", vec![zm, s_gab_flat.clone()], vec![], &format!("{p}_gf"))
            };

            let z1 = emit_linear(&mut g, &z_pooled, &gab.compress_w, Some(&gab.compress_b), opts.block_precision, &format!("{p}_gcomp"));
            let z1 = emit_gelu(&mut g, &z1, opts.gelu, &blk_half, &blk_one, &blk_inv_sqrt2, &blk_gelu_k, &format!("{p}_gg1"));
            let n1w = add_block_const(&mut g, &format!("{p}_gn1w"), vec![cfg.gab_hidden as i64], &gab.norm1_w.data, use_f16_compute);
            let n1b = add_block_const(&mut g, &format!("{p}_gn1b"), vec![cfg.gab_hidden as i64], &gab.norm1_b.data, use_f16_compute);
            let z1 = emit_layernorm(&mut g, &z1, &n1w, &n1b, &blk_eps, &format!("{p}_gn1"));

            let z2 = emit_linear(&mut g, &z1, &gab.mix_w, Some(&gab.mix_b), opts.block_precision, &format!("{p}_gmix"));
            let z2 = emit_gelu(&mut g, &z2, opts.gelu, &blk_half, &blk_one, &blk_inv_sqrt2, &blk_gelu_k, &format!("{p}_gg2"));
            let z2_shape = if opts.flat_2d_stream { s_gab_mix_2d.clone() } else { s_gab_mix.clone() };
            let z2 = g.node("Reshape", vec![z2, z2_shape], vec![], &format!("{p}_gmr"));
            let n2w = add_block_const(&mut g, &format!("{p}_gn2w"), vec![cfg.gab_templates as i64], &gab.norm2_w.data, use_f16_compute);
            let n2b = add_block_const(&mut g, &format!("{p}_gn2b"), vec![cfg.gab_templates as i64], &gab.norm2_b.data, use_f16_compute);
            let z2 = emit_layernorm(&mut g, &z2, &n2w, &n2b, &blk_eps, &format!("{p}_gn2"));

            let b_mm = g.node("MatMul", vec![z2, tw.clone()], vec![], &format!("{p}_gtmm"));
            let b_add = g.node("Add", vec![b_mm, tb.clone()], vec![], &format!("{p}_gtb"));

            if opts.flat_2d_stream {
                // Both scores and b_add are 2D [B*4, 4096]!
                let s_flat = g.node("Reshape", vec![scores, s_bh_4096.clone()], vec![], &format!("{p}_sf"));
                let s_sum = g.node("Add", vec![s_flat, b_add], vec![], &format!("{p}_qkb"));
                scores = g.node("Reshape", vec![s_sum, s_gab_bias.clone()], vec![], &format!("{p}_s4d"));
            } else {
                let bias = g.node("Reshape", vec![b_add, s_gab_bias.clone()], vec![], &format!("{p}_gbias"));
                scores = g.node("Add", vec![scores, bias], vec![], &format!("{p}_qkb"));
            }
        }

        let probs = g.node("Softmax", vec![scores], vec![Attribute::int("axis", -1)], &format!("{p}_sm"));
        let attn = g.node("MatMul", vec![probs, v], vec![], &format!("{p}_av"));
        let attn_t = g.node("Transpose", vec![attn], vec![Attribute::ints("perm", vec![0, 2, 1, 3])], &format!("{p}_at"));
        let attn_out_shape = if opts.flat_2d_stream { s_b64_d.clone() } else { s_b_64_d.clone() };
        let attn_f = g.node("Reshape", vec![attn_t, attn_out_shape], vec![], &format!("{p}_af"));
        let proj = emit_linear(&mut g, &attn_f, &blk.proj_w, None, opts.block_precision, &format!("{p}_proj"));
        x = g.node("Add", vec![x, proj], vec![], &format!("{p}_x1"));

        // 2. SwiGLU MLP (all 2D [B*64, ...] when flat_2d_stream!)
        let (h_in, up_w_eff) = if opts.fold_weights {
            (
                emit_rmsnorm_unit(&mut g, &x, &blk_eps, &format!("{p}_hin")),
                fold_input_scale(&blk.up_w, &blk.n2_w.data),
            )
        } else {
            let n2_w = add_block_const(&mut g, &format!("{p}_n2"), vec![d], &blk.n2_w.data, use_f16_compute);
            (
                emit_rmsnorm(&mut g, &x, &n2_w, &blk_eps, &format!("{p}_hin")),
                blk.up_w.clone(),
            )
        };
        let up = emit_linear(&mut g, &h_in, &up_w_eff, None, opts.block_precision, &format!("{p}_up"));
        let (gate, val) = if opts.fuse_up_gemm {
            if opts.flat_2d_stream {
                // [B*64, 384] -> [B*64, 2, 192] -> Gather(axis=1) -> [B*64, 192] (clean 2D!)
                let up3 = g.node("Reshape", vec![up, s_b64_2_hid.clone()], vec![], &format!("{p}_up3"));
                let g_t = g.node("Gather", vec![up3.clone(), idx0.clone()], vec![Attribute::int("axis", 1)], &format!("{p}_g"));
                let u_t = g.node("Gather", vec![up3, idx1.clone()], vec![Attribute::int("axis", 1)], &format!("{p}_u"));
                (g_t, u_t)
            } else {
                let up4 = g.node("Reshape", vec![up, s_b_64_2_hid.clone()], vec![], &format!("{p}_up4"));
                let g_t = g.node("Gather", vec![up4.clone(), idx0.clone()], vec![Attribute::int("axis", 2)], &format!("{p}_g"));
                let u_t = g.node("Gather", vec![up4, idx1.clone()], vec![Attribute::int("axis", 2)], &format!("{p}_u"));
                (g_t, u_t)
            }
        } else {
            let gate = g.fresh(&format!("{p}_g"));
            let val = g.fresh(&format!("{p}_u"));
            g.node_named_out(
                "Split",
                vec![up, s_mlp_split.clone()],
                vec![gate.clone(), val.clone()],
                vec![Attribute::int("axis", -1)],
            );
            (gate, val)
        };
        let sig_g = g.node("Sigmoid", vec![gate.clone()], vec![], &format!("{p}_sg"));
        let silu_g = g.node("Mul", vec![gate, sig_g], vec![], &format!("{p}_silu"));
        let gated = g.node("Mul", vec![silu_g, val], vec![], &format!("{p}_gated"));
        let down = emit_linear(&mut g, &gated, &blk.down_w, None, opts.block_precision, &format!("{p}_down"));
        x = g.node("Add", vec![x, down], vec![], &format!("{p}_x2"));
    }

    // Output heads always run in F32
    if use_f16_compute {
        x = g.node("Cast", vec![x], vec![Attribute::int("to", ONNX_FLOAT as i64)], "x_f32");
    }

    let (x, pq_w_use, pq_b_use, pk_w_use, v1_w_use) = if opts.fold_weights {
        let pscale = (cfg.policy_dim as f32).powf(-0.5);
        let pq_w_scaled = fold_input_scale(&w.pq_w, &w.norm_w.data);
        let pq_w_final = TensorF32 {
            shape: pq_w_scaled.shape,
            data: pq_w_scaled.data.iter().map(|&v| v * pscale).collect(),
        };
        let pq_b_final = TensorF32 {
            shape: w.pq_b.shape.clone(),
            data: w.pq_b.data.iter().map(|&v| v * pscale).collect(),
        };
        let pk_w_final = fold_input_scale(&w.pk_w, &w.norm_w.data);
        let v1_w_final = fold_input_scale(&w.v1_w, &w.norm_w.data);
        (
            emit_rmsnorm_unit(&mut g, &x, &eps_f32, "x_norm"),
            pq_w_final,
            pq_b_final,
            pk_w_final,
            v1_w_final,
        )
    } else {
        let norm_w = g.add_f32("norm_w", vec![d], &w.norm_w.data);
        (
            emit_rmsnorm(&mut g, &x, &norm_w, &eps_f32, "x_norm"),
            w.pq_w.clone(),
            w.pq_b.clone(),
            w.pk_w.clone(),
            w.v1_w.clone(),
        )
    };

    // Policy head
    let mut pq = emit_linear(&mut g, &x, &pq_w_use, Some(&pq_b_use), BlockPrecision::F32, "pq");
    let mut pk = emit_linear(&mut g, &x, &pk_w_use, Some(&w.pk_b), BlockPrecision::F32, "pk");
    if opts.flat_2d_stream {
        pq = g.node("Reshape", vec![pq, s_b_64_pd.clone()], vec![], "pq_3d");
        pk = g.node("Reshape", vec![pk, s_b_64_pd], vec![], "pk_3d");
    }
    let pk_t = g.node("Transpose", vec![pk], vec![Attribute::ints("perm", vec![0, 2, 1])], "pk_t");
    let mut pol = g.node("MatMul", vec![pq, pk_t], vec![], "pol_mm");
    if !opts.fold_weights {
        let pscale = g.add_f32("pscale", vec![], &[(cfg.policy_dim as f32).powf(-0.5)]);
        pol = g.node("Mul", vec![pol, pscale], vec![], "pol_sc");
    }
    let s_pol_out = g.add_i64("s_pol_out", vec![2], &[b_i64, 4096]);
    g.node_named_out("Reshape", vec![pol, s_pol_out], vec!["policy".to_string()], vec![]);

    // Value head
    let v1 = emit_linear(&mut g, &x, &v1_w_use, Some(&w.v1_b), BlockPrecision::F32, "v1");
    let v1 = emit_gelu(&mut g, &v1, opts.gelu, &half_f32, &one_f32, &inv_sqrt2_f32, &gelu_quick_k, "v1g");
    let s_v_flat = g.add_i64("s_v_flat", vec![2], &[b_i64, (64 * cfg.value_dim) as i64]);
    let v1_flat = g.node("Reshape", vec![v1, s_v_flat], vec![], "v1_flat");
    let v2 = emit_linear(&mut g, &v1_flat, &w.v2_w, Some(&w.v2_b), BlockPrecision::F32, "v2");
    let v2 = emit_gelu(&mut g, &v2, opts.gelu, &half_f32, &one_f32, &inv_sqrt2_f32, &gelu_quick_k, "v2g");
    let v3 = emit_linear(&mut g, &v2, &w.v3_w, Some(&w.v3_b), BlockPrecision::F32, "v3");
    let s_val_out = g.add_i64("s_val_out", vec![1], &[b_i64]);
    if opts.value_sigmoid {
        let v3_r = g.node("Reshape", vec![v3, s_val_out], vec![], "val_logit");
        g.node_named_out("Sigmoid", vec![v3_r], vec!["value".to_string()], vec![]);
    } else {
        g.node_named_out("Reshape", vec![v3, s_val_out], vec!["value".to_string()], vec![]);
    }

    g.encode_model(17)
}

fn add_block_const(g: &mut GraphBuilder, prefix: &str, dims: Vec<i64>, data: &[f32], use_f16: bool) -> String {
    if use_f16 {
        g.add_f16(prefix, dims, data)
    } else {
        g.add_f32(prefix, dims, data)
    }
}

fn add_weight_tensor(
    g: &mut GraphBuilder,
    prefix: &str,
    dims: Vec<i64>,
    data: &[f32],
    precision: BlockPrecision,
) -> String {
    match precision {
        BlockPrecision::F32 | BlockPrecision::Int8Dynamic => g.add_f32(prefix, dims, data),
        BlockPrecision::F16Compute => g.add_f16(prefix, dims, data),
        BlockPrecision::F16Storage => {
            let raw = g.add_f16(&format!("{prefix}_f16"), dims, data);
            g.node("Cast", vec![raw], vec![Attribute::int("to", ONNX_FLOAT as i64)], prefix)
        }
    }
}

fn emit_linear(
    g: &mut GraphBuilder,
    x: &str,
    weight: &TensorF32, // [out_dim, in_dim]
    bias: Option<&TensorF32>,
    precision: BlockPrecision,
    prefix: &str,
) -> String {
    let wt = weight.transpose_2d(); // [in_dim, out_dim]
    let in_dim = wt.shape[0] as i64;
    let out_dim = wt.shape[1] as i64;

    let mm = match precision {
        BlockPrecision::F32 | BlockPrecision::F16Storage => {
            let w_name = add_weight_tensor(g, &format!("{prefix}_wt"), vec![in_dim, out_dim], &wt.data, precision);
            g.node("MatMul", vec![x.to_string(), w_name], vec![], &format!("{prefix}_mm"))
        }
        BlockPrecision::F16Compute => {
            let w_name = g.add_f16(&format!("{prefix}_wt"), vec![in_dim, out_dim], &wt.data);
            g.node("MatMul", vec![x.to_string(), w_name], vec![], &format!("{prefix}_mm"))
        }
        BlockPrecision::Int8Dynamic => {
            let mut scales = vec![0.0f32; out_dim as usize];
            let mut qdata = vec![0i8; (in_dim * out_dim) as usize];
            for o in 0..(out_dim as usize) {
                let mut max_abs = 0.0f32;
                for i in 0..(in_dim as usize) {
                    let v = wt.data[i * (out_dim as usize) + o].abs();
                    if v > max_abs {
                        max_abs = v;
                    }
                }
                let scale = if max_abs > 1e-8 { max_abs / 127.0 } else { 1.0 };
                scales[o] = scale;
                let inv = 1.0 / scale;
                for i in 0..(in_dim as usize) {
                    let q = (wt.data[i * (out_dim as usize) + o] * inv).round().clamp(-127.0, 127.0) as i8;
                    qdata[i * (out_dim as usize) + o] = q;
                }
            }
            let x_q = g.fresh(&format!("{prefix}_xq"));
            let x_scale = g.fresh(&format!("{prefix}_xs"));
            let x_zp = g.fresh(&format!("{prefix}_xzp"));
            g.node_named_out(
                "DynamicQuantizeLinear",
                vec![x.to_string()],
                vec![x_q.clone(), x_scale.clone(), x_zp.clone()],
                vec![],
            );
            let w_q = g.add_i8(&format!("{prefix}_wq"), vec![in_dim, out_dim], &qdata);
            let w_zp = g.add_i8(&format!("{prefix}_wzp"), vec![], &[0]);
            let w_scale = g.add_f32(&format!("{prefix}_ws"), vec![out_dim], &scales);
            let mm_i32 = g.node("MatMulInteger", vec![x_q, w_q, x_zp, w_zp], vec![], &format!("{prefix}_mmi32"));
            let mm_f32 = g.node("Cast", vec![mm_i32], vec![Attribute::int("to", ONNX_FLOAT as i64)], &format!("{prefix}_mmf32"));
            let total_scale = g.node("Mul", vec![x_scale, w_scale], vec![], &format!("{prefix}_ts"));
            g.node("Mul", vec![mm_f32, total_scale], vec![], &format!("{prefix}_mm"))
        }
    };

    if let Some(b) = bias {
        let b_name = add_weight_tensor(g, &format!("{prefix}_b"), vec![out_dim], &b.data, precision);
        g.node("Add", vec![mm, b_name], vec![], prefix)
    } else {
        mm
    }
}

fn emit_rmsnorm_unit(g: &mut GraphBuilder, x: &str, eps: &str, prefix: &str) -> String {
    let x2 = g.node("Mul", vec![x.to_string(), x.to_string()], vec![], &format!("{prefix}_sq"));
    let mean = g.node(
        "ReduceMean",
        vec![x2],
        vec![Attribute::ints("axes", vec![-1]), Attribute::int("keepdims", 1)],
        &format!("{prefix}_ms"),
    );
    let var_eps = g.node("Add", vec![mean, eps.to_string()], vec![], &format!("{prefix}_ve"));
    let rms = g.node("Sqrt", vec![var_eps], vec![], &format!("{prefix}_rms"));
    g.node("Div", vec![x.to_string(), rms], vec![], prefix)
}

fn emit_rmsnorm(g: &mut GraphBuilder, x: &str, weight: &str, eps: &str, prefix: &str) -> String {
    let norm = emit_rmsnorm_unit(g, x, eps, &format!("{prefix}_u"));
    g.node("Mul", vec![norm, weight.to_string()], vec![], prefix)
}

fn emit_layernorm(g: &mut GraphBuilder, x: &str, weight: &str, bias: &str, _eps: &str, prefix: &str) -> String {
    g.node(
        "LayerNormalization",
        vec![x.to_string(), weight.to_string(), bias.to_string()],
        vec![Attribute::int("axis", -1), Attribute::float("epsilon", 1e-5)],
        prefix,
    )
}

#[allow(clippy::too_many_arguments)]
fn emit_gelu(
    g: &mut GraphBuilder,
    x: &str,
    mode: GeluMode,
    half: &str,
    one: &str,
    inv_sqrt2: &str,
    quick_k: &str,
    prefix: &str,
) -> String {
    match mode {
        GeluMode::ExactErf => {
            let scaled = g.node("Mul", vec![x.to_string(), inv_sqrt2.to_string()], vec![], &format!("{prefix}_s"));
            let erf = g.node("Erf", vec![scaled], vec![], &format!("{prefix}_erf"));
            let one_p = g.node("Add", vec![erf, one.to_string()], vec![], &format!("{prefix}_p1"));
            let hx = g.node("Mul", vec![x.to_string(), half.to_string()], vec![], &format!("{prefix}_hx"));
            g.node("Mul", vec![hx, one_p], vec![], prefix)
        }
        GeluMode::QuickSigmoid => {
            let kx = g.node("Mul", vec![x.to_string(), quick_k.to_string()], vec![], &format!("{prefix}_kx"));
            let sig = g.node("Sigmoid", vec![kx], vec![], &format!("{prefix}_sig"));
            g.node("Mul", vec![x.to_string(), sig], vec![], prefix)
        }
    }
}
