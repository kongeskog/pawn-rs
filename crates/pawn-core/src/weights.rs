use half::bf16;
use safetensors::{Dtype, SafeTensors};
use thiserror::Error;

use crate::config::PawnConfig;

#[derive(Debug, Error)]
pub enum WeightsError {
    #[error("safetensors error: {0}")]
    SafeTensors(#[from] safetensors::SafeTensorError),
    #[error("config json error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("missing tensor: {0}")]
    MissingTensor(String),
    #[error("unsupported dtype {dtype:?} for tensor {name}")]
    UnsupportedDtype { name: String, dtype: Dtype },
    #[error("unexpected shape for {name}: expected {expected:?}, got {actual:?}")]
    UnexpectedShape {
        name: String,
        expected: Vec<usize>,
        actual: Vec<usize>,
    },
}

#[derive(Debug, Clone)]
pub struct TensorF32 {
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

impl TensorF32 {
    pub fn transpose_2d(&self) -> Self {
        assert_eq!(self.shape.len(), 2);
        let (rows, cols) = (self.shape[0], self.shape[1]);
        let mut out = vec![0.0f32; rows * cols];
        for r in 0..rows {
            for c in 0..cols {
                out[c * rows + r] = self.data[r * cols + c];
            }
        }
        Self {
            shape: vec![cols, rows],
            data: out,
        }
    }
}

#[derive(Debug, Clone)]
pub struct GabWeights {
    pub compress_w: TensorF32, // [gab_hidden, 64 * gab_pool]
    pub compress_b: TensorF32, // [gab_hidden]
    pub norm1_w: TensorF32,    // [gab_hidden]
    pub norm1_b: TensorF32,    // [gab_hidden]
    pub mix_w: TensorF32,      // [heads * gab_templates, gab_hidden]
    pub mix_b: TensorF32,      // [heads * gab_templates]
    pub norm2_w: TensorF32,    // [gab_templates]
    pub norm2_b: TensorF32,    // [gab_templates]
}

#[derive(Debug, Clone)]
pub struct BlockWeights {
    pub n1_w: TensorF32,   // [dim]
    pub qkv_w: TensorF32,  // [3 * dim, dim]
    pub qn_w: TensorF32,   // [head_dim]
    pub kn_w: TensorF32,   // [head_dim]
    pub proj_w: TensorF32, // [dim, dim]
    pub gab: Option<GabWeights>,
    pub n2_w: TensorF32,   // [dim]
    pub up_w: TensorF32,   // [2 * mlp_hidden, dim]
    pub down_w: TensorF32, // [dim, mlp_hidden]
}

#[derive(Debug, Clone)]
pub struct PawnWeights {
    pub cfg: PawnConfig,
    pub piece_w: TensorF32,            // [13, dim]
    pub square: TensorF32,             // [64, dim]
    pub castle_w: TensorF32,           // [16, dim]
    pub ep_w: TensorF32,               // [9, dim]
    pub templates_w: Option<TensorF32>, // [4096, gab_templates]
    pub templates_b: Option<TensorF32>, // [4096]
    pub blocks: Vec<BlockWeights>,
    pub norm_w: TensorF32, // [dim]
    pub pq_w: TensorF32,   // [policy_dim, dim]
    pub pq_b: TensorF32,   // [policy_dim]
    pub pk_w: TensorF32,   // [policy_dim, dim]
    pub pk_b: TensorF32,   // [policy_dim]
    pub v1_w: TensorF32,   // [value_dim, dim]
    pub v1_b: TensorF32,   // [value_dim]
    pub v2_w: TensorF32,   // [64, 64 * value_dim]
    pub v2_b: TensorF32,   // [64]
    pub v3_w: TensorF32,   // [1, 64]
    pub v3_b: TensorF32,   // [1]
}

fn load_tensor(st: &SafeTensors<'_>, name: &str, expected: &[usize]) -> Result<TensorF32, WeightsError> {
    let view = st
        .tensor(name)
        .map_err(|_| WeightsError::MissingTensor(name.to_string()))?;
    let shape = view.shape().to_vec();
    if shape != expected {
        return Err(WeightsError::UnexpectedShape {
            name: name.to_string(),
            expected: expected.to_vec(),
            actual: shape,
        });
    }
    let bytes = view.data();
    let data = match view.dtype() {
        Dtype::F32 => bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect(),
        Dtype::BF16 => bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| bf16::from_le_bytes(c).to_f32())
            .collect(),
        Dtype::F16 => bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| half::f16::from_le_bytes(c).to_f32())
            .collect(),
        other => {
            return Err(WeightsError::UnsupportedDtype {
                name: name.to_string(),
                dtype: other,
            });
        }
    };
    Ok(TensorF32 { shape, data })
}

impl PawnWeights {
    pub fn from_bytes(config_json: &str, safetensors_bytes: &[u8]) -> Result<Self, WeightsError> {
        let cfg = PawnConfig::from_json_str(config_json)?;
        let st = SafeTensors::deserialize(safetensors_bytes)?;
        let d = cfg.dim;
        let hd = cfg.head_dim();
        let hid = cfg.mlp_hidden();

        let piece_w = load_tensor(&st, "piece.weight", &[13, d])?;
        let square = load_tensor(&st, "square", &[64, d])?;
        let castle_w = load_tensor(&st, "castle.weight", &[16, d])?;
        let ep_w = load_tensor(&st, "ep.weight", &[9, d])?;

        let (templates_w, templates_b) = if cfg.gab {
            (
                Some(load_tensor(&st, "templates.weight", &[4096, cfg.gab_templates])?),
                Some(load_tensor(&st, "templates.bias", &[4096])?),
            )
        } else {
            (None, None)
        };

        let mut blocks = Vec::with_capacity(cfg.layers);
        for i in 0..cfg.layers {
            let p = format!("blocks.{i}");
            let gab = if cfg.gab {
                Some(GabWeights {
                    compress_w: load_tensor(&st, &format!("{p}.gab.compress.weight"), &[cfg.gab_hidden, 64 * cfg.gab_pool])?,
                    compress_b: load_tensor(&st, &format!("{p}.gab.compress.bias"), &[cfg.gab_hidden])?,
                    norm1_w: load_tensor(&st, &format!("{p}.gab.norm1.weight"), &[cfg.gab_hidden])?,
                    norm1_b: load_tensor(&st, &format!("{p}.gab.norm1.bias"), &[cfg.gab_hidden])?,
                    mix_w: load_tensor(&st, &format!("{p}.gab.mix.weight"), &[cfg.heads * cfg.gab_templates, cfg.gab_hidden])?,
                    mix_b: load_tensor(&st, &format!("{p}.gab.mix.bias"), &[cfg.heads * cfg.gab_templates])?,
                    norm2_w: load_tensor(&st, &format!("{p}.gab.norm2.weight"), &[cfg.gab_templates])?,
                    norm2_b: load_tensor(&st, &format!("{p}.gab.norm2.bias"), &[cfg.gab_templates])?,
                })
            } else {
                None
            };
            blocks.push(BlockWeights {
                n1_w: load_tensor(&st, &format!("{p}.n1.weight"), &[d])?,
                qkv_w: load_tensor(&st, &format!("{p}.qkv.weight"), &[3 * d, d])?,
                qn_w: load_tensor(&st, &format!("{p}.qn.weight"), &[hd])?,
                kn_w: load_tensor(&st, &format!("{p}.kn.weight"), &[hd])?,
                proj_w: load_tensor(&st, &format!("{p}.proj.weight"), &[d, d])?,
                gab,
                n2_w: load_tensor(&st, &format!("{p}.n2.weight"), &[d])?,
                up_w: load_tensor(&st, &format!("{p}.up.weight"), &[2 * hid, d])?,
                down_w: load_tensor(&st, &format!("{p}.down.weight"), &[d, hid])?,
            });
        }

        Ok(Self {
            piece_w,
            square,
            castle_w,
            ep_w,
            templates_w,
            templates_b,
            blocks,
            norm_w: load_tensor(&st, "norm.weight", &[d])?,
            pq_w: load_tensor(&st, "pq.weight", &[cfg.policy_dim, d])?,
            pq_b: load_tensor(&st, "pq.bias", &[cfg.policy_dim])?,
            pk_w: load_tensor(&st, "pk.weight", &[cfg.policy_dim, d])?,
            pk_b: load_tensor(&st, "pk.bias", &[cfg.policy_dim])?,
            v1_w: load_tensor(&st, "v1.weight", &[cfg.value_dim, d])?,
            v1_b: load_tensor(&st, "v1.bias", &[cfg.value_dim])?,
            v2_w: load_tensor(&st, "v2.weight", &[64, 64 * cfg.value_dim])?,
            v2_b: load_tensor(&st, "v2.bias", &[64])?,
            v3_w: load_tensor(&st, "v3.weight", &[1, 64])?,
            v3_b: load_tensor(&st, "v3.bias", &[1])?,
            cfg,
        })
    }

    pub fn param_count(&self) -> usize {
        let mut total = self.piece_w.data.len()
            + self.square.data.len()
            + self.castle_w.data.len()
            + self.ep_w.data.len()
            + self.norm_w.data.len()
            + self.pq_w.data.len()
            + self.pq_b.data.len()
            + self.pk_w.data.len()
            + self.pk_b.data.len()
            + self.v1_w.data.len()
            + self.v1_b.data.len()
            + self.v2_w.data.len()
            + self.v2_b.data.len()
            + self.v3_w.data.len()
            + self.v3_b.data.len();
        if let Some(t) = &self.templates_w {
            total += t.data.len();
        }
        if let Some(t) = &self.templates_b {
            total += t.data.len();
        }
        for b in &self.blocks {
            total += b.n1_w.data.len()
                + b.qkv_w.data.len()
                + b.qn_w.data.len()
                + b.kn_w.data.len()
                + b.proj_w.data.len()
                + b.n2_w.data.len()
                + b.up_w.data.len()
                + b.down_w.data.len();
            if let Some(g) = &b.gab {
                total += g.compress_w.data.len()
                    + g.compress_b.data.len()
                    + g.norm1_w.data.len()
                    + g.norm1_b.data.len()
                    + g.mix_w.data.len()
                    + g.mix_b.data.len()
                    + g.norm2_w.data.len()
                    + g.norm2_b.data.len();
            }
        }
        total
    }

    /// Exact pure-Rust reference forward pass for a single position (matches pawn/model.py).
    /// Returns `(policy_logits[4096], value_logit)`.
    pub fn reference_forward_single(&self, board: &[i64; 64], aux: &[i64; 2]) -> (Vec<f32>, f32) {
        let d = self.cfg.dim;
        let h = self.cfg.heads;
        let hd = self.cfg.head_dim();
        let hid = self.cfg.mlp_hidden();

        // 1. Embeddings: [64, d]
        let castle_idx = aux[0] as usize;
        let ep_idx = aux[1] as usize;
        let mut x = vec![0.0f32; 64 * d];
        for sq in 0..64 {
            let p = board[sq] as usize;
            for j in 0..d {
                x[sq * d + j] = self.piece_w.data[p * d + j]
                    + self.square.data[sq * d + j]
                    + self.castle_w.data[castle_idx * d + j]
                    + self.ep_w.data[ep_idx * d + j];
            }
        }

        // 2. Transformer blocks
        for blk in &self.blocks {
            let y = rms_norm_rows(&x, 64, d, &blk.n1_w.data, 1e-5);
            let qkv = linear_rows(&y, 64, d, &blk.qkv_w.data, None, 3 * d);

            // Split q, k, v: each [h, 64, hd]
            let mut q = vec![0.0f32; h * 64 * hd];
            let mut k = vec![0.0f32; h * 64 * hd];
            let mut v = vec![0.0f32; h * 64 * hd];
            for sq in 0..64 {
                for hi in 0..h {
                    for j in 0..hd {
                        let dst = (hi * 64 + sq) * hd + j;
                        q[dst] = qkv[sq * 3 * d + hi * hd + j];
                        k[dst] = qkv[sq * 3 * d + d + hi * hd + j];
                        v[dst] = qkv[sq * 3 * d + 2 * d + hi * hd + j];
                    }
                }
            }
            let q = rms_norm_rows(&q, h * 64, hd, &blk.qn_w.data, 1e-5);
            let k = rms_norm_rows(&k, h * 64, hd, &blk.kn_w.data, 1e-5);

            // GAB bias: [h, 64, 64]
            let bias = if let (Some(gab), Some(tw), Some(tb)) = (&blk.gab, &self.templates_w, &self.templates_b) {
                let pool = self.cfg.gab_pool;
                let chunk = d / pool;
                let mut z = vec![0.0f32; 64 * pool];
                for sq in 0..64 {
                    for pi in 0..pool {
                        let mut sum = 0.0f32;
                        for ci in 0..chunk {
                            sum += y[sq * d + pi * chunk + ci];
                        }
                        z[sq * pool + pi] = sum / (chunk as f32);
                    }
                }
                let mut z = linear_rows(&z, 1, 64 * pool, &gab.compress_w.data, Some(&gab.compress_b.data), self.cfg.gab_hidden);
                for val in &mut z {
                    *val = gelu_exact(*val);
                }
                let z = layer_norm_rows(&z, 1, self.cfg.gab_hidden, &gab.norm1_w.data, &gab.norm1_b.data, 1e-5);
                let mut z = linear_rows(&z, 1, self.cfg.gab_hidden, &gab.mix_w.data, Some(&gab.mix_b.data), h * self.cfg.gab_templates);
                for val in &mut z {
                    *val = gelu_exact(*val);
                }
                let z = layer_norm_rows(&z, h, self.cfg.gab_templates, &gab.norm2_w.data, &gab.norm2_b.data, 1e-5);
                Some(linear_rows(&z, h, self.cfg.gab_templates, &tw.data, Some(&tb.data), 4096))
            } else {
                None
            };

            // Scaled dot-product attention
            let scale = (hd as f32).powf(-0.5);
            let mut attn_out = vec![0.0f32; 64 * d];
            for hi in 0..h {
                for sq_i in 0..64 {
                    let mut scores = [0.0f32; 64];
                    let mut max_s = f32::NEG_INFINITY;
                    for sq_j in 0..64 {
                        let mut dot = 0.0f32;
                        let qi = (hi * 64 + sq_i) * hd;
                        let kj = (hi * 64 + sq_j) * hd;
                        for c in 0..hd {
                            dot += q[qi + c] * k[kj + c];
                        }
                        let mut s = dot * scale;
                        if let Some(b) = &bias {
                            s += b[hi * 4096 + sq_i * 64 + sq_j];
                        }
                        scores[sq_j] = s;
                        if s > max_s {
                            max_s = s;
                        }
                    }
                    let mut sum_exp = 0.0f32;
                    for s in &mut scores {
                        *s = (*s - max_s).exp();
                        sum_exp += *s;
                    }
                    let inv = 1.0 / sum_exp;
                    for c in 0..hd {
                        let mut acc = 0.0f32;
                        for sq_j in 0..64 {
                            acc += (scores[sq_j] * inv) * v[(hi * 64 + sq_j) * hd + c];
                        }
                        attn_out[sq_i * d + hi * hd + c] = acc;
                    }
                }
            }

            let proj = linear_rows(&attn_out, 64, d, &blk.proj_w.data, None, d);
            for i in 0..x.len() {
                x[i] += proj[i];
            }

            // SwiGLU MLP
            let h_in = rms_norm_rows(&x, 64, d, &blk.n2_w.data, 1e-5);
            let up = linear_rows(&h_in, 64, d, &blk.up_w.data, None, 2 * hid);
            let mut gated = vec![0.0f32; 64 * hid];
            for sq in 0..64 {
                for c in 0..hid {
                    let g = up[sq * 2 * hid + c];
                    let u = up[sq * 2 * hid + hid + c];
                    let silu_g = g / (1.0 + (-g).exp());
                    gated[sq * hid + c] = silu_g * u;
                }
            }
            let down = linear_rows(&gated, 64, hid, &blk.down_w.data, None, d);
            for i in 0..x.len() {
                x[i] += down[i];
            }
        }

        // 3. Final norm + Policy & Value heads
        let x = rms_norm_rows(&x, 64, d, &self.norm_w.data, 1e-5);
        let pd = self.cfg.policy_dim;
        let pq = linear_rows(&x, 64, d, &self.pq_w.data, Some(&self.pq_b.data), pd);
        let pk = linear_rows(&x, 64, d, &self.pk_w.data, Some(&self.pk_b.data), pd);
        let pscale = (pd as f32).powf(-0.5);
        let mut pol = vec![0.0f32; 4096];
        for i in 0..64 {
            for j in 0..64 {
                let mut dot = 0.0f32;
                for c in 0..pd {
                    dot += pq[i * pd + c] * pk[j * pd + c];
                }
                pol[i * 64 + j] = dot * pscale;
            }
        }

        let vd = self.cfg.value_dim;
        let mut v1 = linear_rows(&x, 64, d, &self.v1_w.data, Some(&self.v1_b.data), vd);
        for val in &mut v1 {
            *val = gelu_exact(*val);
        }
        let mut v2 = linear_rows(&v1, 1, 64 * vd, &self.v2_w.data, Some(&self.v2_b.data), 64);
        for val in &mut v2 {
            *val = gelu_exact(*val);
        }
        let v3 = linear_rows(&v2, 1, 64, &self.v3_w.data, Some(&self.v3_b.data), 1);
        (pol, v3[0])
    }
}

fn rms_norm_rows(x: &[f32], rows: usize, dim: usize, weight: &[f32], eps: f32) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * dim];
    for r in 0..rows {
        let row = &x[r * dim..(r + 1) * dim];
        let mean_sq: f32 = row.iter().map(|&v| v * v).sum::<f32>() / (dim as f32);
        let inv_rms = (mean_sq + eps).sqrt().recip();
        for c in 0..dim {
            out[r * dim + c] = row[c] * inv_rms * weight[c];
        }
    }
    out
}

fn layer_norm_rows(x: &[f32], rows: usize, dim: usize, weight: &[f32], bias: &[f32], eps: f32) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * dim];
    for r in 0..rows {
        let row = &x[r * dim..(r + 1) * dim];
        let mean: f32 = row.iter().sum::<f32>() / (dim as f32);
        let var: f32 = row.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / (dim as f32);
        let inv_std = (var + eps).sqrt().recip();
        for c in 0..dim {
            out[r * dim + c] = (row[c] - mean) * inv_std * weight[c] + bias[c];
        }
    }
    out
}

fn linear_rows(x: &[f32], rows: usize, in_dim: usize, w: &[f32], b: Option<&[f32]>, out_dim: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * out_dim];
    for r in 0..rows {
        for o in 0..out_dim {
            let mut sum = b.map_or(0.0, |bias| bias[o]);
            let w_row = &w[o * in_dim..(o + 1) * in_dim];
            let x_row = &x[r * in_dim..(r + 1) * in_dim];
            for i in 0..in_dim {
                sum += x_row[i] * w_row[i];
            }
            out[r * out_dim + o] = sum;
        }
    }
    out
}

/// Exact GELU using Abramowitz & Stegun erf approximation (max error < 1.5e-7).
fn gelu_exact(x: f32) -> f32 {
    0.5 * x * (1.0 + erff(x * std::f32::consts::FRAC_1_SQRT_2))
}

fn erff(x: f32) -> f32 {
    let sign = if x < 0.0 { -1.0f64 } else { 1.0f64 };
    let a = (x as f64).abs();
    let t = 1.0 / (1.0 + 0.3275911 * a);
    let y = 1.0
        - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t
            + 0.254829592)
            * t
            * (-a * a).exp();
    (sign * y) as f32
}
