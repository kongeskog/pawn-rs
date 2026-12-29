//! ONNX CPU inference runners:
//! - `OrtTractRunner`: uses `ort` with the `ort-tract` backend (native, per https://ort.pyke.io/backends/tract)
//! - `TractDirectRunner`: uses `tract-onnx` directly with persistent `SimpleState` reuse (native + wasm32!)

use std::io::Cursor;
#[cfg(not(target_arch = "wasm32"))]
use std::sync::OnceLock;

use thiserror::Error;
use tract_onnx::prelude::{
    Framework, InferenceModelExt, IntoRunnable, TValue, Tensor as TractTensor, TypedFact, TypedOp,
    tvec,
};
use tract_onnx::tract_core::plan::SimpleState;
use tract_onnx::tract_hir::internal::DimLike;

use crate::board::sigmoid;

#[derive(Debug, Error)]
pub enum RunnerError {
    #[cfg(not(target_arch = "wasm32"))]
    #[error("ort error: {0}")]
    Ort(String),
    #[error("tract error: {0}")]
    Tract(String),
    #[error("invalid input length: expected {expected}, got {actual}")]
    InvalidInputLength { expected: usize, actual: usize },
}

/// Unified ONNX inference runner trait implemented by both `ort-tract` and direct `tract-onnx`.
pub trait ModelRunner: Send {
    /// Run batched inference.
    /// - `boards`: flat slice of length `batch * 64` (piece codes 0..12)
    /// - `aux`: flat slice of length `batch * 2` (`[castle, ep]` per position)
    ///
    /// Returns `(policy_logits [batch * 4096], value_win_prob [batch])`.
    fn run_batch(
        &mut self,
        boards: &[i64],
        aux: &[i64],
        batch: usize,
    ) -> Result<(Vec<f32>, Vec<f32>), RunnerError>;

    /// If the compiled ONNX graph was specialized for a fixed batch size, returns `Some(fb)`.
    fn fixed_batch_size(&self) -> Option<usize>;

    /// Human-readable backend name.
    fn backend_name(&self) -> &'static str;
}

/// Initialize the `ort-tract` backend for `ort` (no-op on wasm32).
pub fn init_ort_tract() {
    #[cfg(not(target_arch = "wasm32"))]
    {
        let _ = ort::set_api(ort_tract::api());
    }
}

/// Configure tract's intra-op MatMul thread pool (1 = SingleThread, >1 = MultiThread(n)).
/// Applies globally to both `ort-tract` and `tract-direct`! No-op on wasm32.
pub fn set_intra_threads(n: usize) {
    #[cfg(not(target_arch = "wasm32"))]
    {
        use tract_linalg::multithread::{Executor, set_default_executor};
        if n <= 1 {
            set_default_executor(Executor::SingleThread);
        } else {
            set_default_executor(Executor::multithread(n));
        }
    }
    #[cfg(target_arch = "wasm32")]
    {
        let _ = n;
    }
}

// ============================================================================
// ort + ort-tract backend (native)
// ============================================================================

#[cfg(not(target_arch = "wasm32"))]
static ORT_ENV: OnceLock<Result<ort::environment::Environment, String>> = OnceLock::new();

#[cfg(not(target_arch = "wasm32"))]
fn get_ort_env() -> Result<&'static ort::environment::Environment, RunnerError> {
    init_ort_tract();
    let res = ORT_ENV.get_or_init(|| ort::init().build().map_err(|e| e.to_string()));
    match res {
        Ok(env) => Ok(env),
        Err(msg) => Err(RunnerError::Ort(msg.clone())),
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub struct OrtTractRunner {
    session: ort::session::Session,
    fixed_batch: Option<usize>,
    output_has_sigmoid: bool,
}

#[cfg(not(target_arch = "wasm32"))]
impl OrtTractRunner {
    pub fn from_onnx_bytes(
        onnx_bytes: &[u8],
        fixed_batch: Option<usize>,
        output_has_sigmoid: bool,
    ) -> Result<Self, RunnerError> {
        let env = get_ort_env()?;
        let session = ort::session::Session::builder(env)
            .map_err(|e| RunnerError::Ort(e.to_string()))?
            .with_optimization_level(ort::session::builder::GraphOptimizationLevel::Level3)
            .map_err(|e| RunnerError::Ort(e.to_string()))?
            .commit_from_memory(onnx_bytes)
            .map_err(|e| RunnerError::Ort(e.to_string()))?;
        Ok(Self {
            session,
            fixed_batch,
            output_has_sigmoid,
        })
    }

    fn run_exact(&mut self, boards: &[i64], aux: &[i64], b: usize) -> Result<(Vec<f32>, Vec<f32>), RunnerError> {
        let b_tensor = ort::value::TensorRef::from_array_view(([b, 64], boards))
            .map_err(|e| RunnerError::Ort(e.to_string()))?;
        let a_tensor = ort::value::TensorRef::from_array_view(([b, 2], aux))
            .map_err(|e| RunnerError::Ort(e.to_string()))?;
        let outputs = self
            .session
            .run(ort::inputs![
                "boards" => b_tensor,
                "aux" => a_tensor,
            ])
            .map_err(|e| RunnerError::Ort(e.to_string()))?;
        let (_, pol_slice) = outputs["policy"]
            .try_extract_tensor::<f32>()
            .map_err(|e| RunnerError::Ort(e.to_string()))?;
        let (_, val_slice) = outputs["value"]
            .try_extract_tensor::<f32>()
            .map_err(|e| RunnerError::Ort(e.to_string()))?;
        let pol = pol_slice.to_vec();
        let val = if self.output_has_sigmoid {
            val_slice.to_vec()
        } else {
            val_slice.iter().map(|&v| sigmoid(v)).collect()
        };
        Ok((pol, val))
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl ModelRunner for OrtTractRunner {
    fn run_batch(
        &mut self,
        boards: &[i64],
        aux: &[i64],
        batch: usize,
    ) -> Result<(Vec<f32>, Vec<f32>), RunnerError> {
        if boards.len() != batch * 64 {
            return Err(RunnerError::InvalidInputLength {
                expected: batch * 64,
                actual: boards.len(),
            });
        }
        if aux.len() != batch * 2 {
            return Err(RunnerError::InvalidInputLength {
                expected: batch * 2,
                actual: aux.len(),
            });
        }
        if batch == 0 {
            return Ok((Vec::new(), Vec::new()));
        }

        match self.fixed_batch {
            None => self.run_exact(boards, aux, batch),
            Some(fb) if fb == batch => self.run_exact(boards, aux, batch),
            Some(fb) => {
                let mut pol_out = Vec::with_capacity(batch * 4096);
                let mut val_out = Vec::with_capacity(batch);
                let mut offset = 0;
                while offset < batch {
                    let take = (batch - offset).min(fb);
                    if take == fb {
                        let (p, v) = self.run_exact(
                            &boards[offset * 64..(offset + fb) * 64],
                            &aux[offset * 2..(offset + fb) * 2],
                            fb,
                        )?;
                        pol_out.extend_from_slice(&p);
                        val_out.extend_from_slice(&v);
                    } else {
                        let mut b_pad = vec![0i64; fb * 64];
                        let mut a_pad = vec![0i64; fb * 2];
                        b_pad[..take * 64].copy_from_slice(&boards[offset * 64..(offset + take) * 64]);
                        a_pad[..take * 2].copy_from_slice(&aux[offset * 2..(offset + take) * 2]);
                        let (p, v) = self.run_exact(&b_pad, &a_pad, fb)?;
                        pol_out.extend_from_slice(&p[..take * 4096]);
                        val_out.extend_from_slice(&v[..take]);
                    }
                    offset += take;
                }
                Ok((pol_out, val_out))
            }
        }
    }

    fn fixed_batch_size(&self) -> Option<usize> {
        self.fixed_batch
    }

    fn backend_name(&self) -> &'static str {
        "ort-tract"
    }
}

// ============================================================================
// Direct tract-onnx backend (native + wasm32!) with SimpleState reuse
// ============================================================================

type TractState = SimpleState<TypedFact, Box<dyn TypedOp>>;

pub struct TractDirectRunner {
    state: TractState,
    fixed_batch: Option<usize>,
    output_has_sigmoid: bool,
    scratch_boards: Vec<i64>,
    scratch_aux: Vec<i64>,
}

impl TractDirectRunner {
    pub fn from_onnx_bytes(
        onnx_bytes: &[u8],
        fixed_batch: Option<usize>,
        output_has_sigmoid: bool,
    ) -> Result<Self, RunnerError> {
        let mut cursor = Cursor::new(onnx_bytes);
        let opt = tract_onnx::onnx()
            .model_for_read(&mut cursor)
            .map_err(|e| RunnerError::Tract(e.to_string()))?
            .into_optimized()
            .map_err(|e| RunnerError::Tract(e.to_string()))?;
        let detected_batch = fixed_batch.or_else(|| {
            opt.input_fact(0).ok().and_then(|f| {
                f.shape
                    .dims()
                    .first()
                    .and_then(|d| d.to_usize().ok())
            })
        });
        let model = opt
            .into_runnable()
            .map_err(|e| RunnerError::Tract(e.to_string()))?;
        let state = model.spawn().map_err(|e| RunnerError::Tract(e.to_string()))?;
        let cap = detected_batch.unwrap_or(1);
        Ok(Self {
            state,
            fixed_batch: detected_batch,
            output_has_sigmoid,
            scratch_boards: vec![0i64; cap * 64],
            scratch_aux: vec![0i64; cap * 2],
        })
    }

    fn run_exact(&mut self, boards: &[i64], aux: &[i64], b: usize) -> Result<(Vec<f32>, Vec<f32>), RunnerError> {
        let b_t = TractTensor::from_shape(&[b, 64], boards)
            .map_err(|e| RunnerError::Tract(e.to_string()))?;
        let a_t = TractTensor::from_shape(&[b, 2], aux)
            .map_err(|e| RunnerError::Tract(e.to_string()))?;
        let outputs = self
            .state
            .run(tvec!(TValue::from(b_t), TValue::from(a_t)))
            .map_err(|e| RunnerError::Tract(e.to_string()))?;
        let pol_plain = outputs[0]
            .try_as_plain_ram()
            .map_err(|e| RunnerError::Tract(e.to_string()))?;
        let pol_slice = pol_plain
            .as_slice::<f32>()
            .map_err(|e| RunnerError::Tract(e.to_string()))?;
        let val_plain = outputs[1]
            .try_as_plain_ram()
            .map_err(|e| RunnerError::Tract(e.to_string()))?;
        let val_slice = val_plain
            .as_slice::<f32>()
            .map_err(|e| RunnerError::Tract(e.to_string()))?;
        let pol = pol_slice.to_vec();
        let val = if self.output_has_sigmoid {
            val_slice.to_vec()
        } else {
            val_slice.iter().map(|&v| sigmoid(v)).collect()
        };
        Ok((pol, val))
    }
}

impl ModelRunner for TractDirectRunner {
    fn run_batch(
        &mut self,
        boards: &[i64],
        aux: &[i64],
        batch: usize,
    ) -> Result<(Vec<f32>, Vec<f32>), RunnerError> {
        if boards.len() != batch * 64 {
            return Err(RunnerError::InvalidInputLength {
                expected: batch * 64,
                actual: boards.len(),
            });
        }
        if aux.len() != batch * 2 {
            return Err(RunnerError::InvalidInputLength {
                expected: batch * 2,
                actual: aux.len(),
            });
        }
        if batch == 0 {
            return Ok((Vec::new(), Vec::new()));
        }

        match self.fixed_batch {
            None => self.run_exact(boards, aux, batch),
            Some(fb) if fb == batch => self.run_exact(boards, aux, batch),
            Some(fb) => {
                let mut pol_out = Vec::with_capacity(batch * 4096);
                let mut val_out = Vec::with_capacity(batch);
                let mut offset = 0;
                while offset < batch {
                    let take = (batch - offset).min(fb);
                    if take == fb {
                        let (p, v) = self.run_exact(
                            &boards[offset * 64..(offset + fb) * 64],
                            &aux[offset * 2..(offset + fb) * 2],
                            fb,
                        )?;
                        pol_out.extend_from_slice(&p);
                        val_out.extend_from_slice(&v);
                    } else {
                        self.scratch_boards.fill(0);
                        self.scratch_aux.fill(0);
                        self.scratch_boards[..take * 64]
                            .copy_from_slice(&boards[offset * 64..(offset + take) * 64]);
                        self.scratch_aux[..take * 2]
                            .copy_from_slice(&aux[offset * 2..(offset + take) * 2]);
                        let b_t = TractTensor::from_shape(&[fb, 64], &self.scratch_boards)
                            .map_err(|e| RunnerError::Tract(e.to_string()))?;
                        let a_t = TractTensor::from_shape(&[fb, 2], &self.scratch_aux)
                            .map_err(|e| RunnerError::Tract(e.to_string()))?;
                        let outputs = self
                            .state
                            .run(tvec!(TValue::from(b_t), TValue::from(a_t)))
                            .map_err(|e| RunnerError::Tract(e.to_string()))?;
                        let pol_plain = outputs[0]
                            .try_as_plain_ram()
                            .map_err(|e| RunnerError::Tract(e.to_string()))?;
                        let pol_slice = pol_plain
                            .as_slice::<f32>()
                            .map_err(|e| RunnerError::Tract(e.to_string()))?;
                        let val_plain = outputs[1]
                            .try_as_plain_ram()
                            .map_err(|e| RunnerError::Tract(e.to_string()))?;
                        let val_slice = val_plain
                            .as_slice::<f32>()
                            .map_err(|e| RunnerError::Tract(e.to_string()))?;
                        pol_out.extend_from_slice(&pol_slice[..take * 4096]);
                        if self.output_has_sigmoid {
                            val_out.extend_from_slice(&val_slice[..take]);
                        } else {
                            val_out.extend(val_slice[..take].iter().map(|&v| sigmoid(v)));
                        }
                    }
                    offset += take;
                }
                Ok((pol_out, val_out))
            }
        }
    }

    fn fixed_batch_size(&self) -> Option<usize> {
        self.fixed_batch
    }

    fn backend_name(&self) -> &'static str {
        "tract-direct"
    }
}
