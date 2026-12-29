//! Pure-Rust ONNX CPU inference runner powered directly by `tract-onnx` (native + wasm32)
//! with persistent `SimpleState` reuse.

use std::io::Cursor;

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
    #[error("tract error: {0}")]
    Tract(String),
    #[error("invalid input length: expected {expected}, got {actual}")]
    InvalidInputLength { expected: usize, actual: usize },
}

/// Unified ONNX inference runner trait.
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

/// Configure tract's intra-op MatMul thread pool (`1` = SingleThread, `>1` = MultiThread(n)).
/// No-op on `wasm32`.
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

type TractState = SimpleState<TypedFact, Box<dyn TypedOp>>;

/// Pure-Rust `tract-onnx` runner (identical across native CPU and `wasm32-unknown-unknown`).
pub struct TractRunner {
    state: TractState,
    fixed_batch: Option<usize>,
    output_has_sigmoid: bool,
    scratch_boards: Vec<i64>,
    scratch_aux: Vec<i64>,
}

impl TractRunner {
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
        let state = model
            .spawn()
            .map_err(|e| RunnerError::Tract(e.to_string()))?;
        let cap = detected_batch.unwrap_or(1);
        Ok(Self {
            state,
            fixed_batch: detected_batch,
            output_has_sigmoid,
            scratch_boards: vec![0i64; cap * 64],
            scratch_aux: vec![0i64; cap * 2],
        })
    }

    fn run_exact(
        &mut self,
        boards: &[i64],
        aux: &[i64],
        b: usize,
    ) -> Result<(Vec<f32>, Vec<f32>), RunnerError> {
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

impl ModelRunner for TractRunner {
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
        "tract-onnx"
    }
}
