use std::fs;
use std::io::{self, BufRead, Write};
use std::path::PathBuf;
use std::time::Instant;

use clap::{Parser, Subcommand, ValueEnum};
use pawn_core::{
    BlockPrecision, Engine, ExportOptions, GameState, GeluMode, ModelRunner, OrtTractRunner,
    PawnWeights, SearchConfig, SearchEngine, SearchStrategy, TractDirectRunner,
    board::{encode_position, move_to_uci, parse_fen, parse_uci_move},
    export_onnx, init_ort_tract, set_intra_threads,
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use shakmaty::{Chess, Color, KnownOutcome, Position};

#[derive(Parser)]
#[command(name = "pawn", about = "Pure-Rust Pawn chess transformer with ONNX/tract CPU inference")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Clone, Copy, ValueEnum)]
enum BackendArg {
    OrtTract,
    TractDirect,
}

#[derive(Clone, Copy, ValueEnum)]
enum PrecisionArg {
    F32,
    F16Storage,
    F16,
    Int8,
}

#[derive(Clone, Copy, ValueEnum)]
enum GeluArg {
    Exact,
    Quick,
}

impl From<PrecisionArg> for BlockPrecision {
    fn from(p: PrecisionArg) -> Self {
        match p {
            PrecisionArg::F32 => BlockPrecision::F32,
            PrecisionArg::F16Storage => BlockPrecision::F16Storage,
            PrecisionArg::F16 => BlockPrecision::F16Compute,
            PrecisionArg::Int8 => BlockPrecision::Int8Dynamic,
        }
    }
}

impl From<GeluArg> for GeluMode {
    fn from(g: GeluArg) -> Self {
        match g {
            GeluArg::Exact => GeluMode::ExactErf,
            GeluArg::Quick => GeluMode::QuickSigmoid,
        }
    }
}

#[derive(Subcommand)]
enum Cmd {
    /// Export weights/pawn-1m (.json + .safetensors) to an ONNX file
    Export {
        #[arg(default_value = "weights/pawn-1m")]
        checkpoint: String,
        #[arg(short, long, default_value = "weights/pawn-1m.onnx")]
        output: PathBuf,
        /// Fixed batch size (0 = dynamic batch "B")
        #[arg(long, default_value_t = 1)]
        batch: usize,
        #[arg(long, value_enum, default_value_t = PrecisionArg::F32)]
        precision: PrecisionArg,
        #[arg(long, value_enum, default_value_t = GeluArg::Exact)]
        gelu: GeluArg,
        #[arg(long)]
        no_graph_opt: bool,
        #[arg(long)]
        no_gab_matmul_pool: bool,
    },
    /// Verify numerical parity between pure-Rust reference forward pass and ONNX ort-tract/tract-direct
    Verify {
        #[arg(default_value = "weights/pawn-1m")]
        checkpoint: String,
    },
    /// Benchmark inference speed across ONNX graph variants, batch sizes, backends, and thread counts
    Bench {
        #[arg(default_value = "weights/pawn-1m")]
        checkpoint: String,
        #[arg(long, default_value_t = 200)]
        iters: usize,
        #[arg(long, default_value_t = 20)]
        warmup: usize,
    },
    /// Profile tract's optimized execution plan node-by-node to identify bottlenecks
    Profile {
        #[arg(default_value = "weights/pawn-1m")]
        checkpoint: String,
        #[arg(long, default_value_t = 1)]
        batch: usize,
        #[arg(long, default_value_t = 100)]
        iters: usize,
        #[arg(long)]
        baseline: bool,
        #[arg(long)]
        dynamic: bool,
    },
    /// Score DeepMind's 10,000-puzzle benchmark (exact-sequence match)
    Puzzles {
        #[arg(default_value = "weights/pawn-1m")]
        checkpoint: String,
        #[arg(long, default_value = "data/puzzles.csv")]
        puzzles: PathBuf,
        #[arg(long)]
        limit: Option<usize>,
        #[arg(long, value_enum, default_value_t = BackendArg::OrtTract)]
        backend: BackendArg,
        #[arg(long, default_value_t = 32)]
        batch: usize,
        #[arg(long, value_enum, default_value_t = PrecisionArg::F32)]
        precision: PrecisionArg,
        #[arg(long, value_enum, default_value_t = GeluArg::Exact)]
        gelu: GeluArg,
        /// Number of MCTS nodes per move (1 = searchless)
        #[arg(long, default_value_t = 1)]
        nodes: usize,
        /// Number of parallel worker threads (each with its own Session)
        #[arg(long)]
        threads: Option<usize>,
    },
    /// Run a UCI chess engine on stdin/stdout (compatible with chess GUIs & cutechess-cli)
    Uci {
        #[arg(default_value = "weights/pawn-1m")]
        checkpoint: String,
        #[arg(long, value_enum, default_value_t = BackendArg::OrtTract)]
        backend: BackendArg,
        #[arg(long, default_value_t = 1)]
        nodes: usize,
        #[arg(long)]
        avoid_repetition: bool,
    },
    /// Serve the interactive browser demo (pure-Rust HTTP server)
    Serve {
        #[arg(default_value = "weights/pawn-1m")]
        checkpoint: String,
        #[arg(long, default_value_t = 8000)]
        port: u16,
        #[arg(long, value_enum, default_value_t = BackendArg::OrtTract)]
        backend: BackendArg,
        #[arg(long, default_value_t = 1)]
        nodes: usize,
    },
}

fn load_weights(checkpoint: &str) -> PawnWeights {
    let json_path = format!("{checkpoint}.json");
    let st_path = format!("{checkpoint}.safetensors");
    let cfg_json = fs::read_to_string(&json_path)
        .unwrap_or_else(|e| panic!("failed to read {json_path}: {e}"));
    let st_bytes = fs::read(&st_path)
        .unwrap_or_else(|e| panic!("failed to read {st_path}: {e}"));
    PawnWeights::from_bytes(&cfg_json, &st_bytes)
        .unwrap_or_else(|e| panic!("failed to parse weights: {e}"))
}

enum AnyRunner {
    Ort(OrtTractRunner),
    Tract(TractDirectRunner),
}

impl ModelRunner for AnyRunner {
    fn run_batch(
        &mut self,
        boards: &[i64],
        aux: &[i64],
        batch: usize,
    ) -> Result<(Vec<f32>, Vec<f32>), pawn_core::runner::RunnerError> {
        match self {
            AnyRunner::Ort(r) => r.run_batch(boards, aux, batch),
            AnyRunner::Tract(r) => r.run_batch(boards, aux, batch),
        }
    }
    fn fixed_batch_size(&self) -> Option<usize> {
        match self {
            AnyRunner::Ort(r) => r.fixed_batch_size(),
            AnyRunner::Tract(r) => r.fixed_batch_size(),
        }
    }
    fn backend_name(&self) -> &'static str {
        match self {
            AnyRunner::Ort(r) => r.backend_name(),
            AnyRunner::Tract(r) => r.backend_name(),
        }
    }
}

fn build_runner(backend: BackendArg, onnx_bytes: &[u8], fixed_batch: Option<usize>) -> AnyRunner {
    match backend {
        BackendArg::OrtTract => AnyRunner::Ort(
            OrtTractRunner::from_onnx_bytes(onnx_bytes, fixed_batch, false)
                .expect("failed to load ONNX with ort-tract"),
        ),
        BackendArg::TractDirect => AnyRunner::Tract(
            TractDirectRunner::from_onnx_bytes(onnx_bytes, fixed_batch, false)
                .expect("failed to load ONNX with tract-direct"),
        ),
    }
}

fn cmd_verify(checkpoint: &str) {
    let w = load_weights(checkpoint);
    println!("Loaded Pawn weights: {} params", w.param_count());

    let test_fens = [
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1",
        "4r1k1/2p1qpp1/3p4/1p1P2PQ/1P5b/3R3P/2PBr3/5RK1 b - - 6 26",
        "r5k1/1pp2Bp1/5n1p/1q2N3/3P4/7P/5PP1/4Q1K1 b - - 2 30",
        "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
    ];

    let configs: &[(&str, ExportOptions)] = &[
        (
            "baseline-dyn",
            ExportOptions {
                batch_size: None,
                fold_weights: false,
                flat_qk_mul: false,
                fuse_up_gemm: false,
                gab_matmul_pool: false,
                flat_2d_stream: false,
                gelu: GeluMode::ExactErf,
                block_precision: BlockPrecision::F32,
                value_sigmoid: false,
            },
        ),
        ("opt-all-f32", ExportOptions::default()),
        (
            "opt-all-f16storage",
            ExportOptions {
                block_precision: BlockPrecision::F16Storage,
                ..ExportOptions::default()
            },
        ),
    ];

    // Precompute reference outputs
    let refs: Vec<(Chess, Vec<f32>, f32, String)> = test_fens
        .iter()
        .map(|&fen| {
            let pos = parse_fen(fen).unwrap();
            let enc = encode_position(&pos);
            let (pol, val_logit) = w.reference_forward_single(&enc.pieces, &enc.aux);
            let val_wp = pawn_core::board::sigmoid(val_logit);
            let legal = pawn_core::board::legal_moves_indexed(&pos, enc.flip);
            let best_mv = legal
                .iter()
                .max_by(|a, b| pol[a.0].total_cmp(&pol[b.0]))
                .unwrap()
                .1;
            (pos, pol, val_wp, move_to_uci(&best_mv))
        })
        .collect();

    for (i, (_, _, wp, mv)) in refs.iter().enumerate() {
        println!("Ref pos {i}: best={mv}  win_prob={wp:.5}");
    }
    println!();

    for &(name, opts) in configs {
        let onnx = export_onnx(&w, opts);
        let ort_res = OrtTractRunner::from_onnx_bytes(&onnx, opts.batch_size, false);
        let mut runner = match ort_res {
            Ok(r) => r,
            Err(e) => {
                println!("[{name:20}] FAILED TO LOAD in ort-tract: {e}");
                continue;
            }
        };
        let mut max_pol_err = 0.0f32;
        let mut max_val_err = 0.0f32;
        let mut move_matches = 0usize;
        for (pos, ref_pol, ref_wp, ref_mv) in &refs {
            let enc = encode_position(pos);
            let (pol, val) = match runner.run_batch(&enc.pieces, &enc.aux, 1) {
                Ok(out) => out,
                Err(e) => {
                    println!("[{name:20}] FAILED TO RUN: {e}");
                    max_pol_err = f32::NAN;
                    break;
                }
            };
            for (a, b) in pol.iter().zip(ref_pol.iter()) {
                max_pol_err = max_pol_err.max((a - b).abs());
            }
            max_val_err = max_val_err.max((val[0] - ref_wp).abs());
            let legal = pawn_core::board::legal_moves_indexed(pos, enc.flip);
            let best_mv = move_to_uci(
                &legal
                    .iter()
                    .max_by(|a, b| pol[a.0].total_cmp(&pol[b.0]))
                    .unwrap()
                    .1,
            );
            if best_mv == *ref_mv {
                move_matches += 1;
            }
        }
        println!(
            "[{name:20}] size={:6.1} KB  max_pol_err={max_pol_err:.6}  max_val_err={max_val_err:.6}  top1_match={move_matches}/{}",
            onnx.len() as f64 / 1024.0,
            refs.len()
        );
    }
}

fn bench_config(
    label: &str,
    backend: BackendArg,
    w: &PawnWeights,
    opts: ExportOptions,
    batch: usize,
    warmup: usize,
    iters: usize,
) {
    let t_exp = Instant::now();
    let onnx = export_onnx(w, opts);
    let exp_ms = t_exp.elapsed().as_secs_f64() * 1e3;

    let t_load = Instant::now();
    let mut runner = match backend {
        BackendArg::OrtTract => match OrtTractRunner::from_onnx_bytes(&onnx, opts.batch_size, false) {
            Ok(r) => AnyRunner::Ort(r),
            Err(e) => {
                println!("{label:38} | LOAD ERR: {e}");
                return;
            }
        },
        BackendArg::TractDirect => {
            match TractDirectRunner::from_onnx_bytes(&onnx, opts.batch_size, false) {
                Ok(r) => AnyRunner::Tract(r),
                Err(e) => {
                    println!("{label:38} | LOAD ERR: {e}");
                    return;
                }
            }
        }
    };
    let load_ms = t_load.elapsed().as_secs_f64() * 1e3;

    let pos = Chess::default();
    let enc = encode_position(&pos);
    let mut boards = Vec::with_capacity(batch * 64);
    let mut aux = Vec::with_capacity(batch * 2);
    for _ in 0..batch {
        boards.extend_from_slice(&enc.pieces);
        aux.extend_from_slice(&enc.aux);
    }

    for _ in 0..warmup {
        if let Err(e) = runner.run_batch(&boards, &aux, batch) {
            println!("{label:38} | RUN ERR: {e}");
            return;
        }
    }

    let mut times_us = Vec::with_capacity(iters);
    let t_all = Instant::now();
    for _ in 0..iters {
        let t0 = Instant::now();
        let _ = runner.run_batch(&boards, &aux, batch).unwrap();
        times_us.push(t0.elapsed().as_secs_f64() * 1e6);
    }
    let total_s = t_all.elapsed().as_secs_f64();
    times_us.sort_by(|a, b| a.total_cmp(b));
    let median_ms = times_us[iters / 2] / 1e3;
    let p95_ms = times_us[(iters * 95) / 100] / 1e3;
    let mean_ms = (total_s * 1e3) / (iters as f64);
    let pos_per_sec = (iters * batch) as f64 / total_s;

    println!(
        "{label:38} | B={batch:3} | load={load_ms:6.1}ms | med={median_ms:6.3}ms | mean={mean_ms:6.3}ms | p95={p95_ms:6.3}ms | {pos_per_sec:8.1} pos/s (exp={exp_ms:.1}ms)"
    );
}

fn cmd_profile(checkpoint: &str, batch: usize, iters: usize, baseline: bool, dynamic: bool) {
    use std::collections::HashMap;
    use std::io::Cursor;
    use tract_onnx::prelude::{Framework, InferenceModelExt, IntoRunnable, TValue, Tensor as TractTensor, tvec};

    let w = load_weights(checkpoint);
    let opts = ExportOptions {
        batch_size: (!dynamic).then_some(batch),
        fold_weights: !baseline,
        flat_qk_mul: !baseline,
        fuse_up_gemm: !baseline,
        gab_matmul_pool: !baseline,
        flat_2d_stream: !baseline,
        gelu: GeluMode::ExactErf,
        block_precision: BlockPrecision::F32,
        value_sigmoid: false,
    };
    let onnx = export_onnx(&w, opts);
    let mut cursor = Cursor::new(onnx.as_slice());
    let opt_model = tract_onnx::onnx()
        .model_for_read(&mut cursor)
        .unwrap()
        .into_optimized()
        .unwrap();
    let runnable = opt_model.into_runnable().unwrap();
    let mut state = runnable.spawn().unwrap();

    let pos = Chess::default();
    let enc = encode_position(&pos);
    let mut boards = Vec::with_capacity(batch * 64);
    let mut aux = Vec::with_capacity(batch * 2);
    for _ in 0..batch {
        boards.extend_from_slice(&enc.pieces);
        aux.extend_from_slice(&enc.aux);
    }

    // Warmup
    for _ in 0..10 {
        let b_t = TractTensor::from_shape(&[batch, 64], &boards).unwrap();
        let a_t = TractTensor::from_shape(&[batch, 2], &aux).unwrap();
        let _ = state.run(tvec!(TValue::from(b_t), TValue::from(a_t))).unwrap();
    }

    let mut by_op: HashMap<String, (f64, usize)> = HashMap::new();
    let mut by_node: HashMap<String, (String, f64)> = HashMap::new();

    for _ in 0..iters {
        let b_t = TractTensor::from_shape(&[batch, 64], &boards).unwrap();
        let a_t = TractTensor::from_shape(&[batch, 2], &aux).unwrap();
        let _ = state
            .run_plan_with_eval(tvec!(TValue::from(b_t), TValue::from(a_t)), |ctx, op_state, node, inputs| {
                let t0 = Instant::now();
                let res = tract_onnx::tract_core::plan::eval(ctx, op_state, node, inputs);
                let us = t0.elapsed().as_secs_f64() * 1e6;
                let op_name = node.op().name().to_string();
                let e = by_op.entry(op_name.clone()).or_insert((0.0, 0));
                e.0 += us;
                e.1 += 1;
                let ne = by_node
                    .entry(node.name.clone())
                    .or_insert_with(|| (op_name, 0.0));
                ne.1 += us;
                res
            })
            .unwrap();
    }

    let total_us: f64 = by_op.values().map(|(t, _)| *t).sum::<f64>() / (iters as f64);
    println!(
        "Profile (baseline={baseline}, dynamic={dynamic}, B={batch}, iters={iters}): total={total_us:.1} us ({:.3} ms), {} nodes",
        total_us / 1e3,
        by_node.len()
    );
    let mut ops: Vec<(String, f64, usize)> = by_op
        .into_iter()
        .map(|(k, (t, c))| (k, t / (iters as f64), c / iters))
        .collect();
    ops.sort_by(|a, b| b.1.total_cmp(&a.1));
    println!("\nBy op type:");
    for (op, us, cnt) in ops.iter().take(25) {
        println!("  {op:35} | {cnt:4} nodes | {us:7.1} us ({:5.1}%)", 100.0 * us / total_us);
    }

    let mut nodes: Vec<(String, String, String, f64)> = Vec::new();
    for (name, (op, t)) in by_node {
        let info = runnable
            .model()
            .nodes()
            .iter()
            .find(|n| n.name == name)
            .map(|n| format!("{:?} -> {:?}", n.op.info().unwrap_or_default(), n.outputs.first().map(|o| &o.fact)))
            .unwrap_or_default();
        nodes.push((name, op, info, t / (iters as f64)));
    }
    nodes.sort_by(|a, b| b.3.total_cmp(&a.3));
    println!("\nTop 25 slowest nodes:");
    for (name, op, info, us) in nodes.iter().take(25) {
        let short_info: String = info.chars().take(120).collect();
        println!("  {name:34} | {op:16} | {us:6.1} us ({:4.1}%) | {short_info}", 100.0 * us / total_us);
    }
    println!("\nAll Mul / Add nodes > 2 us:");
    for (name, op, info, us) in nodes.iter().filter(|(_, op, _, us)| (op == "Mul" || op == "Add") && *us > 2.0) {
        let short_info: String = info.chars().take(90).collect();
        println!("  {name:34} | {op:16} | {us:6.1} us | {short_info}");
    }
}

fn cmd_bench(checkpoint: &str, iters: usize, warmup: usize) {
    let w = load_weights(checkpoint);
    println!("Benchmarking Pawn ({} params) on {} logical CPUs", w.param_count(), rayon::current_num_threads());
    println!("{:-<120}", "");

    // 1. Single-position latency (B=1) ablation across every optimization knob
    set_intra_threads(1);
    let base = ExportOptions {
        batch_size: None,
        fold_weights: false,
        flat_qk_mul: false,
        fuse_up_gemm: false,
        gab_matmul_pool: false,
        flat_2d_stream: false,
        gelu: GeluMode::ExactErf,
        block_precision: BlockPrecision::F32,
        value_sigmoid: false,
    };
    let b1_cases: &[(&str, BackendArg, ExportOptions)] = &[
        ("ort-tract | 0. baseline dyn", BackendArg::OrtTract, base),
        (
            "ort-tract | 1. +fold_weights",
            BackendArg::OrtTract,
            ExportOptions {
                fold_weights: true,
                gab_matmul_pool: true,
                ..base
            },
        ),
        (
            "ort-tract | 2. +flat_qk_mul",
            BackendArg::OrtTract,
            ExportOptions {
                fold_weights: true,
                gab_matmul_pool: true,
                flat_qk_mul: true,
                ..base
            },
        ),
        (
            "ort-tract | 3. +fuse_up_gemm",
            BackendArg::OrtTract,
            ExportOptions {
                fold_weights: true,
                gab_matmul_pool: true,
                flat_qk_mul: true,
                fuse_up_gemm: true,
                ..base
            },
        ),
        (
            "ort-tract | 4. +flat_2d_stream (ALL)",
            BackendArg::OrtTract,
            ExportOptions::default(),
        ),
        (
            "ort-tract | 5. ALL + F16Storage (2MB)",
            BackendArg::OrtTract,
            ExportOptions {
                block_precision: BlockPrecision::F16Storage,
                ..ExportOptions::default()
            },
        ),
        (
            "ort-tract | 6. ALL - gab_matmul_pool",
            BackendArg::OrtTract,
            ExportOptions {
                gab_matmul_pool: false,
                ..ExportOptions::default()
            },
        ),
        (
            "tract-direct | ALL f32",
            BackendArg::TractDirect,
            ExportOptions::default(),
        ),
    ];

    for &(label, backend, opts) in b1_cases {
        bench_config(label, backend, &w, opts, 1, warmup, iters);
    }

    println!("{:-<120}", "");
    println!("Intra-op multithreading (tract_linalg multithread-mm inside ort-tract!):");
    let best_opts = ExportOptions::default();
    for &t in &[1usize, 2, 4, 8] {
        set_intra_threads(t);
        bench_config(&format!("ort-tract | B=1  intra={t}T"), BackendArg::OrtTract, &w, best_opts, 1, 10, iters);
    }
    for &t in &[1usize, 2, 4, 8] {
        set_intra_threads(t);
        bench_config(&format!("ort-tract | B=8  intra={t}T"), BackendArg::OrtTract, &w, best_opts, 8, 5, (iters / 4).max(20));
    }
    for &t in &[1usize, 2, 4, 8] {
        set_intra_threads(t);
        bench_config(&format!("ort-tract | B=32 intra={t}T"), BackendArg::OrtTract, &w, best_opts, 32, 3, (iters / 8).max(15));
    }
    set_intra_threads(1);

    println!("{:-<120}", "");
    println!("Batched throughput (single-threaded, ALL opt dyn f32):");
    for &b in &[1usize, 4, 8, 16, 32, 64] {
        let biters = (iters / 4).max(15);
        bench_config("ort-tract | ALL opt dyn", BackendArg::OrtTract, &w, best_opts, b, 5, biters);
    }

    println!("{:-<120}", "");
    // Multi-threaded throughput benchmark with per-thread ort-tract Session
    let n_threads = rayon::current_num_threads();
    for &(b, label) in &[(1usize, "B=1"), (8, "B=8"), (16, "B=16")] {
        let onnx = export_onnx(&w, best_opts);
        let pos = Chess::default();
        let enc = encode_position(&pos);
        let mut boards = Vec::with_capacity(b * 64);
        let mut aux = Vec::with_capacity(b * 2);
        for _ in 0..b {
            boards.extend_from_slice(&enc.pieces);
            aux.extend_from_slice(&enc.aux);
        }

        let runs_per_thread = (iters / 2).max(20);
        let mut runners: Vec<OrtTractRunner> = (0..n_threads)
            .into_par_iter()
            .map(|_| OrtTractRunner::from_onnx_bytes(&onnx, None, false).unwrap())
            .collect();
        // warmup
        runners.par_iter_mut().for_each(|r| {
            for _ in 0..3 {
                let _ = r.run_batch(&boards, &aux, b).unwrap();
            }
        });
        let t0 = Instant::now();
        runners.par_iter_mut().for_each(|r| {
            for _ in 0..runs_per_thread {
                let _ = r.run_batch(&boards, &aux, b).unwrap();
            }
        });
        let elapsed = t0.elapsed().as_secs_f64();
        let total_pos = n_threads * runs_per_thread * b;
        println!(
            "ort-tract | {n_threads} threads x {label:4}             | total={total_pos:6} pos in {elapsed:.3}s | {:9.1} pos/s",
            total_pos as f64 / elapsed
        );
    }
}

struct PuzzleRow {
    rating: i32,
    fen: String,
    moves: Vec<String>,
}

fn load_puzzles(path: &PathBuf, limit: Option<usize>) -> Vec<PuzzleRow> {
    let text = fs::read_to_string(path).unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
    let mut rows = Vec::new();
    for line in text.lines().skip(1) {
        if let Some(lim) = limit
            && rows.len() >= lim
        {
            break;
        }
        // CSV columns: PuzzleId,Rating,PGN,Solution,FEN,Moves
        // Note: PGN/Solution never contain quotes or commas in this dataset, so split(',') works cleanly.
        let cols: Vec<&str> = line.split(',').collect();
        if cols.len() < 6 {
            continue;
        }
        let rating: i32 = cols[1].trim().parse().unwrap_or(0);
        let fen = cols[4].trim().to_string();
        let moves: Vec<String> = cols[5].split_whitespace().map(|s| s.to_string()).collect();
        rows.push(PuzzleRow { rating, fen, moves });
    }
    rows
}

#[allow(clippy::too_many_arguments)]
fn cmd_puzzles(
    checkpoint: &str,
    puzzles_path: &PathBuf,
    limit: Option<usize>,
    backend: BackendArg,
    batch: usize,
    precision: PrecisionArg,
    gelu: GeluArg,
    nodes: usize,
    threads: Option<usize>,
) {
    let w = load_weights(checkpoint);
    let rows = load_puzzles(puzzles_path, limit);
    let n_threads = threads.unwrap_or_else(rayon::current_num_threads).max(1);
    let batch_size = if nodes > 1 { 8 } else { batch };
    let opts = ExportOptions {
        batch_size: None,
        gelu: gelu.into(),
        block_precision: precision.into(),
        ..ExportOptions::default()
    };
    let onnx = export_onnx(&w, opts);

    println!(
        "Evaluating {} puzzles (nodes={}, batch={}, threads={}, precision={:?}, gelu={:?})",
        rows.len(),
        nodes,
        batch_size,
        n_threads,
        opts.block_precision,
        opts.gelu
    );

    let t0 = Instant::now();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(n_threads)
        .build()
        .unwrap();

    let chunk_size = rows.len().div_ceil(n_threads).max(1);
    let solved_flags: Vec<(i32, bool)> = pool.install(|| {
        rows.par_chunks(chunk_size)
            .flat_map(|chunk| {
                let runner = build_runner(backend, &onnx, None);
                if nodes <= 1 {
                    let mut engine = Engine::new(runner, batch_size);
                    let mut games: Vec<GameState> = chunk
                        .iter()
                        .map(|r| GameState::from_fen(&r.fen).unwrap())
                        .collect();
                    let mut solved: Vec<Option<bool>> = vec![None; chunk.len()];
                    let mut ply = 0usize;
                    loop {
                        let mut active = false;
                        let mut need = Vec::new();
                        for i in 0..chunk.len() {
                            if solved[i].is_some() {
                                continue;
                            }
                            active = true;
                            if ply >= chunk[i].moves.len() {
                                solved[i] = Some(true);
                            } else if ply.is_multiple_of(2) {
                                games[i].push_uci(&chunk[i].moves[ply]).unwrap();
                            } else {
                                need.push(i);
                            }
                        }
                        if !active {
                            break;
                        }
                        if !need.is_empty() {
                            let refs: Vec<&GameState> = need.iter().map(|&i| &games[i]).collect();
                            let picks = engine.best_moves(&refs, 0.0, false).unwrap();
                            for (idx, pick) in need.into_iter().zip(picks) {
                                let mv = pick.unwrap();
                                let mv_uci = move_to_uci(&mv);
                                games[idx].push(mv);
                                if mv_uci != chunk[idx].moves[ply] {
                                    solved[idx] = Some(games[idx].pos.is_checkmate());
                                }
                            }
                        }
                        ply += 1;
                    }
                    chunk
                        .iter()
                        .zip(solved)
                        .map(|(r, s)| (r.rating, s.unwrap_or(false)))
                        .collect::<Vec<_>>()
                } else {
                    let scfg = SearchConfig {
                        strategy: SearchStrategy::Mcts,
                        nodes,
                        leaf_batch: 8,
                        ..Default::default()
                    };
                    let mut search = SearchEngine::new(runner, scfg, batch_size);
                    chunk
                        .iter()
                        .map(|r| {
                            let mut game = GameState::from_fen(&r.fen).unwrap();
                            let mut ok = true;
                            for (ply, mv_str) in r.moves.iter().enumerate() {
                                if ply % 2 == 0 {
                                    game.push_uci(mv_str).unwrap();
                                } else {
                                    let mv = search.best_move(&game).unwrap().unwrap();
                                    let mv_uci = move_to_uci(&mv);
                                    game.push(mv);
                                    if mv_uci != *mv_str {
                                        ok = game.pos.is_checkmate();
                                        break;
                                    }
                                }
                            }
                            (r.rating, ok)
                        })
                        .collect::<Vec<_>>()
                }
            })
            .collect()
    });

    let elapsed = t0.elapsed().as_secs_f64();
    let total = solved_flags.len();
    let correct = solved_flags.iter().filter(|&&(_, ok)| ok).count();
    println!(
        "\nOverall: {correct}/{total} ({:.2}%) in {elapsed:.2}s ({:.1} puzzles/s)",
        100.0 * correct as f64 / total as f64,
        total as f64 / elapsed
    );

    println!("\nBy rating band:");
    for lo in (0..3200).step_by(400) {
        let band: Vec<bool> = solved_flags
            .iter()
            .filter(|&&(r, _)| r >= lo && r < lo + 400)
            .map(|&(_, ok)| ok)
            .collect();
        if !band.is_empty() {
            let c = band.iter().filter(|&&ok| ok).count();
            println!(
                "  {lo:4}-{:4}: {:5.1}% ({c}/{})",
                lo + 399,
                100.0 * c as f64 / band.len() as f64,
                band.len()
            );
        }
    }
}

fn cmd_uci(checkpoint: &str, backend: BackendArg, nodes: usize, avoid_repetition: bool) {
    let w = load_weights(checkpoint);
    let batch = if nodes > 1 { 8 } else { 1 };
    let opts = ExportOptions {
        batch_size: Some(batch),
        ..Default::default()
    };
    let onnx = export_onnx(&w, opts);
    let runner = build_runner(backend, &onnx, Some(batch));
    let mut engine = Engine::new(runner, batch);
    let mut game = GameState::new();

    let stdin = io::stdin();
    let mut stdout = io::stdout();
    for line in stdin.lock().lines() {
        let Ok(line) = line else { break };
        let parts: Vec<&str> = line.split_whitespace().collect();
        if parts.is_empty() {
            continue;
        }
        match parts[0] {
            "uci" => {
                writeln!(stdout, "id name Pawn-RS (ort-tract)").unwrap();
                writeln!(stdout, "id author d3xvn / pawn-rs").unwrap();
                writeln!(stdout, "uciok").unwrap();
            }
            "isready" => {
                writeln!(stdout, "readyok").unwrap();
            }
            "ucinewgame" => {
                game = GameState::new();
            }
            "position" => {
                let mut idx = 1;
                if parts.get(idx) == Some(&"startpos") {
                    game = GameState::new();
                    idx += 1;
                } else if parts.get(idx) == Some(&"fen") {
                    idx += 1;
                    let mut fen_parts = Vec::new();
                    while idx < parts.len() && parts[idx] != "moves" {
                        fen_parts.push(parts[idx]);
                        idx += 1;
                    }
                    if let Ok(g) = GameState::from_fen(&fen_parts.join(" ")) {
                        game = g;
                    }
                }
                if parts.get(idx) == Some(&"moves") {
                    for &mv_s in &parts[idx + 1..] {
                        if let Ok(mv) = parse_uci_move(&game.pos, mv_s) {
                            game.push(mv);
                        }
                    }
                }
            }
            "go" => {
                let best = if nodes <= 1 {
                    engine
                        .best_move(&game, 0.0, avoid_repetition)
                        .unwrap()
                        .map(|(m, _)| m)
                } else {
                    // Use SearchEngine borrowing logic via single-position MCTS
                    let mut search = SearchEngine::new(
                        build_runner(backend, &onnx, Some(batch)),
                        SearchConfig {
                            nodes,
                            ..Default::default()
                        },
                        batch,
                    );
                    search.best_move(&game).unwrap()
                };
                match best {
                    Some(mv) => writeln!(stdout, "bestmove {}", move_to_uci(&mv)).unwrap(),
                    None => writeln!(stdout, "bestmove 0000").unwrap(),
                }
            }
            "quit" => break,
            _ => {}
        }
        stdout.flush().unwrap();
    }
}

#[derive(Deserialize)]
struct ApiReq {
    #[serde(default)]
    moves: Vec<String>,
}

#[derive(Serialize)]
struct ApiState {
    fen: String,
    moves: Vec<String>,
    san: String,
    legal: Vec<String>,
    turn: &'static str,
    check: bool,
    over: bool,
    result: Option<String>,
    reason: Option<String>,
    white_win_prob: f32,
}

fn game_to_api_state(game: &GameState, engine: &mut Engine<AnyRunner>) -> ApiState {
    let (_, wp, _) = engine.eval_single(&game.pos).unwrap();
    let white_wp = if game.pos.turn() == Color::White {
        wp
    } else {
        1.0 - wp
    };
    let outcome = game.pos.outcome().known();
    let is_rep3 = game.is_repetition(3);
    let is_50 = game.pos.halfmoves() >= 100;
    let (over, result, reason) = if let Some(out) = outcome {
        let res = match out {
            KnownOutcome::Decisive { winner: Color::White } => "1-0",
            KnownOutcome::Decisive { winner: Color::Black } => "0-1",
            KnownOutcome::Draw => "1/2-1/2",
        };
        let rsn = if game.pos.is_checkmate() {
            "checkmate"
        } else if game.pos.is_stalemate() {
            "stalemate"
        } else {
            "insufficient material"
        };
        (true, Some(res.to_string()), Some(rsn.to_string()))
    } else if is_rep3 {
        (true, Some("1/2-1/2".to_string()), Some("threefold repetition".to_string()))
    } else if is_50 {
        (true, Some("1/2-1/2".to_string()), Some("fifty moves".to_string()))
    } else {
        (false, None, None)
    };

    let legal: Vec<String> = game.pos.legal_moves().iter().map(move_to_uci).collect();
    let moves_uci: Vec<String> = game.moves.iter().map(move_to_uci).collect();
    // Build simple SAN move list
    let mut san_parts = Vec::new();
    let mut replay = Chess::default();
    for (i, &mv) in game.moves.iter().enumerate() {
        let san = shakmaty::san::SanPlus::from_move_and_play_unchecked(&mut replay, mv);
        if i % 2 == 0 {
            san_parts.push(format!("{}. {san}", i / 2 + 1));
        } else {
            san_parts.push(san.to_string());
        }
    }

    ApiState {
        fen: shakmaty::fen::Fen::from_position(&game.pos, shakmaty::EnPassantMode::Legal).to_string(),
        moves: moves_uci,
        san: san_parts.join(" "),
        legal,
        turn: if game.pos.turn() == Color::White { "w" } else { "b" },
        check: game.pos.is_check(),
        over,
        result,
        reason,
        white_win_prob: white_wp,
    }
}

fn cmd_serve(checkpoint: &str, port: u16, backend: BackendArg, nodes: usize) {
    let w = load_weights(checkpoint);
    let params = w.param_count();
    let batch = if nodes > 1 { 8 } else { 1 };
    let opts = ExportOptions {
        batch_size: Some(batch),
        ..Default::default()
    };
    let onnx = export_onnx(&w, opts);
    let mut engine = Engine::new(build_runner(backend, &onnx, Some(batch)), batch);
    let mut search = (nodes > 1).then(|| {
        SearchEngine::new(
            build_runner(backend, &onnx, Some(batch)),
            SearchConfig {
                nodes,
                ..Default::default()
            },
            batch,
        )
    });
    let page = fs::read("assets/demo.html").expect("missing assets/demo.html");
    let info_json = serde_json::json!({
        "name": format!("pawn-rs ({}, nodes={nodes})", engine.runner.backend_name()),
        "params": params
    })
    .to_string();

    let server = tiny_http::Server::http(("127.0.0.1", port)).expect("failed to bind HTTP server");
    println!("Pawn-RS ({params} params, backend={}) at http://localhost:{port}", engine.runner.backend_name());

    for mut req in server.incoming_requests() {
        let method = req.method().as_str().to_string();
        let url = req.url().to_string();
        match (method.as_str(), url.as_str()) {
            ("GET", "/") => {
                let resp = tiny_http::Response::from_data(page.clone()).with_header(
                    tiny_http::Header::from_bytes("Content-Type", "text/html; charset=utf-8").unwrap(),
                );
                let _ = req.respond(resp);
            }
            ("GET", "/api/info") => {
                let resp = tiny_http::Response::from_string(info_json.clone()).with_header(
                    tiny_http::Header::from_bytes("Content-Type", "application/json").unwrap(),
                );
                let _ = req.respond(resp);
            }
            ("POST", "/api/play") | ("POST", "/api/state") => {
                let mut body = String::new();
                let _ = req.as_reader().read_to_string(&mut body);
                let parsed: ApiReq = serde_json::from_str(&body).unwrap_or(ApiReq { moves: vec![] });
                let mut game = GameState::new();
                let mut ok = true;
                for mv_s in &parsed.moves {
                    if game.push_uci(mv_s).is_err() {
                        ok = false;
                        break;
                    }
                }
                if !ok {
                    let resp = tiny_http::Response::from_string(r#"{"error":"illegal move list"}"#)
                        .with_status_code(400);
                    let _ = req.respond(resp);
                    continue;
                }
                if url == "/api/play" && game.pos.outcome().known().is_none() && !game.is_repetition(3) {
                    let mv = if let Some(s) = &mut search {
                        s.best_move(&game).unwrap()
                    } else {
                        engine.best_move(&game, 0.0, true).unwrap().map(|(m, _)| m)
                    };
                    if let Some(m) = mv {
                        game.push(m);
                    }
                }
                let st = serde_json::to_string(&game_to_api_state(&game, &mut engine)).unwrap();
                let resp = tiny_http::Response::from_string(st).with_header(
                    tiny_http::Header::from_bytes("Content-Type", "application/json").unwrap(),
                );
                let _ = req.respond(resp);
            }
            _ => {
                let _ = req.respond(tiny_http::Response::from_string("{}").with_status_code(404));
            }
        }
    }
}

fn main() {
    init_ort_tract();
    let cli = Cli::parse();
    match cli.cmd {
        Cmd::Export {
            checkpoint,
            output,
            batch,
            precision,
            gelu,
            no_graph_opt,
            no_gab_matmul_pool,
        } => {
            let w = load_weights(&checkpoint);
            let opts = ExportOptions {
                batch_size: (batch > 0).then_some(batch),
                fold_weights: !no_graph_opt,
                flat_qk_mul: !no_graph_opt,
                fuse_up_gemm: !no_graph_opt,
                gab_matmul_pool: !no_gab_matmul_pool,
                flat_2d_stream: !no_graph_opt,
                gelu: gelu.into(),
                block_precision: precision.into(),
                value_sigmoid: false,
            };
            let bytes = export_onnx(&w, opts);
            fs::write(&output, &bytes).expect("failed to write ONNX file");
            println!(
                "Exported {} ({:.1} KB, batch={:?}, precision={:?}, gelu={:?})",
                output.display(),
                bytes.len() as f64 / 1024.0,
                opts.batch_size,
                opts.block_precision,
                opts.gelu
            );
        }
        Cmd::Verify { checkpoint } => cmd_verify(&checkpoint),
        Cmd::Bench {
            checkpoint,
            iters,
            warmup,
        } => cmd_bench(&checkpoint, iters, warmup),
        Cmd::Profile {
            checkpoint,
            batch,
            iters,
            baseline,
            dynamic,
        } => cmd_profile(&checkpoint, batch, iters, baseline, dynamic),
        Cmd::Puzzles {
            checkpoint,
            puzzles,
            limit,
            backend,
            batch,
            precision,
            gelu,
            nodes,
            threads,
        } => cmd_puzzles(&checkpoint, &puzzles, limit, backend, batch, precision, gelu, nodes, threads),
        Cmd::Uci {
            checkpoint,
            backend,
            nodes,
            avoid_repetition,
        } => cmd_uci(&checkpoint, backend, nodes, avoid_repetition),
        Cmd::Serve {
            checkpoint,
            port,
            backend,
            nodes,
        } => cmd_serve(&checkpoint, port, backend, nodes),
    }
}
