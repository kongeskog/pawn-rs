# pawn-rs

A pure-Rust rewrite of [d3xvn/pawn](https://github.com/d3xvn/pawn) (a 0.94M-parameter searchless chess transformer) with ONNX CPU inference powered by [`ort`](https://ort.pyke.io/) + [`ort-tract`](https://ort.pyke.io/backends/tract) on native and `tract-onnx` directly on `wasm32-unknown-unknown`.

**[Play Pawn-RS in your browser (WebAssembly SIMD128)](https://kongeskog.github.io/pawn-rs/)** — runs 100% locally in a Web Worker (~8 ms/move searchless, optional 16/64/256-node MCTS).

Zero Python, zero PyTorch, zero C/C++ ONNX Runtime binaries.

## Workspace Layout

- `crates/pawn-core` — WASM-compatible core library:
  - `board.rs` — Board encoding, move indexing, Zobrist repetition history via `shakmaty`
  - `weights.rs` — Pure-Rust `.safetensors` (BF16/F16/F32) loader + exact reference forward pass
  - `onnx_proto.rs` & `onnx_export.rs` — Zero-dependency pure-Rust ONNX protobuf serializer & graph optimizer
  - `runner.rs` — `OrtTractRunner` (`ort` + `ort-tract` on native) and `TractDirectRunner` (`tract-onnx` with `SimpleState` reuse on native & `wasm32`)
  - `engine.rs` — Batched searchless move selection with legal-move masking and repetition avoidance
  - `search.rs` — Arena-allocated AlphaZero/Lc0-style PUCT MCTS and one-ply `value1` search
- `crates/pawn-cli` — CLI binary (`pawn`): `export`, `verify`, `bench`, `profile`, `puzzles`, `uci`, `serve`
- `crates/pawn-wasm` — `wasm-bindgen` bindings (`PawnWasm`, `mcts_best_move_from_fen`) for browser / Node.js
- `weights/` — Original `pawn-1m.{json,safetensors}` (1.9 MB) and pre-exported `pawn-1m-f16.onnx` (1.99 MB, F16 storage → F32 compute)

## Accuracy Verification (DeepMind 10,000-Puzzle Benchmark)

| Mode | Model | Accuracy | Speed (22 CPUs) | Original MLX README |
|---|---|---:|---:|---:|
| Searchless (1 node) | F32 ONNX (3.73 MB) | **74.61%** (7,461/10,000) | 6.34 s (1,578 puzzles/s, B=32) | 74.6% |
| Searchless (1 node) | F16Storage ONNX (1.99 MB) | **74.63%** (7,463/10,000) | **3.94 s (2,541 puzzles/s, B=16)** | 74.6% |
| PUCT MCTS (64 nodes) | F32 ONNX (200-puzzle sample) | **90.50%** (181/200) | 4.86 s (41.1 puzzles/s) | 90.0% |

Numerical parity vs. exact pure-Rust reference forward pass: `max_pol_err = 3.1e-5`, `max_val_err = 0.0`, 5/5 top-1 move match.

## Benchmarks (Intel Core Ultra 9 275HX, 22 cores, AVX2+FMA, Ubuntu Linux)

### Python (`d3xvn/pawn` + `mlx[cpu]`) vs. Pure Rust (`ort-tract` / WASM SIMD128)

| Workload | Python / MLX CPU (BF16) | Rust WASM SIMD128 (Node) | Rust `ort-tract` (1T) | Rust `ort-tract` (22T) | Rust vs. Python |
|---|---:|---:|---:|---:|---:|
| **B=1 median** | 15.77 ms (63.2 pos/s) | **7.80 ms** (124.7 pos/s) | **2.11 ms** (462.2 pos/s) | 5,841 pos/s | **7.5× faster** (WASM: 2.0×) |
| **B=8 median** | 108.24 ms (73.6 pos/s) | — | **16.13 ms** (495.3 pos/s) | **5,421–6,228 pos/s** | **6.7× (1T) / ~75–85× (22T)** |
| **1,000 DeepMind puzzles** (searchless) | 26.41 s (37.9 puz/s) | — | **3.81 s** (262.3 puz/s) | **0.48 s** (2,078 puz/s) | **6.9× (1T) / 55× (22T)** |
| **50 DeepMind puzzles** (MCTS 64 nodes) | 74.64 s (0.7 puz/s) | — | **10.77 s** (4.6 puz/s) | **1.44 s** (34.7 puz/s) | **6.9× (1T) / 52× (22T)** |
| **Model load** | **13.6 ms** | 179.2 ms | 63.2 ms | — | MLX loads raw tensors without packing |
| **Peak RSS (1k puzzles)** | 380.8 MB | — | **59.5 MB** | 369.2 MB | **6.4× less RAM (1T)** |

*Note: Original `d3xvn/pawn` targets Apple Silicon Metal GPU (where batched MLX reaches ~5,000 pos/s during training at `batch=1024`). On Linux x86_64 CPU, `mlx[cpu]` tops out at ~74 pos/s while 22-core `ort-tract` reaches 5,400–6,200 pos/s on pure CPU.*

### Native & WebAssembly Breakdown

| Configuration | Batch | Load | Median | Mean | Throughput |
|---|---:|---:|---:|---:|---:|
| `ort-tract` baseline dynamic (`release-fat`) | 1 | 86.3 ms | 2.159 ms | 2.216 ms | 451.2 pos/s |
| `ort-tract` optimized F32 (3.73 MB) | 1 | 63.2 ms | **2.110 ms** | **2.163 ms** | **462.2 pos/s** |
| `ort-tract` optimized F16Storage (1.99 MB) | 1 | 65.4 ms | 2.164 ms | 2.218 ms | 450.8 pos/s |
| `tract-direct` optimized F32 | 1 | 65.1 ms | 2.126 ms | 2.181 ms | 458.4 pos/s |
| `pawn-wasm` SIMD128 (`wasm-opt -O3`, 16 MB / 4.14 MB gzip) | 1 | 179.2 ms | **7.80 ms** | **8.02 ms** | **124.7 pos/s** |

## Usage

```bash
# Build optimized native CLI (or use --release for fast builds)
RUSTFLAGS="-C target-cpu=native" cargo build --profile release-fat -p pawn-cli

# Export optimized ONNX graphs directly from Pawn's safetensors
./target/release-fat/pawn export --batch 0 --precision f32 -o weights/pawn-1m-f32.onnx
./target/release-fat/pawn export --batch 0 --precision f16-storage -o weights/pawn-1m-f16.onnx

# Verify numerical parity, benchmark, and profile node-by-node
./target/release-fat/pawn verify
./target/release-fat/pawn bench
./target/release-fat/pawn profile --dynamic

# Download DeepMind puzzles and evaluate (searchless or with PUCT MCTS)
mkdir -p data
curl -L -o data/puzzles.csv https://storage.googleapis.com/searchless_chess/data/puzzles.csv
./target/release-fat/pawn puzzles --precision f16-storage --batch 16
./target/release-fat/pawn puzzles --limit 200 --nodes 64

# Run as a UCI chess engine or local browser demo
./target/release-fat/pawn uci --avoid-repetition
./target/release-fat/pawn serve --port 8000

# Cross-compile to WebAssembly with SIMD128
RUSTFLAGS='--cfg getrandom_backend="wasm_js" -C target-feature=+simd128' \
  cargo build --release -p pawn-wasm --target wasm32-unknown-unknown
wasm-bindgen --target web --out-dir pkg-web target/wasm32-unknown-unknown/release/pawn_wasm.wasm
wasm-opt -O3 --enable-simd --enable-bulk-memory --enable-nontrapping-float-to-int \
  --enable-sign-ext --enable-mutable-globals --enable-reference-types \
  -o pkg-web/pawn_wasm_bg.wasm pkg-web/pawn_wasm_bg.wasm
```

## Key Optimization Notes

1. **Dynamic batch `B` beats static `B=1` by ~20% on x86_64 AVX2+FMA**: Tract's static cost model selects `fma_mmm_f32_8x8` for `n=64`, whereas symbolic `64*B` selects `fma_mmm_f32_16x6` (~93 GFLOP/s single-core vs ~75 GFLOP/s).
2. **Exact algebraic RMSNorm weight folding**: Folding `n1.weight`, `n2.weight`, `kn.weight`, `norm.weight`, `head_dim^-0.5`, and `policy_dim^-0.5` into adjacent linear / QK weights eliminates 26 elementwise `Mul` ops with zero accuracy loss.
3. **2D residual stream & fused `up`/`qkv` GEMMs**: Avoiding `Split` directly on `qkv`/`up` keeps them as single wide GEMMs (`[64*B, 288]` and `[64*B, 384]`), and flattening QK scaling from 5D to 2D cuts QK multiply overhead by 13× (85 µs → 6.4 µs).
4. **F16 weight storage + F32 compute (`F16Storage`)**: Stores transformer block weights in FP16 with `Cast(F16 → F32)` nodes that tract constant-folds at load time, cutting ONNX size from 3.73 MB to 1.99 MB with negligible latency difference and identical 74.6% puzzle accuracy.
5. **WASM note**: `ort-sys` v2.0.0-rc.14 changes `CreateSession`/`CreateSessionFromArray` to async Rust fns on `wasm32`, which `ort-tract` v0.5.0+0.23 does not yet implement. `pawn-core` uses `ort` + `ort-tract` on native and drops directly to the same `tract-onnx` 0.23 engine on `wasm32-unknown-unknown` behind the shared `ModelRunner` trait.

## Acknowledgements

Original model architecture, training, weights (`weights/pawn-1m.*`), and browser UI (`assets/demo.html`) are from [d3xvn/pawn](https://github.com/d3xvn/pawn) by Deven Joshi (MIT License).

## License

MIT
