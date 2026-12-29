use std::fs;
use std::path::PathBuf;

use pawn_core::{
    BlockPrecision, Engine, ExportOptions, GameState, ModelRunner, OrtTractRunner, PawnWeights,
    SearchConfig, SearchEngine, SearchStrategy, TractDirectRunner,
    board::{encode_position, move_to_uci},
    export_onnx,
};

fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn load_weights() -> PawnWeights {
    let root = workspace_root();
    let cfg = fs::read_to_string(root.join("weights/pawn-1m.json")).unwrap();
    let st = fs::read(root.join("weights/pawn-1m.safetensors")).unwrap();
    PawnWeights::from_bytes(&cfg, &st).unwrap()
}

#[test]
fn test_ort_tract_and_tract_direct_match_reference() {
    let w = load_weights();
    assert_eq!(w.param_count(), 942_057);

    let onnx = export_onnx(&w, ExportOptions::default());
    let mut ort_runner = OrtTractRunner::from_onnx_bytes(&onnx, None, false).unwrap();
    let mut direct_runner = TractDirectRunner::from_onnx_bytes(&onnx, None, false).unwrap();

    let fens = [
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1",
        "r5k1/1pp2Bp1/5n1p/1q2N3/3P4/7P/5PP1/4Q1K1 b - - 2 30",
    ];

    for fen in fens {
        let game = GameState::from_fen(fen).unwrap();
        let enc = encode_position(&game.pos);
        let (ref_pol, ref_val_logit) = w.reference_forward_single(&enc.pieces, &enc.aux);
        let ref_wp = pawn_core::board::sigmoid(ref_val_logit);

        let (ort_pol, ort_val) = ort_runner.run_batch(&enc.pieces, &enc.aux, 1).unwrap();
        let (dir_pol, dir_val) = direct_runner.run_batch(&enc.pieces, &enc.aux, 1).unwrap();

        let max_ort = ort_pol
            .iter()
            .zip(ref_pol.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let max_dir = dir_pol
            .iter()
            .zip(ref_pol.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);

        assert!(max_ort < 1e-3, "ort-tract policy mismatch: {max_ort}");
        assert!(max_dir < 1e-3, "tract-direct policy mismatch: {max_dir}");
        assert!((ort_val[0] - ref_wp).abs() < 1e-4);
        assert!((dir_val[0] - ref_wp).abs() < 1e-4);
    }
}

#[test]
fn test_f16_storage_and_mcts_puzzle() {
    let w = load_weights();
    let onnx = export_onnx(
        &w,
        ExportOptions {
            block_precision: BlockPrecision::F16Storage,
            ..Default::default()
        },
    );
    assert!(onnx.len() < 2_100_000, "F16Storage ONNX should be ~2 MB");

    let runner = OrtTractRunner::from_onnx_bytes(&onnx, None, false).unwrap();
    let mut engine = Engine::new(runner, 1);
    let game = GameState::new();
    let (mv, wp) = engine.best_move(&game, 0.0, false).unwrap().unwrap();
    assert_eq!(move_to_uci(&mv), "e2e4");
    assert!(wp > 0.5 && wp < 0.6);

    // Verify PUCT MCTS runs cleanly on a tactical puzzle position
    let runner2 = OrtTractRunner::from_onnx_bytes(&onnx, None, false).unwrap();
    let mut search = SearchEngine::new(
        runner2,
        SearchConfig {
            strategy: SearchStrategy::Mcts,
            nodes: 16,
            leaf_batch: 4,
            ..Default::default()
        },
        4,
    );
    let mut puzzle = GameState::from_fen("r5k1/1pp2Bp1/5n1p/1q2N3/3P4/7P/5PP1/4Q1K1 b - - 2 30").unwrap();
    puzzle.push_uci("g8f8").unwrap();
    let mv2 = search.best_move(&puzzle).unwrap().unwrap();
    assert_eq!(move_to_uci(&mv2), "f7c4");
}
