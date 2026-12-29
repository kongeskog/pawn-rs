use std::fs;
use std::path::PathBuf;

use pawn_core::{
    BlockPrecision, Engine, ExportOptions, GameState, ModelRunner, PawnWeights, SearchConfig,
    SearchEngine, SearchStrategy, TractRunner,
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
fn test_tract_onnx_matches_reference() {
    let w = load_weights();
    assert_eq!(w.param_count(), 942_057);

    let onnx_dyn = export_onnx(&w, ExportOptions::default());
    let onnx_b1 = export_onnx(
        &w,
        ExportOptions {
            batch_size: Some(1),
            ..Default::default()
        },
    );
    let mut dyn_runner = TractRunner::from_onnx_bytes(&onnx_dyn, None, false).unwrap();
    let mut b1_runner = TractRunner::from_onnx_bytes(&onnx_b1, None, false).unwrap();
    assert_eq!(dyn_runner.fixed_batch_size(), None);
    assert_eq!(b1_runner.fixed_batch_size(), Some(1));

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

        let (dyn_pol, dyn_val) = dyn_runner.run_batch(&enc.pieces, &enc.aux, 1).unwrap();
        let (b1_pol, b1_val) = b1_runner.run_batch(&enc.pieces, &enc.aux, 1).unwrap();

        let max_dyn = dyn_pol
            .iter()
            .zip(ref_pol.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let max_b1 = b1_pol
            .iter()
            .zip(ref_pol.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);

        assert!(max_dyn < 1e-3, "tract dynamic policy mismatch: {max_dyn}");
        assert!(max_b1 < 1e-3, "tract static B=1 policy mismatch: {max_b1}");
        assert!((dyn_val[0] - ref_wp).abs() < 1e-4);
        assert!((b1_val[0] - ref_wp).abs() < 1e-4);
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

    let runner = TractRunner::from_onnx_bytes(&onnx, None, false).unwrap();
    let mut engine = Engine::new(runner, 1);
    let game = GameState::new();
    let (mv, wp) = engine.best_move(&game, 0.0, false).unwrap().unwrap();
    assert_eq!(move_to_uci(&mv), "e2e4");
    assert!(wp > 0.5 && wp < 0.6);

    // Verify PUCT MCTS runs cleanly on a tactical puzzle position
    let runner2 = TractRunner::from_onnx_bytes(&onnx, None, false).unwrap();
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
