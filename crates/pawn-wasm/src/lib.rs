use pawn_core::{
    Engine, ExportOptions, GameState, PawnWeights, SearchConfig, SearchEngine, SearchStrategy,
    TractDirectRunner,
    board::move_to_uci,
    export_onnx,
};
use serde::Serialize;
use shakmaty::{Color, Position};
use wasm_bindgen::prelude::*;

#[derive(Serialize)]
struct MoveResult {
    best_move: Option<String>,
    white_win_prob: f32,
}

#[wasm_bindgen]
pub struct PawnWasm {
    engine: Engine<TractDirectRunner>,
}

#[wasm_bindgen]
impl PawnWasm {
    /// Load a pre-exported ONNX model (dynamic batch "B" or fixed batch=1).
    #[wasm_bindgen(constructor)]
    pub fn new(onnx_bytes: &[u8]) -> Result<PawnWasm, JsValue> {
        let runner = TractDirectRunner::from_onnx_bytes(onnx_bytes, None, false)
            .map_err(|e| JsValue::from_str(&e.to_string()))?;
        Ok(Self {
            engine: Engine::new(runner, 1),
        })
    }

    /// Load directly from Pawn's `.json` config + `.safetensors` weights (exports ONNX in-memory!).
    #[wasm_bindgen]
    pub fn from_safetensors(config_json: &str, safetensors_bytes: &[u8]) -> Result<PawnWasm, JsValue> {
        let weights = PawnWeights::from_bytes(config_json, safetensors_bytes)
            .map_err(|e| JsValue::from_str(&e.to_string()))?;
        let onnx = export_onnx(&weights, ExportOptions::default());
        Self::new(&onnx)
    }

    /// Evaluate a FEN position and return JSON `{ best_move, white_win_prob }`.
    #[wasm_bindgen]
    pub fn best_move_from_fen(&mut self, fen: &str) -> Result<String, JsValue> {
        let game = GameState::from_fen(fen).map_err(|e| JsValue::from_str(&e.to_string()))?;
        let res = self
            .engine
            .best_move(&game, 0.0, false)
            .map_err(|e| JsValue::from_str(&e.to_string()))?;
        let (best_move, stm_wp) = match res {
            Some((mv, wp)) => (Some(move_to_uci(&mv)), wp),
            None => (None, 0.5),
        };
        let white_win_prob = if game.pos.turn() == Color::White {
            stm_wp
        } else {
            1.0 - stm_wp
        };
        serde_json::to_string(&MoveResult {
            best_move,
            white_win_prob,
        })
        .map_err(|e| JsValue::from_str(&e.to_string()))
    }

    /// Play a move from a UCI move history (JSON array of UCI strings), with optional MCTS nodes.
    #[wasm_bindgen]
    pub fn play_from_moves(
        &mut self,
        moves_json: &str,
        avoid_repetition: bool,
    ) -> Result<String, JsValue> {
        let moves: Vec<String> = serde_json::from_str(moves_json)
            .map_err(|e| JsValue::from_str(&e.to_string()))?;
        let mut game = GameState::new();
        for m in &moves {
            game.push_uci(m)
                .map_err(|e| JsValue::from_str(&e.to_string()))?;
        }
        let res = self
            .engine
            .best_move(&game, 0.0, avoid_repetition)
            .map_err(|e| JsValue::from_str(&e.to_string()))?;
        let (best_move, stm_wp) = match res {
            Some((mv, wp)) => (Some(move_to_uci(&mv)), wp),
            None => (None, 0.5),
        };
        let white_win_prob = if game.pos.turn() == Color::White {
            stm_wp
        } else {
            1.0 - stm_wp
        };
        serde_json::to_string(&MoveResult {
            best_move,
            white_win_prob,
        })
        .map_err(|e| JsValue::from_str(&e.to_string()))
    }
}

/// Optional MCTS search in WASM (pass ONNX bytes and FEN, runs PUCT search for `nodes` visits).
#[wasm_bindgen]
pub fn mcts_best_move_from_fen(onnx_bytes: &[u8], fen: &str, nodes: usize) -> Result<String, JsValue> {
    let runner = TractDirectRunner::from_onnx_bytes(onnx_bytes, None, false)
        .map_err(|e| JsValue::from_str(&e.to_string()))?;
    let mut search = SearchEngine::new(
        runner,
        SearchConfig {
            strategy: SearchStrategy::Mcts,
            nodes,
            leaf_batch: 1,
            ..Default::default()
        },
        1,
    );
    let game = GameState::from_fen(fen).map_err(|e| JsValue::from_str(&e.to_string()))?;
    let mv = search
        .best_move(&game)
        .map_err(|e| JsValue::from_str(&e.to_string()))?;
    Ok(mv.map(|m| move_to_uci(&m)).unwrap_or_default())
}
