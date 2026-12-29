use pawn_core::{
    Engine, ExportOptions, GameState, ModelRunner, PawnWeights, SearchConfig, SearchStrategy,
    TractDirectRunner,
    board::move_to_uci,
    export_onnx, search_best_move_with_value,
};
use serde::Serialize;
use shakmaty::{Chess, Color, EnPassantMode, KnownOutcome, Position, fen::Fen, san::SanPlus};
use wasm_bindgen::prelude::*;

#[derive(Serialize)]
struct MoveResult {
    best_move: Option<String>,
    white_win_prob: f32,
}

#[derive(Serialize)]
struct GameSnapshot {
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
    played_move: Option<String>,
}

fn game_from_moves_json(moves_json: &str) -> Result<GameState, JsValue> {
    let moves: Vec<String> =
        serde_json::from_str(moves_json).map_err(|e| JsValue::from_str(&e.to_string()))?;
    let mut game = GameState::new();
    for m in &moves {
        game.push_uci(m)
            .map_err(|e| JsValue::from_str(&e.to_string()))?;
    }
    Ok(game)
}

fn build_snapshot(
    game: &GameState,
    mut white_win_prob: f32,
    played_move: Option<String>,
) -> Result<String, JsValue> {
    let outcome = game.pos.outcome().known();
    let is_rep3 = game.is_repetition(3);
    let is_50 = game.pos.halfmoves() >= 100;
    let (over, result, reason) = if let Some(out) = outcome {
        let res = match out {
            KnownOutcome::Decisive { winner: Color::White } => {
                white_win_prob = 1.0;
                "1-0"
            }
            KnownOutcome::Decisive { winner: Color::Black } => {
                white_win_prob = 0.0;
                "0-1"
            }
            KnownOutcome::Draw => {
                white_win_prob = 0.5;
                "1/2-1/2"
            }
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
        white_win_prob = 0.5;
        (true, Some("1/2-1/2".to_string()), Some("threefold repetition".to_string()))
    } else if is_50 {
        white_win_prob = 0.5;
        (true, Some("1/2-1/2".to_string()), Some("fifty-move rule".to_string()))
    } else {
        (false, None, None)
    };

    let legal: Vec<String> = game.pos.legal_moves().iter().map(move_to_uci).collect();
    let moves_uci: Vec<String> = game.moves.iter().map(move_to_uci).collect();

    let mut san_parts = Vec::with_capacity(game.moves.len());
    let mut replay = Chess::default();
    for (i, &mv) in game.moves.iter().enumerate() {
        let san = SanPlus::from_move_and_play_unchecked(&mut replay, mv);
        if i.is_multiple_of(2) {
            san_parts.push(format!("{}. {san}", i / 2 + 1));
        } else {
            san_parts.push(san.to_string());
        }
    }

    let snap = GameSnapshot {
        fen: Fen::from_position(&game.pos, EnPassantMode::Legal).to_string(),
        moves: moves_uci,
        san: san_parts.join(" "),
        legal,
        turn: if game.pos.turn() == Color::White { "w" } else { "b" },
        check: game.pos.is_check(),
        over,
        result,
        reason,
        white_win_prob,
        played_move,
    };
    serde_json::to_string(&snap).map_err(|e| JsValue::from_str(&e.to_string()))
}

#[wasm_bindgen]
pub struct PawnWasm {
    engine: Engine<TractDirectRunner>,
}

#[wasm_bindgen]
impl PawnWasm {
    /// Load a pre-exported ONNX model (dynamic batch "B" recommended, e.g. `pawn-1m-f16.onnx`).
    #[wasm_bindgen(constructor)]
    pub fn new(onnx_bytes: &[u8]) -> Result<PawnWasm, JsValue> {
        let runner = TractDirectRunner::from_onnx_bytes(onnx_bytes, None, false)
            .map_err(|e| JsValue::from_str(&e.to_string()))?;
        Ok(Self {
            engine: Engine::new(runner, 8),
        })
    }

    /// Load directly from Pawn's `.json` config + `.safetensors` weights.
    /// Exports a static `B=1` ONNX graph in-memory for lowest WASM SIMD128 latency (~2x faster load, ~26% faster inference).
    #[wasm_bindgen]
    pub fn from_safetensors(config_json: &str, safetensors_bytes: &[u8]) -> Result<PawnWasm, JsValue> {
        let weights = PawnWeights::from_bytes(config_json, safetensors_bytes)
            .map_err(|e| JsValue::from_str(&e.to_string()))?;
        let onnx = export_onnx(
            &weights,
            ExportOptions {
                batch_size: Some(1),
                ..ExportOptions::default()
            },
        );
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

    /// Return full game state (FEN, legal moves, SAN, check/outcome, win probability).
    /// When `evaluate` is false, skips the neural net pass (useful for instant rendering of a human move).
    #[wasm_bindgen]
    pub fn state_from_moves(
        &mut self,
        moves_json: &str,
        evaluate: Option<bool>,
        fallback_white_wp: Option<f32>,
    ) -> Result<String, JsValue> {
        let game = game_from_moves_json(moves_json)?;
        let white_wp = if evaluate.unwrap_or(true) {
            let (_, stm_wp, _) = self
                .engine
                .eval_single(&game.pos)
                .map_err(|e| JsValue::from_str(&e.to_string()))?;
            if game.pos.turn() == Color::White {
                stm_wp
            } else {
                1.0 - stm_wp
            }
        } else {
            fallback_white_wp.unwrap_or(0.5)
        };
        build_snapshot(&game, white_wp, None)
    }

    /// Play Pawn's move from a UCI move list (`nodes <= 1`: single forward pass; `nodes > 1`: PUCT MCTS)
    /// and return the full updated `GameSnapshot` JSON without running a redundant post-move pass.
    #[wasm_bindgen]
    pub fn play_move(
        &mut self,
        moves_json: &str,
        nodes: usize,
        avoid_repetition: bool,
    ) -> Result<String, JsValue> {
        let mut game = game_from_moves_json(moves_json)?;
        let is_over = game.pos.outcome().known().is_some()
            || game.is_repetition(3)
            || game.pos.halfmoves() >= 100;
        let mut played = None;
        let mut white_wp = 0.5f32;

        if !is_over {
            let mover = game.pos.turn();
            let res = if nodes <= 1 {
                self.engine
                    .best_move(&game, 0.0, avoid_repetition)
                    .map_err(|e| JsValue::from_str(&e.to_string()))?
            } else {
                let leaf_batch = if self.engine.runner.fixed_batch_size() == Some(1) {
                    1
                } else {
                    8.min(nodes)
                };
                let cfg = SearchConfig {
                    strategy: SearchStrategy::Mcts,
                    nodes,
                    leaf_batch,
                    ..Default::default()
                };
                search_best_move_with_value(&mut self.engine, &game, &cfg)
                    .map_err(|e| JsValue::from_str(&e.to_string()))?
            };
            if let Some((m, mover_wp)) = res {
                white_wp = if mover == Color::White {
                    mover_wp
                } else {
                    1.0 - mover_wp
                };
                played = Some(move_to_uci(&m));
                game.push(m);
            }
        }
        build_snapshot(&game, white_wp, played)
    }
}
