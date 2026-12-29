//! Searchless Pawn engine: batched move selection with legal-move masking and repetition avoidance.

use rand::Rng;
use shakmaty::{Chess, Move};

use crate::board::{GameState, encode_position, legal_moves_indexed};
use crate::runner::{ModelRunner, RunnerError};

pub struct Engine<R: ModelRunner> {
    pub runner: R,
    pub max_batch: usize,
}

#[derive(Debug, Clone)]
pub struct EvalOutput {
    pub policy: Vec<f32>, // len = batch * 4096
    pub value: Vec<f32>,  // len = batch (win probability for side to move in [0, 1])
    pub flips: Vec<bool>,
}

impl<R: ModelRunner> Engine<R> {
    pub fn new(runner: R, max_batch: usize) -> Self {
        Self { runner, max_batch }
    }

    pub fn eval_positions(&mut self, positions: &[&Chess]) -> Result<EvalOutput, RunnerError> {
        let n = positions.len();
        if n == 0 {
            return Ok(EvalOutput {
                policy: Vec::new(),
                value: Vec::new(),
                flips: Vec::new(),
            });
        }
        let mut boards = Vec::with_capacity(n * 64);
        let mut aux = Vec::with_capacity(n * 2);
        let mut flips = Vec::with_capacity(n);
        for pos in positions {
            let enc = encode_position(pos);
            boards.extend_from_slice(&enc.pieces);
            aux.extend_from_slice(&enc.aux);
            flips.push(enc.flip);
        }

        let mut pol_all = Vec::with_capacity(n * 4096);
        let mut val_all = Vec::with_capacity(n);
        let chunk = self.max_batch.max(1);
        let mut i = 0;
        while i < n {
            let end = (i + chunk).min(n);
            let cnt = end - i;
            let (p, v) = self.runner.run_batch(
                &boards[i * 64..end * 64],
                &aux[i * 2..end * 2],
                cnt,
            )?;
            pol_all.extend_from_slice(&p);
            val_all.extend_from_slice(&v);
            i = end;
        }
        Ok(EvalOutput {
            policy: pol_all,
            value: val_all,
            flips,
        })
    }

    pub fn eval_single(&mut self, pos: &Chess) -> Result<(Vec<f32>, f32, bool), RunnerError> {
        let enc = encode_position(pos);
        let (pol, val) = self.runner.run_batch(&enc.pieces, &enc.aux, 1)?;
        Ok((pol, val[0], enc.flip))
    }

    /// Pick the best move for a single `GameState` (with optional repetition avoidance).
    pub fn best_move(
        &mut self,
        game: &GameState,
        temperature: f32,
        avoid_repetition: bool,
    ) -> Result<Option<(Move, f32)>, RunnerError> {
        let (logits, win_prob, flip) = self.eval_single(&game.pos)?;
        let mv = select_move(game, &logits, win_prob, flip, temperature, avoid_repetition);
        Ok(mv.map(|m| (m, win_prob)))
    }

    /// Batched move selection across multiple `GameState`s.
    pub fn best_moves(
        &mut self,
        games: &[&GameState],
        temperature: f32,
        avoid_repetition: bool,
    ) -> Result<Vec<Option<Move>>, RunnerError> {
        if games.is_empty() {
            return Ok(Vec::new());
        }
        let positions: Vec<&Chess> = games.iter().map(|g| &g.pos).collect();
        let eval = self.eval_positions(&positions)?;
        let mut out = Vec::with_capacity(games.len());
        for (i, game) in games.iter().enumerate() {
            let logits = &eval.policy[i * 4096..(i + 1) * 4096];
            let v = eval.value[i];
            let flip = eval.flips[i];
            out.push(select_move(game, logits, v, flip, temperature, avoid_repetition));
        }
        Ok(out)
    }
}

fn select_move(
    game: &GameState,
    logits: &[f32],
    win_prob: f32,
    flip: bool,
    temperature: f32,
    avoid_repetition: bool,
) -> Option<Move> {
    let mut legal = legal_moves_indexed(&game.pos, flip);
    if legal.is_empty() {
        return None;
    }
    if avoid_repetition && win_prob > 0.6 {
        let fresh: Vec<(usize, Move)> = legal
            .iter()
            .copied()
            .filter(|&(_, mv)| !game.would_repeat(mv))
            .collect();
        if !fresh.is_empty() {
            legal = fresh;
        }
    }

    if temperature > 0.0 {
        let max_s = legal
            .iter()
            .map(|&(idx, _)| logits[idx])
            .fold(f32::NEG_INFINITY, f32::max);
        let weights: Vec<f64> = legal
            .iter()
            .map(|&(idx, _)| (((logits[idx] - max_s) / temperature) as f64).exp())
            .collect();
        let sum: f64 = weights.iter().sum();
        let mut r: f64 = rand::rng().random::<f64>() * sum;
        for (k, &w) in weights.iter().enumerate() {
            r -= w;
            if r <= 0.0 {
                return Some(legal[k].1);
            }
        }
        return Some(legal.last().unwrap().1);
    }

    let mut best_k = 0;
    let mut best_s = f32::NEG_INFINITY;
    for (k, &(idx, _)) in legal.iter().enumerate() {
        let s = logits[idx];
        if s > best_s {
            best_s = s;
            best_k = k;
        }
    }
    Some(legal[best_k].1)
}
