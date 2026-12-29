//! Optional search on top of Pawn: `value1` (one-ply value search) and AlphaZero/Lc0-style PUCT MCTS.
//! Exact port of `pawn/search.py` using arena-allocated nodes for high speed and WASM compatibility.

use shakmaty::{Chess, Color, KnownOutcome, Move, Position};

use crate::board::{GameState, legal_moves_indexed, position_hash};
use crate::engine::Engine;
use crate::runner::{ModelRunner, RunnerError};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SearchStrategy {
    Value1,
    Mcts,
}

#[derive(Debug, Clone, Copy)]
pub struct SearchConfig {
    pub strategy: SearchStrategy,
    pub nodes: usize,
    pub leaf_batch: usize,
    pub c_init: f64,
    pub c_base: f64,
    pub fpu_reduction: f64,
    pub policy_temp: f32,
    pub draw_score: f64,
    pub value_temp: f64,
}

impl Default for SearchConfig {
    fn default() -> Self {
        Self {
            strategy: SearchStrategy::Mcts,
            nodes: 100,
            leaf_batch: 8,
            c_init: 0.8,
            c_base: 19652.0,
            fpu_reduction: 0.6,
            policy_temp: 1.3,
            draw_score: 0.0,
            value_temp: 1.0,
        }
    }
}

#[derive(Debug, Clone)]
struct Node {
    prior: f64,
    n: u32,
    w: f64, // summed value from perspective of player who moved into this node
    moves: Vec<Move>,
    children: Vec<usize>, // indices into arena
    expanded: bool,
    terminal: Option<f64>,
    pending: bool,
}

impl Node {
    fn new(prior: f64) -> Self {
        Self {
            prior,
            n: 0,
            w: 0.0,
            moves: Vec::new(),
            children: Vec::new(),
            expanded: false,
            terminal: None,
            pending: false,
        }
    }
}

/// Terminal value from side-to-move perspective if game is over, else None.
fn terminal_value(pos: &Chess, history: &[u64], draw: f64) -> Option<f64> {
    if let Some(outcome) = pos.outcome().known() {
        return match outcome {
            KnownOutcome::Decisive { .. } => Some(-1.0), // side to move is checkmated
            KnownOutcome::Draw => Some(draw),
        };
    }
    if pos.halfmoves() >= 100 {
        return Some(draw);
    }
    // Check if current position repeated (count >= 2)
    let cur = position_hash(pos);
    let count = history.iter().filter(|&&h| h == cur).count();
    if count >= 2 {
        return Some(draw);
    }
    None
}

pub struct SearchEngine<R: ModelRunner> {
    pub engine: Engine<R>,
    pub cfg: SearchConfig,
}

type EvalTempResult = Result<(Vec<f32>, Vec<f64>, Vec<bool>), RunnerError>;

impl<R: ModelRunner> SearchEngine<R> {
    pub fn new(runner: R, cfg: SearchConfig, max_batch: usize) -> Self {
        Self {
            engine: Engine::new(runner, max_batch),
            cfg,
        }
    }

    fn eval_value_temp(&mut self, positions: &[&Chess]) -> EvalTempResult {
        let out = self.engine.eval_positions(positions)?;
        let vals: Vec<f64> = if (self.cfg.value_temp - 1.0).abs() > 1e-9 {
            out.value
                .iter()
                .map(|&v| {
                    let p = (v as f64).clamp(1e-6, 1.0 - 1e-6);
                    let logit = (p / (1.0 - p)).ln();
                    1.0 / (1.0 + (-logit / self.cfg.value_temp).exp())
                })
                .collect()
        } else {
            out.value.iter().map(|&v| v as f64).collect()
        };
        Ok((out.policy, vals, out.flips))
    }

    pub fn best_move(&mut self, game: &GameState) -> Result<Option<Move>, RunnerError> {
        match self.cfg.strategy {
            SearchStrategy::Value1 => self.value1_single(game),
            SearchStrategy::Mcts => self.mcts_single(game),
        }
    }

    fn value1_single(&mut self, game: &GameState) -> Result<Option<Move>, RunnerError> {
        let flip = game.pos.turn() == Color::Black;
        let legal: Vec<Move> = legal_moves_indexed(&game.pos, flip)
            .into_iter()
            .map(|(_, mv)| mv)
            .collect();
        if legal.is_empty() {
            return Ok(None);
        }

        let mut scores = vec![f64::NEG_INFINITY; legal.len()];
        let mut child_positions = Vec::new();
        let mut child_indices = Vec::new();

        for (mi, &mv) in legal.iter().enumerate() {
            let mut next = game.pos.clone();
            next.play_unchecked(mv);
            let mut next_hist = game.hashes.clone();
            next_hist.push(position_hash(&next));
            if let Some(t) = terminal_value(&next, &next_hist, -self.cfg.draw_score) {
                scores[mi] = -t;
            } else {
                child_positions.push(next);
                child_indices.push(mi);
            }
        }

        if !child_positions.is_empty() {
            let refs: Vec<&Chess> = child_positions.iter().collect();
            let (_, vals, _) = self.eval_value_temp(&refs)?;
            for (mi, v) in child_indices.into_iter().zip(vals) {
                scores[mi] = -(2.0 * v - 1.0);
            }
        }

        let mut best_i = 0;
        let mut best_s = f64::NEG_INFINITY;
        for (i, &s) in scores.iter().enumerate() {
            if s > best_s {
                best_s = s;
                best_i = i;
            }
        }
        Ok(Some(legal[best_i]))
    }

    fn expand(
        &self,
        arena: &mut Vec<Node>,
        node_idx: usize,
        pos: &Chess,
        logits: &[f32],
        flip: bool,
    ) {
        let legal = legal_moves_indexed(pos, flip);
        let temp = self.cfg.policy_temp;
        let max_z = legal
            .iter()
            .map(|&(idx, _)| logits[idx] / temp)
            .fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f64> = legal
            .iter()
            .map(|&(idx, _)| ((logits[idx] / temp - max_z) as f64).exp())
            .collect();
        let sum: f64 = exps.iter().sum();

        let mut child_ids = Vec::with_capacity(legal.len());
        let mut moves = Vec::with_capacity(legal.len());
        for ((_, mv), e) in legal.into_iter().zip(exps) {
            let cid = arena.len();
            arena.push(Node::new(e / sum));
            child_ids.push(cid);
            moves.push(mv);
        }
        let node = &mut arena[node_idx];
        node.moves = moves;
        node.children = child_ids;
        node.expanded = true;
    }

    fn select_child(&self, arena: &[Node], node_idx: usize, is_root: bool, root_value: f64) -> usize {
        let node = &arena[node_idx];
        let n_f = node.n as f64;
        let c = ((1.0 + n_f + self.cfg.c_base) / self.cfg.c_base).ln() + self.cfg.c_init;
        let sqrt_n = n_f.max(1.0).sqrt();
        let parent_q = if is_root {
            root_value
        } else if node.n > 0 {
            -node.w / n_f
        } else {
            0.0
        };
        let visited_policy: f64 = node
            .children
            .iter()
            .filter_map(|&cid| {
                let ch = &arena[cid];
                (ch.n > 0).then_some(ch.prior)
            })
            .sum();
        let fpu = parent_q - self.cfg.fpu_reduction * visited_policy.sqrt();

        let mut best_k = 0;
        let mut best_score = f64::NEG_INFINITY;
        for (k, &cid) in node.children.iter().enumerate() {
            let ch = &arena[cid];
            let q = if ch.n > 0 {
                ch.w / (ch.n as f64)
            } else {
                fpu
            };
            let s = q + c * ch.prior * sqrt_n / (1.0 + ch.n as f64);
            if s > best_score {
                best_score = s;
                best_k = k;
            }
        }
        best_k
    }

    fn backup(arena: &mut [Node], path: &[usize], value_stm_at_leaf: f64) {
        let mut v = -value_stm_at_leaf;
        for &nid in path.iter().rev() {
            arena[nid].n += 1;
            arena[nid].w += v;
            v = -v;
        }
    }

    fn mcts_single(&mut self, game: &GameState) -> Result<Option<Move>, RunnerError> {
        let mut arena = Vec::with_capacity(self.cfg.nodes * 32);
        arena.push(Node::new(1.0));

        let (pol, val, flips) = self.eval_value_temp(&[&game.pos])?;
        let root_value = 2.0 * val[0] - 1.0;
        self.expand(&mut arena, 0, &game.pos, &pol[..4096], flips[0]);
        arena[0].n = 1;

        if arena[0].children.is_empty() {
            return Ok(None);
        }
        if arena[0].children.len() == 1 {
            return Ok(Some(arena[0].moves[0]));
        }

        let target = self.cfg.nodes as u32;
        let root_turn = game.pos.turn();

        while arena[0].n < target {
            let remaining = (target - arena[0].n) as usize;
            let batch_lim = self.cfg.leaf_batch.min(remaining);
            let mut leaves: Vec<(Vec<usize>, usize, Chess)> = Vec::with_capacity(batch_lim);

            for _ in 0..batch_lim {
                let mut cur_idx = 0usize;
                let mut path = vec![0usize];
                let mut pos = game.pos.clone();
                let mut hist = game.hashes.clone();
                let mut depth = 0usize;

                while arena[cur_idx].expanded && arena[cur_idx].terminal.is_none() {
                    let k = self.select_child(&arena, cur_idx, depth == 0, root_value);
                    let mv = arena[cur_idx].moves[k];
                    pos.play_unchecked(mv);
                    hist.push(position_hash(&pos));
                    cur_idx = arena[cur_idx].children[k];
                    path.push(cur_idx);
                    depth += 1;
                }

                if arena[cur_idx].pending {
                    break;
                }

                if arena[cur_idx].terminal.is_none() && !arena[cur_idx].expanded {
                    let draw = if pos.turn() == root_turn {
                        self.cfg.draw_score
                    } else {
                        -self.cfg.draw_score
                    };
                    if let Some(t) = terminal_value(&pos, &hist, draw) {
                        arena[cur_idx].terminal = Some(t);
                    }
                }

                if let Some(t) = arena[cur_idx].terminal {
                    Self::backup(&mut arena, &path, t);
                } else {
                    arena[cur_idx].pending = true;
                    // Virtual loss
                    for &nid in &path[1..] {
                        arena[nid].n += 1;
                        arena[nid].w -= 1.0;
                    }
                    leaves.push((path, cur_idx, pos));
                }
            }

            if leaves.is_empty() {
                continue;
            }

            let leaf_refs: Vec<&Chess> = leaves.iter().map(|(_, _, p)| p).collect();
            let (pols, vals, flips) = self.eval_value_temp(&leaf_refs)?;
            for (li, (path, nid, lpos)) in leaves.into_iter().enumerate() {
                for &pid in &path[1..] {
                    arena[pid].n -= 1;
                    arena[pid].w += 1.0;
                }
                arena[nid].pending = false;
                let lg = &pols[li * 4096..(li + 1) * 4096];
                let v_stm = 2.0 * vals[li] - 1.0;
                self.expand(&mut arena, nid, &lpos, lg, flips[li]);
                Self::backup(&mut arena, &path, v_stm);
            }
        }

        // Select child with highest visits (tie-break by Q)
        let root = &arena[0];
        let mut best_k = 0;
        let mut best_n = 0u32;
        let mut best_q = f64::NEG_INFINITY;
        for (k, &cid) in root.children.iter().enumerate() {
            let ch = &arena[cid];
            let q = if ch.n > 0 {
                ch.w / (ch.n as f64)
            } else {
                -2.0
            };
            if ch.n > best_n || (ch.n == best_n && q > best_q) {
                best_n = ch.n;
                best_q = q;
                best_k = k;
            }
        }
        Ok(Some(root.moves[best_k]))
    }
}
