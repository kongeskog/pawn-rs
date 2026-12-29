//! Board encoding and move indexing matching pawn/board.py identically.

use shakmaty::{
    CastlingMode, CastlingSide, Chess, Color, EnPassantMode, Move, Position, Role, Square,
    fen::Fen,
    uci::UciMove,
    zobrist::Zobrist64,
};
use thiserror::Error;

pub const N_PIECE: usize = 13;
pub const N_CASTLE: usize = 16;
pub const N_EP: usize = 9;

#[derive(Debug, Error)]
pub enum BoardError {
    #[error("invalid FEN: {0}")]
    InvalidFen(String),
    #[error("invalid UCI move: {0}")]
    InvalidUci(String),
    #[error("illegal move: {0}")]
    IllegalMove(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EncodedBoard {
    pub pieces: [i64; 64],
    pub aux: [i64; 2], // [castle, ep]
    pub flip: bool,
}

#[inline]
fn role_code(role: Role, mine: bool) -> i64 {
    let base = match role {
        Role::Pawn => 1,
        Role::Knight => 2,
        Role::Bishop => 3,
        Role::Rook => 4,
        Role::Queen => 5,
        Role::King => 6,
    };
    if mine { base } else { base + 6 }
}

/// Fast zero-allocation encoding directly from a `shakmaty::Chess` position.
#[inline]
pub fn encode_position(pos: &Chess) -> EncodedBoard {
    let stm = pos.turn();
    let flip = stm == Color::Black;
    let mut pieces = [0i64; 64];

    for (sq, piece) in pos.board().iter() {
        let mut idx = sq as usize;
        if flip {
            idx ^= 56;
        }
        pieces[idx] = role_code(piece.role, piece.color == stm);
    }

    let castles = pos.castles();
    let opp = !stm;
    let c = (castles.has(stm, CastlingSide::KingSide) as i64)
        | ((castles.has(stm, CastlingSide::QueenSide) as i64) << 1)
        | ((castles.has(opp, CastlingSide::KingSide) as i64) << 2)
        | ((castles.has(opp, CastlingSide::QueenSide) as i64) << 3);

    let e = match pos.ep_square(EnPassantMode::Legal) {
        Some(sq) => (sq.file() as i64) + 1,
        None => 0,
    };

    EncodedBoard {
        pieces,
        aux: [c, e],
        flip,
    }
}

/// Parse a FEN string into a `shakmaty::Chess` position.
pub fn parse_fen(fen: &str) -> Result<Chess, BoardError> {
    let parsed: Fen = fen
        .parse()
        .map_err(|e| BoardError::InvalidFen(format!("{e}")))?;
    parsed
        .into_position(CastlingMode::Standard)
        .map_err(|e| BoardError::InvalidFen(format!("{e}")))
}

/// Direct FEN encoding (matches `pawn.board.encode_fen` for raw FEN strings).
pub fn encode_fen(fen: &str) -> Result<EncodedBoard, BoardError> {
    let pos = parse_fen(fen)?;
    Ok(encode_position(&pos))
}

/// Convert a legal `shakmaty::Move` to Pawn's 0..4095 from*64+to move index.
#[inline]
pub fn move_to_idx(mv: &Move, flip: bool) -> usize {
    let uci = UciMove::from_standard(*mv);
    match uci {
        UciMove::Normal { from, to, .. } => {
            let mut f = from as usize;
            let mut t = to as usize;
            if flip {
                f ^= 56;
                t ^= 56;
            }
            f * 64 + t
        }
        _ => unreachable!("standard chess only produces Normal UCI moves"),
    }
}

/// Convert a UCI move string (e.g. "e2e4", "e7e8q") to Pawn's 0..4095 index.
#[inline]
pub fn uci_to_idx(uci: &str, flip: bool) -> usize {
    let b = uci.as_bytes();
    let mut f = (b[0] - b'a') as usize + 8 * (b[1] - b'1') as usize;
    let mut t = (b[2] - b'a') as usize + 8 * (b[3] - b'1') as usize;
    if flip {
        f ^= 56;
        t ^= 56;
    }
    f * 64 + t
}

/// Convert Pawn's 0..4095 index back to `(from, to)` squares.
#[inline]
pub fn idx_to_squares(idx: usize, flip: bool) -> (Square, Square) {
    let mut f = idx / 64;
    let mut t = idx % 64;
    if flip {
        f ^= 56;
        t ^= 56;
    }
    (Square::new(f as u32), Square::new(t as u32))
}

/// All legal moves paired with their policy logit index.
/// Under-promotions share the queen's from/to slot, so they are dropped (matching pawn/engine.py).
pub fn legal_moves_indexed(pos: &Chess, flip: bool) -> Vec<(usize, Move)> {
    let moves = pos.legal_moves();
    let mut out = Vec::with_capacity(moves.len());
    for mv in moves {
        if let Some(promo) = mv.promotion()
            && promo != Role::Queen
        {
            continue;
        }
        out.push((move_to_idx(&mv, flip), mv));
    }
    out
}

/// Format a `Move` in standard UCI notation (e.g. "e2e4", "e1g1", "e7e8q").
#[inline]
pub fn move_to_uci(mv: &Move) -> String {
    UciMove::from_standard(*mv).to_string()
}

/// Parse a UCI move string and validate it against the position.
pub fn parse_uci_move(pos: &Chess, uci_str: &str) -> Result<Move, BoardError> {
    let uci: UciMove = uci_str
        .parse()
        .map_err(|_| BoardError::InvalidUci(uci_str.to_string()))?;
    uci.to_move(pos)
        .map_err(|_| BoardError::IllegalMove(uci_str.to_string()))
}

/// Position hash for repetition detection (board, side-to-move, castling rights, legal ep).
#[inline]
pub fn position_hash(pos: &Chess) -> u64 {
    pos.zobrist_hash::<Zobrist64>(EnPassantMode::Legal).0
}

/// A chess position together with its move and hash history for repetition detection.
#[derive(Debug, Clone)]
pub struct GameState {
    pub pos: Chess,
    pub hashes: Vec<u64>,
    pub moves: Vec<Move>,
}

impl Default for GameState {
    fn default() -> Self {
        Self::new()
    }
}

impl GameState {
    pub fn new() -> Self {
        let pos = Chess::default();
        let h = position_hash(&pos);
        Self {
            pos,
            hashes: vec![h],
            moves: Vec::new(),
        }
    }

    pub fn from_fen(fen: &str) -> Result<Self, BoardError> {
        let pos = parse_fen(fen)?;
        let h = position_hash(&pos);
        Ok(Self {
            pos,
            hashes: vec![h],
            moves: Vec::new(),
        })
    }

    pub fn push(&mut self, mv: Move) {
        self.pos.play_unchecked(mv);
        self.moves.push(mv);
        self.hashes.push(position_hash(&self.pos));
    }

    pub fn push_uci(&mut self, uci: &str) -> Result<Move, BoardError> {
        let mv = parse_uci_move(&self.pos, uci)?;
        self.push(mv);
        Ok(mv)
    }

    /// True if the current position has occurred at least `count` times in history
    /// (matches `python-chess`'s `board.is_repetition(count)`).
    pub fn is_repetition(&self, count: usize) -> bool {
        let Some(&cur) = self.hashes.last() else {
            return false;
        };
        self.hashes.iter().filter(|&&h| h == cur).count() >= count
    }

    /// Check if pushing `mv` would reach a position that has already occurred (repetition(2)).
    pub fn would_repeat(&self, mv: Move) -> bool {
        let mut next = self.pos.clone();
        next.play_unchecked(mv);
        let h = position_hash(&next);
        self.hashes.contains(&h)
    }
}

#[inline]
pub fn cp_to_wp(cp: f64) -> f64 {
    1.0 / (1.0 + (-0.00368208 * cp).exp())
}

#[inline]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}
