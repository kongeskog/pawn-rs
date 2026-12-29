use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PawnConfig {
    pub dim: usize,
    pub layers: usize,
    pub heads: usize,
    pub mlp_mult: f32,
    pub gab: bool,
    pub gab_pool: usize,
    pub gab_hidden: usize,
    pub gab_templates: usize,
    pub policy_dim: usize,
    pub value_dim: usize,
}

impl Default for PawnConfig {
    fn default() -> Self {
        Self {
            dim: 96,
            layers: 8,
            heads: 4,
            mlp_mult: 2.0,
            gab: true,
            gab_pool: 4,
            gab_hidden: 32,
            gab_templates: 16,
            policy_dim: 32,
            value_dim: 8,
        }
    }
}

impl PawnConfig {
    pub fn head_dim(&self) -> usize {
        self.dim / self.heads
    }

    pub fn mlp_hidden(&self) -> usize {
        (self.mlp_mult * self.dim as f32) as usize
    }

    pub fn from_json_str(s: &str) -> Result<Self, serde_json::Error> {
        serde_json::from_str(s)
    }
}
