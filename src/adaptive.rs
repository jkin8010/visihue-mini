//! Adaptive loop termination (three-signal rule from the loopxDINOMatte spec).
//!
//! stability: 1 - agreement(mask_t, mask_{t-1})  -- primary
//! margin   : top1 - top2 prototype cosine       -- hubness filter
//! entropy  : mean class entropy of the mask      -- auxiliary
//!
//! halt when stability < eps && (margin > delta || entropy < eta).

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AdaptiveConfig {
    pub eps: f32,
    pub delta: f32,
    pub eta: f32,
    pub t_min: usize,
}

impl Default for AdaptiveConfig {
    fn default() -> Self {
        Self {
            eps: 0.01,
            delta: 0.04,
            eta: 0.55,
            t_min: 2,
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct Signals {
    pub stability: f32,
    pub margin: f32,
    pub entropy: f32,
}

impl Signals {
    pub fn halt(&self, cfg: &AdaptiveConfig, step: usize) -> bool {
        step + 1 >= cfg.t_min
            && self.stability < cfg.eps
            && (self.margin > cfg.delta || self.entropy < cfg.eta)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn halts_only_after_t_min_and_on_stable_confident_signals() {
        let cfg = AdaptiveConfig::default();
        let stable = Signals {
            stability: 0.001,
            margin: 0.5,
            entropy: 0.2,
        };
        assert!(!stable.halt(&cfg, 0), "t_min blocks step 0");
        assert!(stable.halt(&cfg, 1));
        let unstable = Signals {
            stability: 0.4,
            margin: 0.9,
            entropy: 0.1,
        };
        assert!(!unstable.halt(&cfg, 3));
        let unsure = Signals {
            stability: 0.0,
            margin: 0.0,
            entropy: 0.9,
        };
        assert!(!unsure.halt(&cfg, 3));
    }
}
