//! Model and run configuration.

use burn::tensor::Device;
use burn_dinov3::DinoVisionTransformer;
use serde::{Deserialize, Serialize};

use crate::adaptive::AdaptiveConfig;

/// DINOv3 ViT preset used as the backbone.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum BackboneSize {
    VitS,
    VitB,
    VitL,
}

impl BackboneSize {
    pub const fn embed_dim(self) -> usize {
        match self {
            Self::VitS => 384,
            Self::VitB => 768,
            Self::VitL => 1024,
        }
    }

    pub const fn nhead(self) -> usize {
        match self {
            Self::VitS => 6,
            Self::VitB => 12,
            Self::VitL => 16,
        }
    }

    pub fn build(self, device: &Device) -> DinoVisionTransformer {
        match self {
            Self::VitS => burn_dinov3::vit_small(16, device),
            Self::VitB => burn_dinov3::vit_base(16, device),
            Self::VitL => burn_dinov3::vit_large(16, device),
        }
    }

    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "vit-s" => Ok(Self::VitS),
            "vit-b" => Ok(Self::VitB),
            "vit-l" => Ok(Self::VitL),
            other => Err(format!("unknown backbone '{other}' (vit-s|vit-b|vit-l)")),
        }
    }
}

/// Everything that shapes the network. Serializable so a run dir is self-describing.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MiniConfig {
    pub backbone: BackboneSize,
    pub img_size: usize,
    pub num_classes: usize,
    /// Decoder width; must equal the backbone embedding dim.
    pub d_model: usize,
    pub ffn_dim: usize,
    pub max_loops: usize,
    /// Loops used by default (also the training cascade depth).
    pub loops: usize,
    /// Side of the coarse mask grid used inside the looped decoder before the 5-scale refinement.
    pub mask_grid: usize,
    pub feat_dim: usize,
    /// Mask-guided attention bias temperature and floor.
    pub bias_tau: f32,
    pub bias_floor: f32,
    /// Prototype memory: how many prototypes are retrieved per image.
    pub memory_top_k: usize,
    pub adaptive: AdaptiveConfig,
    /// Number of trailing backbone blocks kept trainable. 0 keeps the whole backbone frozen.
    #[serde(default)]
    pub unfreeze_blocks: usize,
    /// Normalize RGB inputs in [0, 1] with DINOv3's LVD-1689M (ImageNet) mean/std inside the graph
    /// before entering the ViT backbone. Defaults to false for legacy configs; new configs set true.
    #[serde(default)]
    pub backbone_norm: bool,
    /// Attach the bottom-up hierarchical CNN SpatialPriorEncoder (S -> S/2 -> S/4 -> S/8) with
    /// zero-initialized residual injection into the BiRef detail branches.
    #[serde(default)]
    pub spatial_prior: bool,
    /// Apply mask-guided attention bias to only the first half of LoopedDecoder cross-attention
    /// heads, keeping the remaining heads permanently global to prevent iterative thin-line erasure.
    #[serde(default)]
    pub half_head_bias: bool,
    /// Use semantic-dominant ConvSgg gating (removes +1.0 open bias) and bidirectional BoundaryRef
    /// modulation (`2 * sigmoid`) to suppress high-contrast background edge ghosts.
    #[serde(default)]
    pub clean_gate: bool,
    /// Extend S/32 AsppSqueeze with a d=6 dilated branch and a Global Average Pooling context branch.
    #[serde(default)]
    pub global_context: bool,
    /// Number of decoupled latent query slots per class in LoopedDecoder (0 or 1 keeps legacy
    /// single-query-per-class behavior; e.g. 4 gives 8 queries for binary matting).
    #[serde(default)]
    pub slots_per_class: usize,
}

impl MiniConfig {
    pub fn for_backbone(backbone: BackboneSize) -> Self {
        Self {
            backbone,
            img_size: 512,
            num_classes: 21,
            d_model: backbone.embed_dim(),
            ffn_dim: backbone.embed_dim() * 4,
            max_loops: 4,
            loops: 4,
            mask_grid: 64,
            feat_dim: 128,
            bias_tau: 0.5,
            bias_floor: -8.0,
            memory_top_k: 8,
            adaptive: AdaptiveConfig::default(),
            unfreeze_blocks: 0,
            backbone_norm: true,
            spatial_prior: false,
            half_head_bias: false,
            clean_gate: false,
            global_context: false,
            slots_per_class: 0,
        }
    }

    /// Effective query slots per class (`>= 1`).
    pub fn effective_slots_per_class(&self) -> usize {
        self.slots_per_class.max(1)
    }

    /// Total latent queries in `query_bank` (`num_classes * effective_slots_per_class()`).
    pub fn total_queries(&self) -> usize {
        self.num_classes * self.effective_slots_per_class()
    }

    pub fn patch_grid(&self) -> usize {
        self.img_size / 16
    }

    /// Reject configurations whose geometry violates the 5-scale pyramid or output-resolution contract.
    pub fn validate(&self) -> Result<(), String> {
        if self.img_size < 32 || !self.img_size.is_multiple_of(32) {
            return Err(format!(
                "img_size {} must be a multiple of 32 and >= 32",
                self.img_size
            ));
        }
        if self.mask_grid == 0 || self.mask_grid > self.img_size {
            return Err(format!(
                "mask_grid {} must be in 1..={} (field side; output is still {} px)",
                self.mask_grid, self.img_size, self.img_size
            ));
        }
        Ok(())
    }

    /// Predictions are emitted at the input resolution, never below it.
    pub fn output_side(&self) -> usize {
        self.img_size
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_pyramid_and_mask_grid_geometry() {
        let mut cfg = MiniConfig::for_backbone(BackboneSize::VitB);
        cfg.img_size = 1024;
        cfg.mask_grid = 256;
        assert!(cfg.validate().is_ok());
        assert_eq!(cfg.output_side(), 1024);

        cfg.mask_grid = 2048;
        assert!(
            cfg.validate().is_err(),
            "mask beyond input must be rejected"
        );

        cfg.mask_grid = 64;
        cfg.img_size = 48;
        assert!(
            cfg.validate().is_err(),
            "non-multiple-of-32 input must be rejected"
        );
    }
}
