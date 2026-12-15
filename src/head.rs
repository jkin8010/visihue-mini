//! Coarse spatial projection, query-to-mask readout, class head, and mask-guided attention prior.

use burn::module::Module;
use burn::nn::conv::{Conv2d, Conv2dConfig};
use burn::nn::{LayerNorm, LayerNormConfig, Linear, LinearConfig, PaddingConfig2d};
use burn::tensor::module::interpolate;
use burn::tensor::ops::{InterpolateMode, InterpolateOptions};
use burn::tensor::{Device, Tensor, activation};

#[derive(Module, Debug)]
pub struct Heads {
    down: Linear,
    norm: LayerNorm,
    refine: Conv2d,
    query_proj: Linear,
    class_head: Linear,
}

impl Heads {
    pub fn new(d_model: usize, feat_dim: usize, num_classes: usize, device: &Device) -> Self {
        Self {
            down: LinearConfig::new(d_model, feat_dim).init(device),
            norm: LayerNormConfig::new(feat_dim).init(device),
            refine: Conv2dConfig::new([feat_dim, feat_dim], [3, 3])
                .with_padding(PaddingConfig2d::Same)
                .init(device),
            query_proj: LinearConfig::new(d_model, feat_dim)
                .with_bias(false)
                .init(device),
            class_head: LinearConfig::new(d_model, num_classes).init(device),
        }
    }

    /// Backbone tokens `[B, S, D]` -> spatial map `[B, feat, out_grid, out_grid]`.
    pub fn spatial(&self, tokens: Tensor<3>, grid: usize, out_grid: usize) -> Tensor<4> {
        let [b, s, _] = tokens.dims();
        assert_eq!(
            s,
            grid * grid,
            "token count {s} does not match grid {grid}x{grid}"
        );
        let x = self.norm.forward(self.down.forward(tokens));
        let feat = x.dims()[2];
        let x = x.reshape([b, grid, grid, feat]).permute([0, 3, 1, 2]);
        let x = upsample(x, out_grid, out_grid);
        x.clone() + self.refine.forward(x)
    }

    pub fn mask_logits(
        &self,
        queries: Tensor<3>,
        spatial: Tensor<4>,
        out_size: [usize; 2],
    ) -> Tensor<4> {
        let [b, lq, _] = queries.dims();
        let [_, feat, h, w] = spatial.dims();
        let q = self.query_proj.forward(queries);
        let field = spatial.reshape([b, feat, h * w]);
        let logits = q.matmul(field).reshape([b, lq, h, w]);
        upsample(logits, out_size[0], out_size[1])
    }

    pub fn class_logits(&self, queries: Tensor<3>) -> Tensor<3> {
        self.class_head.forward(queries)
    }
}

/// Resize to `[h, w]`: pure bilinear at inference/export, straight-through bilinear/nearest under
/// autodiff (the CUDA JIT backend has no bilinear backward).
pub(crate) fn upsample(x: Tensor<4>, h: usize, w: usize) -> Tensor<4> {
    let [_, _, cur_h, cur_w] = x.dims();
    if cur_h == h && cur_w == w {
        return x;
    }
    let bilinear = interpolate(
        x.clone(),
        InterpolateOptions::new(InterpolateMode::Bilinear).with_output_size([h, w]),
    );
    if x.device().is_autodiff() {
        let nearest = interpolate(
            x,
            InterpolateOptions::new(InterpolateMode::Nearest).with_output_size([h, w]),
        );
        nearest.clone() + (bilinear - nearest).detach()
    } else {
        bilinear
    }
}

/// Pads the prior for extra K/V slots (prototype memory) with the per-query mean instead of 0.0,
/// so memory tokens do not become free attention sinks.
pub fn pad_bias(bias: Tensor<4>, extra: usize) -> Tensor<4> {
    if extra == 0 {
        return bias;
    }
    let [b, _, lq, _] = bias.dims();
    let mean = bias.clone().mean_dim(3).expand([b, 1, lq, extra]);
    Tensor::cat(vec![bias, mean], 3)
}

/// Mask-guided attention prior: softmax over classes, resized to the token grid, log-scaled and
/// clamped to `[floor, 0]`. `[B, Lq, H, W] -> [B, 1, Lq, S]`.
pub fn mask_bias(mask_logits: Tensor<4>, grid: usize, tau: f32, floor: f32) -> Tensor<4> {
    let [b, lq, _, _] = mask_logits.dims();
    let probs = activation::softmax(mask_logits, 1);
    let small = upsample(probs, grid, grid);
    let flat = small.reshape([b, lq, grid * grid]);
    (flat.add_scalar(1e-4).log() * tau)
        .clamp(floor, 0.0)
        .reshape([b, 1, lq, grid * grid])
}
