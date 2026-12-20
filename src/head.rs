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
        self.mask_logits_slotted(queries, spatial, out_size, 1)
    }

    /// Query-to-mask readout supporting `slots_per_class >= 1` decoupled latent slots per class.
    ///
    /// When `slots_per_class > 1`, `queries` has shape `[B, C * M, D]`; per-slot logits are
    /// reshaped to 4D `[B, C, M, H * W]` and aggregated over `M` via smooth softmax-weighted
    /// max pooling so multiple foreground objects can lock onto distinct slots without altering
    /// the `[B, C, out_h, out_w]` output contract.
    pub fn mask_logits_slotted(
        &self,
        queries: Tensor<3>,
        spatial: Tensor<4>,
        out_size: [usize; 2],
        slots_per_class: usize,
    ) -> Tensor<4> {
        let [b, lq, _] = queries.dims();
        let [_, feat, h, w] = spatial.dims();
        let m = slots_per_class.max(1);
        debug_assert!(lq.is_multiple_of(m));
        let num_classes = lq / m;
        let q = self.query_proj.forward(queries);
        let field = spatial.reshape([b, feat, h * w]);
        let raw = q.matmul(field);
        let logits = if m == 1 {
            raw.reshape([b, num_classes, h, w])
        } else {
            let slotted = raw.reshape([b, num_classes, m, h * w]);
            let weights = activation::softmax(slotted.clone(), 2);
            (slotted * weights)
                .sum_dim(2)
                .reshape([b, num_classes, h, w])
        };
        upsample(logits, out_size[0], out_size[1])
    }

    pub fn class_logits(&self, queries: Tensor<3>) -> Tensor<3> {
        self.class_logits_slotted(queries, 1)
    }

    /// Per-class query classification logits, averaging across slots when `slots_per_class > 1`
    /// so the exported `[B, C, C]` contract stays unchanged.
    pub fn class_logits_slotted(&self, queries: Tensor<3>, slots_per_class: usize) -> Tensor<3> {
        let raw = self.class_head.forward(queries);
        let m = slots_per_class.max(1);
        if m == 1 {
            return raw;
        }
        let [b, lq, c] = raw.dims();
        let num_classes = lq / m;
        raw.reshape([b, num_classes, m, c])
            .mean_dim(2)
            .reshape([b, num_classes, c])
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
/// clamped to `[floor, 0]`. `[B, C, H, W] -> [B, 1, C, S]`.
pub fn mask_bias(mask_logits: Tensor<4>, grid: usize, tau: f32, floor: f32) -> Tensor<4> {
    mask_bias_slotted(mask_logits, grid, tau, floor, 1)
}

/// Slotted mask-guided attention prior: replicates each class's spatial bias across its `M`
/// slots while keeping every intermediate tensor 4D (`[B, 1, C * M, S]`).
pub fn mask_bias_slotted(
    mask_logits: Tensor<4>,
    grid: usize,
    tau: f32,
    floor: f32,
    slots_per_class: usize,
) -> Tensor<4> {
    let [b, c, _, _] = mask_logits.dims();
    let m = slots_per_class.max(1);
    let probs = activation::softmax(mask_logits, 1);
    let small = upsample(probs, grid, grid);
    let s = grid * grid;
    let clamped = (small.reshape([b, c, s]).add_scalar(1e-4).log() * tau).clamp(floor, 0.0);
    if m == 1 {
        clamped.reshape([b, 1, c, s])
    } else {
        clamped
            .reshape([b, c, 1, s])
            .expand([b, c, m, s])
            .reshape([b, 1, c * m, s])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::TensorData;

    #[test]
    fn slot_layout_is_class_major_across_readouts() {
        let device = Device::default();
        let (b, c, m, d, feat) = (1, 3, 2, 6, 4);
        let lq = c * m;
        let heads = Heads::new(d, feat, c, &device);

        // Class-major slotted queries [b, c*m, d] -> [b, c, h, w] & [b, c, c]
        let q_vals: Vec<f32> = (0..b * lq * d)
            .map(|i| ((i * 13) % 29) as f32 / 29.0)
            .collect();
        let queries = Tensor::<3>::from_data(TensorData::new(q_vals, [b, lq, d]), &device);
        let spatial = Tensor::<4>::ones([b, feat, 4, 4], &device);

        let masks = heads.mask_logits_slotted(queries.clone(), spatial, [8, 8], m);
        assert_eq!(masks.dims(), [b, c, 8, 8]);
        let cls = heads.class_logits_slotted(queries, m);
        assert_eq!(cls.dims(), [b, c, c]);

        // Verify class-major replication in mask_bias_slotted: rows c*m..(c+1)*m must be identical.
        let mut ml = vec![-2.0f32; b * c * 4 * 4];
        for cls_idx in 0..c {
            ml[cls_idx * 16 + cls_idx] = 4.0;
        }
        let mask_logits = Tensor::<4>::from_data(TensorData::new(ml, [b, c, 4, 4]), &device);
        let bias = mask_bias_slotted(mask_logits, 4, 0.5, -8.0, m);
        assert_eq!(bias.dims(), [b, 1, lq, 16]);
        let data: Vec<f32> = bias.into_data().try_to_vec::<f32>().unwrap();
        for cls_idx in 0..c {
            let row0 = &data[(cls_idx * m) * 16..(cls_idx * m + 1) * 16];
            for slot in 1..m {
                let row_s = &data[(cls_idx * m + slot) * 16..(cls_idx * m + slot + 1) * 16];
                assert_eq!(row0, row_s, "class {cls_idx} slot {slot} diverged");
            }
        }
        assert_ne!(
            &data[0..16],
            &data[m * 16..(m + 1) * 16],
            "distinct classes must carry distinct spatial priors"
        );
    }
}
