//! Parameter-shared looped cross-attention decoder (loopxDINO "System 2").
//!
//! Single parameter set applied `loops` times over queries that attend to the
//! frozen backbone's patch tokens. Step identity is injected with adaLN
//! modulation (gamma/beta for self-attn, cross-attn and FFN), and the residual is
//! damped by a learned contraction factor.

use burn::module::{Module, Param};
use burn::nn::Initializer;
use burn::tensor::{Device, Tensor, activation};

use burn::nn::{LayerNorm, LayerNormConfig, Linear, LinearConfig};

#[derive(Module, Debug)]
pub struct LoopedDecoder {
    /// `[max_loops, 6 * d_model]`: adaLN gammas/betas for (self, cross, ffn).
    step_mod: Param<Tensor<2>>,
    k_proj: Linear,
    v_proj: Linear,
    q_proj: Linear,
    self_q: Linear,
    self_k: Linear,
    self_v: Linear,
    self_out: Linear,
    norm_self: LayerNorm,
    norm_cross: LayerNorm,
    norm_ffn: LayerNorm,
    pub final_norm: LayerNorm,
    ffn_in: Linear,
    ffn_out: Linear,
    /// Clamped to [0, 1]: residual damping that keeps the loop contractive.
    residual_alpha: Param<Tensor<1>>,
}

impl LoopedDecoder {
    pub fn new(d_model: usize, ffn_dim: usize, max_loops: usize, device: &Device) -> Self {
        let linear = |i: usize, o: usize| LinearConfig::new(i, o).init(device);
        let step_mod = Initializer::Normal {
            mean: 0.0,
            std: 0.02,
        }
        .init([max_loops, 6 * d_model], device);
        let residual_alpha = Initializer::Constant { value: 0.9 }.init([1], device);
        Self {
            step_mod,
            k_proj: LinearConfig::new(d_model, d_model)
                .with_bias(false)
                .init(device),
            v_proj: LinearConfig::new(d_model, d_model)
                .with_bias(false)
                .init(device),
            q_proj: LinearConfig::new(d_model, d_model)
                .with_bias(false)
                .init(device),
            self_q: LinearConfig::new(d_model, d_model)
                .with_bias(false)
                .init(device),
            self_k: LinearConfig::new(d_model, d_model)
                .with_bias(false)
                .init(device),
            self_v: LinearConfig::new(d_model, d_model)
                .with_bias(false)
                .init(device),
            self_out: linear(d_model, d_model),
            norm_self: LayerNormConfig::new(d_model).init(device),
            norm_cross: LayerNormConfig::new(d_model).init(device),
            norm_ffn: LayerNormConfig::new(d_model).init(device),
            final_norm: LayerNormConfig::new(d_model).init(device),
            ffn_in: linear(d_model, ffn_dim),
            ffn_out: linear(ffn_dim, d_model),
            residual_alpha,
        }
    }

    /// Static K/V, computed once per image (KV caching from the loopxDINO decoder).
    pub fn precompute_kv(&self, visual: Tensor<3>) -> (Tensor<3>, Tensor<3>) {
        (
            self.k_proj.forward(visual.clone()),
            self.v_proj.forward(visual),
        )
    }

    /// One reasoning step. `bias` is the mask-guided attention prior, `[B, 1, Lq, S]`.
    /// When `half_head_bias` is true and `nhead >= 2`, only the first `nhead / 2` cross-attention
    /// heads receive `bias`; the remaining heads keep an unbiased global view over all visual tokens.
    #[allow(clippy::too_many_arguments)]
    pub fn step(
        &self,
        q: Tensor<3>,
        k: Tensor<3>,
        v: Tensor<3>,
        step: usize,
        nhead: usize,
        bias: Option<Tensor<4>>,
        half_head_bias: bool,
    ) -> Tensor<3> {
        let d = q.dims()[2];
        let mods = self.step_mod.val().narrow(0, step, 1);
        let (g_s, b_s) = (mods.clone().narrow(1, 0, d), mods.clone().narrow(1, d, d));
        let (g_c, b_c) = (
            mods.clone().narrow(1, 2 * d, d),
            mods.clone().narrow(1, 3 * d, d),
        );
        let (g_f, b_f) = (mods.clone().narrow(1, 4 * d, d), mods.narrow(1, 5 * d, d));

        // 1. query self-attention (adaln)
        let qs = modulate(self.norm_self.forward(q.clone()), g_s, b_s);
        let sq = self.self_q.forward(qs.clone());
        let sk = self.self_k.forward(qs.clone());
        let sv = self.self_v.forward(qs);
        let q = q + self
            .self_out
            .forward(attend(sq, sk, sv, nhead, None, false));

        // 2. cross-attention to the frozen visual memory (adaln + mask guidance)
        let qc = modulate(self.norm_cross.forward(q.clone()), g_c, b_c);
        let qp = self.q_proj.forward(qc);
        let q = q + attend(qp, k, v, nhead, bias, half_head_bias);

        // 3. FFN (adaln) with contraction-damped residual
        let qf = modulate(self.norm_ffn.forward(q.clone()), g_f, b_f);
        let h = activation::gelu(self.ffn_in.forward(qf));
        let out = self.ffn_out.forward(h);
        let alpha = self.residual_alpha.val().clamp(0.0, 1.0).reshape([1, 1, 1]);
        q + out * alpha
    }
}

fn modulate(x: Tensor<3>, gamma: Tensor<2>, beta: Tensor<2>) -> Tensor<3> {
    let d = x.dims()[2];
    x * (gamma.reshape([1, 1, d]) + 1.0) + beta.reshape([1, 1, d])
}

/// Multi-head scaled dot-product attention over pre-projected tensors.
fn attend(
    q: Tensor<3>,
    k: Tensor<3>,
    v: Tensor<3>,
    nhead: usize,
    bias: Option<Tensor<4>>,
    half_head_bias: bool,
) -> Tensor<3> {
    let [b, lq, d] = q.dims();
    let s = k.dims()[1];
    let hd = d / nhead;
    let q = q.reshape([b, lq, nhead, hd]).swap_dims(1, 2);
    let k = k.reshape([b, s, nhead, hd]).swap_dims(1, 2);
    let v = v.reshape([b, s, nhead, hd]).swap_dims(1, 2);
    let scores = q
        .matmul(k.swap_dims(2, 3))
        .mul_scalar(1.0 / (hd as f32).sqrt());
    let scores = match bias {
        Some(bias) if half_head_bias && nhead >= 2 => {
            let half = nhead / 2;
            let [_, _, blq, bs] = bias.dims();
            let zeros = bias.zeros_like();
            let biased = bias.expand([b, half, blq, bs]);
            let unbiased = zeros.expand([b, nhead - half, blq, bs]);
            scores + Tensor::cat(vec![biased, unbiased], 1)
        }
        Some(bias) => scores + bias,
        None => scores,
    };
    activation::softmax(scores, 3)
        .matmul(v)
        .swap_dims(1, 2)
        .reshape([b, lq, d])
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::TensorData;

    #[test]
    fn half_head_bias_preserves_unbiased_global_heads() {
        let device = Device::default();
        let (b, lq, s, nhead, hd) = (1, 2, 4, 4, 2);
        let d = nhead * hd;
        let q = Tensor::<3>::ones([b, lq, d], &device);
        let k = Tensor::<3>::from_data(
            TensorData::new(
                (0..b * s * d).map(|i| (i % 5) as f32 * 0.1).collect(),
                [b, s, d],
            ),
            &device,
        );
        let v = Tensor::<3>::from_data(
            TensorData::new(
                (0..b * s * d).map(|i| (i as f32) * 0.05).collect(),
                [b, s, d],
            ),
            &device,
        );
        let bias = Tensor::<4>::from_data(
            TensorData::new(
                vec![0.0f32, -8.0, -8.0, -8.0, -8.0, -8.0, -8.0, 0.0],
                [b, 1, lq, s],
            ),
            &device,
        );

        let no_bias: Vec<f32> = attend(q.clone(), k.clone(), v.clone(), nhead, None, true)
            .into_data()
            .try_to_vec()
            .unwrap();
        let half: Vec<f32> = attend(
            q.clone(),
            k.clone(),
            v.clone(),
            nhead,
            Some(bias.clone()),
            true,
        )
        .into_data()
        .try_to_vec()
        .unwrap();
        let full: Vec<f32> = attend(q, k, v, nhead, Some(bias), false)
            .into_data()
            .try_to_vec()
            .unwrap();

        let half_dim = (nhead / 2) * hd;
        for row in 0..lq {
            let base = row * d;
            // First half of heads must match full-biased attention.
            for j in 0..half_dim {
                assert!((half[base + j] - full[base + j]).abs() < 1e-5);
            }
            // Second half of heads must match completely unbiased global attention.
            for j in half_dim..d {
                assert!((half[base + j] - no_bias[base + j]).abs() < 1e-5);
            }
        }
    }
}
