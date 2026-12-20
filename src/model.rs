//! Looped DINOv3 + 6-scale BiRef matting model:
//! ImageNet-normalized DINOv3 ViT -> looped cross-attention decoder -> 6-scale S2D/SGG pyramid.

use burn::module::{Module, Param};
use burn::nn::Initializer;
use burn::tensor::{Device, Tensor, activation};

use burn_dinov3::{DinoVisionTransformer, LVD1689M_MEAN, LVD1689M_STD, LayerSelection};

use crate::adaptive::Signals;
use crate::config::MiniConfig;
use crate::decoder::LoopedDecoder;
use crate::head::{Heads, mask_bias_slotted, pad_bias, upsample};
use crate::memory::ProtoBank;
use crate::pyramid::{MultiScaleBiRefDecoder, intermediate_indices};

/// Fixed DINOv3 (LVD-1689M / ImageNet) channel normalization stored as non-trainable buffers so
/// ONNX capture lowers it to plain Sub/Mul ops with no device-handle hazard.
#[derive(Module, Debug)]
pub struct ImageNetNorm {
    mean: Param<Tensor<4>>,
    inv_std: Param<Tensor<4>>,
}

impl ImageNetNorm {
    pub fn new(device: &Device) -> Self {
        let mean = Tensor::<1>::from_data(LVD1689M_MEAN, device).reshape([1, 3, 1, 1]);
        let inv_std =
            Tensor::<1>::from_data(LVD1689M_STD.map(|s| 1.0 / s), device).reshape([1, 3, 1, 1]);
        Self {
            mean: Param::from_tensor(mean).set_require_grad(false),
            inv_std: Param::from_tensor(inv_std).set_require_grad(false),
        }
    }

    pub fn forward(&self, image: Tensor<4>) -> Tensor<4> {
        (image - self.mean.val()) * self.inv_std.val()
    }
}

#[derive(Module, Debug)]
pub struct VisiHueMini {
    /// Optional in-graph ImageNet normalization feeding the DINOv3 backbone.
    pub backbone_norm: Option<ImageNetNorm>,
    /// Frozen (or trailing-blocks-trainable) DINOv3 ViT backbone.
    pub backbone: DinoVisionTransformer,
    /// Parameter-shared looped cross-attention decoder.
    pub decoder: LoopedDecoder,
    /// Coarse spatial projection, query-to-mask readout, and class head.
    pub heads: Heads,
    /// Six-scale BiRefNet-V2-style decoder (S/32 -> S/16 -> S/8 -> S/4 -> S/2 -> S).
    pub pyramid: MultiScaleBiRefDecoder,
    /// Learned query bank shared across loop steps: `[1, num_classes, d_model]`.
    pub query_bank: Param<Tensor<3>>,
}

#[derive(Debug, Clone)]
pub struct ForwardOpts {
    pub loops: usize,
    pub adaptive: bool,
}

impl Default for ForwardOpts {
    fn default() -> Self {
        Self {
            loops: 4,
            adaptive: false,
        }
    }
}

#[derive(Debug)]
pub struct MiniOutput {
    /// `[B, C, H, W]` refined mask logits of the last executed step.
    pub mask: Tensor<4>,
    /// `[B, 1, H, W]` full-resolution alpha logits of the last executed step.
    pub alpha: Tensor<4>,
    /// `[B, C, C]` per-query class logits.
    pub class: Tensor<3>,
    /// Per-step `[B, C, H, W]` masks, in execution order.
    pub step_masks: Vec<Tensor<4>>,
    /// Intermediate multi-scale alpha logits at S/32, S/16, S/8, S/4, S/2.
    pub aux_alphas: Vec<Tensor<4>>,
    /// Predicted boundary logits at S/16, S/8, S/4, S/2 for ground-truth-gated image-edge supervision.
    pub edge_logits: Vec<Tensor<4>>,
    pub halt_steps: Vec<usize>,
    pub exec_steps: usize,
}

impl VisiHueMini {
    /// Build the model, optionally loading a Meta DINOv3 .pth into the backbone.
    pub fn from_weights(
        cfg: &MiniConfig,
        device: &Device,
        weights: Option<&std::path::Path>,
    ) -> Result<Self, String> {
        let mut backbone = cfg.backbone.build(device);
        if let Some(path) = weights {
            load_meta_checkpoint(&mut backbone, path)?;
        }
        let backbone = unfreeze_last_blocks(backbone.freeze(), cfg.unfreeze_blocks);
        Ok(Self {
            backbone_norm: cfg.backbone_norm.then(|| ImageNetNorm::new(device)),
            backbone,
            decoder: LoopedDecoder::new(cfg.d_model, cfg.ffn_dim, cfg.max_loops, device),
            heads: Heads::new(cfg.d_model, cfg.feat_dim, cfg.num_classes, device),
            pyramid: MultiScaleBiRefDecoder::with_options(
                cfg.d_model,
                cfg.feat_dim,
                cfg.spatial_prior,
                cfg.global_context,
                device,
            ),
            query_bank: Initializer::Normal {
                mean: 0.0,
                std: 0.02,
            }
            .init([1, cfg.total_queries(), cfg.d_model], device),
        })
    }

    /// Normalize an RGB `[0, 1]` input for the DINOv3 backbone when `backbone_norm` is enabled.
    pub fn backbone_input(&self, image: Tensor<4>) -> Tensor<4> {
        match &self.backbone_norm {
            Some(norm) => norm.forward(image),
            None => image,
        }
    }

    pub fn forward(
        &self,
        image: Tensor<4>,
        cfg: &MiniConfig,
        bank: Option<&ProtoBank>,
        opts: &ForwardOpts,
    ) -> MiniOutput {
        let [b, _, h, w] = image.dims();
        debug_assert!(cfg.mask_grid <= h && h.is_multiple_of(32) && w.is_multiple_of(32));
        debug_assert_eq!(cfg.output_side(), h.min(cfg.img_size));

        let tap = intermediate_indices(self.backbone.blocks.len());
        let mut inter = self.backbone.get_intermediate_layers(
            self.backbone_input(image.clone()),
            LayerSelection::Indices(&tap),
            true,
        );
        let grid = inter[3].patch_grid[0];
        let l3 = inter.pop().expect("4 intermediate layers").patch_tokens;
        let l2 = inter.pop().expect("4 intermediate layers").patch_tokens;
        let l1 = inter.pop().expect("4 intermediate layers").patch_tokens;
        let l0 = inter.pop().expect("4 intermediate layers").patch_tokens;
        let tokens = l3.clone();
        let layers = [l0, l1, l2, l3];

        // Compute the static coarse spatial map once outside the loop.
        let mask_spatial = self.heads.spatial(tokens.clone(), grid, cfg.mask_grid);

        let (mut k, mut v) = self.decoder.precompute_kv(tokens.clone());
        let mut sims: Option<Tensor<2>> = None;
        if let Some(bank) = bank {
            let pooled = tokens.mean_dim(1).reshape([b, cfg.d_model]);
            let (values, idx) = bank.retrieve(pooled, cfg.memory_top_k);
            let (k_m, v_m) = self.decoder.precompute_kv(bank.gather(idx));
            k = Tensor::cat(vec![k, k_m], 1);
            v = Tensor::cat(vec![v, v_m], 1);
            sims = Some(values);
        }
        let extra_kv = k.dims()[1].saturating_sub(grid * grid);

        let loops = opts.loops.clamp(1, cfg.max_loops);
        let slots = cfg.effective_slots_per_class();
        let mut q = self
            .query_bank
            .val()
            .clone()
            .expand([b, cfg.total_queries(), cfg.d_model]);
        let mut bias: Option<Tensor<4>> = None;
        let mut prev: Option<Tensor<4>> = None;
        let mut step_masks: Vec<Tensor<4>> = Vec::with_capacity(loops);
        let mut halt_steps = vec![loops; b];
        let mut alpha = None;
        let mut class = None;
        let mut aux_alphas = Vec::new();
        let mut edge_logits = Vec::new();
        let mut exec_steps = 0;

        for step in 0..loops {
            q = self.decoder.step(
                q,
                k.clone(),
                v.clone(),
                step,
                cfg.backbone.nhead(),
                bias.clone(),
                cfg.half_head_bias,
            );
            let qn = self.decoder.final_norm.forward(q.clone());
            let coarse_mask =
                self.heads
                    .mask_logits_slotted(qn.clone(), mask_spatial.clone(), [h, w], slots);
            let step_class = self.heads.class_logits_slotted(qn.clone(), slots);
            let mut masks = coarse_mask.clone();

            // Run the 5-scale pyramid once on the final step (or whenever adaptive halting can stop).
            if step + 1 == loops || opts.adaptive {
                let fg_query = if cfg.num_classes > 1 {
                    qn.clone()
                        .narrow(1, slots, slots)
                        .mean_dim(1)
                        .reshape([b, cfg.d_model])
                } else {
                    qn.clone().mean_dim(1).reshape([b, cfg.d_model])
                };
                let probs = activation::softmax(coarse_mask, 1);
                let fg_prob = if cfg.num_classes > 1 {
                    probs.narrow(1, 1, 1)
                } else {
                    probs.narrow(1, 0, 1)
                };
                let pyr = self.pyramid.forward(
                    image.clone(),
                    &layers,
                    grid,
                    fg_query,
                    upsample(fg_prob, h / 16, w / 16),
                    cfg.clean_gate,
                );
                masks = self
                    .heads
                    .mask_logits_slotted(qn, pyr.mask_feat, [h, w], slots);
                alpha = Some(pyr.alpha);
                aux_alphas = pyr.aux_alphas;
                edge_logits = pyr.edge_logits;
            }
            class = Some(step_class);
            exec_steps = step + 1;

            if opts.adaptive {
                for (i, s) in self
                    .signals(&masks, prev.as_ref(), sims.as_ref())
                    .iter()
                    .enumerate()
                {
                    if halt_steps[i] == loops && s.halt(&cfg.adaptive, step) {
                        halt_steps[i] = step + 1;
                    }
                }
            }

            step_masks.push(masks.clone());
            prev = Some(masks);
            if opts.adaptive && halt_steps.iter().all(|&s| s != loops) {
                break;
            }
            if step + 1 < loops {
                bias = Some(pad_bias(
                    mask_bias_slotted(
                        step_masks.last().expect("just pushed").clone(),
                        grid,
                        cfg.bias_tau,
                        cfg.bias_floor,
                        slots,
                    ),
                    extra_kv,
                ));
            }
        }

        MiniOutput {
            mask: step_masks.last().expect("at least one loop step").clone(),
            alpha: alpha.expect("alpha computed on the final step"),
            class: class.expect("class logits computed every step"),
            step_masks,
            aux_alphas,
            edge_logits,
            halt_steps,
            exec_steps,
        }
    }

    /// Host-side signals for the adaptive rule (eval only: readouts, not gates).
    fn signals(
        &self,
        mask: &Tensor<4>,
        prev: Option<&Tensor<4>>,
        sims: Option<&Tensor<2>>,
    ) -> Vec<Signals> {
        let [b, _, _, _] = mask.dims();
        let probs = activation::softmax(mask.clone(), 1);
        let entropy = (probs.clone() * probs.add_scalar(1e-6).log())
            .neg()
            .sum_dim(1)
            .mean_dims(&[1, 2, 3]);
        let entropy = read_f32(entropy, b);

        // AdaptiveConfig::halt checks `stability < eps`, where stability = 1 - agreement = disagree.
        let stability = match prev {
            Some(prev) => {
                let a = mask.clone().argmax(1).float();
                let p = prev.clone().argmax(1).float();
                let disagree = (a - p).abs().clamp_max(1.0).mean_dims(&[1, 2]);
                read_f32(disagree, b)
            }
            None => vec![1.0; b],
        };

        let margin = match sims {
            Some(sims) if sims.dims()[1] >= 2 => {
                let top = sims.clone().topk(2, 1);
                let gap = top.clone().narrow(1, 0, 1) - top.narrow(1, 1, 1);
                read_f32(gap, b)
            }
            _ => vec![0.0; b],
        };

        (0..b)
            .map(|i| Signals {
                stability: stability.get(i).copied().unwrap_or(1.0),
                margin: margin.get(i).copied().unwrap_or(0.0),
                entropy: entropy.get(i).copied().unwrap_or(0.0),
            })
            .collect()
    }
}

fn read_f32<const D: usize>(t: Tensor<D>, n: usize) -> Vec<f32> {
    t.into_data()
        .as_slice::<f32>()
        .map(|s| s.to_vec())
        .unwrap_or_else(|_| vec![0.0; n])
}

#[cfg(feature = "pytorch")]
fn load_meta_checkpoint(
    backbone: &mut DinoVisionTransformer,
    path: &std::path::Path,
) -> Result<(), String> {
    let report = backbone
        .load_meta_pytorch(path.to_string_lossy().as_ref())
        .map_err(|e| format!("load {}: {e}", path.display()))?;
    println!("backbone weights: {report}");
    Ok(())
}

#[cfg(not(feature = "pytorch"))]
fn load_meta_checkpoint(
    _backbone: &mut DinoVisionTransformer,
    path: &std::path::Path,
) -> Result<(), String> {
    Err(format!(
        "cannot load {} without the pytorch feature: cargo run --features pytorch",
        path.display()
    ))
}

/// Re-enables gradients on the last `count` backbone blocks and the final norm.
fn unfreeze_last_blocks(
    mut backbone: DinoVisionTransformer,
    count: usize,
) -> DinoVisionTransformer {
    if count == 0 {
        return backbone;
    }
    struct AllowGrad;
    impl burn::module::ModuleMapper for AllowGrad {
        fn map_float<const D: usize>(
            &mut self,
            param: burn::module::Param<burn::tensor::Tensor<D>>,
        ) -> burn::module::Param<burn::tensor::Tensor<D>> {
            param.set_require_grad(true)
        }
    }
    let start = backbone.blocks.len().saturating_sub(count);
    let mut mapper = AllowGrad;
    backbone.blocks = backbone
        .blocks
        .into_iter()
        .enumerate()
        .map(|(index, block)| {
            if index >= start {
                block.map(&mut mapper)
            } else {
                block
            }
        })
        .collect();
    backbone.norm = backbone.norm.map(&mut mapper);
    println!(
        "backbone: last {} of {} blocks trainable",
        count.min(backbone.blocks.len()),
        backbone.blocks.len()
    );
    backbone
}
