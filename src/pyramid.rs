//! Six-scale BiRefNet-V2-style decoder: S/32 -> S/16 -> S/8 -> S/4 -> S/2 -> S
//! (32 -> 64 -> 128 -> 256 -> 512 -> 1024 at 1024²).
//!
//! Combines four DINOv3 intermediate layers with lossless Space-to-Depth (`pixel_unshuffle`) detail
//! injection, analytical high-frequency edge channels (RGB high-pass + Sobel Gx/Gy), multi-scale
//! dilated shallow branches (`d=1, 2, 4`) at S/4 and S/2 to bridge ViT-B/16's single-scale patch
//! bottleneck, Semantically Guided Gates (`ConvSgg`), Dual-Branch blocks, and learned full-channel
//! boundary residual attention (BiRefNet-V2 §III-B/C/D).

use burn::module::{Module, Param};
use burn::nn::conv::{Conv2d, Conv2dConfig};
use burn::nn::{Initializer, LayerNorm, LayerNormConfig, Linear, LinearConfig, PaddingConfig2d};
use burn::tensor::{Device, Tensor, TensorData, activation};

use crate::head::upsample;

fn conv2d(in_ch: usize, out_ch: usize, k: usize, pad: usize, device: &Device) -> Conv2d {
    Conv2dConfig::new([in_ch, out_ch], [k, k])
        .with_padding(PaddingConfig2d::Explicit(pad, pad, pad, pad))
        .init(device)
}

fn conv2d_dilated(
    in_ch: usize,
    out_ch: usize,
    k: usize,
    dilation: usize,
    pad: usize,
    device: &Device,
) -> Conv2d {
    // Keep `groups == 1` so burn-cubecl 0.22 uses Tensor Core ImplicitGemm for forward, dgrad, and
    // wgrad (grouped/depthwise convs fall back to a [H_out, W_out] direct conv in wgrad on CUDA).
    Conv2dConfig::new([in_ch, out_ch], [k, k])
        .with_dilation([dilation, dilation])
        .with_padding(PaddingConfig2d::Explicit(pad, pad, pad, pad))
        .init(device)
}

fn conv2d_stride(
    in_ch: usize,
    out_ch: usize,
    k: usize,
    stride: usize,
    pad: usize,
    device: &Device,
) -> Conv2d {
    Conv2dConfig::new([in_ch, out_ch], [k, k])
        .with_stride([stride, stride])
        .with_padding(PaddingConfig2d::Explicit(pad, pad, pad, pad))
        .init(device)
}

fn conv2d_zero(in_ch: usize, out_ch: usize, device: &Device) -> Conv2d {
    Conv2dConfig::new([in_ch, out_ch], [1, 1])
        .with_bias(false)
        .with_initializer(Initializer::Zeros)
        .init(device)
}

/// Channels-last LayerNorm over `[B, C, H, W]`.
#[derive(Module, Debug)]
pub struct LayerNorm2d {
    norm: LayerNorm,
}

impl LayerNorm2d {
    pub fn new(channels: usize, device: &Device) -> Self {
        Self {
            norm: LayerNormConfig::new(channels).init(device),
        }
    }

    pub fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        self.norm
            .forward(x.permute([0, 2, 3, 1]))
            .permute([0, 3, 1, 2])
    }
}

/// Conv2d + LayerNorm2d + GELU building block.
#[derive(Module, Debug)]
struct ConvNormAct {
    conv: Conv2d,
    ln: LayerNorm2d,
}

impl ConvNormAct {
    fn new(conv: Conv2d, out_ch: usize, device: &Device) -> Self {
        Self {
            conv,
            ln: LayerNorm2d::new(out_ch, device),
        }
    }

    fn k1(in_ch: usize, out_ch: usize, device: &Device) -> Self {
        Self::new(conv2d(in_ch, out_ch, 1, 0, device), out_ch, device)
    }

    fn k3(in_ch: usize, out_ch: usize, device: &Device) -> Self {
        Self::new(conv2d(in_ch, out_ch, 3, 1, device), out_ch, device)
    }

    fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        activation::gelu(self.ln.forward(self.conv.forward(x)))
    }
}

/// Space-to-Depth (`pixel_unshuffle`): `[B, C, H, W] -> [B, C*r*r, H/r, W/r]`.
pub fn pixel_unshuffle(x: Tensor<4>, factor: usize) -> Tensor<4> {
    if factor == 1 {
        return x;
    }
    let [b, c, h, w] = x.dims();
    debug_assert!(h.is_multiple_of(factor) && w.is_multiple_of(factor));
    let (h2, w2) = (h / factor, w / factor);
    x.reshape([b, c, h2, factor, w2, factor])
        .permute([0, 1, 3, 5, 2, 4])
        .reshape([b, c * factor * factor, h2, w2])
}

/// Multi-dilation ASPP squeeze at S/32 plus FiLM conditioning from the looped foreground query.
/// When `global_context` is enabled, adds a `d=6` branch and a Global Average Pooling branch so
/// every S/32 cell sees full-image foreground/background context.
#[derive(Module, Debug)]
struct AsppSqueeze {
    branches: Vec<ConvNormAct>,
    gap: Option<ConvNormAct>,
    fuse: ConvNormAct,
    query_film: Linear,
}

impl AsppSqueeze {
    fn new(channels: usize, d_model: usize, global_context: bool, device: &Device) -> Self {
        let br = channels / 4;
        let dilated = |d: usize| {
            let c = Conv2dConfig::new([channels, br], [3, 3])
                .with_dilation([d, d])
                .with_padding(PaddingConfig2d::Explicit(d, d, d, d))
                .init(device);
            ConvNormAct::new(c, br, device)
        };
        let mut branches = vec![
            ConvNormAct::k1(channels, br, device),
            dilated(2),
            dilated(4),
        ];
        let gap = if global_context {
            branches.push(dilated(6));
            Some(ConvNormAct::k1(channels, br, device))
        } else {
            None
        };
        let total_br = branches.len() + usize::from(gap.is_some());
        Self {
            branches,
            gap,
            fuse: ConvNormAct::k1(br * total_br, channels, device),
            query_film: LinearConfig::new(d_model, channels * 2)
                .with_initializer(Initializer::Normal {
                    mean: 0.0,
                    std: 0.02,
                })
                .init(device),
        }
    }

    fn forward(&self, x: Tensor<4>, fg_query: Tensor<2>) -> Tensor<4> {
        let [b, c, h, w] = x.dims();
        let mut outs: Vec<Tensor<4>> = self
            .branches
            .iter()
            .map(|br| br.forward(x.clone()))
            .collect();
        if let Some(gap) = &self.gap {
            let pooled = x.clone().mean_dim(2).mean_dim(3);
            let g = gap.forward(pooled);
            let g_ch = g.dims()[1];
            outs.push(g.expand([b, g_ch, h, w]));
        }
        let x = x + self.fuse.forward(Tensor::cat(outs, 1));
        let film = self.query_film.forward(fg_query);
        let gamma = film.clone().narrow(1, 0, c).reshape([b, c, 1, 1]);
        let beta = film.narrow(1, c, c).reshape([b, c, 1, 1]);
        x * (gamma + 1.0) + beta
    }
}

/// Frozen analytical high-frequency extractor: concatenates RGB (3ch) with per-channel RGB
/// high-pass (3ch: `c - avg_8_neighbors(c)`) and luminance Sobel `(Gx, Gy)` (2ch) -> 8ch total.
/// Implemented as a single non-trainable `Conv2d(3 -> 5, k=3, groups=1)` so ONNX export lowers it
/// cleanly to one standard `Conv` node while exposing 1px whiskers, spokes, and grille ribs at
/// step 0 without waiting for random convs to invent derivative filters.
#[derive(Module, Debug)]
struct HighFreqFilter {
    conv: Conv2d,
}

impl HighFreqFilter {
    const OUT_CH: usize = 8;

    fn new(device: &Device) -> Self {
        let mut conv = Conv2dConfig::new([3, 5], [3, 3])
            .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
            .with_bias(false)
            .init(device);

        // Weight layout: [out_ch=5, in_ch=3, kh=3, kw=3]
        let mut w = vec![0.0f32; 5 * 3 * 3 * 3];
        let mut set = |o: usize, c: usize, y: usize, x: usize, v: f32| {
            w[((o * 3 + c) * 3 + y) * 3 + x] = v;
        };

        // Channels 0..3: per-channel RGB high-pass (center +1.0, 8 neighbors -1/8).
        for ch in 0..3 {
            for y in 0..3 {
                for x in 0..3 {
                    let v = if y == 1 && x == 1 { 1.0 } else { -0.125 };
                    set(ch, ch, y, x, v);
                }
            }
        }

        // Channels 3..5: luminance Sobel Gx and Gy (scaled by 1/4 for O(1) magnitude).
        let luma = [0.299f32, 0.587, 0.114];
        let sobel_x = [[-1.0f32, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]];
        let sobel_y = [[-1.0f32, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]];
        for (c, &lc) in luma.iter().enumerate() {
            for y in 0..3 {
                for x in 0..3 {
                    set(3, c, y, x, sobel_x[y][x] * 0.25 * lc);
                    set(4, c, y, x, sobel_y[y][x] * 0.25 * lc);
                }
            }
        }

        let kernel = Tensor::<4>::from_data(TensorData::new(w, [5, 3, 3, 3]), device);
        conv.weight = Param::from_tensor(kernel).set_require_grad(false);
        Self { conv }
    }

    fn forward(&self, image: Tensor<4>) -> Tensor<4> {
        let hf = self.conv.forward(image.clone());
        Tensor::cat(vec![image, hf], 1)
    }
}

/// Lossless Space-to-Depth inward reference (BiRefNet-V2 §III-B1/B2).
#[derive(Module, Debug)]
struct InwardRefBlock {
    factor: usize,
    compress: Option<ConvNormAct>,
    conv1: ConvNormAct,
    conv2: ConvNormAct,
}

impl InwardRefBlock {
    fn new(factor: usize, out_ch: usize, device: &Device) -> Self {
        let raw_ch = 3 * factor * factor;
        let (compress, c1_in) = if raw_ch > 64 {
            (Some(ConvNormAct::k1(raw_ch, out_ch, device)), out_ch)
        } else {
            (None, raw_ch)
        };
        Self {
            factor,
            compress,
            conv1: ConvNormAct::k3(c1_in, out_ch, device),
            conv2: ConvNormAct::k3(out_ch, out_ch, device),
        }
    }

    fn forward(&self, image: Tensor<4>) -> Tensor<4> {
        let mut x = pixel_unshuffle(image, self.factor);
        if let Some(c) = &self.compress {
            x = c.forward(x);
        }
        self.conv2.forward(self.conv1.forward(x))
    }
}

/// Multi-scale dilated high-frequency shallow branch for S/4 (256²) and S/2 (512²).
/// Packs `[RGB, HighFreq]` (8ch) losslessly via `pixel_unshuffle(factor)`, then extracts local,
/// medium, and wide-context structure via parallel `d=1, 2, 4` dilated 3x3 convolutions (`groups=1`
/// for CUDA Tensor Core ImplicitGemm). Bridges ViT-B/16's 16x16 patch bottleneck so 1px whiskers,
/// bicycle spokes, and honeycomb grille cells get wide spatial context before semantic gating.
#[derive(Module, Debug)]
struct MultiScaleDetailBlock {
    factor: usize,
    stem: ConvNormAct,
    br_d1: ConvNormAct,
    br_d2: ConvNormAct,
    br_d4: ConvNormAct,
    fuse: ConvNormAct,
    refine: ConvNormAct,
}

impl MultiScaleDetailBlock {
    fn new(in_ch: usize, factor: usize, out_ch: usize, device: &Device) -> Self {
        let raw_ch = in_ch * factor * factor;
        let br_ch = (out_ch / 2).max(16);
        let dilated = |d: usize| {
            ConvNormAct::new(
                conv2d_dilated(out_ch, br_ch, 3, d, d, device),
                br_ch,
                device,
            )
        };
        Self {
            factor,
            stem: ConvNormAct::k1(raw_ch, out_ch, device),
            br_d1: dilated(1),
            br_d2: dilated(2),
            br_d4: dilated(4),
            fuse: ConvNormAct::k1(br_ch * 3, out_ch, device),
            refine: ConvNormAct::k3(out_ch, out_ch, device),
        }
    }

    fn forward(&self, rgb_hf: Tensor<4>) -> Tensor<4> {
        let base = self.stem.forward(pixel_unshuffle(rgb_hf, self.factor));
        let ms = Tensor::cat(
            vec![
                self.br_d1.forward(base.clone()),
                self.br_d2.forward(base.clone()),
                self.br_d4.forward(base.clone()),
            ],
            1,
        );
        self.refine.forward(base + self.fuse.forward(ms))
    }
}

/// Residual 3x3 block for the bottom-up CNN spatial prior encoder (`groups == 1`).
#[derive(Module, Debug)]
struct SpatialResBlock {
    conv1: ConvNormAct,
    conv2: Conv2d,
    ln2: LayerNorm2d,
}

impl SpatialResBlock {
    fn new(ch: usize, dilation: usize, device: &Device) -> Self {
        Self {
            conv1: ConvNormAct::new(
                conv2d_dilated(ch, ch, 3, dilation, dilation, device),
                ch,
                device,
            ),
            conv2: conv2d_dilated(ch, ch, 3, dilation, dilation, device),
            ln2: LayerNorm2d::new(ch, device),
        }
    }

    fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        let h = self
            .ln2
            .forward(self.conv2.forward(self.conv1.forward(x.clone())));
        activation::gelu(h + x)
    }
}

/// Bottom-up hierarchical CNN Spatial Prior Encoder (`S -> S/2 -> S/4 -> S/8`, ~0.33M params).
///
/// Builds genuine multi-layer spatial features from `[RGB, HighFreq]` (8ch) to complement ViT's
/// single-scale `S/16` patch tokens on 1px lineart, thin typography, and fine openwork. Each
/// scale is injected into the BiRef detail branches through a zero-initialized `1x1` projection so
/// warm-starting from an existing checkpoint preserves exact step-0 behaviour.
#[derive(Module, Debug)]
struct SpatialPriorEncoder {
    stem: ConvNormAct,
    res_s1: SpatialResBlock,
    down_s2: ConvNormAct,
    res_s2a: SpatialResBlock,
    res_s2b: SpatialResBlock,
    down_s4: ConvNormAct,
    res_s4a: SpatialResBlock,
    res_s4b: SpatialResBlock,
    down_s8: ConvNormAct,
    res_s8a: SpatialResBlock,
    res_s8b: SpatialResBlock,
    inj_s1: Conv2d,
    inj_s2: Conv2d,
    inj_s4: Conv2d,
    inj_s8: Conv2d,
}

impl SpatialPriorEncoder {
    fn new(cr_full: usize, c_s2: usize, cr_s4: usize, cr_s8: usize, device: &Device) -> Self {
        let (c1, c2, c4, c8) = (16, 32, 48, 64);
        Self {
            stem: ConvNormAct::k3(HighFreqFilter::OUT_CH, c1, device),
            res_s1: SpatialResBlock::new(c1, 1, device),
            down_s2: ConvNormAct::new(conv2d_stride(c1, c2, 3, 2, 1, device), c2, device),
            res_s2a: SpatialResBlock::new(c2, 1, device),
            res_s2b: SpatialResBlock::new(c2, 2, device),
            down_s4: ConvNormAct::new(conv2d_stride(c2, c4, 3, 2, 1, device), c4, device),
            res_s4a: SpatialResBlock::new(c4, 1, device),
            res_s4b: SpatialResBlock::new(c4, 2, device),
            down_s8: ConvNormAct::new(conv2d_stride(c4, c8, 3, 2, 1, device), c8, device),
            res_s8a: SpatialResBlock::new(c8, 1, device),
            res_s8b: SpatialResBlock::new(c8, 2, device),
            inj_s1: conv2d_zero(c1, cr_full, device),
            inj_s2: conv2d_zero(c2, c_s2, device),
            inj_s4: conv2d_zero(c4, cr_s4, device),
            inj_s8: conv2d_zero(c8, cr_s8, device),
        }
    }

    /// Returns zero-init projected residual detail maps `(sp_s8, sp_s4, sp_s2, sp_s1)`.
    fn forward(&self, rgb_hf: Tensor<4>) -> (Tensor<4>, Tensor<4>, Tensor<4>, Tensor<4>) {
        let f1 = self.res_s1.forward(self.stem.forward(rgb_hf));
        let f2 = self
            .res_s2b
            .forward(self.res_s2a.forward(self.down_s2.forward(f1.clone())));
        let f4 = self
            .res_s4b
            .forward(self.res_s4a.forward(self.down_s4.forward(f2.clone())));
        let f8 = self
            .res_s8b
            .forward(self.res_s8a.forward(self.down_s8.forward(f4.clone())));
        (
            self.inj_s8.forward(f8),
            self.inj_s4.forward(f4),
            self.inj_s2.forward(f2),
            self.inj_s1.forward(f1),
        )
    }
}

/// Full-resolution (S x S) detail extractor over `[RGB, HighFreq]` with dilated context (`d=2`).
#[derive(Module, Debug)]
struct FullResDetailBlock {
    conv1: ConvNormAct,
    dilated: ConvNormAct,
    conv2: ConvNormAct,
}

impl FullResDetailBlock {
    fn new(in_ch: usize, out_ch: usize, device: &Device) -> Self {
        Self {
            conv1: ConvNormAct::k3(in_ch, out_ch, device),
            dilated: ConvNormAct::new(
                conv2d_dilated(out_ch, out_ch, 3, 2, 2, device),
                out_ch,
                device,
            ),
            conv2: ConvNormAct::k3(out_ch, out_ch, device),
        }
    }

    fn forward(&self, rgb_hf: Tensor<4>) -> Tensor<4> {
        let x = self.conv1.forward(rgb_hf);
        let x = x.clone() + self.dilated.forward(x);
        self.conv2.forward(x)
    }
}

/// Semantically Guided Gate (Conv SGG, BiRefNet-V2 §III-B3).
#[derive(Module, Debug)]
struct ConvSgg {
    sem_proj: Conv2d,
    sem_ln: LayerNorm2d,
    det_proj: Conv2d,
    det_ln: LayerNorm2d,
    gate_pw: Conv2d,
    gate_dw: Conv2d,
}

impl ConvSgg {
    fn new(sem_ch: usize, det_ch: usize, device: &Device) -> Self {
        Self {
            sem_proj: conv2d(sem_ch + 1, det_ch, 1, 0, device),
            sem_ln: LayerNorm2d::new(det_ch, device),
            det_proj: conv2d(det_ch, det_ch, 1, 0, device),
            det_ln: LayerNorm2d::new(det_ch, device),
            gate_pw: conv2d(det_ch, det_ch, 1, 0, device),
            gate_dw: conv2d(det_ch, det_ch, 3, 1, device),
        }
    }

    fn forward(
        &self,
        sem: Tensor<4>,
        detail: Tensor<4>,
        fg_prob: Tensor<4>,
        clean_gate: bool,
    ) -> Tensor<4> {
        let s = self
            .sem_ln
            .forward(self.sem_proj.forward(Tensor::cat(vec![sem, fg_prob], 1)));
        let d = self.det_ln.forward(self.det_proj.forward(detail.clone()));
        let logits = if clean_gate {
            // Semantic-dominant gate: suppress high-contrast background edges before detail
            // features can override semantic silence, and remove the +1.0 always-open bias.
            let sem_gate = activation::sigmoid(s.clone());
            let u = activation::gelu(s + d * sem_gate);
            self.gate_pw.forward(u.clone()) + self.gate_dw.forward(u)
        } else {
            let u = activation::gelu(s + d);
            // Biased open (+1.0 -> sigmoid ≈ 0.73) at init so detail gradients flow from step 0.
            self.gate_pw.forward(u.clone()) + self.gate_dw.forward(u) + 1.0
        };
        detail * activation::sigmoid(logits)
    }
}

/// Dual-Branch Decoder Block (BiRefNet-V2 §III-C):
/// 3x3 boundary branch + large-receptive-field dilated LKA context branch (17x17 RF on a compact
/// 32ch subspace so every conv stays `groups == 1` for CUDA Tensor Core ImplicitGemm).
#[derive(Module, Debug)]
struct DualBranchBlock {
    in_proj: ConvNormAct,
    b_conv1: ConvNormAct,
    b_conv2: Conv2d,
    b_ln2: LayerNorm2d,
    c_ln: LayerNorm2d,
    c_pw1: Conv2d,
    lka_1: Conv2d,
    lka_2: Conv2d,
    lka_pw: Conv2d,
    c_pw2: Conv2d,
    fuse_gate: Conv2d,
    fuse_res: Conv2d,
    out_conv: Conv2d,
    out_ln: LayerNorm2d,
    skip_conv: Conv2d,
    skip_ln: LayerNorm2d,
}

impl DualBranchBlock {
    fn new(in_ch: usize, out_ch: usize, mid_ch: usize, device: &Device) -> Self {
        let lka_ch = (mid_ch / 2).max(16);
        Self {
            in_proj: ConvNormAct::k1(in_ch, mid_ch, device),
            b_conv1: ConvNormAct::k3(mid_ch, mid_ch, device),
            b_conv2: conv2d(mid_ch, mid_ch, 3, 1, device),
            b_ln2: LayerNorm2d::new(mid_ch, device),
            c_ln: LayerNorm2d::new(mid_ch, device),
            c_pw1: conv2d(mid_ch, lka_ch, 1, 0, device),
            lka_1: conv2d_dilated(lka_ch, lka_ch, 5, 1, 2, device),
            lka_2: conv2d_dilated(lka_ch, lka_ch, 5, 3, 6, device),
            lka_pw: conv2d(lka_ch, lka_ch, 1, 0, device),
            c_pw2: conv2d(lka_ch, mid_ch, 1, 0, device),
            fuse_gate: conv2d(mid_ch * 2, mid_ch, 1, 0, device),
            fuse_res: conv2d(mid_ch * 2, mid_ch, 1, 0, device),
            out_conv: conv2d(mid_ch, out_ch, 3, 1, device),
            out_ln: LayerNorm2d::new(out_ch, device),
            skip_conv: conv2d(in_ch, out_ch, 1, 0, device),
            skip_ln: LayerNorm2d::new(out_ch, device),
        }
    }

    fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        let mid = self.in_proj.forward(x.clone());
        let b = self
            .b_ln2
            .forward(self.b_conv2.forward(self.b_conv1.forward(mid.clone())));
        let z = activation::gelu(self.c_pw1.forward(self.c_ln.forward(mid.clone())));
        let attn = self
            .lka_pw
            .forward(self.lka_2.forward(self.lka_1.forward(z.clone())));
        let c = mid + self.c_pw2.forward(z * attn);
        let bc = Tensor::cat(vec![b.clone(), c.clone()], 1);
        let gf = activation::sigmoid(self.fuse_gate.forward(bc.clone()));
        let fused =
            gf.clone() * b + (gf.neg().add_scalar(1.0)) * c + self.fuse_res.forward(bc) * 0.1;
        let out = self.out_ln.forward(self.out_conv.forward(fused));
        let skip = self.skip_ln.forward(self.skip_conv.forward(x));
        activation::gelu(out + skip)
    }
}

/// Learned outward boundary stream with full-channel residual attention (BiRefNet-V2 §III-D2/D3).
#[derive(Module, Debug)]
struct BoundaryRef {
    pw: ConvNormAct,
    spatial: ConvNormAct,
    edge_head: Conv2d,
    attn_head: Conv2d,
}

impl BoundaryRef {
    fn new(ch: usize, device: &Device) -> Self {
        let hidden = 16;
        Self {
            pw: ConvNormAct::k1(ch, hidden, device),
            spatial: ConvNormAct::k3(hidden, hidden, device),
            edge_head: conv2d(hidden, 1, 1, 0, device),
            attn_head: conv2d(hidden + 1, ch, 1, 0, device),
        }
    }

    fn forward(&self, y: Tensor<4>, clean_gate: bool) -> (Tensor<4>, Tensor<4>) {
        let h = self.spatial.forward(self.pw.forward(y.clone()));
        let edge_logit = self.edge_head.forward(h.clone());
        let edge_prob = activation::sigmoid(edge_logit.clone());
        let attn = activation::sigmoid(self.attn_head.forward(Tensor::cat(vec![h, edge_prob], 1)));
        // When `clean_gate` is enabled, `2 * sigmoid(attn)` spans (0, 2) centered at 1.0 so the
        // boundary head can both amplify true contours and attenuate false background edge ghosts.
        let modulated = if clean_gate {
            y * attn.mul_scalar(2.0)
        } else {
            y * (attn + 1.0)
        };
        (modulated, edge_logit)
    }
}

/// One decoding stage (S/32, S/16, S/8, or S/4): S2D -> SGG -> DualBranch -> optional BoundaryRef -> aux head.
#[derive(Module, Debug)]
struct PyramidStage {
    ir: InwardRefBlock,
    sgg: ConvSgg,
    db: DualBranchBlock,
    boundary: Option<BoundaryRef>,
    aux: Conv2d,
}

impl PyramidStage {
    fn new(
        factor: usize,
        sem_ch: usize,
        out_ch: usize,
        det_ch: usize,
        mid_ch: usize,
        with_boundary: bool,
        device: &Device,
    ) -> Self {
        Self {
            ir: InwardRefBlock::new(factor, det_ch, device),
            sgg: ConvSgg::new(sem_ch, det_ch, device),
            db: DualBranchBlock::new(sem_ch + det_ch, out_ch, mid_ch, device),
            boundary: with_boundary.then(|| BoundaryRef::new(out_ch, device)),
            aux: conv2d(out_ch, 1, 1, 0, device),
        }
    }

    fn forward(
        &self,
        sem: Tensor<4>,
        image: Tensor<4>,
        fg_prob: Tensor<4>,
        extra_detail: Option<Tensor<4>>,
        clean_gate: bool,
    ) -> (Tensor<4>, Tensor<4>, Option<Tensor<4>>) {
        let mut detail = self.ir.forward(image);
        if let Some(extra) = extra_detail {
            detail = detail + extra;
        }
        let gated = self.sgg.forward(sem.clone(), detail, fg_prob, clean_gate);
        let y = self.db.forward(Tensor::cat(vec![sem, gated], 1));
        let (y, edge) = match &self.boundary {
            Some(or) => {
                let (yr, e) = or.forward(y, clean_gate);
                (yr, Some(e))
            }
            None => (y, None),
        };
        let aux = self.aux.forward(y.clone());
        (y, aux, edge)
    }
}

/// Fine S/4 (256²) decoding stage with high-frequency multi-scale dilated detail injection.
#[derive(Module, Debug)]
struct FinePyramidStage {
    detail: MultiScaleDetailBlock,
    sgg: ConvSgg,
    db: DualBranchBlock,
    boundary: BoundaryRef,
    aux: Conv2d,
}

impl FinePyramidStage {
    fn new(
        factor: usize,
        sem_ch: usize,
        out_ch: usize,
        det_ch: usize,
        mid_ch: usize,
        device: &Device,
    ) -> Self {
        Self {
            detail: MultiScaleDetailBlock::new(HighFreqFilter::OUT_CH, factor, det_ch, device),
            sgg: ConvSgg::new(sem_ch, det_ch, device),
            db: DualBranchBlock::new(sem_ch + det_ch, out_ch, mid_ch, device),
            boundary: BoundaryRef::new(out_ch, device),
            aux: conv2d(out_ch, 1, 1, 0, device),
        }
    }

    fn forward(
        &self,
        sem: Tensor<4>,
        rgb_hf: Tensor<4>,
        fg_prob: Tensor<4>,
        extra_detail: Option<Tensor<4>>,
        clean_gate: bool,
    ) -> (Tensor<4>, Tensor<4>, Tensor<4>) {
        let mut detail = self.detail.forward(rgb_hf);
        if let Some(extra) = extra_detail {
            detail = detail + extra;
        }
        let gated = self.sgg.forward(sem.clone(), detail, fg_prob, clean_gate);
        let y = self.db.forward(Tensor::cat(vec![sem, gated], 1));
        let (y, edge) = self.boundary.forward(y, clean_gate);
        let aux = self.aux.forward(y.clone());
        (y, aux, edge)
    }
}

/// Lean high-resolution S/2 (512²) stage bridging S/4 (256²) and S (1024²):
/// combines upsampled semantics with lossless `pixel_unshuffle(2)` high-frequency multi-dilation
/// (`d=1, 2, 4`) features, `ConvSgg`, residual 3x3 fusion, and `BoundaryRef` edge supervision.
#[derive(Module, Debug)]
struct HighResStage {
    sem_proj: ConvNormAct,
    detail: MultiScaleDetailBlock,
    sgg: ConvSgg,
    fuse1: ConvNormAct,
    fuse2: Conv2d,
    fuse2_ln: LayerNorm2d,
    skip: Conv2d,
    skip_ln: LayerNorm2d,
    boundary: BoundaryRef,
    aux: Conv2d,
}

impl HighResStage {
    fn new(in_sem_ch: usize, ch: usize, device: &Device) -> Self {
        Self {
            sem_proj: ConvNormAct::k1(in_sem_ch, ch, device),
            detail: MultiScaleDetailBlock::new(HighFreqFilter::OUT_CH, 2, ch, device),
            sgg: ConvSgg::new(ch, ch, device),
            fuse1: ConvNormAct::k3(ch * 2, ch, device),
            fuse2: conv2d(ch, ch, 3, 1, device),
            fuse2_ln: LayerNorm2d::new(ch, device),
            skip: conv2d(ch * 2, ch, 1, 0, device),
            skip_ln: LayerNorm2d::new(ch, device),
            boundary: BoundaryRef::new(ch, device),
            aux: conv2d(ch, 1, 1, 0, device),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn forward(
        &self,
        prev_sem: Tensor<4>,
        rgb_hf: Tensor<4>,
        fg_prob: Tensor<4>,
        h2: usize,
        w2: usize,
        extra_detail: Option<Tensor<4>>,
        clean_gate: bool,
    ) -> (Tensor<4>, Tensor<4>, Tensor<4>) {
        let sem = upsample(self.sem_proj.forward(prev_sem), h2, w2);
        let mut detail = self.detail.forward(rgb_hf);
        if let Some(extra) = extra_detail {
            detail = detail + extra;
        }
        let gated = self
            .sgg
            .forward(sem.clone(), detail, upsample(fg_prob, h2, w2), clean_gate);
        let cat = Tensor::cat(vec![sem, gated], 1);
        let h = self
            .fuse2_ln
            .forward(self.fuse2.forward(self.fuse1.forward(cat.clone())));
        let y = activation::gelu(h + self.skip_ln.forward(self.skip.forward(cat)));
        let (y, edge) = self.boundary.forward(y, clean_gate);
        let aux = self.aux.forward(y.clone());
        (y, aux, edge)
    }
}

/// Outputs of the 6-scale BiRef decoder.
#[derive(Debug)]
pub struct PyramidOutput {
    pub alpha: Tensor<4>,
    pub mask_feat: Tensor<4>,
    pub aux_alphas: Vec<Tensor<4>>,
    pub edge_logits: Vec<Tensor<4>>,
}

/// Six-scale BiRefNet-V2-style decoder: S/32 -> S/16 -> S/8 -> S/4 -> S/2 -> S.
#[derive(Module, Debug)]
pub struct MultiScaleBiRefDecoder {
    /// Analytical RGB high-pass + Sobel Gx/Gy extractor shared by S/4, S/2, and S stages.
    hf_filter: HighFreqFilter,
    /// Optional bottom-up hierarchical CNN spatial prior encoder (S -> S/2 -> S/4 -> S/8).
    spatial_prior: Option<SpatialPriorEncoder>,
    /// Four 1x1 neck projections ordered shallow -> deep (S/4, S/8, S/16, S/32).
    necks: Vec<ConvNormAct>,
    squeeze: AsppSqueeze,
    /// Three coarse decoding stages (S/32, S/16, S/8).
    stages: Vec<PyramidStage>,
    /// High-frequency multi-dilation S/4 (256²) stage.
    stage_s4: FinePyramidStage,
    mask_proj: ConvNormAct,
    /// High-frequency multi-dilation S/2 (512²) bridge stage.
    stage_s2: HighResStage,
    // Full-resolution stage (S x S)
    s4_sem: ConvNormAct,
    ir4: FullResDetailBlock,
    sgg4: ConvSgg,
    s4_fuse: ConvNormAct,
    out_head: Conv2d,
}

impl MultiScaleBiRefDecoder {
    pub fn new(d_model: usize, feat_dim: usize, device: &Device) -> Self {
        Self::with_options(d_model, feat_dim, false, false, device)
    }

    pub fn with_spatial_prior(
        d_model: usize,
        feat_dim: usize,
        use_spatial_prior: bool,
        device: &Device,
    ) -> Self {
        Self::with_options(d_model, feat_dim, use_spatial_prior, false, device)
    }

    pub fn with_options(
        d_model: usize,
        feat_dim: usize,
        use_spatial_prior: bool,
        global_context: bool,
        device: &Device,
    ) -> Self {
        let (c0, c1, c2, c3, c_s2) = (256, 192, 128, 64, 32);
        let (cr, cr_s4, cr_full, mid) = (32, 48, 16, 64);
        Self {
            hf_filter: HighFreqFilter::new(device),
            spatial_prior: use_spatial_prior
                .then(|| SpatialPriorEncoder::new(cr_full, c_s2, cr_s4, cr, device)),
            necks: [c3, c2, c1, c0]
                .into_iter()
                .map(|c| ConvNormAct::k1(d_model, c, device))
                .collect(),
            squeeze: AsppSqueeze::new(c0, d_model, global_context, device),
            stages: vec![
                PyramidStage::new(32, c0, c1, cr, mid, false, device),
                PyramidStage::new(16, c1, c2, cr, mid, true, device),
                PyramidStage::new(8, c2, c3, cr, mid, true, device),
            ],
            stage_s4: FinePyramidStage::new(4, c3, c3, cr_s4, mid, device),
            mask_proj: ConvNormAct::k1(c3, feat_dim, device),
            stage_s2: HighResStage::new(c3, c_s2, device),
            s4_sem: ConvNormAct::k1(c_s2, cr_full, device),
            ir4: FullResDetailBlock::new(HighFreqFilter::OUT_CH, cr_full, device),
            sgg4: ConvSgg::new(cr_full, cr_full, device),
            s4_fuse: ConvNormAct::k3(cr_full * 2, cr_full, device),
            out_head: conv2d(cr_full, 1, 1, 0, device),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        image: Tensor<4>,
        layers: &[Tensor<3>; 4],
        grid: usize,
        fg_query: Tensor<2>,
        coarse_fg_prob: Tensor<4>,
        clean_gate: bool,
    ) -> PyramidOutput {
        let [b, _, h, w] = image.dims();
        // Neck projections ordered coarse -> fine: [S/32, S/16, S/8, S/4].
        let neck_divs = [4usize, 8, 16, 32];
        let mut pyramid_feats: Vec<Tensor<4>> = (0..4)
            .map(|i| {
                let d = layers[i].dims()[2];
                let map = layers[i]
                    .clone()
                    .reshape([b, grid, grid, d])
                    .permute([0, 3, 1, 2]);
                let div = neck_divs[i];
                self.necks[i].forward(upsample(map, h / div, w / div))
            })
            .collect();
        pyramid_feats.reverse();

        // Compute `[RGB, HighFreq]` (8ch) once at full resolution for spatial prior and S/4..S stages.
        let rgb_hf = self.hf_filter.forward(image.clone());
        let (mut sp_s8, sp_s4, sp_s2, sp_s1) = match &self.spatial_prior {
            Some(sp) => {
                let (s8, s4, s2, s1) = sp.forward(rgb_hf.clone());
                (Some(s8), Some(s4), Some(s2), Some(s1))
            }
            None => (None, None, None, None),
        };

        let stage_divs = [32usize, 16, 8];
        let mut aux_alphas = Vec::with_capacity(5);
        let mut edge_logits = Vec::with_capacity(4);
        let mut prev_y: Option<Tensor<4>> = None;
        let mut guide = coarse_fg_prob;

        for (i, stage) in self.stages.iter().enumerate() {
            let div = stage_divs[i];
            let (sh, sw) = (h / div, w / div);
            let neck_f = pyramid_feats[i].clone();
            let sem = match prev_y {
                None => self.squeeze.forward(neck_f, fg_query.clone()),
                Some(y) => upsample(y, sh, sw) + neck_f,
            };
            let extra = if div == 8 { sp_s8.take() } else { None };
            let (y, aux, edge) = stage.forward(
                sem,
                image.clone(),
                upsample(guide, sh, sw),
                extra,
                clean_gate,
            );
            guide = activation::sigmoid(aux.clone());
            aux_alphas.push(aux);
            if let Some(e) = edge {
                edge_logits.push(e);
            }
            prev_y = Some(y);
        }

        // S/4 (256² at 1024²) with high-frequency multi-dilation branch
        let (h4, w4) = (h / 4, w / 4);
        let sem_s4 = upsample(prev_y.expect("3 coarse stages"), h4, w4) + pyramid_feats[3].clone();
        let (y_s4, aux_s4, edge_s4) = self.stage_s4.forward(
            sem_s4,
            rgb_hf.clone(),
            upsample(guide, h4, w4),
            sp_s4,
            clean_gate,
        );
        guide = activation::sigmoid(aux_s4.clone());
        aux_alphas.push(aux_s4);
        edge_logits.push(edge_s4);

        let mask_feat = self.mask_proj.forward(y_s4.clone());

        // S/2 (512² at 1024²) high-frequency bridge stage
        let (y_s2, aux_s2, edge_s2) =
            self.stage_s2
                .forward(y_s4, rgb_hf.clone(), guide, h / 2, w / 2, sp_s2, clean_gate);
        guide = activation::sigmoid(aux_s2.clone());
        aux_alphas.push(aux_s2);
        edge_logits.push(edge_s2);

        // Full resolution S x S (1024²)
        let d4_sem = upsample(self.s4_sem.forward(y_s2), h, w);
        let mut r4 = self.ir4.forward(rgb_hf);
        if let Some(extra) = sp_s1 {
            r4 = r4 + extra;
        }
        let g4 = self
            .sgg4
            .forward(d4_sem.clone(), r4, upsample(guide, h, w), clean_gate);
        let x4 = self.s4_fuse.forward(Tensor::cat(vec![d4_sem, g4], 1));
        let alpha = self.out_head.forward(x4);

        PyramidOutput {
            alpha,
            mask_feat,
            aux_alphas,
            edge_logits,
        }
    }
}

/// Tap 4 evenly spaced block indices (shallow -> deep): [2, 5, 8, 11] on 12-block ViT-S/B and
/// [5, 11, 17, 23] on 24-block ViT-L.
pub fn intermediate_indices(depth: usize) -> [usize; 4] {
    assert!(depth >= 4, "backbone depth must be >= 4, got {depth}");
    [depth / 4 - 1, depth / 2 - 1, (3 * depth) / 4 - 1, depth - 1]
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::TensorData;

    #[test]
    fn pixel_unshuffle_preserves_every_pixel_in_local_cell() {
        let device = Device::default();
        let vals: Vec<f32> = (0..16).map(|i| i as f32).collect();
        let x = Tensor::<4>::from_data(TensorData::new(vals, [1, 1, 4, 4]), &device);
        let y = pixel_unshuffle(x, 2);
        assert_eq!(y.dims(), [1, 4, 2, 2]);
        let flat: Vec<f32> = y.into_data().try_to_vec::<f32>().unwrap();
        assert_eq!([flat[0], flat[4], flat[8], flat[12]], [0.0, 1.0, 4.0, 5.0]);
    }

    #[test]
    fn intermediate_indices_match_vit_depths() {
        assert_eq!(intermediate_indices(12), [2, 5, 8, 11]);
        assert_eq!(intermediate_indices(24), [5, 11, 17, 23]);
    }

    #[test]
    fn high_freq_filter_is_zero_on_flat_interior_and_peaks_on_1px_line() {
        let device = Device::default();
        let filter = HighFreqFilter::new(&device);
        let flat = Tensor::<4>::full([1, 3, 8, 8], 0.5, &device);
        let out_flat: Vec<f32> = filter
            .forward(flat)
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        // Interior pixel (4, 4) in high-pass & Sobel channels 3..8 must be ~0 on uniform image.
        for ch in 3..8 {
            let v = out_flat[(ch * 8 + 4) * 8 + 4];
            assert!(v.abs() < 1e-5, "channel {ch} on flat image = {v}");
        }

        // 1px bright horizontal line at y=4 across a dark background.
        let mut img = vec![0.0f32; 3 * 8 * 8];
        for c in 0..3 {
            for x in 0..8 {
                img[(c * 8 + 4) * 8 + x] = 1.0;
            }
        }
        let line = Tensor::<4>::from_data(TensorData::new(img, [1, 3, 8, 8]), &device);
        let out_line: Vec<f32> = filter
            .forward(line)
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        // R/G/B high-pass channels (3, 4, 5) at (4, 4) should be 1.0 - 2/8 = 0.75.
        for ch in 3..6 {
            let v = out_line[(ch * 8 + 4) * 8 + 4];
            assert!(
                (v - 0.75).abs() < 1e-4,
                "high-pass ch {ch} on 1px line = {v}"
            );
        }
    }

    #[test]
    fn spatial_prior_encoder_is_exact_zero_at_init_and_matches_pyramid_shapes() {
        let device = Device::default();
        let sp = SpatialPriorEncoder::new(16, 32, 48, 32, &device);
        let x = Tensor::<4>::from_data(
            TensorData::new(
                (0..8 * 32 * 32)
                    .map(|i| ((i * 19) % 97) as f32 / 97.0)
                    .collect(),
                [1, 8, 32, 32],
            ),
            &device,
        );
        let (s8, s4, s2, s1) = sp.forward(x);
        assert_eq!(s8.dims(), [1, 32, 4, 4]);
        assert_eq!(s4.dims(), [1, 48, 8, 8]);
        assert_eq!(s2.dims(), [1, 32, 16, 16]);
        assert_eq!(s1.dims(), [1, 16, 32, 32]);
        for (name, t) in [("s8", s8), ("s4", s4), ("s2", s2), ("s1", s1)] {
            let max_abs = t.abs().max().into_scalar::<f32>();
            assert!(
                max_abs < 1e-7,
                "zero-init injection {name} should be 0 at step 0, got {max_abs}"
            );
        }
    }

    #[test]
    fn biref_decoder_forward_with_spatial_prior_clean_gate_and_global_context() {
        let device = Device::default();
        let (d_model, feat_dim, side, grid) = (32, 16, 64, 4);
        let dec = MultiScaleBiRefDecoder::with_options(d_model, feat_dim, true, true, &device);
        let image = Tensor::<4>::ones([1, 3, side, side], &device).mul_scalar(0.5);
        let layers: [Tensor<3>; 4] = std::array::from_fn(|_| {
            Tensor::<3>::ones([1, grid * grid, d_model], &device).mul_scalar(0.1)
        });
        let fg_query = Tensor::<2>::ones([1, d_model], &device).mul_scalar(0.2);
        let coarse_fg = Tensor::<4>::ones([1, 1, grid, grid], &device).mul_scalar(0.5);

        for clean_gate in [false, true] {
            let out = dec.forward(
                image.clone(),
                &layers,
                grid,
                fg_query.clone(),
                coarse_fg.clone(),
                clean_gate,
            );
            assert_eq!(out.alpha.dims(), [1, 1, side, side]);
            assert_eq!(out.mask_feat.dims(), [1, feat_dim, side / 4, side / 4]);
            assert_eq!(out.aux_alphas.len(), 5);
            assert_eq!(out.edge_logits.len(), 4);
        }
    }
}
