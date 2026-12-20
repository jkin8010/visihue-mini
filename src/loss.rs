//! Segmentation losses (masked CE + soft Dice with optional boundary band weighting),
//! matte losses (BCE + L1 + per-sample IoU + SSIM), multi-scale deep supervision,
//! ground-truth-gated image-edge supervision (BiRefNet-V2 §III-D1), and gated distillation.

use burn::tensor::{Int, Tensor, activation};

fn split_target(
    target: Tensor<3, Int>,
    num_classes: usize,
    ignore_index: i64,
) -> (Tensor<4>, Tensor<3>) {
    let valid = target
        .clone()
        .not_equal_elem(ignore_index)
        .bool_and(target.clone().greater_elem(-1))
        .bool_and(target.clone().lower_elem(num_classes as i64));
    let safe = target.clamp(0, (num_classes - 1) as i64);
    let one_hot = safe.one_hot::<4>(num_classes).float().permute([0, 3, 1, 2]);
    (one_hot, valid.float())
}

/// Masked cross-entropy over `[B, C, H, W]` logits, optionally weighted per pixel (`[B, 1, H, W]`).
pub fn cross_entropy(
    logits: Tensor<4>,
    target: Tensor<3, Int>,
    ignore_index: i64,
    weight: Option<Tensor<4>>,
) -> Tensor<1> {
    let [_b, c, _h, _w] = logits.dims();
    let (one_hot, mask) = split_target(target, c, ignore_index);
    let logp = activation::log_softmax(logits, 1);
    let nll = (logp * one_hot).sum_dim(1);
    let eff = match weight {
        Some(w) => w.mul(mask.unsqueeze_dim::<4>(1)),
        None => mask.unsqueeze_dim::<4>(1),
    };
    let num = nll.mul(eff.clone()).neg().mean();
    let den = eff.mean().clamp_min(1e-6);
    num / den
}

/// Soft multi-class Dice over classes present in the target, optionally weighted per pixel.
pub fn dice(
    logits: Tensor<4>,
    target: Tensor<3, Int>,
    ignore_index: i64,
    weight: Option<Tensor<4>>,
) -> Tensor<1> {
    let [b, c, h, w] = logits.dims();
    let (one_hot, mask) = split_target(target, c, ignore_index);
    let mask4 = mask.unsqueeze_dim::<4>(1);
    let probs = activation::softmax(logits, 1) * mask4.clone();
    let target4 = one_hot * mask4;
    let sum_per_class = |t: Tensor<4>| {
        t.permute([1, 0, 2, 3])
            .reshape([c, b * h * w])
            .sum_dim(1)
            .reshape([c])
    };
    let support = sum_per_class(target4.clone()).greater_elem(0.0).float();
    let (inter, card) = match weight {
        Some(wt) => (
            sum_per_class(probs.clone() * target4.clone() * wt.clone()),
            sum_per_class((probs.powf_scalar(2.0) + target4.powf_scalar(2.0)) * wt),
        ),
        None => (
            sum_per_class(probs.clone() * target4.clone()),
            sum_per_class(probs.powf_scalar(2.0) + target4.powf_scalar(2.0)),
        ),
    };
    let score = (inter * 2.0 + 1.0) / (card + 1.0);
    1.0 - (score * support.clone()).sum() / support.sum().clamp_min(1.0)
}

pub fn segment_loss(
    logits: Tensor<4>,
    target: Tensor<3, Int>,
    ignore_index: i64,
    weight: Option<Tensor<4>>,
) -> Tensor<1> {
    cross_entropy(logits.clone(), target.clone(), ignore_index, weight.clone())
        + dice(logits, target, ignore_index, weight)
}

/// Deep supervision over the loop cascade: later steps count proportionally more.
pub fn cascade_loss(
    steps: &[Tensor<4>],
    target: Tensor<3, Int>,
    ignore_index: i64,
    weight: Option<Tensor<4>>,
) -> Tensor<1> {
    let n = steps.len();
    assert!(n > 0, "cascade needs at least one step");
    let total: f32 = (1..=n).map(|i| i as f32).sum();
    let mut acc: Option<Tensor<1>> = None;
    for (i, logits) in steps.iter().enumerate() {
        let w = (i + 1) as f32 / total;
        let l = segment_loss(logits.clone(), target.clone(), ignore_index, weight.clone()) * w;
        acc = Some(match acc {
            Some(prev) => prev + l,
            None => l,
        });
    }
    acc.expect("cascade has at least one step")
}

/// `t` shifted by `(dy, dx)` with zeros in the vacated border (no wrap-around).
fn shift(t: &Tensor<4>, dy: i64, dx: i64) -> Tensor<4> {
    let [b, c, h, w] = t.dims();
    let mut s = t.clone().roll(&[dy], &[2usize]).roll(&[dx], &[3usize]);
    if dy > 0 {
        s = s.slice_fill([0..b, 0..c, 0..dy as usize, 0..w], 0.0);
    }
    if dy < 0 {
        s = s.slice_fill([0..b, 0..c, (h as i64 + dy) as usize..h, 0..w], 0.0);
    }
    if dx > 0 {
        s = s.slice_fill([0..b, 0..c, 0..h, 0..dx as usize], 0.0);
    }
    if dx < 0 {
        s = s.slice_fill([0..b, 0..c, 0..h, (w as i64 + dx) as usize..w], 0.0);
    }
    s
}

/// One 4-neighbour dilation step.
fn dilate(t: &Tensor<4>) -> Tensor<4> {
    t.clone()
        .max_pair(shift(t, 1, 0))
        .max_pair(shift(t, -1, 0))
        .max_pair(shift(t, 0, 1))
        .max_pair(shift(t, 0, -1))
}

/// Per-pixel weight emphasising a band of `width` pixels around the true contour.
pub fn boundary_weight(target: Tensor<3, Int>, class: i64, width: usize, gain: f32) -> Tensor<4> {
    let [b, h, w] = target.dims();
    let fg = target.equal_elem(class).float().reshape([b, 1, h, w]);
    if width == 0 {
        return Tensor::ones([b, 1, h, w], &fg.device());
    }
    let dv = (fg.clone() - shift(&fg, 1, 0))
        .abs()
        .slice_fill([0..b, 0..1, 0..1, 0..w], 0.0);
    let dh = (fg.clone() - shift(&fg, 0, 1))
        .abs()
        .slice_fill([0..b, 0..1, 0..h, 0..1], 0.0);
    let mut band = dv + dh;
    for _ in 0..width {
        band = dilate(&band);
    }
    band.clamp(0.0, 1.0).mul_scalar(gain) + 1.0
}

/// Teacher uncertain band: probabilities strictly between `lo` and `hi`, as 0/1 floats.
pub fn teacher_band(teacher: Tensor<4>, lo: f32, hi: f32) -> Tensor<4> {
    teacher.clone().greater_elem(lo).float() * teacher.clone().lower_elem(hi).float()
}

/// Band-weighted L1 distillation that discounts teacher foreground contradicting the hard mask.
pub fn distill_loss_gated(
    logits: Tensor<4>,
    teacher: Tensor<4>,
    band_weight: f32,
    hard: &Option<Tensor<4>>,
    reliability: f32,
) -> Tensor<1> {
    let band = teacher_band(teacher.clone(), 0.05, 0.95).mul_scalar(band_weight) + 1.0;
    let weight = match hard {
        Some(mask) => {
            let zero = logits.clone().zeros_like();
            let over = (teacher.clone() - mask.clone().clamp(0.0, 1.0))
                .max_pair(zero)
                .clamp(0.0, 1.0);
            band * over.mul_scalar(1.0 - reliability).neg().add_scalar(1.0)
        }
        None => band,
    };
    let prob = activation::sigmoid(logits);
    ((prob - teacher).abs() * weight.clone()).sum() / weight.sum().clamp_min(1.0)
}

/// Numerically stable BCE-with-logits via Burn's analytical `log_sigmoid`:
/// `(1 - t) * z - log_sigmoid(z)`.
fn bce_with_logits(logits: Tensor<4>, target: Tensor<4>) -> Tensor<4> {
    (target.neg().add_scalar(1.0)) * logits.clone() - activation::log_sigmoid(logits)
}

/// Sum of `t` over a window of radius `radius` along one axis, zero outside the frame.
fn shift_sum(t: &Tensor<4>, along_height: bool, radius: usize) -> Tensor<4> {
    let mut acc = t.clone();
    for d in 1..=radius {
        let dd = d as i64;
        let (dy, dx): (i64, i64) = if along_height { (dd, 0) } else { (0, dd) };
        acc = acc + shift(t, dy, dx) + shift(t, -dy, -dx);
    }
    acc
}

/// Uniform window mean over a `(2r+1)` square normalized by valid contributing pixels.
fn box_mean(t: &Tensor<4>, radius: usize) -> Tensor<4> {
    let [_b, _c, h, w] = t.dims();
    let r = radius.min(h.min(w).saturating_sub(1));
    let ones = t.ones_like();
    let count = shift_sum(&shift_sum(&ones, true, r), false, r);
    let raw = shift_sum(&shift_sum(t, true, r), false, r);
    raw.div(count.clamp_min(1.0))
}

/// Per-sample soft Jaccard loss on a single-channel probability map.
/// Uses single-axis `sum_dim(1)` on `[B, C*H*W]` to avoid CubeCL multi-axis `sum_dims` bugs at `B=1`.
pub fn iou_loss(prob: Tensor<4>, target: Tensor<4>) -> Tensor<1> {
    let [b, c, h, w] = prob.dims();
    let n = c * h * w;
    let p = prob.reshape([b, n]);
    let t = target.reshape([b, n]);
    let inter = (p.clone() * t.clone()).sum_dim(1);
    let union = p.sum_dim(1) + t.sum_dim(1) - inter.clone();
    let iou = (inter + 1.0) / (union + 1.0);
    iou.neg().add_scalar(1.0).mean()
}

/// Structural similarity loss `(1 - SSIM) / 2` in `[0, 1]` over a uniform `(2r+1)` window.
pub fn ssim_loss(a: Tensor<4>, b: Tensor<4>, radius: usize) -> Tensor<1> {
    let c1 = 0.01f32 * 0.01;
    let c2 = 0.03f32 * 0.03;
    let ma = box_mean(&a, radius);
    let mb = box_mean(&b, radius);
    let va = (box_mean(&(a.clone() * a.clone()), radius) - ma.clone() * ma.clone()).clamp_min(0.0);
    let vb = (box_mean(&(b.clone() * b.clone()), radius) - mb.clone() * mb.clone()).clamp_min(0.0);
    let vab = box_mean(&(a * b), radius) - ma.clone() * mb.clone();
    let num = (ma.clone() * mb.clone() * 2.0 + c1) * (vab * 2.0 + c2);
    let den = (ma.clone() * ma + mb.clone() * mb + c1) * (va + vb + c2);
    let score = num.div(den).clamp(-1.0, 1.0);
    (score.neg().add_scalar(1.0) * 0.5).mean()
}

/// BCE + L1 on alpha in `[0, 1]`.
pub fn alpha_loss(logits: Tensor<4>, target: Tensor<4>) -> Tensor<1> {
    alpha_loss_shaped(logits, target, 0.0, 0.0, 3)
}

/// Per-pixel weight emphasizing matte contours and 1–3px thin/openwork structures (whiskers,
/// spokes, grille ribs) so fine details are not drowned out by 98% flat interior/background pixels.
pub fn fine_structure_weight(alpha: &Tensor<4>, width: usize, gain: f32) -> Tensor<4> {
    let [b, _, h, w] = alpha.dims();
    if gain <= 0.0 {
        return Tensor::ones([b, 1, h, w], &alpha.device());
    }
    let a = alpha.clone().detach().clamp(0.0, 1.0);
    let dv = (a.clone() - shift(&a, 1, 0))
        .abs()
        .slice_fill([0..b, 0..1, 0..1, 0..w], 0.0);
    let dh = (a.clone() - shift(&a, 0, 1))
        .abs()
        .slice_fill([0..b, 0..1, 0..h, 0..1], 0.0);
    let mut contour = (dv + dh).clamp(0.0, 1.0);
    for _ in 0..width {
        contour = dilate(&contour);
    }
    // Thin-structure detector: |alpha - local 5x5 mean| peaks on 1–3px lines and tiny holes.
    let thin = (a.clone() - box_mean(&a, 2)).abs().mul_scalar(2.0);
    let emphasis = (contour + thin).clamp(0.0, 1.0);
    (emphasis.mul_scalar(gain) + 1.0).detach()
}

/// Paper-style pixel loss for the matte: BCE + L1 + optional per-sample IoU + SSIM.
pub fn alpha_loss_shaped(
    logits: Tensor<4>,
    target: Tensor<4>,
    iou_weight: f32,
    ssim_weight: f32,
    ssim_radius: usize,
) -> Tensor<1> {
    alpha_loss_weighted(logits, target, None, iou_weight, ssim_weight, ssim_radius)
}

/// Matte loss with optional per-pixel weight emphasizing contours and thin structures.
pub fn alpha_loss_weighted(
    logits: Tensor<4>,
    target: Tensor<4>,
    weight: Option<Tensor<4>>,
    iou_weight: f32,
    ssim_weight: f32,
    ssim_radius: usize,
) -> Tensor<1> {
    let pred = activation::sigmoid(logits.clone());
    let bce_map = bce_with_logits(logits, target.clone());
    let l1_map = (pred.clone() - target.clone()).abs();
    let (bce, l1) = match weight {
        Some(w) => {
            let denom = w.clone().mean().clamp_min(1e-6);
            (
                (bce_map * w.clone()).mean() / denom.clone(),
                (l1_map * w).mean() / denom,
            )
        }
        None => (bce_map.mean(), l1_map.mean()),
    };
    let mut out = bce + l1;
    if iou_weight > 0.0 {
        out = out + iou_loss(pred.clone(), target.clone()) * iou_weight;
    }
    if ssim_weight > 0.0 {
        out = out + ssim_loss(pred, target, ssim_radius) * ssim_weight;
    }
    out
}

/// Bounded image-edge map `E = (4 * |Lap(Blur(gray(I)))|) / (1 + 4 * |Lap(Blur(gray(I)))|)` in `[0, 1)`.
pub fn image_edge_map(image: Tensor<4>) -> Tensor<4> {
    let [b, _, h, w] = image.dims();
    let r = image.clone().narrow(1, 0, 1);
    let g = image.clone().narrow(1, 1, 1);
    let bl = image.narrow(1, 2, 1);
    let gray = (r * 0.299 + g * 0.587 + bl * 0.114).detach();
    let smooth = (gray.clone() * 4.0
        + shift(&gray, 1, 0)
        + shift(&gray, -1, 0)
        + shift(&gray, 0, 1)
        + shift(&gray, 0, -1))
    .div_scalar(8.0);
    let lap = (smooth.clone() * 4.0
        - shift(&smooth, 1, 0)
        - shift(&smooth, -1, 0)
        - shift(&smooth, 0, 1)
        - shift(&smooth, 0, -1))
    .abs();
    let lap = if h > 2 && w > 2 {
        lap.slice_fill([0..b, 0..1, 0..1, 0..w], 0.0)
            .slice_fill([0..b, 0..1, h - 1..h, 0..w], 0.0)
            .slice_fill([0..b, 0..1, 0..h, 0..1], 0.0)
            .slice_fill([0..b, 0..1, 0..h, w - 1..w], 0.0)
    } else {
        lap.zeros_like()
    };
    let scaled = lap * 4.0;
    (scaled.clone() / (scaled + 1.0)).detach()
}

/// Ground-truth-gated boundary/edge supervision across `edge_logits`:
/// combines foreground-gated image edges (capturing 1px whiskers, spokes, grille ribs) with true
/// matte contours inside a detached `[0, 1]` target so training has no trivial-collapse feedback.
pub fn boundary_edge_loss(
    edge_logits: &[Tensor<4>],
    alpha_target: &Tensor<4>,
    image_edges: &Tensor<4>,
) -> Tensor<1> {
    assert!(!edge_logits.is_empty(), "edge_logits must not be empty");
    let [b, _, h, w] = image_edges.dims();
    let fg = alpha_target.clone().detach().clamp(0.0, 1.0);
    let fg_dilated = dilate(&dilate(&fg)).clamp(0.0, 1.0);
    let dv = (fg.clone() - shift(&fg, 1, 0))
        .abs()
        .slice_fill([0..b, 0..1, 0..1, 0..w], 0.0);
    let dh = (fg.clone() - shift(&fg, 0, 1))
        .abs()
        .slice_fill([0..b, 0..1, 0..h, 0..1], 0.0);
    let gt_contour = (dv + dh).clamp(0.0, 1.0);
    let target = (image_edges.clone().detach() * fg_dilated)
        .max_pair(gt_contour)
        .clamp(0.0, 1.0)
        .detach();

    let n = edge_logits.len() as f32;
    let mut acc: Option<Tensor<1>> = None;
    for e_logit in edge_logits {
        let e_up = crate::head::upsample(e_logit.clone(), h, w);
        let term = bce_with_logits(e_up, target.clone()).mean();
        acc = Some(match acc {
            Some(prev) => prev + term,
            None => term,
        });
    }
    acc.expect("non-empty").div_scalar(n)
}

/// Exact 4D area-average downsampling for integer power-of-2 scale factors (avoids CUDA
/// bilinear-downsampling & avg_pool2d quirks), falling back to `upsample` otherwise.
fn downsample_area(target: Tensor<4>, ah: usize, aw: usize) -> Tensor<4> {
    let [b, c, h, w] = target.dims();
    if h == ah && w == aw {
        return target;
    }
    if c == 1 && h > ah && w > aw && h.is_multiple_of(ah) && w.is_multiple_of(aw) {
        let fh = h / ah;
        let fw = w / aw;
        target
            .reshape([b, ah, fh, w])
            .mean_dim(2)
            .reshape([b, ah, aw, fw])
            .mean_dim(3)
            .reshape([b, 1, ah, aw])
    } else {
        crate::head::upsample(target, ah, aw)
    }
}

/// Multi-scale deep supervision (BCE + optional IoU) across intermediate stages `s0..s4`.
///
/// Downsamples the ground-truth `target` via exact area averaging to each auxiliary head's native
/// `[ah, aw]` grid instead of upsampling coarse `32x32` logits 32x to `1024x1024`, giving honest
/// fractional area targets on boundary cells and avoiding late-epoch coarse BCE blow-up.
pub fn multiscale_alpha_loss(
    aux_alphas: &[Tensor<4>],
    target: &Tensor<4>,
    iou_weight: f32,
) -> Tensor<1> {
    assert!(!aux_alphas.is_empty(), "aux_alphas must not be empty");
    let n = aux_alphas.len() as f32;
    let mut acc: Option<Tensor<1>> = None;
    for a_logit in aux_alphas {
        let [_, _, ah, aw] = a_logit.dims();
        let t_scale = downsample_area(target.clone().detach(), ah, aw).detach();
        let mut term = bce_with_logits(a_logit.clone(), t_scale.clone()).mean();
        if iou_weight > 0.0 {
            term = term + iou_loss(activation::sigmoid(a_logit.clone()), t_scale) * iou_weight;
        }
        acc = Some(match acc {
            Some(prev) => prev + term,
            None => term,
        });
    }
    acc.expect("non-empty").div_scalar(n)
}

/// Pure-background ghost-suppression loss: penalizes non-zero alpha predictions (`softplus(z)`)
/// strictly on pure background pixels (`target < 0.02`), driving semi-transparent poster/overlay
/// ghost outlines cleanly to `0.000` without penalizing foreground or genuine soft transitions.
pub fn bg_clean_loss(logits: Tensor<4>, target: Tensor<4>) -> Tensor<1> {
    let bg_mask = target.detach().lower_elem(0.02).float();
    let zero_target = logits.clone().zeros_like();
    let fp_bce = bce_with_logits(logits, zero_target);
    let num = (fp_bce * bg_mask.clone()).mean();
    let den = bg_mask.mean().clamp_min(1e-6);
    num / den
}

/// Reference target for `bg_clean_loss`: when a soft teacher plane is supplied, take the pixelwise
/// union `max(alpha_target, teacher)` so thin structures recovered by the teacher (e.g. 1px cat
/// whiskers or fine hair strands omitted from polygon GT masks) are exempt from background
/// suppression while pixels both GT and teacher mark `< 0.02` still receive full suppression.
pub fn bg_clean_ref(alpha_target: Tensor<4>, teacher: Option<&Tensor<4>>) -> Tensor<4> {
    match teacher {
        Some(t) => alpha_target.detach().max_pair(t.clone().detach()),
        None => alpha_target.detach(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::{Device, Int, Tensor, TensorData};

    #[test]
    fn distill_weights_the_boundary_band_and_discounts_false_positives() {
        let device = Device::default();
        let teacher = Tensor::<4>::from_data(
            TensorData::new(vec![0.0f32, 1.0, 0.5, 0.5], [1, 1, 2, 2]),
            &device,
        );
        let logits = Tensor::<4>::zeros([1, 1, 2, 2], &device);
        let loss = distill_loss_gated(logits.clone(), teacher.clone(), 4.0, &None, 1.0)
            .into_scalar::<f32>();
        let want = 1.0f32 / 12.0;
        assert!((loss - want).abs() < 1e-5, "loss {loss} != {want}");

        // When teacher claims foreground the hard mask denies, reliability=0 removes its penalty.
        let hard = Some(Tensor::<4>::zeros([1, 1, 2, 2], &device));
        let gated = distill_loss_gated(logits, teacher, 0.0, &hard, 0.0).into_scalar::<f32>();
        assert!(
            gated < 0.5,
            "discounted over-claim loss should shrink: {gated}"
        );
    }

    #[test]
    fn band_weights_contour_without_border_wrap() {
        let device = Device::default();
        let side = 12;
        let values: Vec<i64> = (0..side * side).map(|i| i64::from(i / side < 3)).collect();
        let target = Tensor::<3, Int>::from_data(TensorData::new(values, [1, side, side]), &device);
        let weight: Vec<f32> = boundary_weight(target, 1, 1, 2.0)
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        let at = |y: usize, x: usize| weight[y * side + x];
        assert_eq!(at(0, 5), 1.0, "image border is not a boundary");
        assert_eq!(at(11, 5), 1.0, "no wrap onto opposite border");
        assert!(at(2, 5) > 1.0 && at(3, 5) > 1.0);
        assert_eq!(at(5, 5), 1.0);
    }

    #[test]
    fn stable_bce_survives_saturation() {
        let device = Device::default();
        let logits = Tensor::<4>::from_data(
            TensorData::new(vec![-3.0f32, 0.0, 3.0, 100.0, -100.0], [1, 1, 1, 5]),
            &device,
        );
        let ones = Tensor::<4>::ones([1, 1, 1, 5], &device);
        let loss: Vec<f32> = bce_with_logits(logits, ones)
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        assert!(loss[3] < 1e-6);
        assert!((loss[4] - 100.0).abs() < 1e-3);
    }

    #[test]
    fn dice_ignores_absent_classes_and_iou_is_per_sample() {
        let device = Device::default();
        let logits = Tensor::<4>::zeros([1, 3, 2, 2], &device);
        let target =
            Tensor::<3, Int>::from_data(TensorData::new(vec![0i64; 4], [1, 2, 2]), &device);
        let d = dice(logits, target, 255, None).into_scalar::<f32>();
        assert!((d - (1.0 - 33.0 / 49.0)).abs() < 1e-4, "dice {d}");

        // Sample 0: 100px hit; Sample 1: 1px miss -> per-sample mean IoU loss ~0.25, not ~0.005.
        let mut p = vec![0.0f32; 2 * 16 * 16];
        let mut t = vec![0.0f32; 2 * 16 * 16];
        for i in 0..100 {
            p[i] = 1.0;
            t[i] = 1.0;
        }
        t[16 * 16] = 1.0;
        let prob = Tensor::<4>::from_data(TensorData::new(p, [2, 1, 16, 16]), &device);
        let targ = Tensor::<4>::from_data(TensorData::new(t, [2, 1, 16, 16]), &device);
        let iou = iou_loss(prob, targ).into_scalar::<f32>();
        assert!(iou > 0.2, "per-sample IoU loss must not be diluted: {iou}");
    }

    #[test]
    fn ssim_stays_bounded_and_penalizes_shifted_bar() {
        let device = Device::default();
        let mut a = vec![0.0f32; 16 * 16];
        let mut b = vec![0.0f32; 16 * 16];
        for y in 2..14 {
            a[y * 16 + 6] = 1.0;
            a[y * 16 + 7] = 1.0;
            b[y * 16 + 7] = 1.0;
            b[y * 16 + 8] = 1.0;
        }
        let ta = Tensor::<4>::from_data(TensorData::new(a, [1, 1, 16, 16]), &device);
        let tb = Tensor::<4>::from_data(TensorData::new(b, [1, 1, 16, 16]), &device);
        let same = ssim_loss(ta.clone(), ta.clone(), 3).into_scalar::<f32>();
        let shifted = ssim_loss(ta, tb, 3).into_scalar::<f32>();
        assert!(same < 1e-4);
        assert!(shifted > 0.05 && shifted <= 1.0);
    }

    #[test]
    fn fine_structure_weight_amplifies_1px_line_over_flat_background() {
        let device = Device::default();
        let side = 16;
        let mut a = vec![0.0f32; side * side];
        for x in 2..14 {
            a[8 * side + x] = 1.0; // 1px horizontal whisker
        }
        let alpha = Tensor::<4>::from_data(TensorData::new(a, [1, 1, side, side]), &device);
        let w: Vec<f32> = fine_structure_weight(&alpha, 1, 3.0)
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        let at = |y: usize, x: usize| w[y * side + x];
        assert!(
            at(8, 8) >= 3.5,
            "1px whisker must get high weight: {}",
            at(8, 8)
        );
        assert!(
            (at(1, 1) - 1.0).abs() < 1e-4,
            "flat background stays 1.0: {}",
            at(1, 1)
        );
    }

    #[test]
    fn boundary_edge_loss_stays_finite_under_extreme_logits() {
        let device = Device::default();
        let side = 16;
        let image = Tensor::<4>::ones([1, 3, side, side], &device);
        let edges = image_edge_map(image);
        let alpha = Tensor::<4>::zeros([1, 1, side, side], &device);
        let hi = Tensor::<4>::full([1, 1, 8, 8], 80.0, &device);
        let lo = Tensor::<4>::full([1, 1, 8, 8], -80.0, &device);
        let loss = boundary_edge_loss(&[hi, lo], &alpha, &edges).into_scalar::<f32>();
        assert!(loss.is_finite() && loss >= 0.0, "got {loss}");
    }

    #[test]
    fn bg_clean_loss_penalizes_background_ghosts_only() {
        let device = Device::default();
        let side = 8;
        let mut t = vec![0.0f32; side * side];
        let mut z_clean = vec![-10.0f32; side * side];
        let mut z_ghost = vec![-10.0f32; side * side];
        for y in 2..6 {
            for x in 2..6 {
                t[y * side + x] = 1.0;
                // Foreground error must not affect bg_clean_loss.
                z_clean[y * side + x] = -5.0;
                z_ghost[y * side + x] = -5.0;
            }
        }
        // Inject a semi-transparent background ghost in the top-left corner.
        z_ghost[0] = 0.0;
        z_ghost[1] = 1.0;

        let target = Tensor::<4>::from_data(TensorData::new(t, [1, 1, side, side]), &device);
        let l_clean = bg_clean_loss(
            Tensor::<4>::from_data(TensorData::new(z_clean, [1, 1, side, side]), &device),
            target.clone(),
        )
        .into_scalar::<f32>();
        let l_ghost = bg_clean_loss(
            Tensor::<4>::from_data(TensorData::new(z_ghost, [1, 1, side, side]), &device),
            target,
        )
        .into_scalar::<f32>();
        assert!(
            l_clean < 1e-3,
            "clean background must have tiny loss: {l_clean}"
        );
        assert!(
            l_ghost > l_clean + 0.02,
            "background ghost must increase loss: {l_ghost} vs {l_clean}"
        );
    }

    #[test]
    fn bg_clean_ref_protects_teacher_thin_structures() {
        let device = Device::default();
        // Polygon GT omits a 1px whisker at index 0; teacher predicts 0.6 there and 0.0 at index 1.
        let hard = Tensor::<4>::from_data(
            TensorData::new(vec![0.0f32, 0.0, 1.0, 1.0], [1, 1, 2, 2]),
            &device,
        );
        let teacher = Tensor::<4>::from_data(
            TensorData::new(vec![0.6f32, 0.0, 1.0, 1.0], [1, 1, 2, 2]),
            &device,
        );
        let clean_ref = bg_clean_ref(hard, Some(&teacher));

        // Predicting positive logit on the whisker (idx 0) with clean background (idx 1) must incur ~0 loss.
        let z_whisker = Tensor::<4>::from_data(
            TensorData::new(vec![4.0f32, -10.0, 5.0, 5.0], [1, 1, 2, 2]),
            &device,
        );
        let l_whisker = bg_clean_loss(z_whisker, clean_ref.clone()).into_scalar::<f32>();
        assert!(
            l_whisker < 1e-3,
            "teacher-detected whisker should not be penalized: {l_whisker}"
        );

        // Predicting positive logit on a shared background/overlay pixel (idx 1) must still be penalized.
        let z_overlay = Tensor::<4>::from_data(
            TensorData::new(vec![4.0f32, 2.0, 5.0, 5.0], [1, 1, 2, 2]),
            &device,
        );
        let l_overlay = bg_clean_loss(z_overlay, clean_ref).into_scalar::<f32>();
        assert!(
            l_overlay > 1.0,
            "shared background/overlay ghost must still be penalized: {l_overlay}"
        );
    }

    #[test]
    fn downsample_area_computes_exact_block_means_and_keeps_multiscale_bounded() {
        let device = Device::default();
        // 4x4 target with top-left 2x2 block = 1.0, rest 0.0; area-downsampled to 2x2 must be [1,0;0,0].
        let mut t = vec![0.0f32; 16];
        for y in 0..2 {
            for x in 0..2 {
                t[y * 4 + x] = 1.0;
            }
        }
        let target = Tensor::<4>::from_data(TensorData::new(t, [1, 1, 4, 4]), &device);
        let ds: Vec<f32> = downsample_area(target.clone(), 2, 2)
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        assert_eq!(ds, vec![1.0, 0.0, 0.0, 0.0]);

        let aux = vec![
            Tensor::<4>::zeros([1, 1, 2, 2], &device),
            Tensor::<4>::zeros([1, 1, 4, 4], &device),
        ];
        let loss = multiscale_alpha_loss(&aux, &target, 1.0).into_scalar::<f32>();
        assert!(loss.is_finite() && loss < 2.0, "got {loss}");
    }
}
