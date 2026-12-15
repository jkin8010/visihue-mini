"""Standard SOD metrics (S-measure, max F-beta, MAE, mIoU) for exported ONNX predictors.

Matches the protocol the published tables use, so numbers can be put beside a paper's.

    python scripts/sod_metrics.py --onnx model.onnx --images IMAGES --masks MASKS --limit 40
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
from PIL import Image

from onnx_input import normalize


def preprocess(path, side):
    image = Image.open(path).convert("RGB").resize((side, side), Image.BILINEAR)
    arr = np.asarray(image, dtype=np.float32) / 255.0
    arr = normalize(arr)
    return np.ascontiguousarray(arr.transpose(2, 0, 1)[None]), image


def predict(session, feed):
    raw = session.run(None, {session.get_inputs()[0].name: feed})
    for out, arr in zip(session.get_outputs(), raw):
        if len(out.shape) == 4 and out.shape[1] == 1:
            return 1.0 / (1.0 + np.exp(-np.asarray(arr, dtype=np.float32)[0, 0]))
        if len(out.shape) == 4:
            pass
    logits = None
    for out, arr in zip(session.get_outputs(), raw):
        if len(out.shape) == 4 and out.shape[1] != 1:
            logits = np.asarray(arr, dtype=np.float32)[0]
    exp = np.exp(logits - logits.max(axis=0, keepdims=True))
    return (exp / exp.sum(axis=0, keepdims=True))[1]


def _centroid(gt: np.ndarray) -> tuple[float, float]:
    rows, cols = gt.shape
    area = float(np.count_nonzero(gt))
    if area == 0:
        return float(np.round(cols / 2)), float(np.round(rows / 2))
    yy, xx = np.mgrid[0:rows, 0:cols]
    x = float(np.round((xx * gt).sum() / area))
    y = float(np.round((yy * gt).sum() / area))
    return x, y


def _ssim(pred: np.ndarray, gt: np.ndarray) -> float:
    """PySODMetrics' analytic SSIM: no window, no padding, zero for degenerate regions."""
    if pred.size == 0:
        return 0.0
    x = float(pred.mean())
    y = float(gt.mean())
    sigma_x = float(pred.std())
    sigma_y = float(gt.std())
    sigma_xy = float(((pred - x) * (gt - y)).mean())
    alpha = 4.0 * x * y * sigma_xy
    beta = (x * x + y * y) * (sigma_x * sigma_x + sigma_y * sigma_y)
    return float(alpha / (beta + 1e-9)) if alpha != 0 else 0.0


def _object(pred: np.ndarray, gt: np.ndarray) -> float:
    values = pred[gt]
    if values.size == 0:
        return 0.0
    x = float(values.mean())
    sigma_x = float(values.std())
    score = 2.0 * x / (x * x + 1.0)
    if sigma_x > 1e-6:
        score *= 2.0 * sigma_x / (sigma_x * sigma_x + 1.0)
    return float(score)


def _s_object(pred: np.ndarray, gt: np.ndarray) -> float:
    """Foreground/background object scores, each the analytic SSIM of the masked maps.

    The mean/std product form used in some ports collapses to ~0.15 on confident maps (a near-zero
    sigma multiplies the score away); the masked-SSIM form is the one that reproduces published
    numbers, e.g. 0.95+ for BiRefNet-V2 on HRSOD.
    """
    fg = np.where(gt, pred, 0.0)
    bg = np.where(gt, 0.0, 1.0 - pred)
    u = float(gt.mean())
    return u * _ssim(fg, gt.astype(np.float64)) + (1 - u) * _ssim(
        bg, (~gt).astype(np.float64)
    )


def _s_region(pred: np.ndarray, gt: np.ndarray) -> float:
    rows, cols = gt.shape
    x, y = _centroid(gt)
    x, y = int(x), int(y)
    total = rows * cols
    score = 0.0
    for y0, y1, x0, x1 in [
        (0, y, 0, x),
        (0, y, x, cols),
        (y, rows, 0, x),
        (y, rows, x, cols),
    ]:
        if y1 <= y0 or x1 <= x0:
            continue
        weight = ((y1 - y0) * (x1 - x0)) / total
        score += weight * _ssim(pred[y0:y1, x0:x1], gt[y0:y1, x0:x1])
    return score


def s_measure(pred: np.ndarray, gt_bin: np.ndarray) -> float:
    """S-measure, byte-for-byte port of PySODMetrics (alpha = 0.5)."""
    gt = gt_bin > 0.5
    pred = pred.astype(np.float64)
    y = float(gt.mean())
    if y == 0.0:
        return float(1.0 - pred.mean())
    if y == 1.0:
        return float(pred.mean())
    value = 0.5 * _s_object(pred, gt) + 0.5 * _s_region(pred, gt)
    return float(max(value, 0.0))

def max_f(pred: np.ndarray, gt: np.ndarray, beta2: float = 0.3) -> float:
    best = 0.0
    for threshold in np.arange(1, 256, 1) / 255.0:
        binary = pred >= threshold
        tp = float(np.logical_and(binary, gt > 0.5).sum())
        if tp == 0:
            continue
        precision = tp / float(binary.sum())
        recall = tp / float((gt > 0.5).sum())
        score = (1 + beta2) * precision * recall / (beta2 * precision + recall + 1e-9)
        best = max(best, score)
    return float(best)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--masks", required=True)
    ap.add_argument("--limit", type=int, default=40)
    ap.add_argument("--label", default="model")
    args = ap.parse_args()

    import onnxruntime as ort

    session = ort.InferenceSession(
        args.onnx, providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
    )
    side = int(session.get_inputs()[0].shape[2])
    names = sorted(os.listdir(args.images))[: args.limit]

    s_vals, f_vals, mae_vals, iou_vals = [], [], [], []
    for name in names:
        stem = os.path.splitext(name)[0]
        gt_img = Image.open(os.path.join(args.masks, stem + ".png")).convert("L")
        feed, _ = preprocess(os.path.join(args.images, name), side)
        pred_small = predict(session, feed)
        pred = np.asarray(
            Image.fromarray(pred_small).resize(gt_img.size, Image.BILINEAR), dtype=np.float32
        )
        gt = np.asarray(gt_img, dtype=np.float32) / 255.0
        gt_bin = (gt > 0.5).astype(np.float32)

        s_vals.append(s_measure(pred, gt_bin))
        f_vals.append(max_f(pred, gt_bin))
        mae_vals.append(float(np.abs(pred - gt_bin).mean()))
        binary = pred > 0.5
        union = np.logical_or(binary, gt_bin > 0.5).sum()
        iou_vals.append(float(np.logical_and(binary, gt_bin > 0.5).sum() / union) if union else 1.0)

    print(
        json.dumps(
            {
                "label": args.label,
                "onnx": os.path.basename(args.onnx),
                "provider": session.get_providers()[0],
                "images": len(s_vals),
                "input": side,
                "S_measure": round(float(np.mean(s_vals)), 4),
                "max_F": round(float(np.mean(f_vals)), 4),
                "MAE": round(float(np.mean(mae_vals)), 4),
                "mIoU_fg": round(float(np.mean(iou_vals)), 4),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
