#!/usr/bin/env python
"""Audit a cached teacher-target directory before an arm trains on it.

One command answers the question PR #69 left open ("does the cache hold masks or genuine
alpha?") and the provenance hazard ("<data-root>/targets exists but its source is unversioned").
Report-only: exits 0 whatever it finds, the verdict is the last line — none of this feeds a
gate, a soft-share number that gates trains the model to blur.

Reads the layouts that exist on the host:
  - raw float32 planes: <dir>/<stem>.f32 at --size squared, row-major (cache_teacher_targets.py,
    manifest.json next to the planes);
  - image alphas: <dir>/*.jpg|*.jpeg|*.png in [0,1] (--jpg), the layout the alpha-target arm expects.

Per plane: soft-pixel share (0.05 < v < 0.95), foreground share above 0.5, mean and value range.
Aggregate verdict:
  - BINARY-ISH   (mean soft < 0.02): masks, not alpha - cannot serve a full-alpha target as-is
  - EDGE-ONLY    (0.02 .. 0.20): boundary-band softness, interiors are hard
  - GENUINE ALPHA(> 0.20): real matte evidence, usable for the alpha path directly

Usage:
  python scripts/audit_teacher_targets.py <data-root>/targets/ben3/train [--size 512]
      [--limit 32] [--jpg] [--images <data-root>/hrsod/images/train]
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path

import numpy as np

SOFT_LO, SOFT_HI = 0.05, 0.95


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("target_dir", help="cached plane directory to audit")
    ap.add_argument("--size", type=int, default=512, help="expected plane side")
    ap.add_argument("--limit", type=int, default=32, help="planes to read, 0 = all")
    ap.add_argument("--jpg", action="store_true", help="directory holds JPG alphas, not .f32")
    ap.add_argument(
        "--images",
        default="",
        help="optional source image dir, compared against the cache count",
    )
    return ap.parse_args()


def collect_planes(directory: Path, jpg: bool) -> list[str]:
    if jpg:
        return sorted(
            glob.glob(str(directory / "*.jpg"))
            + glob.glob(str(directory / "*.jpeg"))
            + glob.glob(str(directory / "*.png"))
        )
    return sorted(glob.glob(str(directory / "*.f32")))


def load_plane(path: Path, size: int) -> tuple[np.ndarray, str]:
    if path.suffix.lower() in (".jpg", ".jpeg", ".png"):
        from PIL import Image

        plane = np.asarray(Image.open(path).convert("L"), dtype=np.float32) / 255.0
        return plane, path.suffix.lower()
    raw = np.fromfile(path, dtype=np.float32)
    expected = size * size
    if raw.size != expected:
        side = int(round(raw.size**0.5))
        note = f"{raw.size} values (expected {expected}"
        note += f", sqrt says {side}x{side})" if side * side == raw.size else ")"
        return raw, f"SHAPE-MISMATCH: {note}"
    return raw.reshape(size, size), "f32"


def plane_stats(plane: np.ndarray) -> dict[str, object]:
    if not np.isfinite(plane).all():
        return {"finite": False}
    return {
        "finite": True,
        "mean": float(plane.mean()),
        "soft": float(((plane > SOFT_LO) & (plane < SOFT_HI)).mean()),
        "fg": float((plane > 0.5).mean()),
        "range_lo": float(plane.min()),
        "range_hi": float(plane.max()),
    }


def main() -> None:
    args = parse_args()
    directory = Path(os.path.expanduser(args.target_dir))
    paths = collect_planes(directory, args.jpg)
    if not paths:
        kind = "JPG/PNG alphas" if args.jpg else ".f32 planes"
        print(f"VERDICT: UNREADABLE - no {kind} under {directory}")
        return

    manifest_path = directory / "manifest.json"
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text())
            print(f"manifest: {json.dumps(manifest, sort_keys=True)}")
        except (OSError, json.JSONDecodeError) as err:
            print(f"manifest: UNREADABLE ({err}) - provenance cannot be established")
    else:
        print("manifest: MISSING - unversioned cache, provenance unknown")

    if args.images:
        src = sum(
            len(glob.glob(os.path.join(os.path.expanduser(args.images), ext)))
            for ext in ("*.jpg", "*.jpeg", "*.png", "*.webp", "*.bmp")
        )
        print(f"counts: cache {len(paths)} vs images {src} ({'OK' if src == len(paths) else 'MISMATCH'})")

    if args.limit:
        paths = paths[: args.limit]
    soft_shares: list[float] = []
    malformed = 0
    for i, path in enumerate(paths):
        try:
            plane, note = load_plane(Path(path), args.size)
        except Exception as err:  # report-only: a corrupt cache must not abort the audit
            malformed += 1
            if malformed <= 4:
                print(f"  {Path(path).name}: unreadable ({err})")
            continue
        if note.startswith("SHAPE-MISMATCH"):
            malformed += 1
            if malformed <= 4:
                print(f"  {Path(path).name}: {note}")
            continue
        stats = plane_stats(plane)
        if not stats["finite"]:
            malformed += 1
            if malformed <= 4:
                print(f"  {Path(path).name}: NON-FINITE values")
            continue
        soft_shares.append(stats["soft"])
        if i < 8:
            print(
                f"  {Path(path).name} [{note}] mean {stats['mean']:.4f} "
                f"range {stats['range_lo']:.3f}..{stats['range_hi']:.3f} "
                f"soft {stats['soft']:.4f} fg {stats['fg']:.4f}"
            )

    if not soft_shares:
        print(
            f"VERDICT: UNREADABLE - 0 of {len(paths)} planes matched --size {args.size}; "
            "fix --size/--jpg before trusting any verdict"
        )
        return
    mean_soft = float(np.mean(soft_shares))
    print(
        f"aggregate over {len(soft_shares)} readable planes "
        f"({malformed} malformed): mean soft share {mean_soft:.4f}"
    )
    if mean_soft < 0.02:
        verdict = "BINARY-ISH: masks, not alpha - a full-alpha target cannot come from this cache as-is"
    elif mean_soft < 0.20:
        verdict = "EDGE-ONLY: boundary-band softness, interiors hard - matte evidence limited to the band"
    else:
        verdict = "GENUINE ALPHA: real matte evidence, usable for the alpha path directly"
    print(f"VERDICT: {verdict}")


if __name__ == "__main__":
    main()
