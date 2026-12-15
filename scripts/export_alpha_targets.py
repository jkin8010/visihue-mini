#!/usr/bin/env python
"""Materialise an alpha-target dataset from cached teacher planes.

The trainer consumes root/{images,masks[,alphas]} natively (src/data.rs), and the ben3 cache
audits as a genuine sigmoid matte (soft share 2.1% vs 0.95% for the birefnet mask cache), so
the full-alpha matte arm needs no new teacher run and no cacher change — only this conversion:
ben3 .f32 planes -> 1024-square PNG alphas, plus relative symlinks for images and masks so the
container-visible /data paths stay valid (a host-absolute symlink resolves to nothing inside the mount).

Usage (inside the training container, data mounted at /data):
    python scripts/export_alpha_targets.py \
        --planes /data/targets/ben3/train --images /data/hrsod/images/train \
        --masks /data/hrsod/masks/train --out /data/hrsod-alpha/train

Report of what it did; exits nonzero only on real failures (missing planes, count mismatch).
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--planes", required=True, help="cached .f32 plane directory (with manifest)")
    ap.add_argument("--images", required=True, help="source image directory to symlink")
    ap.add_argument("--masks", required=True, help="source mask directory to symlink")
    ap.add_argument("--out", required=True, help="dataset root to create (images/masks/alphas)")
    ap.add_argument("--size", type=int, default=0, help="plane side; 0 = read from manifest")
    ap.add_argument("--out-size", type=int, default=1024, help="alpha PNG side")
    ap.add_argument("--limit", type=int, default=0, help="planes to convert, 0 = all")
    return ap.parse_args()


def link(target: Path, link: Path) -> None:
    """Relative symlink so the pair resolves inside any mount that contains both."""
    if not target.is_dir():
        raise SystemExit(f"{target} missing - refusing to symlink a nonexistent source")
    if link.is_symlink() or link.exists():
        if os.path.realpath(link) != str(target):
            raise SystemExit(
                f"{link} already points at {os.path.realpath(link)}, expected {target}"
            )
        return
    rel = os.path.relpath(target, link.parent)
    os.symlink(rel, link)


def main() -> None:
    args = parse_args()
    planes = Path(args.planes)
    manifest_path = planes / "manifest.json"
    if not manifest_path.exists():
        raise SystemExit(f"{manifest_path} missing - refusing to convert an unversioned cache")
    try:
        manifest = json.loads(manifest_path.read_text())
    except (OSError, json.JSONDecodeError) as err:
        raise SystemExit(f"{manifest_path} unreadable or invalid JSON: {err}") from err
    try:
        size = args.size or int(manifest.get("size", 0))
    except (TypeError, ValueError) as err:
        raise SystemExit(f"{manifest_path} has no usable size - pass --size explicitly") from err
    if size <= 0:
        raise SystemExit(f"{manifest_path} has no usable size - pass --size explicitly")
    stems = {
        os.path.splitext(os.path.basename(p))[0]
        for p in glob.glob(str(planes / "*.f32"))
    }
    if args.limit:
        stems = set(sorted(stems)[: args.limit])
    if not stems:
        raise SystemExit(f"no .f32 planes under {planes}")

    out = Path(args.out)
    for sub in ("alphas",):
        (out / sub).mkdir(parents=True, exist_ok=True)
    stale = len(glob.glob(str(out / "alphas" / "*.png")))
    link(Path(args.images).resolve(), out / "images")
    link(Path(args.masks).resolve(), out / "masks")

    written = 0
    missing = 0
    written_stems: set[str] = set()
    disk_alpha_stems: set[str] = {
        os.path.splitext(os.path.basename(f))[0]
        for f in glob.glob(str(out / "alphas" / "*.png"))
    }
    for stem in sorted(stems):
        try:
            raw = np.fromfile(planes / f"{stem}.f32", dtype=np.float32)
        except OSError as err:
            print(f"  {stem}: unreadable ({err}) - skipped")
            missing += 1
            continue
        if raw.size != size * size:
            missing += 1
            if missing <= 4:
                print(f"  {stem}: {raw.size} values, expected {size * size} - skipped")
            continue
        plane = raw.reshape(size, size)
        if not np.isfinite(plane).all():
            print(f"  {stem}: NON-FINITE values - skipped")
            missing += 1
            continue
        plane = np.clip(plane, 0.0, 1.0)
        img = Image.fromarray(plane, mode="F").resize(
            (args.out_size, args.out_size), Image.BILINEAR
        )
        png = np.clip(np.asarray(img, dtype=np.float32) * 255.0 + 0.5, 0, 255).astype(np.uint8)
        Image.fromarray(png, mode="L").save(out / "alphas" / f"{stem}.png")
        written += 1
        written_stems.add(stem)
        disk_alpha_stems.add(stem)
        if written % 200 == 0:
            print(f"{written}/{len(stems)}", flush=True)

    # Same extension set as the trainer (src/data.rs is_image) so the gate checks the
    # contract the trainer actually enforces. The trainer lowercases extensions before
    # matching; these globs are case-sensitive, so an uppercase-suffixed image
    # (IMG_0001.JPG) is gated as unpaired instead of being silently consumed.
    def count(dirpath: str) -> int:
        return sum(
            len(glob.glob(os.path.join(dirpath, ext)))
            for ext in ("*.jpg", "*.jpeg", "*.png", "*.webp", "*.bmp")
        )

    src_count = count(args.images)
    # The trainer looks masks up as masks/{stem}.png (src/data.rs scan), so non-PNG mask
    # files are invisible to it; counting them would fail the gate on harmless extras.
    mask_count = len(glob.glob(os.path.join(args.masks, "*.png")))
    print(f"converted {written} alphas ({missing} malformed planes skipped)")
    print(
        f"dataset {out}: alphas {written} written ({stale} pre-existing), "
        f"image pairs {src_count}, masks {mask_count}"
    )
    if args.limit == 0 and (written != src_count or written != mask_count):
        raise SystemExit(
            f"FAIL converted {written} != {src_count} images / {mask_count} masks - the arm "
            "would train on a partially targeted set"
        )
    if args.limit == 0:
        # The trainer pairs alphas BY STEM, so counts alone cannot catch orphaned or stale
        # alphas from an earlier run: compare stem sets, not just totals.
        def stems(dirpath: str) -> set[str]:
            files = sum(
                (
                    glob.glob(os.path.join(dirpath, ext))
                    for ext in ("*.jpg", "*.jpeg", "*.png", "*.webp", "*.bmp")
                ),
                [],
            )
            return {os.path.splitext(os.path.basename(f))[0] for f in files}

        img_stems = stems(args.images)
        mask_stems = {
            os.path.splitext(os.path.basename(f))[0]
            for f in glob.glob(os.path.join(args.masks, "*.png"))
        }
        missing_alpha = img_stems - disk_alpha_stems
        extra_alpha = disk_alpha_stems - img_stems
        if missing_alpha or extra_alpha:
            raise SystemExit(
                f"FAIL stem sets differ: {len(missing_alpha)} images without alphas "
                f"(e.g. {sorted(missing_alpha)[:4]}), {len(extra_alpha)} orphaned alphas "
                f"(e.g. {sorted(extra_alpha)[:4]})"
            )
        if img_stems != mask_stems:
            raise SystemExit(
                f"FAIL image/mask stems differ: {len(img_stems ^ mask_stems)} unpaired "
                "- the trainer would silently drop them"
            )
    print("OK")


if __name__ == "__main__":
    main()
