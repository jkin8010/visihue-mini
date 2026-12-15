"""Synthetic pairs for the smoke run: shapes on a flat background.

    python3 scripts/make_demo_data.py data/demo
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image


def main(root: Path, n: int = 8, size: int = 96) -> None:
    rng = np.random.default_rng(7)
    for sub in ("images", "masks", "alphas"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    yy, xx = np.mgrid[0:size, 0:size]
    for i in range(n):
        img = np.full((size, size, 3), (40, 60, 90), np.uint8)
        mask = np.zeros((size, size), np.uint8)
        y, x = rng.integers(8, size // 2, 2)
        s = size // 3
        img[y : y + s, x : x + s] = (200, 80, 70)
        mask[y : y + s, x : x + s] = 1
        cy, cx = rng.integers(size // 2, size - 8, 2)
        r = size // 8
        disc = (yy - cy) ** 2 + (xx - cx) ** 2 < r * r
        img[disc] = (90, 200, 120)
        mask[disc] = 2
        Image.fromarray(img).save(root / "images" / f"{i:03d}.png")
        Image.fromarray(mask).save(root / "masks" / f"{i:03d}.png")
        Image.fromarray(((mask > 0) * 255).astype(np.uint8)).save(
            root / "alphas" / f"{i:03d}.png"
        )
    print(f"wrote {n} pairs under {root}")


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "data/demo"))
