"""Materialise a HF parquet image/mask dataset as <images>/<masks> pairs for PairDataset::scan."""

from __future__ import annotations

import argparse
import io
import os
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", required=True, help="file or directory of .parquet shards")
    ap.add_argument("--out", required=True)
    ap.add_argument("--prefix", default="")
    ap.add_argument("--size", type=int, default=1024)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--image-col", default="image")
    ap.add_argument("--mask-col", default="mask")
    args = ap.parse_args()

    files = sorted(Path(args.parquet).glob("*.parquet")) if os.path.isdir(args.parquet) else [Path(args.parquet)]
    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "masks").mkdir(parents=True, exist_ok=True)

    written = 0
    for shard in files:
        table = pq.read_table(shard)
        names = table.column_names
        if written == 0:
            print("columns:", names, flush=True)
        images = table.column(args.image_col).to_pylist()
        masks = table.column(args.mask_col).to_pylist()
        for idx, (image_blob, mask_blob) in enumerate(zip(images, masks)):
            if args.limit and written >= args.limit:
                break
            # Shard name must be part of the stem: "train-00001-of-00046" and its 45 siblings all
            # start their own index at 0, so dropping the shard id makes every shard overwrite the same
            # files (UHRSD collapsed to 207 pairs before this fix).
            shard_id = shard.stem.replace(chr(45), "_")
            stem = f"{args.prefix}{shard_id}_{idx:06d}"
            image = Image.open(io.BytesIO(image_blob["bytes"])).convert("RGB")
            mask = Image.open(io.BytesIO(mask_blob["bytes"])).convert("L")
            image = image.resize((args.size, args.size), Image.LANCZOS)
            mask = mask.resize((args.size, args.size), Image.NEAREST)
            image.save(out / "images" / f"{stem}.jpg", quality=95)
            mask.save(out / "masks" / f"{stem}.png", compress_level=1)
            written += 1
        if args.limit and written >= args.limit:
            break
    print(f"wrote {written} pairs to {out}")


if __name__ == "__main__":
    main()