"""Alpha matte from an exported visihue-mini ONNX graph, via ONNX Runtime.

Usage:
    .venv/bin/python scripts/infer_onnx.py runs/export/model.onnx data/demo/images/000.png \
        --out runs/export/000-alpha.png
"""

import argparse
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image


def load_image(path: Path, size: int) -> np.ndarray:
    """Match src/data.rs::load_image: triangle resize, RGB, [0,1], CHW."""
    image = Image.open(path).convert("RGB").resize((size, size), Image.BILINEAR)
    return (np.asarray(image, np.float32).transpose(2, 0, 1) / 255.0)[None].copy()


def pick(outputs: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The graph names its tensors by captured id, so pick them by shape."""
    alpha = mask = cls = None
    for value in outputs.values():
        if value.ndim == 3:
            cls = value
        elif value.ndim == 4 and value.shape[1] == 1:
            alpha = value
        elif value.ndim == 4:
            mask = value
    if mask is None or alpha is None or cls is None:
        raise SystemExit(f"unexpected graph outputs: {[(k, v.shape) for k, v in outputs.items()]}")
    return mask, alpha, cls


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("image")
    parser.add_argument("--out", default="runs/export/matte.png")
    args = parser.parse_args()

    session = ort.InferenceSession(args.model, providers=["CPUExecutionProvider"])
    feed = session.get_inputs()[0]
    size = int(feed.shape[-1])
    image = load_image(Path(args.image), size)

    names = [output.name for output in session.get_outputs()]
    mask, alpha, cls = pick(dict(zip(names, session.run(names, {feed.name: image}))))

    matte = 1.0 / (1.0 + np.exp(-alpha[0, 0]))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.clip(matte * 255.0, 0, 255).astype(np.uint8), "L").save(out)

    labels = mask[0].argmax(0).astype(np.uint8)
    labels_path = out.with_name(out.stem + "-labels.png")
    Image.fromarray(labels, "L").save(labels_path)

    print(f"{out} ({size}x{size}), classes {cls[0].argmax(-1).tolist()}")
    print(f"{labels_path} ({sorted(set(labels.flatten().tolist()))})")


if __name__ == "__main__":
    main()
