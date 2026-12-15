"""Diff an exported ONNX graph against the Burn reference tensors.

Usage: .venv/bin/python scripts/check_onnx.py runs/export/model.onnx
"""

import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort

TOLERANCE = 1e-4


def load_reference(directory: Path):
    meta = json.loads((directory / "shapes.json").read_text())
    tensors = {}
    for name in ("input", "mask", "alpha", "class"):
        raw = np.fromfile(directory / f"{name}.f32", dtype=np.float32)
        tensors[name] = raw.reshape(meta[name])
    return meta, tensors


def match_outputs(outputs, reference):
    """Pair each graph output with a Burn reference tensor by shape."""
    pairs, used = [], set()
    for name, value in outputs:
        for candidate in ("mask", "alpha", "class"):
            if candidate in used:
                continue
            if reference[candidate].shape == value.shape:
                pairs.append((candidate, name, value))
                used.add(candidate)
                break
        else:
            raise SystemExit(f"no reference tensor matches output {name} {value.shape}")
    return pairs


def dead_weights(model_path: Path):
    """Weights present in the graph but consumed by no node.

    A parameter that no op reads is dead in the checkpoint too: it costs size, it looks trained in the
    tensor list, and when the exporter silently drops a branch this is the only signal. Every
    initializer in the exported graph must be consumed.
    """
    try:
        import onnx
    except ImportError:
        # The gate depends on this: without the onnx package the audit is a no-op, so
        # scripts/requirements.txt has to carry it and acceptance must probe for it before running.
        return None
    graph = onnx.load(str(model_path)).graph
    used = {name for node in graph.node for name in node.input}
    return [init.name for init in graph.initializer if init.name not in used]


def main(model_path: Path) -> int:
    reference_dir = Path(str(model_path) + ".ref")
    meta, reference = load_reference(reference_dir)

    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    inputs = session.get_inputs()
    if len(inputs) != 1:
        print(f"expected one graph input, found {len(inputs)}: {[i.name for i in inputs]}")
        return 2
    feed = {inputs[0].name: reference["input"]}
    names = [output.name for output in session.get_outputs()]
    values = session.run(names, feed)

    # Contract: predictions are emitted at the input resolution, never below it.
    in_h, in_w = reference["input"].shape[-2:]
    for name, value in zip(names, values):
        if value.ndim != 4:
            continue
        if value.shape[-2] < in_h or value.shape[-1] < in_w:
            print(
                f"output {name} is {value.shape[-2]}x{value.shape[-1]}, "
                f"smaller than the {in_h}x{in_w} input"
            )
            return 3

    print(f"model   {model_path} ({model_path.stat().st_size / 2**20:.1f} MiB)")
    print(f"input   {inputs[0].name} {reference['input'].shape}")
    print(f"outputs {names} loops={meta['loops']} size={meta['size']}")

    worst = 0.0
    for label, name, value in match_outputs(list(zip(names, values)), reference):
        want = reference[label]
        diff = float(np.max(np.abs(value - want)))
        scale = float(np.max(np.abs(want))) or 1.0
        worst = max(worst, diff / scale)
        print(f"{label:5s} <- {name}  shape {tuple(want.shape)}  max|d| {diff:.3e}  rel {diff / scale:.3e}")

    dead = dead_weights(model_path)
    if dead is None:
        print("dead weights: skipped (install the onnx package to enable)")
    elif dead:
        print(f"DEAD WEIGHTS: {len(dead)} unreferenced initializers: {dead[:8]}")
        return 4
    else:
        print("dead weights: none (every initializer is consumed)")

    ok = worst <= TOLERANCE
    print("ok" if ok else f"MISMATCH: relative error {worst:.3e} > {TOLERANCE:.0e}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1] if len(sys.argv) > 1 else "runs/export/model.onnx")))
