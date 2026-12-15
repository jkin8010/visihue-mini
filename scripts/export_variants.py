"""Produce lossless/near-lossless compressed ONNX variants from an exported visihue-mini graph.

No retraining or calibration is required for the default weight-only variants:

- `model_fp16.onnx` (W16A32): stores float32 weight initializers (>=1024 elems) as float16 with
  `Cast(FLOAT16 -> FLOAT)` back to fp32 compute. Halves model size (~391 MB -> ~196 MB) while
  avoiding DINOv3 register-token activation overflows (>65504 -> NaN) on CUDA fp16 kernels and
  avoiding fp16 software-emulation slowdown on CPU.
- `model_int8_w8a32.onnx` (per-channel symmetric W8A32): folds Transpose/Gemm via ORT pre-pass,
  squeezes 3D `[1, K, N]` MatMul weights to 2D `[K, N]`, and quantizes every large (>=4096 elems)
  MatMul/Gemm/Conv weight tensor per output channel to int8 `[-127, 127]` via standard ONNX
  `DequantizeLinear` (opset >=13). Cuts model size ~3.86x (~391 MB -> ~101 MB) while keeping
  activations and tiny high-frequency layers (`HighFreqFilter`, `out_head`) in fp32.

Optional flags:
- `--include-dynamic-int8`: also emits ORT dynamic-activation int8 (`model_int8_dynamic.onnx`,
  faster on CPU at the cost of accuracy loss from DINOv3 activation outliers).
- `--calib DIR`: also emits static uint8 QDQ (`model_uint8.onnx`).

Usage:
    python scripts/export_variants.py --src runs/v3-1024-e8/model.onnx --out runs/v3-1024-e8/variants
"""

from __future__ import annotations

import argparse
import os
import tempfile

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from onnxruntime.quantization import QuantType, quantize_dynamic
from onnxruntime.quantization.shape_inference import quant_pre_process


def _calibration_images(directory: str) -> list[str]:
    names = sorted(os.listdir(directory))
    return [os.path.join(directory, n) for n in names]


def _input_tensor(path: str, side: int) -> np.ndarray:
    from PIL import Image

    from onnx_input import normalize

    image = Image.open(path).convert("RGB").resize((side, side), Image.BILINEAR)
    arr = normalize(np.asarray(image, dtype=np.float32) / 255.0)
    return np.ascontiguousarray(arr.transpose(2, 0, 1)[None])


def save(model: onnx.ModelProto, path: str) -> None:
    onnx.save_model(model, path)
    print(f"{os.path.basename(path):28s} {os.path.getsize(path) / 1e6:8.1f} MB")


def squeeze_3d_matmul_weights(model: onnx.ModelProto) -> int:
    """Squeeze constant `[1, K, N]` MatMul B-inputs to 2D `[K, N]` (identical ONNX broadcast)."""
    matmul_b = {
        n.input[1]
        for n in model.graph.node
        if n.op_type == "MatMul" and len(n.input) >= 2
    }
    other_uses = {
        inp
        for n in model.graph.node
        for idx, inp in enumerate(n.input)
        if not (n.op_type == "MatMul" and idx == 1)
    }
    squeezed = 0
    for init in model.graph.initializer:
        if (
            init.name in matmul_b
            and init.name not in other_uses
            and len(init.dims) == 3
            and init.dims[0] == 1
        ):
            arr = numpy_helper.to_array(init).reshape(init.dims[1], init.dims[2])
            init.CopyFrom(numpy_helper.from_array(arr, name=init.name))
            squeezed += 1
    return squeezed


def convert_w16a32(src_model: onnx.ModelProto, min_elems: int = 1024) -> tuple[onnx.ModelProto, int]:
    """Store large float32 weight tensors as float16 with Cast back to float32."""
    model = onnx.ModelProto()
    model.CopyFrom(src_model)

    new_inits = []
    cast_nodes = []
    replaced: dict[str, str] = {}
    for init in model.graph.initializer:
        arr = numpy_helper.to_array(init)
        if (
            arr.dtype == np.float32
            and arr.size >= min_elems
            and np.isfinite(arr).all()
            and float(np.max(np.abs(arr))) < 65000.0
        ):
            f16_name = init.name + "_f16"
            f32_out = init.name + "_f32"
            new_inits.append(numpy_helper.from_array(arr.astype(np.float16), name=f16_name))
            cast_nodes.append(
                helper.make_node("Cast", inputs=[f16_name], outputs=[f32_out], to=TensorProto.FLOAT)
            )
            replaced[init.name] = f32_out
        else:
            new_inits.append(init)

    for node in model.graph.node:
        for idx, inp in enumerate(node.input):
            if inp in replaced:
                node.input[idx] = replaced[inp]

    del model.graph.initializer[:]
    model.graph.initializer.extend(new_inits)
    orig_nodes = list(model.graph.node)
    del model.graph.node[:]
    model.graph.node.extend(cast_nodes + orig_nodes)
    return model, len(replaced)


def convert_w8a32_per_channel(
    src_model: onnx.ModelProto, min_elems: int = 4096
) -> tuple[onnx.ModelProto, int]:
    """Per-channel symmetric INT8 weight-only quantization via standard ONNX DequantizeLinear."""
    model = onnx.ModelProto()
    model.CopyFrom(src_model)
    squeeze_3d_matmul_weights(model)

    inits = {i.name: i for i in model.graph.initializer}
    quant_targets: dict[str, int] = {}
    for node in model.graph.node:
        if node.op_type in ("MatMul", "Gemm") and len(node.input) >= 2:
            w = node.input[1]
            if w in inits:
                arr = numpy_helper.to_array(inits[w])
                if arr.dtype == np.float32 and arr.ndim in (2, 3) and arr.size >= min_elems:
                    trans_b = (
                        any(a.name == "transB" and a.i == 1 for a in node.attribute)
                        if node.op_type == "Gemm"
                        else False
                    )
                    quant_targets[w] = 0 if trans_b else (arr.ndim - 1)
        elif node.op_type == "Conv" and len(node.input) >= 2:
            w = node.input[1]
            if w in inits:
                arr = numpy_helper.to_array(inits[w])
                if arr.dtype == np.float32 and arr.ndim == 4 and arr.size >= min_elems:
                    quant_targets[w] = 0

    new_inits = []
    dq_nodes = []
    replaced: dict[str, str] = {}
    for init in model.graph.initializer:
        if init.name not in quant_targets:
            new_inits.append(init)
            continue
        axis = quant_targets[init.name]
        arr = numpy_helper.to_array(init)
        reduce_axes = tuple(i for i in range(arr.ndim) if i != axis)
        max_abs = np.max(np.abs(arr), axis=reduce_axes)
        scale = np.where(max_abs > 0, max_abs / 127.0, 1.0).astype(np.float32)
        bcast = [arr.shape[axis] if i == axis else 1 for i in range(arr.ndim)]
        q = np.clip(np.round(arr / scale.reshape(bcast)), -127, 127).astype(np.int8)

        qn = init.name + "_i8"
        sn = init.name + "_sc"
        zn = init.name + "_zp"
        dn = init.name + "_dq"
        new_inits.append(numpy_helper.from_array(q, name=qn))
        new_inits.append(numpy_helper.from_array(scale, name=sn))
        new_inits.append(numpy_helper.from_array(np.zeros_like(scale, dtype=np.int8), name=zn))
        dq_nodes.append(
            helper.make_node("DequantizeLinear", inputs=[qn, sn, zn], outputs=[dn], axis=axis)
        )
        replaced[init.name] = dn

    for node in model.graph.node:
        for idx, inp in enumerate(node.input):
            if inp in replaced:
                node.input[idx] = replaced[inp]

    del model.graph.initializer[:]
    model.graph.initializer.extend(new_inits)
    orig_nodes = list(model.graph.node)
    del model.graph.node[:]
    model.graph.node.extend(dq_nodes + orig_nodes)
    # Per-axis DequantizeLinear requires ONNX opset >= 13. The vendored exporter already emits
    # opset 18; refuse older sources instead of re-labeling them, which would mis-describe ops
    # whose semantics changed at 13 (Squeeze/Unsqueeze/Reduce*/Split take `axes` as an input).
    for op in model.opset_import:
        if op.domain in ("", "ai.onnx") and op.version < 13:
            raise SystemExit(
                f"source opset is {op.version}; needs >= 13 for per-axis DequantizeLinear — "
                "re-export at opset >= 13 or convert with onnx.version_converter first"
            )
    return model, len(replaced)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="input fp32 ONNX model")
    ap.add_argument("--out", required=True, help="output directory for variant ONNX files")
    ap.add_argument(
        "--include-dynamic-int8",
        action="store_true",
        help="also emit ORT dynamic-activation int8 (faster on CPU, lower accuracy on ViT outliers)",
    )
    ap.add_argument("--calib", help="directory of images used to calibrate static uint8 QDQ graph")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    src_model = onnx.load(args.src)
    print(f"{os.path.basename(args.src):28s} {os.path.getsize(args.src) / 1e6:8.1f} MB  (source)")

    fp16_model, n_fp16 = convert_w16a32(src_model)
    save(fp16_model, os.path.join(args.out, "model_fp16.onnx"))
    print(f"  W16A32: converted {n_fp16} weight tensors to float16")

    with tempfile.TemporaryDirectory() as tmpdir:
        pre_path = os.path.join(tmpdir, "model_pre.onnx")
        # Fold Transpose/Gemm before weight-only or dynamic quantization so Linear weights are exposed.
        quant_pre_process(args.src, pre_path, skip_symbolic_shape=True)
        pre_model = onnx.load(pre_path)

        w8_model, n_w8 = convert_w8a32_per_channel(pre_model)
        save(w8_model, os.path.join(args.out, "model_int8_w8a32.onnx"))
        print(f"  W8A32:  quantized {n_w8} weight tensors per-channel to int8")

        if args.include_dynamic_int8:
            dyn_path = os.path.join(args.out, "model_int8_dynamic.onnx")
            quantize_dynamic(
                pre_path,
                dyn_path,
                weight_type=QuantType.QInt8,
                per_channel=False,
            )
            save(onnx.load(dyn_path), dyn_path)

        if args.calib:
            from onnxruntime.quantization import CalibrationDataReader, QuantFormat, quantize_static

            input_name = pre_model.graph.input[0].name
            dim = pre_model.graph.input[0].type.tensor_type.shape.dim[2]
            side = int(dim.dim_value)
            if side <= 0:
                raise SystemExit(
                    f"calibration needs a static spatial input size, got dim_param={dim.dim_param!r}"
                )

            class Reader(CalibrationDataReader):
                def __init__(self, images: list[str]):
                    self.feeds = iter([{input_name: _input_tensor(p, side)} for p in images])

                def get_next(self):
                    return next(self.feeds, None)

            u8_path = os.path.join(args.out, "model_uint8.onnx")
            quantize_static(
                pre_path,
                u8_path,
                Reader(_calibration_images(args.calib)),
                quant_format=QuantFormat.QDQ,
                weight_type=QuantType.QUInt8,
                activation_type=QuantType.QUInt8,
            )
            save(onnx.load(u8_path), u8_path)


if __name__ == "__main__":
    main()
