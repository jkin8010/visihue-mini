---
license: other
license_name: cc-by-nc-4.0
license_link: https://creativecommons.org/licenses/by-nc/4.0/
language:
  - en
  - zh
library_name: onnxruntime
pipeline_tag: image-segmentation
tags:
  - background-removal
  - image-matting
  - dichotomous-image-segmentation
  - salient-object-detection
  - onnx
  - onnxruntime
  - dinov3
  - looped-transformer
  - birefnet
base_model: facebook/dinov3-vitb16-pretrain-lvd1689m
---

# visihue-mini v0.2.0 — High-Frequency 1024×1024 Image Matting (ONNX)

English | [简体中文](MODEL_CARD.zh-CN.md)

[![Hugging Face Models](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Models-FFD21E.svg)](https://huggingface.co/jkin8010/visihue-mini)
[![Hugging Face Spaces](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Spaces-FFD21E.svg)](https://huggingface.co/spaces/jkin8010/visihue-mini)
[![ModelScope Models](https://img.shields.io/badge/ModelScope-Models-624AFF.svg)](https://modelscope.cn/models/jkin8010/visihue-mini)
[![ModelScope Studios](https://img.shields.io/badge/ModelScope-Studios-624AFF.svg)](https://modelscope.cn/studios/jkin8010/visihue-mini)
[![GitHub Repository](https://img.shields.io/badge/GitHub-visihue--mini-181717?logo=github)](https://github.com/jkin8010/visihue-mini)
![Version: 0.2.0](https://img.shields.io/badge/release-v0.2.0-0F6B62.svg)

**visihue-mini v0.2.0** is a compact **98.14 M** parameter high-resolution (`1024 × 1024`) image matting and dichotomous segmentation model trained in pure Rust on [Burn](https://github.com/tracel-ai/burn) and shipped as self-contained **ONNX** graphs (`FP32`, `FP16 W16A32`, and `Per-Channel INT8 W8A32`) for zero-dependency deployment on **ONNX Runtime** (CUDA & CPU).

It upgrades the `v0.1.0` architecture with a bottom-up **`SpatialPriorEncoder`**, **half-head global `mask_bias`** (`loops = 2`), **4 decoupled query slots per class**, **S/32 GAP + `d = 6` context**, and **clean semantic-dominant gating (`CleanGate`)** inside the 6-scale high-frequency BiRef decoder (`32 → 64 → 128 → 256 → 512 → 1024`). Compared to `BiRefNet-V2` (`312.90 M`), `v0.2.0` uses **3.19× fewer parameters**, **5.75× smaller INT8 weight size (`104.0 MB`)**, and **2.11× faster CUDA latency**, while improving both public benchmarks (`HRSOD-400`, `DIS5K-VD`) and real-photo openwork/multi-subject fidelity over `v0.1.0`.

> **Release Note (v0.2.0)**: Production **ONNX weights** (`model.onnx`, `model_fp16.onnx`, `model_int8_w8a32.onnx`) and **interactive online demos** are published on both **Hugging Face** ([Models](https://huggingface.co/jkin8010/visihue-mini) · [Spaces Demo](https://huggingface.co/spaces/jkin8010/visihue-mini)) and **ModelScope** ([Models](https://modelscope.cn/models/jkin8010/visihue-mini) · [Studios Demo](https://modelscope.cn/studios/jkin8010/visihue-mini)). The Rust/Burn training source repository will be opened on GitHub after a few upcoming iterations.

---

## Architecture

![Architecture](architecture.png)

1. **Dual-Path Input (`1024 × 1024 RGB`, `[0, 1]`)**:
   - **Semantic path**: In-graph `ImageNetNorm` (`LVD-1689M`) feeds `DINOv3 ViT-B/16`, emitting final patch tokens (`64 × 64`, `D = 768`) plus **4 intermediate layer taps** (`blocks 3, 6, 9, 12`).
   - **High-frequency + spatial prior path**: Raw `[0, 1]` RGB bypasses `ImageNetNorm` into a frozen analytical `HighFreqFilter` (`3-ch RGB + 3-ch RGB high-pass + 2-ch Sobel Gx/Gy = 8 ch`), feeding both direct `pixel_unshuffle` taps and the 4-stage bottom-up `SpatialPriorEncoder` (`S:16 → S/2:32 → S/4:48 → S/8:64`, zero-init residual injection).
2. **Multi-Slot Parameter-Shared Looped Decoder (`loops = 2`, `slots_per_class = 4`)**:
   - A single transformer decoder body executes 2 iterations over **8 decoupled latent queries** (4 BG + 4 FG, pooled per class via 4D softmax-weighted smooth max) with per-step `adaLN[t]` modulation and **half-head `mask_bias`** (first half focus-guided, second half globally unbiased).
3. **Clean-Gated 6-Scale High-Frequency BiRef Decoder (`S/32 → S/16 → S/8 → S/4 → S/2 → S`)**:
   - Root `AsppSqueeze + FiLM` at `S/32` (`32²`) adds `d = 6` dilation and Global Average Pooling (GAP) for full-frame context.
   - Top-down stages fuse Space-to-Depth detail through semantic-dominant `ConvSgg` (`gelu(s + d * sigmoid(s))`, removing `+1.0` always-open leakage), Dual-Branch blocks, and bidirectional `BoundaryRef` (`y * 2 * sigmoid(attn)`), emitting a native `1024 × 1024` soft alpha matte.

<details>
<summary>Supervision lineage view (per-step loop, 5-scale deep, and 4× GT-gated edge taps)</summary>

![Supervision lineage architecture](architecture-alt.png)

</details>

---

## Benchmarks & Model Comparison (`1024 × 1024`)

### 1. Standard High-Resolution Benchmarks & Efficiency vs. `v0.1.0` and BiRefNet-V2

| Model | Params | ONNX Weight Size | RTX 4080S CUDA | HRSOD-400 `S_m` ↑ | HRSOD-400 `maxF` ↑ | HRSOD-400 `fgIoU` ↑ | HRSOD-400 `MAE` ↓ | DIS5K-VD (470) `S_m` ↑ | DIS5K-VD `maxF` ↑ | DIS5K-VD `fgIoU` ↑ | DIS5K-VD `MAE` ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **visihue-mini v0.2.0 (FP32)** | **98.14 M** | 392.9 MB | **139.0 ms** (7.2 FPS) | **0.9555** | **0.9588** | **0.9305** | **0.0170** | **0.9020** | **0.9066** | **0.8311** | **0.0386** |
| **visihue-mini v0.2.0 (FP16 W16A32)** | **98.14 M** | **196.8 MB** (-50%) | **139.0 ms** (7.2 FPS) | **0.9555** | **0.9588** | **0.9305** | **0.0170** | **0.9020** | **0.9066** | **0.8311** | **0.0386** |
| **visihue-mini v0.2.0 (INT8 W8A32)** | **98.14 M** | **104.0 MB** (-74%) | **139.2 ms** (7.2 FPS) | **0.9548** | **0.9587** | **0.9293** | **0.0173** | **0.9024** | **0.9069** | **0.8318** | **0.0385** |
| visihue-mini v0.1.0 (FP32 baseline) | 97.62 M | 390.8 MB | 126.3 ms (7.9 FPS) | 0.9545 | 0.9583 | 0.9282 | 0.0173 | 0.8971 | 0.9036 | — | 0.0386 |
| BiRefNet-V2 (Swin-L reference) | 312.90 M | 598.0 MB (FP16) | 294.0 ms (3.4 FPS) | — | — | — | — | — | — | — | — |

### 2. Out-of-Domain Real-Photo Gate (41 Challenging Real Photos vs. BiRefNet-V2)

Evaluated across 41 real-world photographs outside the training distribution (dense honeycomb grilles, bicycle spokes, 1 px cat whiskers, portraits, fine hair, e-commerce products):

| Variant | File | Size | Compression | Mean `fgIoU` ↑ | Mean `MAE` ↓ | `thin` Recall (`≥ 0.50`) | Openwork `holes` (`≥ 0.50`) | Interior `core` (`≥ 0.95`) | Boundary `soft` (`≤ 0.05`) | Drift vs. FP32 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **FP32** | `model.onnx` | 392.9 MB | 1.00× | **0.9574** | **0.0148** | **0.5095**\* | **254 / 321 (79.1%)** | **0.9861** | **0.0227** | `0.00000` |
| **FP16 (W16A32)** | `model_fp16.onnx` | **196.8 MB** | **2.00× (-49.9%)** | **0.9574** | **0.0148** | **0.5083** | **255 / 321 (79.4%)** | **0.9861** | **0.0227** | **`0.000012`** |
| **INT8 (Per-Ch W8A32)** | `model_int8_w8a32.onnx` | **104.0 MB** | **3.78× (-73.5%)** | **0.9576** | **0.0148** | **0.5028** | **253 / 321 (78.8%)** | **0.9862** | **0.0228** | **`0.000428`** |
| *`v0.1.0` FP32* | *`model.onnx`* | *390.8 MB* | *1.00×* | *0.9552* | *0.0152* | *0.5281* | *243 / 321 (75.7%)* | *0.9852* | *0.0236* | *`0.00000`* |

*\*`0.5095` measured by the official CPU `scripts/real_photo_gate.py` gate (`0.5086` on CUDA).*

> **Why W16A32 and Per-Channel W8A32?** DINOv3 ViT register tokens produce large activation outliers that overflow pure FP16 Tensor Core accumulations (`> 65504 → NaN`) and degrade dynamic-activation INT8. Storing weights in **FP16 (`W16A32`)** or **per-channel symmetric INT8 (`W8A32` via `DequantizeLinear`)** while keeping activations in FP32 cuts size by **50%–74%** (and speeds up INT8 cold load to `0.14–0.16 s`) with **zero NaN** and `< 0.05%` pixel drift on both CUDA and CPU.

---

## Published Files & Parameter Breakdown

| File | Precision | Bytes | Size (MB, $10^6$) | SHA-256 (first 12) | Recommended Use |
| --- | --- | ---: | ---: | --- | --- |
| `model_fp16.onnx` | **W16A32** (FP16 weights, FP32 compute) | `196,825,025` | **196.8 MB** | `ee21ed3ff991` | **Default production choice** (50% smaller, bit-level parity) |
| `model_int8_w8a32.onnx` | **Per-Channel W8A32** (INT8 weights, FP32 compute) | `103,985,015` | **104.0 MB** | `abe492100e99` | **Edge / Space / bandwidth-constrained deployment** (-73.5%) |
| `model.onnx` | **FP32** | `392,872,308` | **392.9 MB** | `8f0d35738605` | Reference full-precision graph (`rel ≤ 5.2e-6` vs Burn) |
| `config.json` | JSON metadata | `495` | — | `7977af7da780` | Model architecture configuration |

**Parameter breakdown (`98.14 M` total)**:
- `DINOv3 ViT-B/16` backbone: **`85.70 M`**
- Parameter-shared looped cross-attention decoder (`2` loops × `1` body, `4` slots/class, `half_head_bias`): **`8.88 M`**
- 6-scale clean-gated BiRef pyramid + `SpatialPriorEncoder` + GAP/d=6 ASPP (`S/32 → S`): **`3.21 M`**
- Coarse spatial / class heads, `ImageNetNorm` buffers & learned `query_bank`: **`0.35 M`**

---

## Quickstart (ONNX Runtime)

### Graph Contract

| Tensor | Shape | Dtype | Description |
| --- | --- | --- | --- |
| **Input** (1st input) | `[1, 3, 1024, 1024]` | `float32` | RGB image resized to `1024×1024`, scaled to `[0, 1]` (**do not** apply external ImageNet mean/std; `ImageNetNorm` is inside the graph) |
| `mask` | `[1, 2, 1024, 1024]` | `float32` | Per-class segmentation logits (`argmax` over channel dim) |
| `alpha` | `[1, 1, 1024, 1024]` | `float32` | Full-resolution alpha matte logits (apply `sigmoid` for `[0, 1]` opacity) |
| `class` | `[1, 2, 2]` | `float32` | Query-to-class logits |

### Python Inference (`onnxruntime` + `huggingface_hub`)

```python
import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from PIL import Image

# 1. Download the recommended 196.8 MB W16A32 model (or "model_int8_w8a32.onnx" at 104.0 MB)
onnx_path = hf_hub_download(repo_id="jkin8010/visihue-mini", filename="model_fp16.onnx")
session = ort.InferenceSession(
    onnx_path,
    providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
)

# 2. Preprocess: resize to 1024x1024 RGB in [0, 1] (no external mean/std!)
orig = Image.open("photo.jpg").convert("RGB")
orig_w, orig_h = orig.size
x = np.ascontiguousarray(
    (np.asarray(orig.resize((1024, 1024), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0)
    .transpose(2, 0, 1)[None]
)

# 3. Run ONNX Runtime & pick alpha logits [1, 1, 1024, 1024] by shape
outputs = session.run(None, {session.get_inputs()[0].name: x})
alpha_logits = next(v for v in outputs if v.ndim == 4 and v.shape[1] == 1)
matte_1024 = 1.0 / (1.0 + np.exp(-np.clip(alpha_logits[0, 0], -40.0, 40.0)))

# 4. Resize soft matte back to original resolution & save RGBA cutout
alpha_img = Image.fromarray(np.clip(np.round(matte_1024 * 255.0), 0, 255).astype(np.uint8), "L")
alpha_img = alpha_img.resize((orig_w, orig_h), Image.Resampling.BICUBIC)

rgba = orig.copy()
rgba.putalpha(alpha_img)
rgba.save("cutout.png")
```

---

## Limitations & License

- **Fixed `1024 × 1024` inference grid**: Very wide panoramic images are squashed during inference and restored afterward; crop or pad extreme aspect ratios for best thin-strand fidelity.
- **License (`CC-BY-NC-4.0`)**: `v0.2.0` weights were trained on a public mixture of `HRSOD-TR`, `DIS5K-TR`, `AM-2K`, and `P3M` with soft distillation targets from `BiRefNet-V2-HRSOD`, carrying **non-commercial research (`CC-BY-NC-4.0`)** terms and inheriting the upstream Meta **DINOv3** license for the backbone.

## Citation & Acknowledgements

```bibtex
@misc{visihue-mini-2026,
  title  = {visihue-mini: High-Frequency 6-Scale BiRef & Looped DINOv3 Matting in Rust on Burn},
  author = {jkin8010},
  year   = {2026},
  note   = {Version 0.2.0 (ONNX Release)}
}
```

Built upon [loopxDINO](https://arxiv.org/abs/2611.29180) (looped cross-attention & `adaLN` latent reasoning), [BiRefNet-V2](https://arxiv.org/abs/2611.11272) (bilateral reference & Space-to-Depth detail gating), [Meta DINOv3](https://github.com/facebookresearch/dinov3), [Burn](https://github.com/tracel-ai/burn), and [burn_dinov3](https://github.com/kingwingfly/burn_dinov3).

## Contact

- Issues & questions: [GitHub Issues](https://github.com/jkin8010/visihue-mini/issues)
- Hugging Face / ModelScope ID: `jkin8010`
