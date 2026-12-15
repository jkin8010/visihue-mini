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

# visihue-mini v0.1.0 — High-Frequency 1024×1024 Image Matting (ONNX)

English | [简体中文](MODEL_CARD.zh-CN.md)

[![Hugging Face Models](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Models-FFD21E.svg)](https://huggingface.co/jkin8010/visihue-mini)
[![Hugging Face Spaces](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Spaces-FFD21E.svg)](https://huggingface.co/spaces/jkin8010/visihue-mini)
[![ModelScope Models](https://img.shields.io/badge/ModelScope-Models-624AFF.svg)](https://modelscope.cn/models/jkin8010/visihue-mini)
[![ModelScope Studios](https://img.shields.io/badge/ModelScope-Studios-624AFF.svg)](https://modelscope.cn/studios/jkin8010/visihue-mini)
[![GitHub Repository](https://img.shields.io/badge/GitHub-visihue--mini-181717?logo=github)](https://github.com/jkin8010/visihue-mini)
![Version: 0.1.0](https://img.shields.io/badge/release-v0.1.0-0F6B62.svg)

**visihue-mini v0.1.0** is a compact **97.62 M** parameter high-resolution (`1024 × 1024`) image matting and dichotomous segmentation model trained in pure Rust on [Burn](https://github.com/tracel-ai/burn) and shipped as self-contained **ONNX** graphs (`FP32`, `FP16 W16A32`, and `Per-Channel INT8 W8A32`) for zero-dependency deployment on **ONNX Runtime** (CUDA & CPU).

It pairs an **ImageNet-normalized DINOv3 ViT-B/16** backbone and a **parameter-shared 4-loop cross-attention decoder** (`loopxDINO`) with a **6-scale high-frequency BiRef decoder** (`32 → 64 → 128 → 256 → 512 → 1024`), recovering 1-pixel cat whiskers, fine hair strands, bicycle spokes, and dense automotive honeycomb grilles at **3.2× fewer parameters**, **up to 5.9× smaller weight size (`101.3 MB` INT8)**, and **2.3× faster GPU latency** than `BiRefNet-V2` (312.9 M).

> **Release Note (v0.1.0)**: Production **ONNX weights** (`model.onnx`, `model_fp16.onnx`, `model_int8_w8a32.onnx`) and **interactive online demos** are available on both **Hugging Face** ([Models](https://huggingface.co/jkin8010/visihue-mini) · [Spaces Demo](https://huggingface.co/spaces/jkin8010/visihue-mini)) and **ModelScope** ([Models](https://modelscope.cn/models/jkin8010/visihue-mini) · [Studios Demo](https://modelscope.cn/studios/jkin8010/visihue-mini)). The Rust/Burn training source repository will be opened on GitHub after a few upcoming iterations.

---

## Architecture

![Architecture](architecture.png)

1. **Dual-Path Input (`1024 × 1024 RGB`, `[0, 1]`)**:
   - **Semantic path**: In-graph `ImageNetNorm` (`LVD-1689M`) feeds `DINOv3 ViT-B/16` (blocks `1–8` frozen, blocks `9–12` fine-tuned), emitting final patch tokens (`64 × 64`, `D = 768`) plus **4 intermediate layer taps** (`blocks 3, 6, 9, 12`).
   - **High-frequency detail path**: Raw `[0, 1]` RGB bypasses `ImageNetNorm` into a frozen analytical `HighFreqFilter` (`3-ch RGB + 3-ch RGB high-pass + 2-ch Sobel Gx/Gy = 8 ch`), preserving 1 px strands and openwork edges from step 0.
2. **Parameter-Shared Looped Decoder (`loops = 4`)**:
   - A single transformer decoder body (`self-attention → cross-attention Q,K/V → FFN`) executes 4 iterations with per-step `adaLN[t]` modulation, contraction-damped residuals (`clamped [0, 1]`), and a mask-guided attention prior `bias[t-1]` derived from the previous step's coarse mask. Depth does not multiply parameters.
3. **6-Scale High-Frequency BiRef Decoder (`S/32 → S/16 → S/8 → S/4 → S/2 → S`)**:
   - Root `ASPP + FiLM` at `S/32` (`32²`) conditions multi-dilation semantics on the looped foreground query `fg_query`.
   - Top-down stages inject lossless Space-to-Depth (`pixel_unshuffle`) detail through Semantically Guided Gates (`ConvSgg`), Dual-Branch blocks, and learned full-channel `BoundaryRef` residual attention, with **multi-dilation (`d = 1, 2, 4`) high-frequency branches** at `S/4` (`256²`) and `S/2` (`512²`) plus `d = 2` fusion at full resolution `S` (`1024²`) to emit a native `1024 × 1024` soft alpha matte.

<details>
<summary>Supervision lineage view (per-step loop, 5-scale deep, and 4× GT-gated edge taps)</summary>

![Supervision lineage architecture](architecture-alt.png)

</details>

---

## Benchmarks & Model Comparison (`1024 × 1024`)

### 1. Standard High-Resolution Benchmarks & Efficiency vs. BiRefNet-V2

| Model | Params | ONNX Weight Size | RTX 4080S CUDA | HRSOD-400 `S_m` ↑ | HRSOD-400 `maxF` ↑ | HRSOD-400 `fgIoU` ↑ | HRSOD-400 `MAE` ↓ | DIS5K-VD (470) `S_m` ↑ | DIS5K-VD `maxF` ↑ | DIS5K-VD `MAE` ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **visihue-mini v0.1.0 (FP32)** | **97.62 M** | 390.8 MB | **126.3 ms** (7.9 FPS) | **0.9545** *(0.9552\*)* | **0.9583** | **0.9282** *(0.9291\*)* | **0.0173** *(0.0167\*)* | **0.8971** *(0.8985\*)* | **0.9036** *(0.9042\*)* | **0.0386** *(0.0377\*)* |
| **visihue-mini v0.1.0 (FP16 W16A32)** | **97.62 M** | **195.8 MB** (-50%) | **126.3 ms** (7.9 FPS) | **0.9545** | **0.9583** | **0.9282** | **0.0173** | **0.8971** | **0.9036** | **0.0386** |
| **visihue-mini v0.1.0 (INT8 W8A32)** | **97.62 M** | **101.3 MB** (-74%) | **127.1 ms** (7.9 FPS) | **0.9544** | **0.9582** | **0.9280** | **0.0174** | **0.8969** | **0.9034** | **0.0387** |
| BiRefNet-V2 (Swin-L reference) | 312.90 M | 598.0 MB (FP16) | 294.0 ms (3.4 FPS) | — | — | — | — | — | — | — |

*\*Parenthetical values mark the `epoch-5` checkpoint peak on held-out `HRSOD-400` and `DIS5K-VD`; shipped `v0.1.0` weights use the final 8-epoch checkpoint for maximum real-photo thin-strand and fur recall.*

### 2. Out-of-Domain Real-Photo Gate (41 Challenging Real Photos vs. BiRefNet-V2)

Evaluated across 41 real-world photographs outside the training distribution (dense honeycomb grilles, bicycle spokes, 1 px cat whiskers, portraits, fine hair, e-commerce products):

| Variant | File | Size | Compression | Mean `fgIoU` ↑ | Mean `MAE` ↓ | `thin` Recall (`≥ 0.50`) | Openwork `holes` (`≥ 0.50`) | Interior `core` (`≥ 0.95`) | Boundary `soft` (`≤ 0.05`) | Drift vs. FP32 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **FP32** | `model.onnx` | 390.8 MB | 1.00× | **0.9552** | **0.0152** | **0.5281** | **243 / 321 (75.7%)** | **0.9852** | **0.0236** | `0.00000` |
| **FP16 (W16A32)** | `model_fp16.onnx` | **195.8 MB** | **2.00× (-49.9%)** | **0.9552** | **0.0152** | **0.5283** | **242 / 321 (75.4%)** | **0.9852** | **0.0236** | **`0.000013`** |
| **INT8 (Per-Ch W8A32)** | `model_int8_w8a32.onnx` | **101.3 MB** | **3.86× (-74.1%)** | **0.9551** | **0.0153** | **0.5264** | **246 / 321 (76.6%)** | **0.9852** | **0.0234** | **`0.000528`** |

> **Why W16A32 and Per-Channel W8A32?** DINOv3 ViT register tokens produce large activation outliers that overflow pure FP16 Tensor Core accumulations (`> 65504 → NaN`) and degrade dynamic-activation INT8. Storing weights in **FP16 (`W16A32`)** or **per-channel symmetric INT8 (`W8A32` via `DequantizeLinear`)** while keeping activations in FP32 cuts size by **50%–74%** with **zero NaN** and `< 0.06%` pixel drift on both CUDA and CPU.

---

## Published Files & Parameter Breakdown

| File | Precision | Bytes | Size (MB, $10^6$) | SHA-256 (first 12) | Recommended Use |
| --- | --- | ---: | ---: | --- | --- |
| `model_fp16.onnx` | **W16A32** (FP16 weights, FP32 compute) | `195,752,190` | **195.8 MB** | `2c09fd2ded6e` | **Default production choice** (50% smaller, bit-level parity) |
| `model_int8_w8a32.onnx` | **Per-Channel W8A32** (INT8 weights, FP32 compute) | `101,288,648` | **101.3 MB** | `e8c696de6157` | **Edge / Space / bandwidth-constrained deployment** (-74.1%) |
| `model.onnx` | **FP32** | `390,750,951` | **390.8 MB** | `6057ad862bb2` | Reference full-precision graph |
| `config.json` | JSON metadata | `372` | — | — | Model architecture configuration |

**Parameter breakdown (`97.62 M` total)**:
- `DINOv3 ViT-B/16` backbone: **`85.70 M`** (blocks `1–8` frozen, blocks `9–12` fine-tuned)
- Parameter-shared looped cross-attention decoder (`4` loops × `1` body): **`8.88 M`**
- 6-scale high-frequency BiRef pyramid (`S/32 → S`): **`2.69 M`**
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

# 1. Download the recommended 195.8 MB W16A32 model (or "model_int8_w8a32.onnx" at 101.3 MB)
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
- **License (`CC-BY-NC-4.0`)**: `v0.1.0` weights were trained on a mixture of `HRSOD-TR`, `DIS5K-TR`, `AM-2K`, and `P3M`, which carry **non-commercial research (`CC-BY-NC-4.0`)** terms, and inherit the upstream Meta **DINOv3** license for the backbone.

## Citation & Acknowledgements

```bibtex
@misc{visihue-mini-2026,
  title  = {visihue-mini: High-Frequency 6-Scale BiRef & Looped DINOv3 Matting in Rust on Burn},
  author = {jkin8010},
  year   = {2026},
  note   = {Version 0.1.0 (ONNX Release)}
}
```

Built upon [loopxDINO](https://arxiv.org/abs/2611.29180) (looped cross-attention & `adaLN` latent reasoning), [BiRefNet-V2](https://arxiv.org/abs/2611.11272) (bilateral reference & Space-to-Depth detail gating), [Meta DINOv3](https://github.com/facebookresearch/dinov3), [Burn](https://github.com/tracel-ai/burn), and [burn_dinov3](https://github.com/kingwingfly/burn_dinov3).

## Contact

- Issues & questions: [GitHub Issues](https://github.com/jkin8010/visihue-mini/issues)
- Hugging Face / ModelScope ID: `jkin8010`
