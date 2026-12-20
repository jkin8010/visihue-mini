# visihue-mini (`v0.2.0`)

English | [简体中文](README.zh-CN.md)

**High-frequency `1024 × 1024` image matting & dichotomous segmentation in pure Rust on [Burn](https://github.com/tracel-ai/burn)**: an ImageNet-normalized **DINOv3 ViT-B/16** backbone, a **multi-slot parameter-shared looped cross-attention decoder** (`loops = 2`, half-head global mask bias, 4 decoupled slots/class), a bottom-up **`SpatialPriorEncoder`**, and a **clean-gated 6-scale high-frequency BiRef decoder** (`S/32 → S/16 → S/8 → S/4 → S/2 → S`). Ships as standalone **ONNX** (`FP32`, `FP16 W16A32`, and `Per-Channel INT8 W8A32`) for **ONNX Runtime**.

[![Hugging Face Models](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Models-FFD21E.svg)](https://huggingface.co/jkin8010/visihue-mini)
[![Hugging Face Spaces](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Spaces-FFD21E.svg)](https://huggingface.co/spaces/jkin8010/visihue-mini)
[![ModelScope Models](https://img.shields.io/badge/ModelScope-Models-624AFF.svg)](https://modelscope.cn/models/jkin8010/visihue-mini)
[![ModelScope Studios](https://img.shields.io/badge/ModelScope-Studios-624AFF.svg)](https://modelscope.cn/studios/jkin8010/visihue-mini)
[![License: Apache-2.0](https://img.shields.io/badge/code%20license-Apache--2.0-blue.svg)](LICENSE)
![Version: 0.2.0](https://img.shields.io/badge/release-v0.2.0-0F6B62.svg)
![Runtime: ONNX Runtime](https://img.shields.io/badge/inference-ONNX%20Runtime-52606D.svg)

> **Release Status (`v0.2.0`)**: Pretrained **ONNX weights** (`model.onnx`, `model_fp16.onnx`, `model_int8_w8a32.onnx`, see [docs/MODEL_CARD.md](docs/MODEL_CARD.md)) and interactive **online demos** ([examples/hf_space/](examples/hf_space/)) are published on [Hugging Face](https://huggingface.co/jkin8010/visihue-mini) ([Space Demo](https://huggingface.co/spaces/jkin8010/visihue-mini)) and [ModelScope](https://modelscope.cn/models/jkin8010/visihue-mini) ([Studio Demo](https://modelscope.cn/studios/jkin8010/visihue-mini)). This Rust/Burn training codebase will be published publicly on GitHub after a few upcoming iterations.

---

## Benchmarks, Model Size & Comparison (`v0.2.0`)

### 1. Accuracy, Parameters & Latency vs. `v0.1.0` and BiRefNet-V2 (`1024 × 1024`)

| Model | Params | ONNX Size | RTX 4080S CUDA | HRSOD-400 `S_m` ↑ | HRSOD-400 `maxF` ↑ | HRSOD-400 `fgIoU` ↑ | HRSOD-400 `MAE` ↓ | DIS5K-VD (470) `S_m` ↑ | DIS5K-VD `maxF` ↑ | DIS5K-VD `fgIoU` ↑ | DIS5K-VD `MAE` ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **visihue-mini v0.2.0 (FP32)** | **98.14 M** | 392.9 MB | **139.0 ms** | **0.9555** | **0.9588** | **0.9305** | **0.0170** | **0.9020** | **0.9066** | **0.8311** | **0.0386** |
| **visihue-mini v0.2.0 (FP16 W16A32)** | **98.14 M** | **196.8 MB** (-50%) | **139.0 ms** | **0.9555** | **0.9588** | **0.9305** | **0.0170** | **0.9020** | **0.9066** | **0.8311** | **0.0386** |
| **visihue-mini v0.2.0 (INT8 W8A32)** | **98.14 M** | **104.0 MB** (-74%) | **139.2 ms** | **0.9548** | **0.9587** | **0.9293** | **0.0173** | **0.9024** | **0.9069** | **0.8318** | **0.0385** |
| visihue-mini v0.1.0 (FP32 baseline) | 97.62 M | 390.8 MB | 126.3 ms | 0.9545 | 0.9583 | 0.9282 | 0.0173 | 0.8971 | 0.9036 | — | 0.0386 |
| BiRefNet-V2 (Swin-L reference) | 312.90 M | 598.0 MB (FP16) | 294.0 ms | — | — | — | — | — | — | — | — |

*Compared to `BiRefNet-V2`, `v0.2.0` uses **3.19× fewer parameters**, **5.75× smaller INT8 weight footprint (`104.0 MB`)**, and **2.11× faster CUDA inference** while improving `HRSOD-400` (`+0.23` fgIoU) and `DIS5K-VD` (`+0.49` S-measure, `+0.30` maxF) over `v0.1.0`.*

### 2. G6 Out-of-Domain Real-Photo Gate (41 Challenging Real Photos)

| ONNX File | Precision | Size | Compression | 41-Photo `fgIoU` ↑ | 41-Photo `MAE` ↓ | `thin` (`≥ 0.50`) | `holes` (`≥ 0.50`) | `core` (`≥ 0.95`) | `soft` (`≤ 0.05`) | Drift vs. FP32 | Gate |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `model.onnx` | FP32 | 392.9 MB | 1.00× | **0.9574** | **0.0148** | **0.5095**\* | **254/321 (79.1%)** | **0.9861** | **0.0227** | `0` | **PASS** |
| `model_fp16.onnx` | W16A32 | **196.8 MB** | **2.00× (-49.9%)** | **0.9574** | **0.0148** | **0.5083** | **255/321 (79.4%)** | **0.9861** | **0.0227** | `1.2e-5` | **PASS** |
| `model_int8_w8a32.onnx` | Per-Ch W8A32 | **104.0 MB** | **3.78× (-73.5%)** | **0.9576** | **0.0148** | **0.5028** | **253/321 (78.8%)** | **0.9862** | **0.0228** | `4.3e-4` | **PASS** |
| *`v0.1.0` FP32 (baseline)* | *FP32* | *390.8 MB* | *1.00×* | *0.9552* | *0.0152* | *0.5281* | *243/321 (75.7%)* | *0.9852* | *0.0236* | *0* | *PASS* |

*\*`0.5095` measured by the official CPU `scripts/real_photo_gate.py` gate (`0.5086` on CUDA); all three variants pass every G6 criterion while setting new project highs in 41-photo `fgIoU`, `MAE`, openwork `holes` (+3.4%), interior `core`, and lower boundary `soft`.*

### 3. What Changed in `v0.2.0`

All new architectural flags are opt-in in `MiniConfig` (defaulting to legacy `v0.1.x` behavior) and preserve the exact `[1, 3, S, S] → (mask, alpha, class)` ONNX tensor contract:

1. **`--spatial-prior` (`SpatialPriorEncoder`)**: Lightweight 4-stage bottom-up CNN (`S:16 → S/2:32 → S/4:48 → S/8:64`, ~0.33 M params) over `[RGB, HighFreq]` with zero-initialized `1×1` residual injection into `S/8..S`.
2. **`--half-head-bias` + `--loops 2`**: Applies `mask_bias` only to the first half of cross-attention heads so the second half retains a global view across iterations, eliminating multi-loop focus collapse.
3. **`--clean-gate`**: Semantic-dominant `ConvSgg` (`gelu(s + d * sigmoid(s))`, removing the `+1.0` always-open bias) and bidirectional `BoundaryRef` (`y * 2 * sigmoid(attn)`), suppressing high-contrast background edge ghosts cleanly to `0.000`.
4. **`--global-context`**: Adds `d = 6` dilation and Global Average Pooling (GAP) branches to `S/32` `AsppSqueeze` for full-frame layout awareness.
5. **`--slots-per-class 4`**: Decoupled multi-slot `LoopedDecoder` queries (4 BG + 4 FG, pooled via 4D softmax-weighted smooth max), preventing single-subject collapse on multi-subject compositions.
6. **Teacher-guarded `bg_clean_loss` + synthetic `--poster-aug` / `--copypaste-prob`**: Suppresses background graphic/text ghosts where both GT and teacher agree on background (`max(alpha_target, teacher) < 0.02`) without erasing teacher-recovered 1px whiskers or hair strands, plus CUDA `B=1`-safe single-axis reductions and exact 4D area downsampling in `src/loss.rs`.

*Tip for `1024²` Stage-2 training on CubeCL 0.11.x CUDA backends: use `--batch 1 --lr 3e-5 --warmup-steps 400` (equivalent to `--batch 2 --lr 6e-5 --warmup-steps 200`) to stay below the 65,535 `matmul_naive` grid limit.*

**Parameter breakdown (`98.14 M` total)**: `DINOv3 ViT-B/16` backbone `85.70 M` · shared looped cross-attention decoder `8.88 M` (`2` loops reusing `1` body, `4` slots/class) · 6-scale high-frequency BiRef pyramid + `SpatialPriorEncoder` + GAP ASPP `3.21 M` · spatial/class heads + `ImageNetNorm` + `query_bank` `0.35 M`.

---

## Architecture

![architecture](docs/architecture.png)

A `[0, 1]` RGB input splits into two paths: in-graph `ImageNetNorm` (`LVD-1689M`) feeds a **DINOv3 ViT-B/16** backbone (blocks `1–4` frozen, `5–12` fine-tuned in Stage 1/2 with differential LR `--backbone-lr-scale 0.05`) emitting final patch tokens plus **4 intermediate layer taps** (`blocks 3/6/9/12` on ViT-S/B, `6/12/18/24` on ViT-L), while raw `[0, 1]` RGB bypasses `ImageNetNorm` through a frozen analytical `HighFreqFilter` (`RGB + RGB high-pass + Sobel Gx/Gy`, 8 ch) and the 4-stage bottom-up `SpatialPriorEncoder` (`S → S/8`, zero-init residual injection).

**One parameter-shared looped decoder** reads the patch tokens twice (`loops = 2`, over `4 slots/class` = `8` decoupled learned queries, carrying `adaLN[t]` step conditioning and **half-head** mask-guided attention prior `half-head bias[t-1]`, keeping 50% of heads globally unbiased), feeding `fg_query (FiLM)` into a cohesive **6-scale BiRef decoder** (`S/32 → S/16 → S/8 → S/4 → S/2 → S` via `ASPP + GAP + FiLM` with `d = 1, 2, 4, 6`, lossless Space-to-Depth `pixel_unshuffle` + `SpatialPrior`, multi-dilation `d = 1, 2, 4` at `S/4` & `S/2`, `d = 2` at `S`, and `CleanGate`: semantic-dominant `ConvSgg` + bidirectional `BoundaryRef 2σ`). Three tensors exit the exported graph at `≥` input resolution:
- `mask logits` (`[1, C, S, S]`, pooled from `S/4 mask_feat` via slot softmax-max and upsampled to `S`),
- `alpha matte` (`[1, 1, S, S]`, decoded natively at full `S × S`),
- `class logits` (`[1, C, C]`).

A second diagram showing the per-step loop ticks (`0..1`), 5-scale area-averaged deep supervision (`S/32..S`), `bg_clean`, `BiRefNet-V2` teacher distillation, and 4× GT-gated edge supervision (`S/16..S/2`) explicitly is in [docs/architecture-alt.png](docs/architecture-alt.png).

---

## Online Demos & ONNX Hub (`examples/hf_space/`)

| Platform | ONNX Weights Repository | Interactive Online Demo |
| --- | --- | --- |
| **Hugging Face** | [huggingface.co/jkin8010/visihue-mini](https://huggingface.co/jkin8010/visihue-mini) | [huggingface.co/spaces/jkin8010/visihue-mini](https://huggingface.co/spaces/jkin8010/visihue-mini) |
| **ModelScope** | [modelscope.cn/models/jkin8010/visihue-mini](https://modelscope.cn/models/jkin8010/visihue-mini) | [modelscope.cn/studios/jkin8010/visihue-mini](https://modelscope.cn/studios/jkin8010/visihue-mini) |

A ready-to-deploy **Gradio** interactive demo (compatible with both Hugging Face Spaces and ModelScope Studios) and standalone Python ONNX Runtime inference module lives in [examples/hf_space/](examples/hf_space/):

```bash
pip install -r examples/hf_space/requirements.txt

# Run against Hugging Face Hub weights (auto-downloads model_fp16.onnx / model_int8_w8a32.onnx)
VISIHUE_REPO_ID=jkin8010/visihue-mini python examples/hf_space/app.py

# Or run against local exported ONNX weights
VISIHUE_MODEL_DIR=runs/release python examples/hf_space/app.py
```

Model Cards: [docs/MODEL_CARD.md](docs/MODEL_CARD.md) (English) · [docs/MODEL_CARD.zh-CN.md](docs/MODEL_CARD.zh-CN.md) (简体中文).

---

## Build & Quickstart (Rust / Burn)

### Requirements

- Rust stable, edition 2024
- Python 3 with `scripts/requirements.txt` for demo data, ONNX verification, and variant compression

```bash
cargo build --release
cargo build --release --features onnx     # ONNX export
```

Cargo features: `onnx` (ONNX graph capture), `pytorch` (load Meta DINOv3 `.pth` weights), `metal`, `cuda`.

### End-to-End Smoke Run

```bash
python3 scripts/make_demo_data.py data/demo        # synthetic image/mask pairs

cargo run --release -- bank  --data data/demo --out runs/demo/bank.bin --size 96 --num-classes 4
cargo run --release -- train --data data/demo --out runs/demo --size 96 --num-classes 4 \
                             --epochs 2 --batch 1 --loops 4 --bank runs/demo/bank.bin
cargo run --release -- eval  --ckpt runs/demo --data data/demo
cargo run --release -- infer --ckpt runs/demo --image data/demo/images/000.png --out runs/demo/000-alpha.png
```

### Three-Stage `v0.2.0` Training Recipe (`512² → 1024² → Fine-Structure Polish`)

Download pretrained Meta DINOv3 `.pth` weights from `facebookresearch/dinov3` (`--backbone`: `vit-s` default, `vit-b`, `vit-l`):

```bash
# Stage 1: 512x512 co-training (6 epochs)
cargo run --release --features pytorch,cuda -- train \
    --data data/mix_v3 --backbone vit-b --weights models/dinov3_vitb16_pretrain_lvd1689m.pth \
    --size 512 --mask-grid 64 --num-classes 2 --binary-mask --loops 2 \
    --spatial-prior --half-head-bias --clean-gate --global-context --slots-per-class 4 \
    --epochs 6 --batch 4 --lr 2e-4 --unfreeze-blocks 8 --backbone-lr-scale 0.05 \
    --edge-weight 0.5 --bg-clean-weight 1.0 --augment --poster-aug --copypaste-prob 0.25 \
    --aux-sources p3m --source-cap 1800 --out runs/v020-s1-512

# Stage 2: 1024x1024 high-frequency distilled training (select epoch-4)
cargo run --release --features cuda -- train \
    --data data/mix_v3 --init runs/v020-s1-512 --backbone vit-b \
    --size 1024 --mask-grid 64 --num-classes 2 --binary-mask --loops 2 \
    --spatial-prior --half-head-bias --clean-gate --global-context --slots-per-class 4 \
    --mask-targets targets/birefnet-1024 --alpha-targets targets/birefnet-1024 \
    --distill-weight 0.5 --band-weight 1.0 --teacher-reliability 1 \
    --epochs 6 --batch 1 --lr 3e-5 --warmup-steps 400 --unfreeze-blocks 8 --backbone-lr-scale 0.05 \
    --boundary-gain 3 --alpha-ssim-weight 1 --edge-weight 0.5 --bg-clean-weight 1.5 \
    --augment --poster-aug --copypaste-prob 0.25 --aux-sources p3m --source-cap 1600 --out runs/v020-s2-1024

# Stage 3: 1024x1024 band-weighted fine-structure polish (1 epoch from Stage-2 epoch-4)
cargo run --release --features cuda -- train \
    --data data/mix_v3 --init runs/v020-s2-1024-ep4 --backbone vit-b \
    --size 1024 --mask-grid 64 --num-classes 2 --binary-mask --loops 2 \
    --spatial-prior --half-head-bias --clean-gate --global-context --slots-per-class 4 \
    --mask-targets targets/birefnet-1024 --alpha-targets targets/birefnet-1024 \
    --distill-weight 1.0 --band-weight 4.0 --teacher-reliability 1 \
    --epochs 1 --batch 1 --lr 1.5e-5 --warmup-steps 200 --unfreeze-blocks 4 --backbone-lr-scale 0.05 \
    --boundary-gain 3 --alpha-ssim-weight 1 --edge-weight 0.5 --bg-clean-weight 1.0 \
    --augment --poster-aug --copypaste-prob 0.25 --aux-sources p3m --source-cap 1600 --out runs/v020-release
```

### Data Layout

```text
root/images/*.png     RGB input (.png/.jpg/.jpeg/.webp/.bmp)
root/masks/*.png      class ids, 255 = ignore (or 0/255 foreground under --binary-mask)
root/alphas/*.png     optional grayscale soft matte target
```

Images and masks pair by file stem. `--limit N` caps the number of pairs. **One run per directory**: `train` refuses to overwrite an `--out` containing existing `.bpk` weights unless `--init` points to that directory for warm-start continuation.

---

## CLI Reference

| Subcommand | Flags |
| --- | --- |
| `bank` | `--data --out --backbone --size --num-classes --weights --limit` |
| `train` | `--data --out --epochs --batch --lr --backbone --size --num-classes --mask-grid --loops --val-frac --val-every --bank --weights --init --limit --binary-mask --mask-targets --alpha-targets --distill-weight --band-weight --teacher-reliability --alpha-iou-weight --alpha-ssim-weight --ssim-radius --loss-guard --no-backbone-norm --backbone-lr-scale --edge-weight --bg-clean-weight --augment --poster-aug --copypaste-prob --spatial-prior --half-head-bias --clean-gate --global-context --slots-per-class --unfreeze-blocks --warmup-steps --lr-min-factor --boundary-band --boundary-gain --source-cap --aux-sources --tui` |
| `eval` | `--ckpt --data --val-frac --bank --binary-mask --alpha-targets` |
| `export` | `--ckpt --out --backbone --size --num-classes --loops --spatial-prior --half-head-bias --clean-gate --global-context --slots-per-class --check` |
| `infer` | `--ckpt --image --out --loops --adaptive --bank` |
| `convert` | `--weights --out --backbone --size --num-classes` (`--features pytorch`) |

Defaults: `--size 512` (`size % 32 == 0`), `--num-classes 21`, `--loops 4`, `--epochs 4`, `--batch 1`, `--lr 1e-4`, `--val-frac 0.1`, `--val-every 1` (`0` skips in-loop validation to save peak VRAM), `--loss-guard 50`, `--alpha-iou-weight 1`, `--alpha-ssim-weight 0.3`, `--ssim-radius 3`, `--boundary-band 3`, `--boundary-gain 2.0`, `--backbone-lr-scale 0.05`, `--edge-weight 0.5` (in-graph ImageNet normalisation is on by default; `--no-backbone-norm` disables it). Optional cached `.f32` teacher distillation is controlled via `--mask-targets`, `--alpha-targets`, `--distill-weight`, `--band-weight`, and `--teacher-reliability`.

---

## ONNX Export, Compression & Graph Contract

```bash
# 1. Export FP32 ONNX graph + Burn parity check
cargo run --release --features onnx -- export --ckpt runs/v010-1024 --out runs/v010-1024/model.onnx --check

# 2. Verify ONNX Runtime parity & zero dead initializers
python3 -m venv .venv && ./.venv/bin/pip install -r scripts/requirements.txt
./.venv/bin/python scripts/check_onnx.py runs/v010-1024/model.onnx
./.venv/bin/python scripts/infer_onnx.py runs/v010-1024/model.onnx data/demo/images/000.png

# 3. Derive W16A32 (model_fp16.onnx) and Per-Channel W8A32 (model_int8_w8a32.onnx)
./.venv/bin/python scripts/export_variants.py --src runs/v010-1024/model.onnx --out runs/v010-1024/variants
```

*(Pass `--include-dynamic-int8` to `scripts/export_variants.py` only when targeting pure-CPU throughput over outlier accuracy.)*

### Graph Interface

One fixed loop count per export (`adaptive halting` and `prototype bank` stay on the host outside the exported graph):

| Tensor | Shape | Dtype | Content |
| --- | --- | --- | --- |
| `input` (1st graph input) | `[1, 3, S, S]` | `float32` | RGB, triangle/bilinear-resized, scaled to `[0, 1]`, no external mean/std |
| `mask` (1st output) | `[1, C, h, w]` | `float32` | Per-class logits (`h = w = S`), `argmax` over `C` for the label map |
| `alpha` (2nd output) | `[1, 1, h, w]` | `float32` | Full-res alpha logits (`h = w = S`), `sigmoid` for `[0, 1]` matte |
| `class` (3rd output) | `[1, C, C]` | `float32` | Query-to-class logits |

Outputs keep captured Burn tensor IDs (`tensor_*`); read them by position or by shape as in `scripts/infer_onnx.py` and `examples/hf_space/app.py`. `vendor/burn-onnx` (`[patch.crates-io]`) provides the ViT lowerings (`Transpose`, `Softmax`, `Erf` GELU, `LayerNormalization`, `Clip`, `ReduceMean`, `Cast`, `Expand`, and unfused `MatMul/Softmax/MatMul` attention).

---

## Configuration (`config.json`)

Written by `train` / `convert` and consumed by `eval`, `infer`, and `export --ckpt`:

| Field | Default | Meaning |
| --- | --- | --- |
| `backbone` | `vit-s` | `vit-s` / `vit-b` / `vit-l` |
| `img_size` | `512` | Square input side (`img_size % 32 == 0`) |
| `num_classes` | `21` | Mask classes (`2` for foreground matting) |
| `d_model` | backbone embedding dim | Decoder width (`768` on `vit-b`) |
| `ffn_dim` | `4 × d_model` | Decoder FFN width (`3072` on `vit-b`) |
| `max_loops` | `4` | `adaLN` step table capacity |
| `loops` | `4` | Default loop count & training cascade depth |
| `mask_grid` | `64` | Coarse per-step mask grid side before upsampling |
| `feat_dim` | `128` | Spatial projection tower width |
| `bias_tau` | `0.5` | Mask-guided attention bias temperature |
| `bias_floor` | `-8.0` | Mask-guided attention bias clamp floor |
| `memory_top_k` | `8` | Prototypes retrieved per image when a bank is supplied |
| `adaptive` | `AdaptiveConfig::default()` | Host-side early-halting thresholds |
| `unfreeze_blocks` | `0` | Trailing backbone blocks kept trainable (`8` in Stage 1/2, `4` in polish for `v0.2.0`) |
| `spatial_prior` | `false` | Attach bottom-up CNN `SpatialPriorEncoder` (`S→S/8`) with zero-init residual injection |
| `half_head_bias` | `false` | Apply `mask_bias` only to the first half of cross-attention heads (keeps half global) |
| `clean_gate` | `false` | Semantic-dominant `ConvSgg` gating (no `+1.0` open bias) and bidirectional `BoundaryRef` (`2 * sigmoid`) |
| `global_context` | `false` | Add `d=6` and Global Average Pooling context branches to `S/32` `AsppSqueeze` |
| `slots_per_class` | `0` | Decoupled latent query slots per class in `LoopedDecoder` (`0`/`1` = legacy single query) |
| `backbone_norm` | `true` | In-graph LVD-1689M mean/std normalisation before DINOv3 |

---

## Project Layout & Tests

```text
src/config.rs         BackboneSize, MiniConfig & geometry validation
src/model.rs          VisiHueMini: ImageNetNorm + DINOv3 + looped decoder + 6-scale pyramid
src/decoder.rs        Parameter-shared looped decoder: static KV cache, adaLN, cross-attention
src/head.rs           Coarse spatial projection, mask/class heads, mask-guided attention bias
src/pyramid.rs        6-scale BiRef decoder: HighFreqFilter, S2D, dilated detail, ConvSgg, BoundaryRef
src/loss.rs           Cascade CE+Dice, fine-structure alpha BCE+L1+IoU+SSIM, 5-scale & GT-gated edge losses
src/data.rs           Dataset pairing, stratified split, source capping, synchronized augmentation
src/memory.rs         External prototype bank (cosine top-k gather)
src/adaptive.rs       Three-signal batch-level adaptive halting
src/bank.rs           Prototype bank builder
src/train.rs          AdamW (grad norm clipping + differential backbone LR), checkpoints, metrics
src/onnx_export.rs    Burn graph capture to ONNX + reference parity dump
src/main.rs           CLI entrypoint
scripts/              ONNX parity audit, W16A32/W8A32 compression, SOD metrics, G6 real-photo gate
examples/hf_space/    Hugging Face Space (Gradio) & standalone Python ONNX Runtime demo
tests/smoke.rs        End-to-end forward/backward, halting, bank I/O, and config tests
```

Run tests and acceptance gates:

```bash
cargo test
cargo test --features onnx
scripts/acceptance.sh --level smoke
```

See [CONTRIBUTING.md](CONTRIBUTING.md), [docs/BRANCHING.md](docs/BRANCHING.md), [ACCEPTANCE.md](ACCEPTANCE.md), and [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).

## Citation & Acknowledgements

- **loopxDINO**: Xiangjing An, Zhibin Jiao, Aiting Chen. *loopxDINO: Dense Visual Prediction via Iterative Latent Reasoning*. [arXiv:2611.29180](https://arxiv.org/abs/2611.29180), 2026.
- **BiRefNet-V2**: [ZhengPeng7/BiRefNet-V2](https://github.com/ZhengPeng7/BiRefNet-V2) ([arXiv:2611.11272](https://arxiv.org/abs/2611.11272)).
- **Runtime & Backbone**: [Burn](https://github.com/tracel-ai/burn), [burn_dinov3](https://github.com/kingwingfly/burn_dinov3), [burn-onnx](https://github.com/tracel-ai/burn-onnx), and [facebookresearch/dinov3](https://github.com/facebookresearch/dinov3).

## Contact

- Issues & questions: [GitHub Issues](https://github.com/jkin8010/visihue-mini/issues)
- Hugging Face / ModelScope ID: `jkin8010`

## License

Code is licensed under the Apache License 2.0, see [LICENSE](LICENSE). Pretrained `v0.2.0` ONNX weights on Hugging Face follow `CC-BY-NC-4.0` (inherited from research training datasets, public teacher distillation targets, and upstream DINOv3 weights; see [docs/MODEL_CARD.md](docs/MODEL_CARD.md)).
