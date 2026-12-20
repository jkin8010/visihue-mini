---
title: visihue-mini v0.2.0
emoji: ✂️
colorFrom: blue
colorTo: gray
sdk: gradio
sdk_version: 6.29.1
app_file: app.py
pinned: false
license: other
short_description: 1024x1024 High-Frequency Matting via ONNX Runtime
---

# visihue-mini v0.2.0 — Online Demo (Hugging Face Spaces & ModelScope Studios)

[![Hugging Face Models](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Models-FFD21E.svg)](https://huggingface.co/jkin8010/visihue-mini)
[![Hugging Face Spaces](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Spaces-FFD21E.svg)](https://huggingface.co/spaces/jkin8010/visihue-mini)
[![ModelScope Models](https://img.shields.io/badge/ModelScope-Models-624AFF.svg)](https://modelscope.cn/models/jkin8010/visihue-mini)
[![ModelScope Studios](https://img.shields.io/badge/ModelScope-Studios-624AFF.svg)](https://modelscope.cn/studios/jkin8010/visihue-mini)

Interactive Gradio demo for **visihue-mini v0.2.0** (`1024 × 1024` multi-slot looped DINOv3 + `SpatialPriorEncoder` + 6-scale clean-gated BiRef matting) running purely on **ONNX Runtime** (`model_fp16.onnx` / `model_int8_w8a32.onnx` / `model.onnx`).

## Run locally

```bash
pip install -r requirements.txt

# Option A: auto-download ONNX weights from Hugging Face Hub
VISIHUE_REPO_ID=jkin8010/visihue-mini python app.py

# Option B: point at a local folder containing model_fp16.onnx / model_int8_w8a32.onnx / model.onnx
VISIHUE_MODEL_DIR=/path/to/onnx_dir python app.py
```

`gradio` is pinned to `6.29.1`, matching the README `sdk_version` and the ModelScope Studio image.
The previous `gradio==5.12.0` pin combined with a current pydantic produces an API schema containing
`additionalProperties: true`, which the `gradio-client 1.5.4` bundled with 5.12.0 cannot parse:
`GET /gradio_api/info` returns **500** and the UI shows `Could not get API info`. Gradio 6 handles
that schema. `requests` stays explicit because ModelScope's SDK and some Gradio CLI paths import it
directly, and `huggingface_hub` is capped below `3` so a future major release cannot silently
remove `hf_hub_download(repo_id, filename, token)`.

## ModelScope Studios

ModelScope's datacenter cannot reach `huggingface.co`, and the Studio image ignores `sdk_version`
in `README.md` (it ships its own Gradio, currently `6.29.1`). Do not pin Gradio below 6 in
`requirements.txt`: the Studio installs that file over its image, and the old 5.12.0 line breaks
`/gradio_api/info` (see above). `app.py` also installs a tiny compatibility shim for the old
`gradio_client` schema builder, so a cached image with an older client still starts instead of
returning 500.
Inside a Studio (`MODELSCOPE_ENVIRONMENT` / `MODELSCOPE_CLOUD_ENVIRONMENT` set) the app therefore
tries **only** the ModelScope hub, and every Hugging Face attempt elsewhere is preceded by a bounded
reachability probe (`VISIHUE_HF_TIMEOUT`, default `8 s`) so an unreachable hub costs seconds, not the
SDK's full retry backoff. The weight transfer itself is never cut short. Override with
`VISIHUE_HUB=huggingface` to force the HF order.

The weights live at `https://modelscope.cn/models/jkin8010/visihue-mini`. If that repository is
**private**, add a ModelScope SDK token to the Studio's **Secrets** as `MODELSCOPE_SDK_TOKEN`
(ModelScope -> 用户中心 -> 访问令牌); the token is forwarded to `model_file_download` and is
required for a private repository — a public repository needs none. Without it the Studio reports
`ModelScope refused ... (private repository?)` instead of a bare 500.

`VISIHUE_REPO_ID` defaults to `jkin8010/visihue-mini`. Surrounding whitespace/newlines in it (and in
`VISIHUE_MODEL_DIR`, `VISIHUE_HUB`, and the token variables) are ignored, so a pasted trailing space
in the Studio's Variables no longer turns the weight download into a 404.

## High-resolution pipeline

Photos larger than `1024×1024` keep their **full original resolution** (up to `4096 px` on the longest
side) for the final cutout. Only the ONNX inference runs on an anti-aliased `1024×1024` downsample;
the float32 soft matte is then upsampled back to the original size and, when **High-Res Color-Guided
Edge Refinement** is on, snapped to the full-resolution original with a fast guided filter. The matte
stays `float32` until the PNGs are written, so 4K soft gradients do not band in the preview.

## Deploy to Hugging Face Spaces

1. Create a new **Gradio** Space on Hugging Face.
2. Copy `app.py`, `requirements.txt`, and this `README.md` to the root of the Space repository.
3. Set `VISIHUE_REPO_ID` in Space Variables if your model repo differs from `jkin8010/visihue-mini` (or place `model_fp16.onnx` / `model_int8_w8a32.onnx` directly in the Space directory and set `VISIHUE_MODEL_DIR=.`).

If the Space hardware is **ZeroGPU** (`zero-a10g`, the HF Spaces default for many new
Spaces), the runtime refuses to start unless at least one Gradio event handler is decorated
with `@spaces.GPU` (`No @spaces.GPU function detected during startup`). `app.py` applies that
decorator to `run_demo` whenever the `spaces` package is available, and falls back to a
no-op on ModelScope, CPU Spaces and local runs. The demo runs on ONNX Runtime, so a **CPU**
Space is also a valid choice and avoids consuming ZeroGPU quota; to actually use the GPU,
install `onnxruntime-gpu` instead of `onnxruntime` and keep the ZeroGPU hardware.
