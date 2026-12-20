---
license: other
license_name: cc-by-nc-4.0
license_link: https://creativecommons.org/licenses/by-nc/4.0/
language:
  - zh
  - en
library_name: onnxruntime
pipeline_tag: image-segmentation
tasks:
  - image-matting
  - image-segmentation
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

# visihue-mini v0.2.0 — 高频 1024×1024 图像抠图与前景分割模型（ONNX）

[English](MODEL_CARD.md) | 简体中文

[![Hugging Face Models](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Models-FFD21E.svg)](https://huggingface.co/jkin8010/visihue-mini)
[![Hugging Face Spaces](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Spaces-FFD21E.svg)](https://huggingface.co/spaces/jkin8010/visihue-mini)
[![ModelScope Models](https://img.shields.io/badge/ModelScope-%E6%A8%A1%E5%9E%8B%E5%BA%93-624AFF.svg)](https://modelscope.cn/models/jkin8010/visihue-mini)
[![ModelScope Studios](https://img.shields.io/badge/ModelScope-%E5%88%9B%E7%A9%BA%E9%97%B4-624AFF.svg)](https://modelscope.cn/studios/jkin8010/visihue-mini)
[![开源项目](https://img.shields.io/badge/%E5%BC%80%E6%BA%90%E9%A1%B9%E7%9B%AE-visihue--mini-181717?logo=github)](https://github.com/jkin8010/visihue-mini)
![Version: 0.2.0](https://img.shields.io/badge/release-v0.2.0-0F6B62.svg)

**visihue-mini v0.2.0** 是一个参数量仅 **98.14 M** 的高分辨率（`1024 × 1024`）图像抠图（Image Matting）与高精度二分前景分割模型，基于纯 Rust 深度学习框架 [Burn](https://github.com/tracel-ai/burn) 训练，并以独立自包含的 **ONNX** 计算图（提供 `FP32`、`FP16 W16A32` 与 `逐通道 INT8 W8A32` 三档精度）发布，可通过 **ONNX Runtime** 在 CUDA 与 CPU 上零训练框架依赖直接部署。

在 `v0.1.0` 基础上，`v0.2.0` 引入自底向上 **`SpatialPriorEncoder`**、**半头全局视野 `half_head_bias`**（`loops = 2`）、**每类 4 槽解耦查询（`slots_per_class = 4`）**、**`S/32` GAP + `d = 6` 全局上下文**与**语义主导干净门控（`CleanGate`）**；相比参考大模型 `BiRefNet-V2`（`312.90 M`），**参数量减少 3.19 倍**、**INT8 权重体积缩小 5.75 倍（仅 `104.0 MB`）**、**GPU 推理速度提升 2.11 倍**，同时在公开基准（`HRSOD-400`、`DIS5K-VD`）与实拍镂空/多主体/背景清底质量上全面超越 `v0.1.0`。

> **发布说明（v0.2.0）**：本版本同步在 **ModelScope 魔搭社区**（[模型库](https://modelscope.cn/models/jkin8010/visihue-mini) · [创空间演示](https://modelscope.cn/studios/jkin8010/visihue-mini)）与 **Hugging Face**（[Models](https://huggingface.co/jkin8010/visihue-mini) · [Spaces 演示](https://huggingface.co/spaces/jkin8010/visihue-mini)）发布生产级 **ONNX 权重**（`model_fp16.onnx`、`model_int8_w8a32.onnx`、`model.onnx`）与在线交互体验；Rust/Burn 训练源码仓库将在继续迭代几个版本后于 GitHub 正式开源。

---

## 模型架构

![模型架构图](architecture.png)

1. **双路径输入（`1024 × 1024 RGB`，`[0, 1]`）**：
   - **语义主路**：图内 `ImageNetNorm`（`LVD-1689M`）直接嵌入 ONNX 首层并送入 `DINOv3 ViT-B/16` 主干，输出最终 patch token（`64 × 64`，`D = 768`）及 **4 个等距中间层特征抽头**（`blocks 3, 6, 9, 12`）。
   - **高频细节 + 空间先验旁路**：原始 `[0, 1]` RGB 绕过 `ImageNetNorm`，通过冻结解析高频滤波器 `HighFreqFilter`（8 通道）同时馈入无损 `pixel_unshuffle` 与 4 级自底向上 `SpatialPriorEncoder`（`S:16 → S/2:32 → S/4:48 → S/8:64`，零初始化残差注入）。
2. **多槽参数共享循环解码器（`loops = 2`，`slots_per_class = 4`）**：
   - 单个 Transformer 解码器主体执行 2 步循环，维护 **8 个解耦查询槽**（背景/前景各 4 槽，按类做 4D softmax 加权平滑 max 聚合），结合每步独立的 `adaLN[t]` 与**半头 `mask_bias`**（前一半头局部聚焦、后一半头永久全局视野），避免多主体场景下的单主体塌缩。
3. **干净门控 6 尺度高频空洞 BiRef 解码器（`S/32 → S/16 → S/8 → S/4 → S/2 → S`）**：
   - `S/32`（`32²`）根节点补齐 `d = 6` 空洞与全局平均池化（GAP）整图上下文；
   - 自顶向下经语义主导 `ConvSgg`（`gelu(s + d * sigmoid(s))`，去除 `+1.0` 常开偏置）、双分支模块与双向 `BoundaryRef`（`y * 2 * sigmoid(attn)`）干净抑制背景高对比边缘残影，原生输出 `1024 × 1024` 软 Alpha Matte。

<details>
<summary>展开查看：多尺度深度监督与逐步循环监督架构视图</summary>

![多尺度与逐步监督架构图](architecture-alt.png)

</details>

---

## 评测基准与模型对比（`1024 × 1024`）

### 1. 公开高分辨率基准、参数量与推理效率对比（vs. `v0.1.0` & BiRefNet-V2）

| 模型 | 参数量 | ONNX 权重体积 | RTX 4080S CUDA | RTX 4090 D CUDA | HRSOD-400 `S_m` ↑ | HRSOD-400 `maxF` ↑ | HRSOD-400 `fgIoU` ↑ | HRSOD-400 `MAE` ↓ | DIS5K-VD (470) `S_m` ↑ | DIS5K-VD `maxF` ↑ | DIS5K-VD `fgIoU` ↑ | DIS5K-VD `MAE` ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **visihue-mini v0.2.0 (FP32)** | **98.14 M** | 392.9 MB | **139.0 ms** | **98.7 ms** | **0.9555** | **0.9588** | **0.9305** | **0.0170** | **0.9020** | **0.9066** | **0.8311** | **0.0386** |
| **visihue-mini v0.2.0 (FP16 W16A32)** | **98.14 M** | **196.8 MB** (-50%) | **139.0 ms** | **98.9 ms** | **0.9555** | **0.9588** | **0.9305** | **0.0170** | **0.9020** | **0.9066** | **0.8311** | **0.0386** |
| **visihue-mini v0.2.0 (INT8 W8A32)** | **98.14 M** | **104.0 MB** (-74%) | **139.2 ms** | **99.4 ms** | **0.9548** | **0.9587** | **0.9293** | **0.0173** | **0.9024** | **0.9069** | **0.8318** | **0.0385** |
| visihue-mini v0.1.0（FP32 基线） | 97.62 M | 390.8 MB | 126.3 ms | 91.6 ms | 0.9545 | 0.9583 | 0.9282 | 0.0173 | 0.8971 | 0.9036 | — | 0.0386 |
| BiRefNet-V2（Swin-L 参考基线） | 312.90 M | 598.0 MB (FP16) | 294.0 ms | 203.5 ms | — | — | — | — | — | — | — | — |

### 2. G6 域外真实实拍照片门禁（41 张高难实拍图，以 BiRefNet-V2 为参考）

在训练分布外的 41 张真实高难照片（密集蜂窝中网、自行车辐条、1px 猫须、人像、动漫细发丝、电商商品）上的实测表现：

| 精度变体 | 文件名 | 体积 | 压缩率 | 平均 `fgIoU` ↑ | 平均 `MAE` ↓ | `thin` 细结构 (`≥ 0.50`) | `holes` 镂空孔洞 (`≥ 0.50`) | `core` 主体实心度 (`≥ 0.95`) | `soft` 软边占比 (`≤ 0.05`) | 相对 FP32 漂移 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **FP32** | `model.onnx` | 392.9 MB | 1.00× | **0.9574** | **0.0148** | **0.5095**\* | **254 / 321 (79.1%)** | **0.9861** | **0.0227** | `0.00000` |
| **FP16 (W16A32)** | `model_fp16.onnx` | **196.8 MB** | **2.00× (-49.9%)** | **0.9574** | **0.0148** | **0.5083** | **255 / 321 (79.4%)** | **0.9861** | **0.0227** | **`0.000012`** |
| **INT8 (逐通道 W8A32)** | `model_int8_w8a32.onnx` | **104.0 MB** | **3.78× (-73.5%)** | **0.9576** | **0.0148** | **0.5028** | **253 / 321 (78.8%)** | **0.9862** | **0.0228** | **`0.000428`** |
| *`v0.1.0` FP32* | *`model.onnx`* | *390.8 MB* | *1.00×* | *0.9552* | *0.0152* | *0.5281* | *243 / 321 (75.7%)* | *0.9852* | *0.0236* | *`0.00000`* |

*\*`0.5095` 为官方 CPU 门禁脚本 `scripts/real_photo_gate.py` 实测值（CUDA 侧为 `0.5086`）。*

> **为什么采用 `W16A32` 与逐通道 `W8A32`？** DINOv3 ViT 的寄存器 token 会产生大幅度激活离群值，全图激活转 FP16 会在 CUDA Tensor Core 下溢出 `65504` 产生 `NaN`，而常规动态激活 INT8 会显著损伤细孔与边缘。采用**仅权重量化（`W16A32` / 基于 `DequantizeLinear` 的逐通道对称 `W8A32`）+ FP32 激活计算**，在缩减 **50%–74%** 体积并把冷加载提速至 `0.14–0.16 s`（INT8）的同时，在 CUDA 与 CPU 上均实现**零 NaN** 与 `< 0.05%` 像素级无损精度。

---

## 发布文件清单与参数量拆解

| 文件名 | 精度方案 | 精确字节数 | 体积 (MB, $10^6$) | SHA-256（前 12 位） | 推荐场景 |
| --- | --- | ---: | ---: | --- | --- |
| `model_fp16.onnx` | **W16A32**（FP16 权重，FP32 计算） | `196,825,025` | **196.8 MB** | `ee21ed3ff991` | **默认主力生产部署**（体积减半，精度与 FP32 等价） |
| `model_int8_w8a32.onnx` | **逐通道 W8A32**（INT8 权重，FP32 计算） | `103,985,015` | **104.0 MB** | `abe492100e99` | **轻量分发 / 在线空间 / 带宽受限环境**（体积缩减 73.5%，冷加载最快） |
| `model.onnx` | **FP32** | `392,872,308` | **392.9 MB** | `8f0d35738605` | 全精度基准参考图（Burn 对齐误差 `≤ 5.2e-6`） |
| `config.json` | JSON 元信息 | `495` | — | `7977af7da780` | 模型结构配置描述 |

**参数量构成（总计 `98.14 M`）**：
- `DINOv3 ViT-B/16` 视觉主干：**`85.70 M`**
- 参数共享循环 Cross-Attention 解码器（`2` 次循环复用 `1` 套权重，每类 `4` 槽，`half_head_bias`）：**`8.88 M`**
- 干净门控 6 尺度高频 BiRef 金字塔 + `SpatialPriorEncoder` + GAP/d=6 ASPP（`S/32 → S`）：**`3.21 M`**
- 粗空间投影/类别头、图内 `ImageNetNorm` 常量与 `query_bank`：**`0.35 M`**

---

## 快速上手（ONNX Runtime 推理）

### 计算图输入/输出契约

| 张量 | 形状 | 数据类型 | 说明 |
| --- | --- | --- | --- |
| **输入**（第 1 个输入） | `[1, 3, 1024, 1024]` | `float32` | RGB 图像双线性缩放至 `1024×1024`，像素值除以 `255.0` 归一至 `[0, 1]`（**切勿**在外部再做 ImageNet 均值/方差归一化，图内已自带 `ImageNetNorm`） |
| `mask` | `[1, 2, 1024, 1024]` | `float32` | 二类分割 logits（沿通道维取 `argmax`） |
| `alpha` | `[1, 1, 1024, 1024]` | `float32` | 全分辨率软抠图 logits（对其取 `sigmoid` 即得 `[0, 1]` 透明度） |
| `class` | `[1, 2, 2]` | `float32` | 查询槽类别 logits |

### Python 推理示例（支持 ModelScope 魔搭 / Hugging Face 一键下载）

```python
import numpy as np
import onnxruntime as ort
from PIL import Image

# 1. 下载推荐的 196.8 MB W16A32 权重（也可换为 104.0 MB 的 "model_int8_w8a32.onnx"）
# 方式 A：通过 ModelScope 魔搭社区下载（国内推荐）
from modelscope.hub.file_download import model_file_download
onnx_path = model_file_download(model_id="jkin8010/visihue-mini", file_path="model_fp16.onnx")

# 方式 B：通过 Hugging Face Hub 下载
# from huggingface_hub import hf_hub_download
# onnx_path = hf_hub_download(repo_id="jkin8010/visihue-mini", filename="model_fp16.onnx")

session = ort.InferenceSession(
    onnx_path,
    providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
)

# 2. 预处理：缩放为 1024x1024 RGB 并归一到 [0, 1]（不要在外部减均值/除方差！）
orig = Image.open("photo.jpg").convert("RGB")
orig_w, orig_h = orig.size
x = np.ascontiguousarray(
    (np.asarray(orig.resize((1024, 1024), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0)
    .transpose(2, 0, 1)[None]
)

# 3. 执行 ONNX Runtime 推理并按形状提取 [1, 1, 1024, 1024] 的 alpha logits
outputs = session.run(None, {session.get_inputs()[0].name: x})
alpha_logits = next(v for v in outputs if v.ndim == 4 and v.shape[1] == 1)
matte_1024 = 1.0 / (1.0 + np.exp(-np.clip(alpha_logits[0, 0], -40.0, 40.0)))

# 4. 将软 Alpha 还原至原图尺寸并保存透明背景 RGBA PNG
alpha_img = Image.fromarray(np.clip(np.round(matte_1024 * 255.0), 0, 255).astype(np.uint8), "L")
alpha_img = alpha_img.resize((orig_w, orig_h), Image.Resampling.BICUBIC)

rgba = orig.copy()
rgba.putalpha(alpha_img)
rgba.save("cutout.png")
```

---

## 局限性与使用许可

- **固定 `1024 × 1024` 推理网格**：超宽/超扁长横幅（如长宽比 `> 4:1` 的文字条）直接拉伸推理会产生一定长宽比形变，建议先做保持比例的 Padding 或分块裁剪后推理。
- **许可协议（`CC-BY-NC-4.0`）**：`v0.2.0` 模型权重训练自公开 `HRSOD-TR`、`DIS5K-TR`、`AM-2K` 与 `P3M` 混合研究数据集，并引入公开 `BiRefNet-V2-HRSOD` 软蒸馏目标，遵循**非商业研究许可（`CC-BY-NC-4.0`）**，同时继承上游 Meta **DINOv3** 主干权重许可条款。

## 引用与致谢

```bibtex
@misc{visihue-mini-2026,
  title  = {visihue-mini: High-Frequency 6-Scale BiRef & Looped DINOv3 Matting in Rust on Burn},
  author = {jkin8010},
  year   = {2026},
  note   = {Version 0.2.0 (ONNX Release)}
}
```

模型设计致谢 [loopxDINO](https://arxiv.org/abs/2611.29180)（循环跨注意力与 `adaLN` 潜在推理）、[BiRefNet-V2](https://arxiv.org/abs/2611.11272)（多尺度双向参考与 Space-to-Depth 语义细节门控）、[Meta DINOv3](https://github.com/facebookresearch/dinov3)、[Burn](https://github.com/tracel-ai/burn) 以及 [burn_dinov3](https://github.com/kingwingfly/burn_dinov3)。

## 联系方式

- 问题与反馈：[GitHub Issues](https://github.com/jkin8010/visihue-mini/issues)
- Hugging Face / ModelScope 账号：`jkin8010`
