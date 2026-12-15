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

# visihue-mini v0.1.0 — 高频 1024×1024 图像抠图与前景分割模型（ONNX）

[English](MODEL_CARD.md) | 简体中文

[![Hugging Face Models](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Models-FFD21E.svg)](https://huggingface.co/jkin8010/visihue-mini)
[![Hugging Face Spaces](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Spaces-FFD21E.svg)](https://huggingface.co/spaces/jkin8010/visihue-mini)
[![ModelScope Models](https://img.shields.io/badge/ModelScope-%E6%A8%A1%E5%9E%8B%E5%BA%93-624AFF.svg)](https://modelscope.cn/models/jkin8010/visihue-mini)
[![ModelScope Studios](https://img.shields.io/badge/ModelScope-%E5%88%9B%E7%A9%BA%E9%97%B4-624AFF.svg)](https://modelscope.cn/studios/jkin8010/visihue-mini)
[![开源项目](https://img.shields.io/badge/%E5%BC%80%E6%BA%90%E9%A1%B9%E7%9B%AE-visihue--mini-181717?logo=github)](https://github.com/jkin8010/visihue-mini)
![Version: 0.1.0](https://img.shields.io/badge/release-v0.1.0-0F6B62.svg)

**visihue-mini v0.1.0** 是一个参数量仅 **97.62 M** 的高分辨率（`1024 × 1024`）图像抠图（Image Matting）与高精度二分前景分割模型，基于纯 Rust 深度学习框架 [Burn](https://github.com/tracel-ai/burn) 训练，并以独立自包含的 **ONNX** 计算图（提供 `FP32`、`FP16 W16A32` 与 `逐通道 INT8 W8A32` 三档精度）发布，可通过 **ONNX Runtime** 在 CUDA 与 CPU 上零训练框架依赖直接部署。

模型将**图内 ImageNet 归一化的 DINOv3 ViT-B/16** 视觉主干、**参数共享 4 步循环 Cross-Attention 解码器**（`loopxDINO`）与 **6 尺度高频空洞 BiRef 解码器**（`32 → 64 → 128 → 256 → 512 → 1024`）融合为统一图结构，能够精准还原 1 像素级猫胡须、动漫与人像细发丝、自行车辐条及密集汽车蜂窝格栅；相比参考大模型 `BiRefNet-V2`（312.90 M），**参数量减少 3.2 倍**、**INT8 权重体积缩小 5.9 倍（仅 `101.3 MB`）**、**GPU 推理速度提升 2.3 倍**。

> **发布说明（v0.1.0）**：本版本率先在 **ModelScope 魔搭社区**（[模型库](https://modelscope.cn/models/jkin8010/visihue-mini) · [创空间演示](https://modelscope.cn/studios/jkin8010/visihue-mini)）与 **Hugging Face**（[Models](https://huggingface.co/jkin8010/visihue-mini) · [Spaces 演示](https://huggingface.co/spaces/jkin8010/visihue-mini)）开放生产级 **ONNX 权重**（`model_fp16.onnx`、`model_int8_w8a32.onnx`、`model.onnx`）与在线交互体验；Rust/Burn 训练源码仓库将在继续迭代几个版本后于 GitHub 正式开源。

---

## 模型架构

![模型架构图](architecture.png)

1. **双路径输入（`1024 × 1024 RGB`，`[0, 1]`）**：
   - **语义主路**：图内 `ImageNetNorm`（`LVD-1689M`）直接嵌入 ONNX 首层并送入 `DINOv3 ViT-B/16` 主干（1–8 层冻结、9–12 层差分学习率微调），输出最终 patch token（`64 × 64`，`D = 768`）及 **4 个等距中间层特征抽头**（`blocks 3, 6, 9, 12`）。
   - **高频细节旁路**：原始 `[0, 1]` RGB 绕过 `ImageNetNorm`，直接通过冻结解析高频滤波器 `HighFreqFilter`（`3 通道 RGB + 3 通道 RGB 高通 + 2 通道亮度 Sobel Gx/Gy = 8 通道`），从第 0 步起无损保留 1px 发丝、胡须与镂空边缘。
2. **参数共享循环解码器（`loops = 4`）**：
   - 单个 Transformer 解码器主体（`self-attention → cross-attention Q,K/V → FFN`）循环执行 4 步，通过每步独立的 `adaLN[t]` 调制、压缩阻尼残差（`clamped [0, 1]`）以及由上一步粗分割生成的注意力偏置 `bias[t-1]` 逐轮收紧前景语义，增加推理深度而不增加参数量。
3. **6 尺度高频空洞 BiRef 解码器（`S/32 → S/16 → S/8 → S/4 → S/2 → S`）**：
   - `S/32`（`32²`）根节点通过 `ASPP + FiLM` 将循环解码器的前景查询 `fg_query` 注入多空洞率上下文；
   - 自顶向下逐级通过无损 Space-to-Depth（`pixel_unshuffle`）+ 语义引导门控（`ConvSgg`）+ 双分支模块 + 全通道边界残差注意力（`BoundaryRef`）恢复几何细节，并在 `S/4`（`256²`）与 `S/2`（`512²`）引入**并行多空洞率（`d = 1, 2, 4`）高频分支**、在全分辨率 `S`（`1024²`）引入 `d = 2` 融合，原生输出 `1024 × 1024` 软 Alpha Matte。

<details>
<summary>展开查看：多尺度深度监督与逐步循环监督架构视图</summary>

![多尺度与逐步监督架构图](architecture-alt.png)

</details>

---

## 评测基准与模型对比（`1024 × 1024`）

### 1. 公开高分辨率基准、参数量与推理效率对比（vs. BiRefNet-V2）

| 模型 | 参数量 | ONNX 权重体积 | RTX 4080S CUDA | RTX 4090 D CUDA | HRSOD-400 `S_m` ↑ | HRSOD-400 `maxF` ↑ | HRSOD-400 `fgIoU` ↑ | HRSOD-400 `MAE` ↓ | DIS5K-VD (470) `S_m` ↑ | DIS5K-VD `maxF` ↑ | DIS5K-VD `MAE` ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **visihue-mini v0.1.0 (FP32)** | **97.62 M** | 390.8 MB | **126.3 ms** | **91.6 ms** | **0.9545** *(0.9552\*)* | **0.9583** | **0.9282** *(0.9291\*)* | **0.0173** *(0.0167\*)* | **0.8971** *(0.8985\*)* | **0.9036** *(0.9042\*)* | **0.0386** *(0.0377\*)* |
| **visihue-mini v0.1.0 (FP16 W16A32)** | **97.62 M** | **195.8 MB** (-50%) | **126.3 ms** | **91.5 ms** | **0.9545** | **0.9583** | **0.9282** | **0.0173** | **0.8971** | **0.9036** | **0.0386** |
| **visihue-mini v0.1.0 (INT8 W8A32)** | **97.62 M** | **101.3 MB** (-74%) | **127.1 ms** | **92.6 ms** | **0.9544** | **0.9582** | **0.9280** | **0.0174** | **0.8969** | **0.9034** | **0.0387** |
| BiRefNet-V2（Swin-L 参考基线） | 312.90 M | 598.0 MB (FP16) | 294.0 ms | 203.5 ms | — | — | — | — | — | — | — |

*\*注：括号内为 `epoch-5` 在 `HRSOD-400` 与 `DIS5K-VD` 留出集上的峰值分数；发布的 `v0.1.0` 选用完整 8-epoch 权重，以获得最佳的域外实拍细发丝与动物胡须软边缘表现。*

### 2. G6 域外真实实拍照片门禁（41 张高难实拍图，以 BiRefNet-V2 为参考）

在训练分布外的 41 张真实高难照片（密集蜂窝中网、自行车辐条、1px 猫须、人像、动漫细发丝、电商商品）上的实测表现：

| 精度变体 | 文件名 | 体积 | 压缩率 | 平均 `fgIoU` ↑ | 平均 `MAE` ↓ | `thin` 细结构 (`≥ 0.50`) | `holes` 镂空孔洞 (`≥ 0.50`) | `core` 主体实心度 (`≥ 0.95`) | `soft` 软边占比 (`≤ 0.05`) | 相对 FP32 漂移 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **FP32** | `model.onnx` | 390.8 MB | 1.00× | **0.9552** | **0.0152** | **0.5281** | **243 / 321 (75.7%)** | **0.9852** | **0.0236** | `0.00000` |
| **FP16 (W16A32)** | `model_fp16.onnx` | **195.8 MB** | **2.00× (-49.9%)** | **0.9552** | **0.0152** | **0.5283** | **242 / 321 (75.4%)** | **0.9852** | **0.0236** | **`0.000013`** |
| **INT8 (逐通道 W8A32)** | `model_int8_w8a32.onnx` | **101.3 MB** | **3.86× (-74.1%)** | **0.9551** | **0.0153** | **0.5264** | **246 / 321 (76.6%)** | **0.9852** | **0.0234** | **`0.000528`** |

> **为什么采用 `W16A32` 与逐通道 `W8A32`？** DINOv3 ViT 的寄存器 token 会产生大幅度激活离群值，全图激活转 FP16 会在 CUDA Tensor Core 下溢出 `65504` 产生 `NaN`，而常规动态激活 INT8 会损失约 4.7 个点的 IoU 与近半镂空细孔。采用**仅权重量化（`W16A32` / 基于 `DequantizeLinear` 的逐通道对称 `W8A32`）+ FP32 激活计算**，在缩减 **50%–74%** 体积并把冷加载提速 **2.9×**（INT8 仅 `0.45 s`）的同时，在 CUDA 与 CPU 上均实现**零 NaN** 与 `< 0.06%` 像素级无损精度。

---

## 发布文件清单与参数量拆解

| 文件名 | 精度方案 | 精确字节数 | 体积 (MB, $10^6$) | SHA-256（前 12 位） | 推荐场景 |
| --- | --- | ---: | ---: | --- | --- |
| `model_fp16.onnx` | **W16A32**（FP16 权重，FP32 计算） | `195,752,190` | **195.8 MB** | `2c09fd2ded6e` | **默认主力生产部署**（体积减半，精度与 FP32 等价） |
| `model_int8_w8a32.onnx` | **逐通道 W8A32**（INT8 权重，FP32 计算） | `101,288,648` | **101.3 MB** | `e8c696de6157` | **轻量分发 / 在线空间 / 带宽受限环境**（体积缩减 74.1%，冷加载最快） |
| `model.onnx` | **FP32** | `390,750,951` | **390.8 MB** | `6057ad862bb2` | 全精度基准参考图 |
| `config.json` | JSON 元信息 | `372` | — | — | 模型结构配置描述 |

**参数量构成（总计 `97.62 M`）**：
- `DINOv3 ViT-B/16` 视觉主干：**`85.70 M`**（1–8 层冻结，9–12 层微调）
- 参数共享循环 Cross-Attention 解码器（`4` 次循环复用 `1` 套权重）：**`8.88 M`**
- 6 尺度高频空洞 BiRef 金字塔（`S/32 → S`）：**`2.69 M`**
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

# 1. 下载推荐的 195.8 MB W16A32 权重（也可换为 101.3 MB 的 "model_int8_w8a32.onnx"）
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
- **许可协议（`CC-BY-NC-4.0`）**：`v0.1.0` 模型权重训练自 `HRSOD-TR`、`DIS5K-TR`、`AM-2K` 与 `P3M` 混合研究数据集，遵循**非商业研究许可（`CC-BY-NC-4.0`）**，同时继承上游 Meta **DINOv3** 主干权重许可条款。

## 引用与致谢

```bibtex
@misc{visihue-mini-2026,
  title  = {visihue-mini: High-Frequency 6-Scale BiRef & Looped DINOv3 Matting in Rust on Burn},
  author = {jkin8010},
  year   = {2026},
  note   = {Version 0.1.0 (ONNX Release)}
}
```

模型设计致谢 [loopxDINO](https://arxiv.org/abs/2611.29180)（循环跨注意力与 `adaLN` 潜在推理）、[BiRefNet-V2](https://arxiv.org/abs/2611.11272)（多尺度双向参考与 Space-to-Depth 语义细节门控）、[Meta DINOv3](https://github.com/facebookresearch/dinov3)、[Burn](https://github.com/tracel-ai/burn) 以及 [burn_dinov3](https://github.com/kingwingfly/burn_dinov3)。

## 联系方式

- 问题与反馈：[GitHub Issues](https://github.com/jkin8010/visihue-mini/issues)
- Hugging Face / ModelScope 账号：`jkin8010`
