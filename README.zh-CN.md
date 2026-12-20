# visihue-mini（`v0.2.0`）

[English](README.md) | 简体中文

**基于 [Burn](https://github.com/tracel-ai/burn) 的纯 Rust 高频 `1024 × 1024` 图像抠图（Matting）与高精度前景分割模型**：结合图内 ImageNet 归一化的 **DINOv3 ViT-B/16** 主干、**多槽参数共享 2 步循环 Cross-Attention 解码器**（半头全局视野 `half_head_bias` + 每类 4 槽解耦查询）、自底向上 **`SpatialPriorEncoder`** 与**干净门控 6 尺度高频空洞 BiRef 解码器**（`S/32 → S/16 → S/8 → S/4 → S/2 → S`）。推理端导出为独立 **ONNX** 计算图（支持 `FP32`、`FP16 W16A32` 与 `逐通道 INT8 W8A32`），由 **ONNX Runtime** 零依赖跨平台执行。

[![Hugging Face Models](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Models-FFD21E.svg)](https://huggingface.co/jkin8010/visihue-mini)
[![Hugging Face Spaces](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Spaces-FFD21E.svg)](https://huggingface.co/spaces/jkin8010/visihue-mini)
[![ModelScope Models](https://img.shields.io/badge/ModelScope-%E6%A8%A1%E5%9E%8B%E5%BA%93-624AFF.svg)](https://modelscope.cn/models/jkin8010/visihue-mini)
[![ModelScope Studios](https://img.shields.io/badge/ModelScope-%E5%88%9B%E7%A9%BA%E9%97%B4-624AFF.svg)](https://modelscope.cn/studios/jkin8010/visihue-mini)
[![License: Apache-2.0](https://img.shields.io/badge/code%20license-Apache--2.0-blue.svg)](LICENSE)
![Version: 0.2.0](https://img.shields.io/badge/release-v0.2.0-0F6B62.svg)
![Runtime: ONNX Runtime](https://img.shields.io/badge/inference-ONNX%20Runtime-52606D.svg)

> **发布说明（`v0.2.0`）**：本项目 `v0.2.0` 在 [Hugging Face](https://huggingface.co/jkin8010/visihue-mini)（[Space 在线演示](https://huggingface.co/spaces/jkin8010/visihue-mini)）与 [ModelScope 魔搭社区](https://modelscope.cn/models/jkin8010/visihue-mini)（[创空间在线演示](https://modelscope.cn/studios/jkin8010/visihue-mini)）发布生产级 **ONNX 模型权重**（`model.onnx`、`model_fp16.onnx`、`model_int8_w8a32.onnx`，模型卡见 [docs/MODEL_CARD.zh-CN.md](docs/MODEL_CARD.zh-CN.md)）及交互演示代码（[examples/hf_space/](examples/hf_space/)）；GitHub 上的 Rust/Burn 训练源码将在后续继续迭代几个版本后再正式公开。

---

## 核心指标、权重体积与对比（`v0.2.0`）

### 1. 公开高分辨率基准、参数量与推理速度对比（`1024 × 1024`）

| 模型 | 参数量 | ONNX 权重体积 | RTX 4080S CUDA | HRSOD-400 `S_m` ↑ | HRSOD-400 `maxF` ↑ | HRSOD-400 `fgIoU` ↑ | HRSOD-400 `MAE` ↓ | DIS5K-VD (470) `S_m` ↑ | DIS5K-VD `maxF` ↑ | DIS5K-VD `fgIoU` ↑ | DIS5K-VD `MAE` ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **visihue-mini v0.2.0 (FP32)** | **98.14 M** | 392.9 MB | **139.0 ms** | **0.9555** | **0.9588** | **0.9305** | **0.0170** | **0.9020** | **0.9066** | **0.8311** | **0.0386** |
| **visihue-mini v0.2.0 (FP16 W16A32)** | **98.14 M** | **196.8 MB** (-50%) | **139.0 ms** | **0.9555** | **0.9588** | **0.9305** | **0.0170** | **0.9020** | **0.9066** | **0.8311** | **0.0386** |
| **visihue-mini v0.2.0 (INT8 W8A32)** | **98.14 M** | **104.0 MB** (-74%) | **139.2 ms** | **0.9548** | **0.9587** | **0.9293** | **0.0173** | **0.9024** | **0.9069** | **0.8318** | **0.0385** |
| visihue-mini v0.1.0（FP32 基线） | 97.62 M | 390.8 MB | 126.3 ms | 0.9545 | 0.9583 | 0.9282 | 0.0173 | 0.8971 | 0.9036 | — | 0.0386 |
| BiRefNet-V2（Swin-L 参考基线） | 312.90 M | 598.0 MB (FP16) | 294.0 ms | — | — | — | — | — | — | — | — |

*相较 `BiRefNet-V2`，`v0.2.0` 参数量减少 **3.19 倍**，INT8 权重体积缩小 **5.75 倍（仅 `104.0 MB`）**，GPU 推理提速 **2.11 倍**；同时相对 `v0.1.0` 在 `HRSOD-400`（`+0.23` fgIoU）与 `DIS5K-VD`（`+0.49` S-measure、`+0.30` maxF）全面提升。*

### 2. G6 域外真实实拍照片门禁（41 张高难实拍图，以 BiRefNet-V2 为参考）

| ONNX 文件 | 精度方案 | 体积 | 压缩率 | 41 图 `fgIoU` ↑ | 41 图 `MAE` ↓ | `thin` 细结构 (`≥ 0.50`) | `holes` 镂空孔洞 (`≥ 0.50`) | `core` 主体实心度 (`≥ 0.95`) | `soft` 软边占比 (`≤ 0.05`) | 相对 FP32 漂移 | 门禁结论 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `model.onnx` | FP32 | 392.9 MB | 1.00× | **0.9574** | **0.0148** | **0.5095**\* | **254/321 (79.1%)** | **0.9861** | **0.0227** | `0` | **PASS** |
| `model_fp16.onnx` | W16A32 | **196.8 MB** | **2.00× (-49.9%)** | **0.9574** | **0.0148** | **0.5083** | **255/321 (79.4%)** | **0.9861** | **0.0227** | `1.2e-5` | **PASS** |
| `model_int8_w8a32.onnx` | 逐通道 W8A32 | **104.0 MB** | **3.78× (-73.5%)** | **0.9576** | **0.0148** | **0.5028** | **253/321 (78.8%)** | **0.9862** | **0.0228** | `4.3e-4` | **PASS** |
| *`v0.1.0` FP32（基线）* | *FP32* | *390.8 MB* | *1.00×* | *0.9552* | *0.0152* | *0.5281* | *243/321 (75.7%)* | *0.9852* | *0.0236* | *0* | *PASS* |

*\*`0.5095` 为官方 CPU 门禁脚本 `scripts/real_photo_gate.py` 实测值（CUDA 侧为 `0.5086`）；三档变体全部通过 G6 门禁，并刷新 41 图 `fgIoU`、`MAE`、镂空孔洞保留率（`+3.4%`）、主体实心度 `core` 与更低软边占比 `soft` 纪录。*

### 3. `v0.2.0` 核心架构与训练升级

所有新增结构开关在 `MiniConfig` 中均为默认关闭的 opt-in 字段（完全兼容 `v0.1.x` 配置），导出的 `[1, 3, S, S] → (mask, alpha, class)` ONNX 张量接口契约保持不变：

1. **`--spatial-prior`（`SpatialPriorEncoder`）**：轻量 4 级自底向上 CNN（`S:16 → S/2:32 → S/4:48 → S/8:64`，约 `0.33 M` 参数），直接编码 `[RGB, HighFreq]` 并以零初始化 `1×1` 残差注入 `S/8..S`。
2. **`--half-head-bias` + `--loops 2`**：仅对前一半交叉注意力头施加 `mask_bias`，后一半永久保持无偏置全局视野，消除多步循环时的注意力塌缩。
3. **`--clean-gate`**：语义主导 `ConvSgg`（`gelu(s + d * sigmoid(s))`，去掉 `+1.0` 常开偏置）与双向 `BoundaryRef`（`y * 2 * sigmoid(attn)`），将背景高对比边缘鬼影干净压至 `0.000`。
4. **`--global-context`**：为 `S/32` `AsppSqueeze` 补齐 `d = 6` 空洞与全局平均池化（GAP）整图上下文分支。
5. **`--slots-per-class 4`**：解耦多槽 `LoopedDecoder` 查询（背景/前景各 4 槽，4D softmax 加权平滑 max 聚合），显著缓解多主体构图中的单主体偏置与漏抠。
6. **教师并集保护的 `bg_clean_loss` + 合成 `--poster-aug` / `--copypaste-prob`**：仅在 GT 与教师一致判定为背景的区域（`max(alpha_target, teacher) < 0.02`）施加鬼影抑制，保护 1px 猫须与细发丝不被误杀；同时修复 `src/loss.rs` 在 CUDA `B=1` 下的多轴 `sum_dims` 规约与 4D 面积均值下采样。

*`1024²` Stage-2 训练提示：在 CubeCL 0.11.x CUDA 后端上建议使用 `--batch 1 --lr 3e-5 --warmup-steps 400`（等效 `--batch 2 --lr 6e-5 --warmup-steps 200`），以避开 `matmul_naive` 的 65,535 网格上限。*

**参数量构成（总计 `98.14 M`）**：`DINOv3 ViT-B/16` 主干 `85.70 M` · 参数共享循环解码器 `8.88 M`（2 次循环复用 1 套权重，每类 4 槽）· 6 尺度高频 BiRef 金字塔 + `SpatialPriorEncoder` + GAP ASPP `3.21 M` · 空间/类别头 + `ImageNetNorm` + `query_bank` `0.35 M`。

---

## 模型架构

![architecture](docs/architecture.png)

输入 `[0, 1]` RGB 图像进入计算图后分为两路：
1. **语义主路**：经图内 `ImageNetNorm`（`LVD-1689M`）送入 **DINOv3 ViT-B/16** 主干（Stage 1/2 冻结 1–4 层、微调 5–12 层，差分学习率 `--backbone-lr-scale 0.05`），同时输出最终 patch token 与 **4 个等距中间层特征**（ViT-S/B 取第 `3/6/9/12` 块，ViT-L 取第 `6/12/18/24` 块）；
2. **高频细节 + 空间先验旁路**：原始 `[0, 1]` RGB 绕过 `ImageNetNorm`，经冻结解析高频滤波器 `HighFreqFilter`（`RGB + RGB 高通 + 亮度 Sobel Gx/Gy`，共 8 通道）和 4 级自底向上 **`SpatialPriorEncoder`**（`S → S/8`，零初始化残差注入），第 0 步即保留 1px 猫须、发丝与镂空边缘。

**单个参数共享循环解码器**执行 2 步迭代（`loops = 2`，每类 `4` 个解耦查询槽共 `8` 槽，回边携带 `adaLN[t]` 步调制与**半头**注意力先验 `half-head bias[t-1]`，后一半头永久保持无偏置全局视野），将前景查询 `fg_query (FiLM)` 送入 **6 尺度 BiRef 解码器**（`S/32 → S/16 → S/8 → S/4 → S/2 → S`，结合 `ASPP + GAP + FiLM`（`d = 1, 2, 4, 6`）、无损 Space-to-Depth `pixel_unshuffle` + `SpatialPrior`、`S/4` 与 `S/2` 并行多空洞率 `d = 1, 2, 4`、全分辨率 `S` 空洞 `d = 2` 以及 `CleanGate`：语义主导 `ConvSgg` + 双向 `BoundaryRef 2σ`）。导出图输出三个张量，且**输出分辨率绝不低于输入**：
- `mask logits`（`[1, C, S, S]`，由 `S/4 mask_feat` 经多槽 softmax-max 聚合精修并上采样至 `S`），
- `alpha matte`（`[1, 1, S, S]`，在 `S` 级原生解码输出全分辨率软透明度），
- `class logits`（`[1, C, C]`）。

显式画出逐步循环抽头（`0..1`）、5 尺度面积均值深度监督（`S/32..S`）、`bg_clean`、`BiRefNet-V2` 教师蒸馏与 4 尺度 GT 门控边缘监督（`S/16..S/2`）的另一视图见 [docs/architecture-alt.png](docs/architecture-alt.png)。

---

## 在线演示、模型仓库与 ONNX 推理示例（`examples/hf_space/`）

| 平台 | ONNX 模型权重仓库 | 在线交互演示（Space / 创空间） |
| --- | --- | --- |
| **Hugging Face** | [huggingface.co/jkin8010/visihue-mini](https://huggingface.co/jkin8010/visihue-mini) | [huggingface.co/spaces/jkin8010/visihue-mini](https://huggingface.co/spaces/jkin8010/visihue-mini) |
| **ModelScope（魔搭）** | [modelscope.cn/models/jkin8010/visihue-mini](https://modelscope.cn/models/jkin8010/visihue-mini) | [modelscope.cn/studios/jkin8010/visihue-mini](https://modelscope.cn/studios/jkin8010/visihue-mini) |

仓库内置了可直接上传至 **Hugging Face Spaces** 或 **ModelScope 创空间（Studios）** 运行的 Gradio 交互应用与独立 Python ONNX Runtime 推理代码，位于 [examples/hf_space/](examples/hf_space/)：

```bash
pip install -r examples/hf_space/requirements.txt

# 方式 A：自动从 Hugging Face Hub 拉取 ONNX 权重（默认推荐 model_fp16.onnx / model_int8_w8a32.onnx）
VISIHUE_REPO_ID=jkin8010/visihue-mini python examples/hf_space/app.py

# 方式 B：指定本地 ONNX 目录运行
VISIHUE_MODEL_DIR=runs/release python examples/hf_space/app.py
```

模型卡文档：[docs/MODEL_CARD.zh-CN.md](docs/MODEL_CARD.zh-CN.md)（简体中文，可直接用于 ModelScope / Hugging Face）· [docs/MODEL_CARD.md](docs/MODEL_CARD.md)（English）。

---

## 构建与训练快速开始（Rust / Burn）

### 环境要求

- Rust stable（edition 2024）
- Python 3，安装 `scripts/requirements.txt`（用于演示数据、ONNX 校验与轻量化变体导出）

```bash
cargo build --release
cargo build --release --features onnx     # 开启 ONNX 导出
```

Cargo features：`onnx`（导出 ONNX）、`pytorch`（加载 Meta DINOv3 `.pth` 预训练权重）、`metal`、`cuda`。

### 最小闭环运行

```bash
python3 scripts/make_demo_data.py data/demo        # 生成合成 image/mask 数据

cargo run --release -- bank  --data data/demo --out runs/demo/bank.bin --size 96 --num-classes 4
cargo run --release -- train --data data/demo --out runs/demo --size 96 --num-classes 4 \
                             --epochs 2 --batch 1 --loops 4 --bank runs/demo/bank.bin
cargo run --release -- eval  --ckpt runs/demo --data data/demo
cargo run --release -- infer --ckpt runs/demo --image data/demo/images/000.png --out runs/demo/000-alpha.png
```

### `v0.2.0` 三阶段正式训练配方（`512² → 1024² → 细结构精修`）

从 `facebookresearch/dinov3` 获取 `.pth` 预训练主干（`--backbone` 支持 `vit-s` 默认、`vit-b`、`vit-l`）：

```bash
# Stage 1：512x512 协同预热训练（6 epochs）
cargo run --release --features pytorch,cuda -- train \
    --data data/mix_v3 --backbone vit-b --weights models/dinov3_vitb16_pretrain_lvd1689m.pth \
    --size 512 --mask-grid 64 --num-classes 2 --binary-mask --loops 2 \
    --spatial-prior --half-head-bias --clean-gate --global-context --slots-per-class 4 \
    --epochs 6 --batch 4 --lr 2e-4 --unfreeze-blocks 8 --backbone-lr-scale 0.05 \
    --edge-weight 0.5 --bg-clean-weight 1.0 --augment --poster-aug --copypaste-prob 0.25 \
    --aux-sources p3m --source-cap 1800 --out runs/v020-s1-512

# Stage 2：1024x1024 高频蒸馏精修（取 epoch-4）
cargo run --release --features cuda -- train \
    --data data/mix_v3 --init runs/v020-s1-512 --backbone vit-b \
    --size 1024 --mask-grid 64 --num-classes 2 --binary-mask --loops 2 \
    --spatial-prior --half-head-bias --clean-gate --global-context --slots-per-class 4 \
    --mask-targets targets/birefnet-1024 --alpha-targets targets/birefnet-1024 \
    --distill-weight 0.5 --band-weight 1.0 --teacher-reliability 1 \
    --epochs 6 --batch 1 --lr 3e-5 --warmup-steps 400 --unfreeze-blocks 8 --backbone-lr-scale 0.05 \
    --boundary-gain 3 --alpha-ssim-weight 1 --edge-weight 0.5 --bg-clean-weight 1.5 \
    --augment --poster-aug --copypaste-prob 0.25 --aux-sources p3m --source-cap 1600 --out runs/v020-s2-1024

# Stage 3：1024x1024 边界带细结构精修（从 Stage-2 epoch-4 续训 1 epoch）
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

### 数据目录约定

```text
root/images/*.png     RGB 输入图像（支持 png/jpg/jpeg/webp/bmp）
root/masks/*.png      类别 id，255 = 忽略（传 --binary-mask 时按 0/255 二值前景解析）
root/alphas/*.png     可选，灰度软 alpha 目标真值
```

图像与 mask 按文件名词干配对，`--limit N` 可限制读取数量。**单目录单次实验保护**：若 `--out` 中已存在 `.bpk` 权重，除非显式传入 `--init` 指向该目录进行热启动续训，否则 `train` 会拒绝覆盖。

---

## 命令行参考

| 子命令 | 参数 |
| --- | --- |
| `bank` | `--data --out --backbone --size --num-classes --weights --limit` |
| `train` | `--data --out --epochs --batch --lr --backbone --size --num-classes --mask-grid --loops --val-frac --val-every --bank --weights --init --limit --binary-mask --mask-targets --alpha-targets --distill-weight --band-weight --teacher-reliability --alpha-iou-weight --alpha-ssim-weight --ssim-radius --loss-guard --no-backbone-norm --backbone-lr-scale --edge-weight --bg-clean-weight --augment --poster-aug --copypaste-prob --spatial-prior --half-head-bias --clean-gate --global-context --slots-per-class --unfreeze-blocks --warmup-steps --lr-min-factor --boundary-band --boundary-gain --source-cap --aux-sources --tui` |
| `eval` | `--ckpt --data --val-frac --bank --binary-mask --alpha-targets` |
| `export` | `--ckpt --out --backbone --size --num-classes --loops --spatial-prior --half-head-bias --clean-gate --global-context --slots-per-class --check` |
| `infer` | `--ckpt --image --out --loops --adaptive --bank` |
| `convert` | `--weights --out --backbone --size --num-classes`（需 `--features pytorch`） |

默认值：`--size 512`（须满足 `size % 32 == 0`）、`--num-classes 21`、`--loops 4`、`--epochs 4`、`--batch 1`、`--lr 1e-4`、`--val-frac 0.1`、`--val-every 1`（设 `0` 可跳过循环内验证以降低显存峰值）、`--loss-guard 50`、`--alpha-iou-weight 1`、`--alpha-ssim-weight 0.3`、`--ssim-radius 3`、`--boundary-band 3`、`--boundary-gain 2.0`、`--backbone-lr-scale 0.05`、`--edge-weight 0.5`（默认开启图内 ImageNet 归一化；`--no-backbone-norm` 可关闭）。可选缓存 `.f32` 教师平面蒸馏由 `--mask-targets`、`--alpha-targets`、`--distill-weight`、`--band-weight` 与 `--teacher-reliability` 控制。

---

## ONNX 导出、轻量化压缩与图接口契约

```bash
# 1. 导出 FP32 ONNX 计算图并生成 Burn 对齐参考数据
cargo run --release --features onnx -- export --ckpt runs/v010-1024 --out runs/v010-1024/model.onnx --check

# 2. 校验 ONNX Runtime 数值一致性与零孤立权重
python3 -m venv .venv && ./.venv/bin/pip install -r scripts/requirements.txt
./.venv/bin/python scripts/check_onnx.py runs/v010-1024/model.onnx
./.venv/bin/python scripts/infer_onnx.py runs/v010-1024/model.onnx data/demo/images/000.png

# 3. 一键导出 W16A32 (model_fp16.onnx) 与逐通道 W8A32 (model_int8_w8a32.onnx)
./.venv/bin/python scripts/export_variants.py --src runs/v010-1024/model.onnx --out runs/v010-1024/variants
```

*（仅在追求纯 CPU 极限吞吐且允许激活离群值轻微掉点时，可附加 `--include-dynamic-int8`。）*

### 计算图接口契约

每次导出对应固定循环次数（`adaptive halting` 自适应停机与 `prototype bank` 原型库保留在宿主侧，不进入导出图）：

| 张量 | 形状 | 类型 | 说明 |
| --- | --- | --- | --- |
| `input`（第 1 个输入） | `[1, 3, S, S]` | `float32` | RGB 图像缩放至 `S×S`，归一到 `[0, 1]`，**无需**外部做均值/方差标准化 |
| `mask`（第 1 个输出） | `[1, C, h, w]` | `float32` | 逐类分割 logits（`h = w = S`），沿 `C` 取 `argmax` 得标签图 |
| `alpha`（第 2 个输出） | `[1, 1, h, w]` | `float32` | 全分辨率 alpha logits（`h = w = S`），取 `sigmoid` 得 `[0, 1]` 软透明度 |
| `class`（第 3 个输出） | `[1, C, C]` | `float32` | query 到类别的 logits |

输出节点名称沿用捕获时的张量 ID（`tensor_*`），按位置或像 `scripts/infer_onnx.py` 与 `examples/hf_space/app.py` 一样按形状读取。`vendor/burn-onnx` 通过 `[patch.crates-io]` 提供 ViT 所需的算子 lowering。

---

## 配置文件（`config.json`）

由 `train` / `convert` 写出，供 `eval`、`infer`、`export --ckpt` 读取：

| 字段 | 默认值 | 含义 |
| --- | --- | --- |
| `backbone` | `vit-s` | `vit-s` / `vit-b` / `vit-l` |
| `img_size` | `512` | 正方形输入边长（要求 `img_size % 32 == 0`） |
| `num_classes` | `21` | 分割类别数（前景抠图为 `2`） |
| `d_model` | 主干嵌入维度 | 解码器特征宽度（`vit-b` 为 `768`） |
| `ffn_dim` | `4 × d_model` | 解码器 FFN 宽度（`vit-b` 为 `3072`） |
| `max_loops` | `4` | `adaLN` 步调制表容量 |
| `loops` | `4` | 默认循环步数与训练级联深度 |
| `mask_grid` | `64` | 逐步粗 mask 网格边长 |
| `feat_dim` | `128` | 空间投影塔通道宽度 |
| `bias_tau` | `0.5` | mask 引导注意力偏置温度 |
| `bias_floor` | `-8.0` | mask 引导注意力偏置下限 |
| `memory_top_k` | `8` | 启用外部原型库时每张图检索的原型数 |
| `adaptive` | `AdaptiveConfig::default()` | 宿主侧三信号早停阈值 |
| `unfreeze_blocks` | `0` | 保持可训练的末尾主干层数（`v0.2.0` Stage 1/2 为 `8`，精修阶段为 `4`） |
| `spatial_prior` | `false` | 启用自底向上 CNN `SpatialPriorEncoder`（`S→S/8`）零初始化残差注入 |
| `half_head_bias` | `false` | 仅对前一半交叉注意力头施加 `mask_bias`，后一半永久保持全局视野 |
| `clean_gate` | `false` | 语义主导 `ConvSgg` 门控（去掉 `+1.0` 常开偏置）与双向 `BoundaryRef`（`2 * sigmoid`），抑制背景边缘鬼影 |
| `global_context` | `false` | 为 `S/32` `AsppSqueeze` 补齐 `d=6` 空洞与全局平均池化（GAP）整图上下文分支 |
| `slots_per_class` | `0` | `LoopedDecoder` 每类解耦 latent query 槽位数（`0`/`1` 保持旧单槽行为，如 `4` 表示前景/背景各 4 槽） |
| `backbone_norm` | `true` | 送入 DINOv3 前的图内 LVD-1689M 均值/方差归一化 |

---

## 目录结构与测试

```text
src/config.rs         BackboneSize、MiniConfig 与几何约束校验
src/model.rs          VisiHueMini：ImageNetNorm + DINOv3 + 循环解码器 + 6 尺度金字塔
src/decoder.rs        参数共享循环解码器：静态 KV cache、adaLN 调制、Cross-Attention
src/head.rs           粗空间投影、mask/类别头、mask 引导注意力偏置
src/pyramid.rs        6 尺度 BiRef 解码器：HighFreqFilter、S2D、多尺度空洞分支、ConvSgg、BoundaryRef
src/loss.rs           级联 CE+Dice、细结构加权 alpha BCE+L1+IoU+SSIM、5 尺度与 GT 门控边缘监督
src/data.rs           数据集配对、分层划分、辅助源限额与同步数据增强
src/memory.rs         外部原型库（cosine top-k 检索）
src/adaptive.rs       三信号 batch 级自适应早停
src/bank.rs           原型库构建
src/train.rs          AdamW（全局梯度裁剪 + 差分主干学习率）、checkpoint 与评估
src/onnx_export.rs    Burn 计算图捕获导出 ONNX 与参考数据落盘
src/main.rs           CLI 命令行入口
scripts/              ONNX 一致性检查、W16A32/W8A32 轻量化导出、SOD 评测与 G6 实拍门禁
examples/hf_space/    Hugging Face Space (Gradio) 在线演示与独立 Python ONNX 推理示例
tests/smoke.rs        端到端前向/反向、早停、原型库读写与配置测试
```

运行测试与验收门禁：

```bash
cargo test
cargo test --features onnx
scripts/acceptance.sh --level smoke
```

参与贡献与分支规范见 [CONTRIBUTING.md](CONTRIBUTING.md)、[docs/BRANCHING.md](docs/BRANCHING.md)、[ACCEPTANCE.md](ACCEPTANCE.md) 与 [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md)。

## 引用与致谢

- **loopxDINO**：Xiangjing An, Zhibin Jiao, Aiting Chen. *loopxDINO: Dense Visual Prediction via Iterative Latent Reasoning*. [arXiv:2611.29180](https://arxiv.org/abs/2611.29180), 2026.
- **BiRefNet-V2**：[ZhengPeng7/BiRefNet-V2](https://github.com/ZhengPeng7/BiRefNet-V2)（[arXiv:2611.11272](https://arxiv.org/abs/2611.11272)）。
- **框架与主干**：[Burn](https://github.com/tracel-ai/burn)、[burn_dinov3](https://github.com/kingwingfly/burn_dinov3)、[burn-onnx](https://github.com/tracel-ai/burn-onnx) 与 [facebookresearch/dinov3](https://github.com/facebookresearch/dinov3)。

## 联系方式

- 问题与反馈：[GitHub Issues](https://github.com/jkin8010/visihue-mini/issues)
- Hugging Face / ModelScope 账号：`jkin8010`

## 许可证

仓库源码采用 Apache License 2.0 授权，详见 [LICENSE](LICENSE)。发布在 Hugging Face 与 ModelScope 上的 `v0.2.0` ONNX 预训练权重遵循 `CC-BY-NC-4.0` 非商业研究许可（继承自研究所用训练数据集、公开教师蒸馏目标与上游 DINOv3 主干权重条款，详见 [docs/MODEL_CARD.zh-CN.md](docs/MODEL_CARD.zh-CN.md)）。
