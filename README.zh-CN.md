# visihue-mini（`v0.1.0`）

[English](README.md) | 简体中文

**基于 [Burn](https://github.com/tracel-ai/burn) 的纯 Rust 高频 `1024 × 1024` 图像抠图（Matting）与高精度前景分割模型**：结合图内 ImageNet 归一化的 **DINOv3 ViT** 主干、**参数共享 4 步循环 Cross-Attention 解码器**与 **6 尺度高频空洞 BiRef 解码器**（`S/32 → S/16 → S/8 → S/4 → S/2 → S`）。推理端导出为独立 **ONNX** 计算图（支持 `FP32`、`FP16 W16A32` 与 `逐通道 INT8 W8A32`），由 **ONNX Runtime** 零依赖跨平台执行。

[![Hugging Face Models](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Models-FFD21E.svg)](https://huggingface.co/jkin8010/visihue-mini)
[![Hugging Face Spaces](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Spaces-FFD21E.svg)](https://huggingface.co/spaces/jkin8010/visihue-mini)
[![ModelScope Models](https://img.shields.io/badge/ModelScope-%E6%A8%A1%E5%9E%8B%E5%BA%93-624AFF.svg)](https://modelscope.cn/models/jkin8010/visihue-mini)
[![ModelScope Studios](https://img.shields.io/badge/ModelScope-%E5%88%9B%E7%A9%BA%E9%97%B4-624AFF.svg)](https://modelscope.cn/studios/jkin8010/visihue-mini)
[![License: Apache-2.0](https://img.shields.io/badge/code%20license-Apache--2.0-blue.svg)](LICENSE)
![Version: 0.1.0](https://img.shields.io/badge/release-v0.1.0-0F6B62.svg)
![Runtime: ONNX Runtime](https://img.shields.io/badge/inference-ONNX%20Runtime-52606D.svg)

> **发布说明（`v0.1.0`）**：本项目 `v0.1.0` 率先在 [Hugging Face](https://huggingface.co/jkin8010/visihue-mini)（[Space 在线演示](https://huggingface.co/spaces/jkin8010/visihue-mini)）与 [ModelScope 魔搭社区](https://modelscope.cn/models/jkin8010/visihue-mini)（[创空间在线演示](https://modelscope.cn/studios/jkin8010/visihue-mini)）发布生产级 **ONNX 模型权重**（`model.onnx`、`model_fp16.onnx`、`model_int8_w8a32.onnx`，模型卡见 [docs/MODEL_CARD.md](docs/MODEL_CARD.md)）及交互演示代码（[examples/hf_space/](examples/hf_space/)）；GitHub 上的 Rust/Burn 训练源码将在后续继续迭代几个版本后再正式公开。

---

## 核心指标、权重体积与对比（`v0.1.0`）

### 1. 公开高分辨率基准、参数量与推理速度对比（`1024 × 1024`）

| 模型 | 参数量 | ONNX 权重体积 | RTX 4080S CUDA | Apple Silicon CPU | HRSOD-400 `S_m` ↑ | HRSOD-400 `maxF` ↑ | HRSOD-400 `fgIoU` ↑ | HRSOD-400 `MAE` ↓ | DIS5K-VD (470) `S_m` ↑ | DIS5K-VD `maxF` ↑ | DIS5K-VD `MAE` ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **visihue-mini v0.1.0 (FP32)** | **97.62 M** | 390.8 MB | **126.3 ms** | 4.93 s | **0.9545** *(0.9552\*)* | **0.9583** | **0.9282** *(0.9291\*)* | **0.0173** *(0.0167\*)* | **0.8971** *(0.8985\*)* | **0.9036** *(0.9042\*)* | **0.0386** *(0.0377\*)* |
| **visihue-mini v0.1.0 (FP16 W16A32)** | **97.62 M** | **195.8 MB** (-50%) | **126.3 ms** | 4.96 s | **0.9545** | **0.9583** | **0.9282** | **0.0173** | **0.8971** | **0.9036** | **0.0386** |
| **visihue-mini v0.1.0 (INT8 W8A32)** | **97.62 M** | **101.3 MB** (-74%) | **127.1 ms** | **4.39–5.31 s** | **0.9544** | **0.9582** | **0.9280** | **0.0174** | **0.8969** | **0.9034** | **0.0387** |
| BiRefNet-V2（Swin-L 参考基线） | 312.90 M | 598.0 MB (FP16) | 294.0 ms | — | — | — | — | — | — | — | — |

*\*注：括号内为 `epoch-5` 在 `HRSOD-400` 与 `DIS5K-VD` 上的峰值分数；正式发布的 `v0.1.0` 采用完整 8-epoch 权重以获得最优的域外实拍细发丝与动物胡须软边缘表现。相较 `BiRefNet-V2`，参数量减少 **3.2 倍**，INT8 体积缩小 **5.9 倍**，GPU 推理提速 **2.3 倍**。*

### 2. G6 域外真实实拍照片门禁（41 张高难实拍图，以 BiRefNet-V2 为参考）

| ONNX 文件 | 精度方案 | 体积 | 压缩率 | 41 图 `fgIoU` ↑ | 41 图 `MAE` ↓ | `thin` 细结构 (`≥ 0.50`) | `holes` 镂空孔洞 (`≥ 0.50`) | `core` 主体实心度 (`≥ 0.95`) | `soft` 软边占比 (`≤ 0.05`) | 相对 FP32 漂移 | 门禁结论 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `model.onnx` | FP32 | 390.8 MB | 1.00× | **0.9552** | **0.0152** | **0.5281** | **243/321 (75.7%)** | **0.9852** | **0.0236** | `0` | **PASS** |
| `model_fp16.onnx` | W16A32 | **195.8 MB** | **2.00× (-49.9%)** | **0.9552** | **0.0152** | **0.5283** | **242/321 (75.4%)** | **0.9852** | **0.0236** | `1.3e-5` | **PASS** |
| `model_int8_w8a32.onnx` | 逐通道 W8A32 | **101.3 MB** | **3.86× (-74.1%)** | **0.9551** | **0.0153** | **0.5264** | **246/321 (76.6%)** | **0.9852** | **0.0234** | `5.3e-4` | **PASS** |

### 3. 研究里程碑：`v0.2`（`SpatialPriorEncoder` + `half_head_bias` + `loops=2`）

在 `feature/v0.3-spatial-prior` 分支（尚未合入 `main` 发布）上，从 Stage 1（`512²`，6 epochs）到
Stage 2（`1024²`，8 epochs）端到端协同训练两项可选结构改进与 `--loops 2` 后，公开高细节基准
**DIS5K-VD（470 张）** 相比 `v0.1.3` 显著提升，且额外开销极低（FP32 ONNX 仅 `+1.33 MB` / `+0.34%`，
CUDA 单图耗时 `+9%`）：

| 模型 | Loops | ONNX 体积 | DIS5K-VD `F1` ↑ | DIS5K-VD `IoU` ↑ | DIS5K-VD `MAE` ↓ | DIS5K-VD `grad_MAE` ↓ | 相对 `v0.1.3` 逐图胜负 (`\|ΔMAE\|>0.001`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `v0.1.3`（基线） | 4 | 390.8 MB | 0.8876 | 0.8234 | 0.0362 | 0.01340 | — |
| **`v0.2`（`epoch-5`）** | 2 | 392.1 MB | **0.8916** | **0.8306** | **0.0359** | 0.01302 | 公开 GT 综合峰值 |
| **`v0.2`（`epoch-7`）** | 2 | 392.1 MB | 0.8909 | 0.8300 | 0.0367 | **0.01291** | **231 胜 / 52 负（4.44 : 1）** |

*`1024²` Stage-2 训练提示：在 CubeCL 0.11.x CUDA 后端上建议使用 `--batch 1 --lr 3e-5 --warmup-steps 400`（等效 `--batch 2 --lr 6e-5 --warmup-steps 200`），以避开 `matmul_naive` 的 65,535 网格上限。*

**参数量构成（总计 `97.62 M`）**：`DINOv3 ViT-B/16` 主干 `85.70 M`（1–8 层冻结，9–12 层差分学习率微调）· 参数共享循环解码器 `8.88 M`（4 次循环复用同一组权重）· 6 尺度高频 BiRef 金字塔 `2.69 M` · 空间/类别头 + `ImageNetNorm` + `query_bank` `0.35 M`。

---

## 模型架构

![architecture](docs/architecture.png)

输入 `[0, 1]` RGB 图像进入计算图后分为两路：
1. **语义主路**：经图内 `ImageNetNorm`（`LVD-1689M`）送入 **DINOv3 ViT-B/16** 主干（1–8 层冻结、9–12 层以 `--backbone-lr-scale 0.05` 微调），同时输出最终 patch token 与 **4 个等距中间层特征**（ViT-S/B 取第 `3/6/9/12` 块，ViT-L 取第 `6/12/18/24` 块）；
2. **高频细节旁路**：原始 `[0, 1]` RGB 绕过 `ImageNetNorm`，经冻结解析高频滤波器 `HighFreqFilter`（`RGB + RGB 高通 + 亮度 Sobel Gx/Gy`，共 8 通道）第 0 步即保留 1px 猫须、发丝与镂空边缘。

**单个参数共享循环解码器**执行 4 步迭代（`loops = 4`，回边携带 `adaLN[t]` 步调制与基于上一步粗 mask 的注意力偏置 `bias[t-1]`），将前景查询 `fg_query (FiLM)` 送入 **6 尺度 BiRef 解码器**（`S/32 → S/16 → S/8 → S/4 → S/2 → S`，结合 `ASPP + FiLM`、无损 Space-to-Depth `pixel_unshuffle`、`S/4` 与 `S/2` 并行多空洞率 `d = 1, 2, 4`、全分辨率 `S` 空洞 `d = 2`、语义门控 `ConvSgg`、双分支 `groups = 1` Tensor Core 卷积块以及 `BoundaryRef` 全通道边界残差注意力）。导出图输出三个张量，且**输出分辨率绝不低于输入**：
- `mask logits`（`[1, C, S, S]`，由 `S/4 mask_feat` 精修并上采样至 `S`），
- `alpha matte`（`[1, 1, S, S]`，在 `S` 级原生解码输出全分辨率软透明度），
- `class logits`（`[1, C, C]`）。

显式画出逐步循环抽头（`0..3`）、5 尺度深度监督（`S/32..S/2`）与 4 尺度 GT 门控边缘监督（`S/16..S/2`）的另一视图见 [docs/architecture-alt.png](docs/architecture-alt.png)。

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

### `v0.1.0` 两阶段正式训练配方（`512² → 1024²`）

从 `facebookresearch/dinov3` 获取 `.pth` 预训练主干（`--backbone` 支持 `vit-s` 默认、`vit-b`、`vit-l`）：

```bash
# Stage 1：512x512 预热训练（6 epochs）
cargo run --release --features pytorch,cuda -- train \
    --data data/mix_v3 --backbone vit-b --weights models/dinov3_vitb16_pretrain_lvd1689m.pth \
    --size 512 --mask-grid 64 --num-classes 2 --binary-mask --loops 4 \
    --epochs 6 --batch 4 --lr 1e-4 --unfreeze-blocks 4 --backbone-lr-scale 0.05 \
    --edge-weight 0.5 --augment --aux-sources p3m --source-cap 9421 --out runs/stage1-512

# Stage 2：1024x1024 高频精细微调（8 epochs）
cargo run --release --features cuda -- train \
    --data data/mix_v3 --init runs/stage1-512 --backbone vit-b \
    --size 1024 --mask-grid 64 --num-classes 2 --binary-mask --loops 4 \
    --epochs 8 --batch 2 --lr 5e-5 --unfreeze-blocks 4 --backbone-lr-scale 0.05 \
    --edge-weight 0.5 --augment --aux-sources p3m --source-cap 9421 --out runs/v010-1024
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
| `unfreeze_blocks` | `0` | 保持可训练的末尾主干层数（`v0.1.0` 为 `4`） |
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

仓库源码采用 Apache License 2.0 授权，详见 [LICENSE](LICENSE)。发布在 Hugging Face 上的 `v0.1.0` ONNX 预训练权重遵循 `CC-BY-NC-4.0` 非商业研究许可（继承自研究所用训练数据集与上游 DINOv3 主干权重条款，详见 [docs/MODEL_CARD.md](docs/MODEL_CARD.md)）。
