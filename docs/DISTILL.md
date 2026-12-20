# Distillation plan

Teachers, feasibility, training environment and supervision mapping for distilling two public matting
models into this student.

## Teachers

| model | repository | backbone | input | outputs | weights |
| --- | --- | --- | --- | --- | --- |
| BiRefNet-V2-HRSOD | `ZhengPeng7/BiRefNet-V2-HRSOD` | `dino_v3_l` (from `config.json` `"bb"`) | 1024², ImageNet mean/std | segmentation logits | `model.safetensors` (transformers `BiRefNetV2`), ONNX fp32/fp16/int8 |
| BEN3 | `PramaLLC/BEN3` | DINOv3 ViT-B/16, `facebook/dinov3-vitb16-pretrain-lvd1689m` | 1024² | 3 outputs (`num_outputs: 3`) | `ben3.pth` + `ben3.py` (torch ≥ 2.1, transformers ≥ 4.56) |

Both teachers are DINOv3 with patch-16 tokens at 1024², so their token grids match the student
backbone grid and feature-level terms are possible, not just output matching.

## Feasibility

- Both teachers run in the same training regime: distillation consumes teacher outputs, not ground
  truth, so one image set feeds both.
- The two targets are not interchangeable. HRSOD is salient-object detection: binary-ish mask.
  BEN3 is matte-oriented with three outputs. Mapping is one teacher per student head.
- Two execution modes:
  1. **Cached targets** (default). Each teacher is run once over the dataset, outputs are stored at
     512² per image, training reads the cache. No VRAM coupling and the busy training GPU is untouched.
  2. **Online joint step**. Feasible only one teacher at a time: the sibling's 35 M lite teacher
     already peaks near 2.0 GB, and a full `dino_v3_l` teacher at 1024² is several times larger,
     so two full teachers plus the student do not fit the 16 GB card. Alternate teachers per
     epoch, or cache one of them.

## Training environment

Distillation experiments used a private CUDA host. Host-specific paths and network configuration are
not part of this repository; use a CUDA 12.4 container with the repository mounted at `/work` and the
dataset roots mounted at `/data`.

## Reuse from the sibling matting project

The sibling project already ran distillation on the same training host and left code, data and
measured recipes. Copy them instead of rebuilding.

| asset | path | use here |
| --- | --- | --- |
| distillation losses | `loopxdino/distill.py` | `kd`, `edge`, `conf`, `band`, `hybrid` modes ready to port |
| teacher loop | `scripts/train_distill.py` | online teacher/student step, `--teacher` selector, records episode JSON |
| teacher bench | `scripts/bench_teacher.py` | verifies a teacher reproduces its published numbers before use |
| dataset fetchers | `scripts/fetch_aim500.py`, `fetch_alpha.py`, `fetch_bg.py`, `download_voc.py` | re-download the same pools |
| dataset cache | `<data-root>/aim500` | AIM-500, 500 GT alpha pairs |
| HF dataset cache | `nobg/aim-500`, `nobg/am2k-rgba`, `nobg/p3m-10k`, `bghira/bg20` | matting pairs and backgrounds already on disk |
| measured recipe | `docs/S3_DISTILL_ROUND1.md` | band-weighted KD, `kd 0.5`, boundary band ×4 |
| teacher analysis | `docs/TEACHER_MODEL_AND_DISTILL.md` | BEN3 open weights are the generator only; candidate variance as pixel weight |

Measured on this hardware (AIM-500, 512², T=2, 6 epochs, bf16, batch 4): band-weighted KD against
a lite BiRefNet teacher gave SAD 0.18845 against a GT-only baseline of 0.20310 (−7.2%). Confidence
masking reached −2.6%, hybrid was flat. Adopt `band` as the default mode; treat `conf` and
`hybrid` as ablations.

## Reuse constraints

- Online teacher costs VRAM: the sibling's lite teacher (35 M) peaks near 2.0 GB, and it is the
  configuration that fit 16 GB. A full `dino_v3_l` BiRefNet-V2 teacher at 1024² is several times
  larger, so two full teachers in one step do not fit the 4080 SUPER. Run teachers one at a time.
- Teacher facts that change the plan: BEN3's open release is the three-candidate generator; its
  MHFNet fusion stage is closed, so its ceiling is the 0.8915 wF single-candidate number, not
  0.9054. The three candidates give a per-pixel variance that is free supervision weight.
- Dataset downloads use the environment's configured HF endpoint; the sibling script documents the
  same requirement.

## Teacher runtime (verified 2026-12-08)

A CUDA 12.4 PyTorch base image with `onnxruntime-gpu==1.20.0`, `transformers==4.56.0`,
`opencv-python-headless`, and `pillow` was used. Run the container with the NVIDIA runtime.

Pinned versions are load-bearing:

- `onnxruntime-gpu` must be the CUDA 12 build (1.20.0). Latest (1.32) wants CUDA 13 and silently
  falls back to CPU at 18 s/image.
- Its CUDA provider also needs the bundled torch libraries on `LD_LIBRARY_PATH` before the process
  starts: `/usr/local/cuda/lib64:/usr/lib/x86_64-linux-gnu:$SITE/nvidia/*/lib`. Setting it inside
  Python is too late; the dynamic loader reads it at exec.
- `transformers==4.56.0`: 5.x renames the ViT layers to `encoder.model.layer.*`, so `BEN3`'s
  checkpoint fails `strict=True` load with hundreds of missing keys.

Measured on the 4080 SUPER: BiRefNet-V2-HRSOD fp16 ONNX ≈ 0.3-0.6 s/image, BEN3 ≈ 0.42 s/image.
Teacher agreement on HRSOD `train_00000`: BiRefNet foreground 0.2060, BEN3 0.2048, GT mask 0.2066.

## Supervision mapping

| student head | teacher | target | loss |
| --- | --- | --- | --- |
| mask logits | BiRefNet-V2-HRSOD | `sigmoid(teacher logits)` at 512² | BCE + Dice, boundary-weighted |
| alpha logits | BEN3 | matte channel of the three outputs | BCE + L1 |
| optional features | both | patch tokens on the 16-grid, projected to the teacher width | cosine |

Cache layout, one directory per teacher:

    targets/<teacher>/manifest.json        # teacher repo, revision, input size, normalisation
    targets/<teacher>/<stem>/mask.f32      # 512x512 float32, sigmoid applied
    targets/<teacher>/<stem>/alpha.f32     # BEN3 only

Training reads the cache through `--mask-targets` and `--alpha-targets` (per-split directory of
`<stem>.f32`); `--distill-weight` (default 0.5) scales both terms and `--band-weight` (default 4.0)
weights the teacher band. `--binary-mask` maps mask values above 127 to class 1, which is what the
HRSOD 8-bit masks need. The mask term supervises channel 1 of the mask head (foreground); the alpha
term supervises the alpha head.

## Measured teacher disagreement and the reliability gate (2026-12-11)

The BEN3 planes are not a faithful foreground reference on part of HRSOD. Comparing every cached
native-1024 test plane against the 8-bit GT mask (`plane > 0.5` versus `mask > 127`, 400 images):

| subset | images | teacher IoU against the mask |
| --- | --- | --- |
| agreement (IoU >= 0.9) | 298 | 0.962 |
| disagreement (IoU < 0.9) | 102 | **0.549** |

A quarter of the set is a teacher that claims whole objects the annotation denies (a duck standing on
its plate, a plate of pastries treated as one object). Distilling against those planes transfers the
error, which is what `--teacher-reliability` exists for: teacher pixels that claim foreground the mask
denies keep weight `1 - over * (1 - reliability)` on the distillation term, under-claims are left alone.

A/B on the same data, same init, same schedule (1024², batch 1, four blocks, `--distill-weight 0.5
--band-weight 4.0`, 399-image protocol, `eval --val-frac 1.0`):

| model | hard subset, fgIoU | easy subset, fgIoU | full set, fgIoU | full set, alphaMAE |
| --- | --- | --- | --- | --- |
| pre-public build (`uf4-1024-duts1610`, no distillation) | 0.8653 | 0.9458 | 0.9283 | 0.0427 |
| new architecture, ungated (dual ep4) | 0.8488 | 0.9465 | 0.9251 | 0.0402 |
| new architecture, `--teacher-reliability 0.5` (gate ep3) | **0.8664** | **0.9476** | **0.9300** | **0.0415** |

The gate moves almost the whole hard subset (+1.76 fgIoU points) and barely touches the easy subset
(+0.11), which is why the pooled number understates it. Ungated distillation was *worse* than no
distillation at all on the hard subset (-1.65 points against the pre-public build); gated distillation
passes it.

### Selection rule that follows from this

`alphaMAE vs teacher` must not be used to choose a checkpoint on the disagreement subset: on those
images the teacher is the wrong reference, so a better mask scores worse against it (gate ep3 measures
0.1318 there against 0.1266 ungated, while gaining 1.76 fgIoU points). Select on `fgIoU` against the
mask everywhere and on `alphaMAE` against the teacher only inside the agreement subset, or report the
two subsets separately as above.

## Acceptance

Gate G6, once a dataset is fixed:

1. the manifest revision and the per-file SHA-256 match the cache that trained the checkpoint;
2. student against teacher agreement on a held-out split: mask IoU and alpha MSE thresholds;
3. `--min-miou` on GT when GT exists.

A release that ships distilled weights needs a model card: dataset, class list, teacher revisions,
`config.json`, checksums.

## Open items

- Datasets: alpha head uses AIM-500 (`<data-root>/aim500`), with
  `nobg/am2k-rgba` and `nobg/p3m-10k` cached for scale-up. Mask head uses HRSOD, fetched by
  `scripts/fetch_hrsod.py` (dataset `nobg/HRSOD`: train 1610, test 400, CC-BY-NC-4.0) into
  `/data/hrsod/{images,masks}/{train,test}` on the training host.
- Container networking: the pytorch image needs `--network host`; default bridge DNS fails to
  resolve on this host.
- **Dataset licence**: `nobg/HRSOD` is CC-BY-NC-4.0, so a checkpoint distilled against HRSOD
  targets carries a non-commercial restriction. Decide before publishing weights: keep HRSOD for
  research runs, or train the shipped student on permissive data only and keep HRSOD for internal
  comparisons.
- Output: `<data-root>/hrsod/{images,masks}/{train,test}` — 1610 train + 400 test pairs, 1024×1024,
  images as JPEG q95, masks as 8-bit PNG with values {0, 255}, 2.0 GB total. Some source masks
  arrive as truncated TIFF reads (PIL warning); verify a sample before training. `HF_DATASETS_CACHE`
  lets the fetch reuse the existing cache.
- BEN3 output order (alpha, foreground, error map) must be read off `ben3.py` after download.
- Whether HRSOD-only images are enough for the alpha head, or matting images are required for
  BEN3 targets to be meaningful.
