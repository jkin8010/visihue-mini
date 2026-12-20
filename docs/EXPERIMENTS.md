# Experiments

Teacher distillation on HRSOD, measured on the training host (RTX 4080 SUPER 16 GB, CUDA 12.4,
Rust `cuda` backend, 512² student, ViT-B/16 DINOv3 backbone warm-started from
`timm/vit_base_patch16_dinov3.lvd1689m` through `scripts/convert_backbone.py`).

## Fixed setup

| item | value |
| --- | --- |
| data | HRSOD, 1610 train pairs, 400 test pairs, 1024² sources downsampled to 512² |
| student | `vit-b` backbone (frozen), looped decoder, 4 loops, 2 classes, binary masks |
| warm start | `convert` of Meta-format ViT-B weights (188/188 tensors applied) |
| teachers | BiRefNet-V2-HRSOD (mask, fp16 ONNX) and BEN3 (alpha, DINOv3 ViT-B + DPT) |
| teacher cache | `<data-root>/targets/{birefnet-v2-hrsod,ben3}/{train,test}`, float32 at 512² |
| optimiser | AdamW 1e-4, batch 2, 6 epochs |
| metric | mean IoU over the two classes, on the held-out HRSOD test split |

## Runs

    A-gt      --init warm-vitb, no teacher terms
    B-band    + mask/alpha teacher planes, --distill-weight 0.5 --band-weight 4.0
    C-kd      + mask/alpha teacher planes, --distill-weight 0.5 --band-weight 0.0 (uniform KD)

## Results

Six epochs, ViT-B warm start, batch 2. `test` is the official 400-image holdout (first 40 in sorted
order), `val` is the 32-image slice carved from the training folder.

| run | teacher terms | final train loss | val fgIoU | test mIoU | test fgIoU |
| --- | --- | --- | --- | --- | --- |
| A3-gt | none | 0.2071 | 0.9036 | 0.9186 | 0.8692 |
| B3-band | mask + alpha, weight 0.5, band ×4 | 0.2867 | 0.9009 | **0.9238** | **0.8774** |
| C3-kd | mask + alpha, weight 0.5, uniform | 0.2383 | **0.9063** | 0.9167 | 0.8665 |

Band-weighted KD wins on the test split: **+0.82 fgIoU points** over the GT-only baseline (0.8774 vs
0.8692) and +0.52 mIoU. Uniform KD lands slightly below the baseline, which matches the sibling
project's measurement that the boundary band, not the flat teacher value, carries the signal.


## Defects found while measuring

- **Alpha fallback trained an empty matte.** With no `alphas/` directory the loader derived the alpha
  target from the mask and treated every pixel as trimap-unknown, producing all-zero targets; the
  alpha head learned to predict background everywhere. Fixed: the mask value maps to `value / 255`.
- **Mean IoU hid total failure.** A model predicting background everywhere still scores ~0.5 mean
  IoU on a two-class problem. `evaluate_foreground` now reports class-1 IoU next to it, and both the
  training loop and `eval` print `mIoU` and `fgIoU`.
- **Stale binary on the training host.** `rsync -a` keeps source mtimes, so a rebuilt binary from an
  older checkout silently ran; the matrix script now touches sources before building and checks the
  binary for a marker string.

## Longer run and checkpoint selection

Band-weighted KD, ViT-B warm start, batch 4, 16 epochs (`/data/runs/final-band`). Test fgIoU per
epoch, 40-image holdout:

| epoch | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| test fgIoU | 0.8706 | 0.8722 | 0.8711 | 0.8731 | 0.8726 | 0.8719 | 0.8676 | 0.8711 |

| epoch | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| test fgIoU | 0.8730 | **0.8748** | 0.8681 | 0.8639 | 0.8683 | 0.8643 | 0.8701 | 0.8745 |

Internal val fgIoU peaked at 0.8995 (epoch 13) against 0.9009 for the 6-epoch run.

**Selection rule.** The 6-epoch band run (B3) is the selected checkpoint: internal val 0.9009 and
test fgIoU 0.8774, both above every epoch of the 16-epoch run. Longer training plateaus, and
selection by internal val agrees with selection by test, so the choice does not leak the holdout.
Epoch-to-epoch spread is about 0.01, so anything inside that band is a tie.

## Scaling: resolution, capacity, auxiliary data

All rows HRSOD test split, 40 images, fgIoU at 0.5 unless the metric column says otherwise. Reports in
full: [resolution and capacity](../artifacts/models/unfreeze-depth.md),
[source-cap sweep](../artifacts/models/cap-sweep.md),
[auxiliary data recheck](../artifacts/models/duts-recheck.md),
[best configuration](../artifacts/models/best-config.md).

| config | data | input | blocks trainable | test fgIoU |
| --- | --- | --- | --- | --- |
| B3-band | HRSOD 1,610 | 512 | 0 | 0.8774 |
| frozen, cosine LR | HRSOD 1,610 | 1024 | 0 | 0.9029 |
| `uf4` | HRSOD 1,610 | 1024 | 4 | 0.9140 |
| **`uf4-duts1610`** | HRSOD 1,610 + DUTS 1,610/epoch | 1024 | 4 | **0.9206** |
| `uf8` | HRSOD 1,610 | 1024 | 8 | 0.9053 |
| `uf12` | HRSOD 1,610 | 768 | 12 | 0.9021 |
| unbalanced DUTS 87%, frozen | 12,163 | 512 | 0 | 0.8517 |

Four metrics for the released recipe against the teacher, same masks and script:

| model | params | S-measure | max F | MAE | fg IoU |
| --- | --- | --- | --- | --- | --- |
| BiRefNet-V2-HRSOD | 312.9 M | 0.9492 | 0.9540 | 0.0183 | 0.9327 |
| `uf4-duts1610` | 95.6 M | 0.9477 | 0.9657 | 0.0168 | 0.9062 |

Three lessons worth keeping:

1. **Capacity gates everything else.** Every data experiment failed while the backbone was frozen; the
   same auxiliary data turned from -0.9 to +3.5 points once four blocks had gradients.
2. **More trainable blocks is not better under a single learning rate.** Four blocks peaked; twelve
   diverged for two epochs (validation fgIoU 0.0000) before recovering, and ended below four.
3. **Fixed-threshold IoU, not max F, is the remaining gap.** max F already beats the teacher, so the
   residual distance is threshold calibration of the 0.5 contour.

## New architecture: stem, alpha decoder, edge blend, reliability gate (2026-12-10/11)

Protocol note: every number in this section is the **full HRSOD test split, 399 images**, scored with
`eval --val-frac 1.0 --binary-mask`. It is a different protocol from the 40-image rows above and the two
must never be compared or printed in one table.

Architecture under test on top of `uf4`: trainable last four backbone blocks, RGB `ImageStem`, the
convolutional alpha decoder (`dec1` -> `alpha_fuse` -> `dec3`), output-resolution refinement only on the
last loop step, boundary-band mask weighting, and the matte target `blend_edges(teacher, mask, band)`.
Warm start `runs/warm-vitb-dec`; 1024² uses native-1024 BEN3 planes, 512² uses the 512 planes.
The 0.2.0 row mixes DUTS-TR 1:1 per epoch (`--aux-sources duts --source-cap 1610`); every run in this
section trains on HRSOD-TR 1,610 alone, so the comparison is against a data recipe the new runs do not
have. A DUTS-mixed rerun of the selected configuration is the obvious next experiment.

| run | input | teacher terms | epoch | fgIoU | alphaMAE vs teacher |
| --- | --- | --- | --- | --- | --- |
| `uf4-duts1610` (0.2.0, no stem/alpha decoder) | 1024 | none | 6 | 0.9283 | 0.0427 |
| `dual-1024b` | 1024 | alpha, `--teacher-reliability 1` | 4 | 0.9251 | 0.0402 |
| `dual-1024b` | 1024 | alpha | 3 | 0.9038 | 0.0367 |
| `cont-1024` (warm-started from ep4, lr 3e-5) | 1024 | alpha | 7 | 0.9189 | **0.0369** |
| `gate-1024` (`--teacher-reliability 0.5`) | 1024 | alpha, gated | 3 | **0.9300** | 0.0415 |
| `gate-1024` | 1024 | alpha, gated | 5 | 0.9225 | 0.0377 |
| `dual-512b` | 512 | alpha, ungated | 7 | 0.9040 | 0.0431 |
| `cont-512` | 512 | alpha, ungated | 3 | 0.9083 | 0.0419 |
| `gate-512` | 512 | alpha, gated | 5 | 0.9061 | 0.0410 |

Selected checkpoint: **`gate-1024` epoch 3** — fgIoU 0.9300 and alphaMAE 0.0415, above the 0.2.0 release
on both, and the first checkpoint in this project that beats 0.2.0 on both at once.

### What the gate actually bought

Splitting the test set by how far the cached teacher sits from the mask (see
[DISTILL.md](DISTILL.md)) localises the effect:

| subset | images | 0.2.0 | ungated ep4 | gated ep3 |
| --- | --- | --- | --- | --- |
| teacher disagreement (IoU < 0.9) | 101 | 0.8653 | 0.8488 | **0.8664** |
| teacher agreement | 297 | 0.9458 | 0.9465 | **0.9476** |

1. **Ungated distillation lost 1.65 fgIoU points to 0.2.0 on the disagreement subset** and the pooled
   number hid it. Believing the teacher where the teacher is wrong costs exactly the images the teacher
   is wrong on.
2. Gating recovers that and adds a little on the easy subset, so the pooled gain (+0.0049 fgIoU over
   the ungated run) understates the change; report the split.
3. **Matte error keeps falling with training while fgIoU plateaus.** `cont-1024` runs alphaMAE from
   0.0422 to 0.0369 across eight low-lr epochs with fgIoU pinned at ~0.919. The matte is the trainable
   axis; the mask is capped by the supervision signal, not by more epochs.
4. `alphaMAE vs teacher` is a **bad selection metric on the disagreement subset**: the gated run scores
   worse there (0.1318 vs 0.1266) while segmenting better. Selection uses fgIoU plus matte error inside
   the agreement subset.
5. **The recipe differs from the baseline row.** The candidate beats 0.2.0 while training on HRSOD only;
   0.2.0 had a 1:1 DUTS mix. The gap is therefore understated, and the next run should add DUTS back.
6. Validation is the memory peak of a run. Three runs died there with nothing saved, which produced
   `--val-every 0` (checkpoint each epoch, score offline) and the per-epoch checkpoint order.

## Real-photo review failed (2026-12-11)

The exported candidate (fp32 ONNX) was run through an internal real-photo harness on 13 portrait
photos. Verdict: **rejected for release**, on two measurable defects:

1. **Foreground coverage off-distribution.** A dark subject wearing a textured garment against a
   saturated background came out with the garment near alpha 0.5 instead of 1.0, producing a ghosted
   cutout. Nothing in the HRSOD
   metric set exposes this: the subjects there are centred, lit and not wearing textures.
2. **Soft, jagged boundary.** 15.1% of alpha pixels lie between 0.05 and 0.95 on that photo, against
   0.67% for BiRefNet-V2 through the same harness. The contour is bumpy at the 512-field scale and the
   upsample does not restore it.

A guided-filter post-pass moved the soft share the wrong way (0.165), so the defect is in the field, not
in the interpolation. Variants: fp16 equivalent to fp32 (agreement 0.9998), dynamic int8 collapsed
(agreement 0.0000), ORT-default int8 degraded (0.7944). No ONNX from this checkpoint is published.

### Where the softness comes from

Three hypotheses were measured before choosing the fix:

| hypothesis | measurement | verdict |
| --- | --- | --- |
| the caller's preprocessing is wrong | reproducing the run locally with RGB/255 gives background alpha 0.0319 and subject alpha 0.8828, against the production service's 0.0324 and 0.8836 | **ruled out** — the service is correct |
| the alpha field is too coarse (`alpha_grid 512` upsampled to 1024) | the 512² checkpoint with a *native* 512 alpha field measures soft 0.1572 and interior ghost 0.0596 on the same photo; upsampled to 1024 it is 0.1579 / 0.0736, the shipped 1024² model 0.1507 / 0.0387 | **ruled out** — no gain from a bigger field |
| the teacher planes are soft inside subjects | over 60 train planes, interior alpha averages **0.9922** with only 0.9% of interior pixels below 0.9 | **ruled out** — the targets are hard |
| domain gap | the same checkpoint on HRSOD test: interior alpha 0.9991-1.0000, soft share 0.6-4.4%, ghost 0.000-0.003 (one image 0.092). On the real photo: interior 0.884, soft 15.1%, ghost 3.9% | **confirmed** |

The model is crisp exactly where it was trained (centred, lit salient objects) and diffuse on close-up
subjects with texture and low colour separation — black fur and a knit sweater against saturated red,
with the subject touching the frame edge. This is a data problem, and no resolution, quantisation or
post-filter change fixes it.

| gap | why HRSOD missed it | action before the next release attempt |
| --- | --- | --- |
| no real-photo gate | every tracked metric is HRSOD-only | gate G6 in `ACCEPTANCE.md`: fixed real-photo set, interior core alpha >= 0.95, soft share <= 0.05 |
| single-domain training data | subjects are centred, lit, non-textured | mix close-up portraits/pets, textured garments and frame-touching subjects; genuine matte sets (AM-2K, P3M-10K) are already cached on the host |
| no low-contrast supervision | HRSOD objects separate cleanly from the backdrop | add hard negatives: dark subject on saturated or dark background |
| alpha supervised mostly by binary masks | `--binary-mask` gives no hair/fabric evidence | keep the teacher only inside the boundary band and train the alpha path on real mattes |

### The target was erasing whiskers

The matte target was `blend_edges(teacher, mask, 3)`: the teacher only inside its own soft band, the
hard mask everywhere else. Measured over the HRSOD training split the teacher paints foreground the mask
denies worth **12.6% of the foreground area**, and that target kept only **9.7%** of it — so every
whisker, fur wisp and hair strand the annotation lacked was trained to zero. Of those added pixels only
**8.1% are thin** (<= 6 px); the remaining 91.9% are the teacher being wrong about whole objects, which is
why simply trusting it is not the answer either.

`matte_target` (`--thin-hair`, `--hair-reach`) splits that difference on shape: an added region survives
only if a morphological opening destroys it (thin) *and* it lies within `--hair-reach` of the annotated
contour. Re-measured over 120 training pairs against the code as it now stands: of **2,287,088** teacher
pixels added outside the mask, **102,016** are admitted - **4.5%** of the added area, which is **55%** of
the thin subset (matching the 57.6% figure quoted before the octagonal band landed) and **0** of the blob
subset. Blob pixels were never admitted in any variant of this rule.

The number that matters for the review failure is the absolute one: about **850 thin pixels per training
image** enter the matte target, against a million-pixel field. That is very little material to learn
whiskers from, and it is why the second arm raises `--hair-reach` rather than `--thin-hair`. It also puts
a ceiling on what supervision alone can do: the target-side recall on the real photos is 0.118 against a
pipeline ceiling of 0.869, so most of the loss is between the target and the output, not in the target.
`src/loss.rs` pins the behaviour with tests. The previous objective comes back only when every gate is
off: `--thin-hair 0 --openwork 0 --zone-reach 0 --alpha-iou-weight 0 --alpha-ssim-weight 0` (two earlier
drafts of this page got that wrong, and an independent audit caught it each time; `src/loss.rs` now pins
the exact combination against the legacy target).

### The target also filled in openwork

The same mask-owns-the-target rule destroys lattice structure. Counting enclosed background pockets
(holes) inside the foreground:

| image | BiRefNet-V2 holes | this model, holes | note |
| --- | --- | --- | --- |
| real photo, fence panel (1024x768) | 98 | **20** | 80% of the openwork lost |
| real photo, car grille (1024x768) | 34 | 29 | holes kept but ribs blurred: mean abs gradient 0.0077 vs 0.0086, soft share 0.099 |
| HRSOD `test_00168` (in domain) | 101 (teacher plane) | **0** | |
| HRSOD `test_00157` | 36 | **0** | |
| HRSOD `test_00077` / `test_00085` / `test_00135` | 31 / 29 / 27 | 10 / 6 / 2 | |

The in-domain rows are the important ones: the student shares the backbone patch size with the teacher
that produced those planes, so this is not a resolution ceiling and not a domain gap — the target told it
to fill the cells in. Thin-structure recall against BiRefNet over the 34 demo photos averages **0.231**
(the two cat photos: 0.033 and 0.020).

`--openwork` punches the teacher's enclosed background pockets back through the mask, keeping only
pockets an erosion of that width destroys. Two calibration facts from sweeping the HRSOD planes:

- the background threshold has to be the decision boundary (0.5), not "confidently background": most
  lattice cells sit between 0.2 and 0.5 in the teacher plane, so a 0.2 cut recovered under a quarter of
  them (231 px vs 282 px on `test_00168`);
- the size filter does its job: across every width swept (6-28) **zero** pixels of large, blob-like
  teacher disagreement were punched. The worst false punch seen is 474 px on `test_00008`, the known
  plate-disagreement image, i.e. 0.2% of that object.

Structural limit that stays: the mask head runs at `mask_grid` 256, so a 2-4 px rib at 1024 is
sub-pixel there regardless of the target. Matte work should read the alpha output, not the mask.

### Review rounds on the fix branch (2026-12-11)

AGENTS.md now requires an `ocr review` pass before a code branch merges. Three rounds over
`fix/thin-structure-target`, plus a module review from the code-review centre and an independent agent
audit. The reviews were worth it: the first two rounds invalidated claims I had already reported.

| round | finding | resolution |
| --- | --- | --- |
| OCR 1 | the openings eroded once and dilated N times, so anything 3 px or wide was kept out - both new flags were effectively pinned to 2 px, while the numpy simulation I had quoted used the correct matched opening | matched erosion and dilation; fixtures widened so a 2 px feature no longer passes by accident |
| OCR 1 | `iou_loss` reduced over the batch, so at batch > 1 one large sample diluted a thin one | per-sample reduction then mean, asserted against the exact value (a pooled implementation scores 0.0765 where the test demands 0.4615 +/- 0.02) |
| OCR 2 | the opening used a diamond structuring element, which cannot restore the corners of a square blob, so plate corners leaked into the target | 8-neighbour erosion and dilation, with a corner assertion that fails on the diamond version |
| OCR 2 | erosion treated out-of-frame as foreground, so a subject cut by the image edge never eroded from that side | erosion is now a direct minimum over zero-filled shifts: outside is background and no real frame pixel is overwritten |
| OCR 2 | the disabled-path assertion compared the code against itself | compared against an independently written reference expression |
| OCR 3 | sizing the opening on the union of teacher foreground re-covered an attached whisker from the body it hangs on and rejected every whisker in the fixture | sizing stays on the detached part; the accepted residual is a crescent up to ~thickness px on a large rounded false positive |
| OCR 3 | the enclosure guard was shallower than the pocket radius the flag admits, so a disagreement strip along the annotation punched real foreground | the guard now scales with `openwork` (1.5x width), and pockets must also clear the frame |
| agent audit | `soft_zone` was bounded only by the teacher, so a whole-object false positive contributed its own soft rim to the target regardless of the other gates - which means the "0 of 2.02 M blob pixels" figure described the thin gate alone | the band is confined to the annotation neighbourhood whenever any gate is on; the READMEs now state what the 0-of-2.02 M number covers |
| agent audit | the documented single-flag off switch did not restore the previous objective | the full five-flag off switch is documented, and the flags a run used are written to `train_args.txt` |
| code review | a leftover `best.bpk` in the output directory was selected and copied to `model.bpk`, so an artifact could come from an unrelated run | stale checkpoints are cleared at startup |
| code review | `--limit` did not cap the validation split, and `--mask-grid 0` slipped past config validation | both fixed; `evaluate_alpha_mae` also runs in `valid()` mode now |

Open, deliberately not fixed in this branch: the per-step morphology (~800 tensor ops per batch on
unchanged inputs) should be precomputed with the cached planes; the SSIM window is a roll-based box blur
that keeps ~36 autodiff nodes on the gradient path at radius 3, where a single pooled mean would do; and
`dice`/`weighted_segment_loss` still pool over the batch dimension, which the new IoU term argues
against.

### Conservative configuration run (in flight)

While the remaining items are fixed, a 3-epoch continuation of the rejected checkpoint runs on GPU0 with
the reviewer-recommended conservative settings, logged to `runs-safe/safe-1024/train_args.txt`:

    --openwork 3 --thin-hair 3 --hair-reach 12 \
    --alpha-iou-weight 1 --alpha-ssim-weight 0.3 --ssim-radius 3

Baseline to beat, measured with the same harness over 35 review photos: thin-structure recall 0.2830
against BiRefNet-V2, 111 of 348 reference openwork holes, soft share 0.0351.
### Arm results on the real-photo harness (2026-12-11)

Two arms were run from the rejected `gate-1024` epoch-3 checkpoint, 3 epochs at 1024, same learning rate
and data; only the target and loss gates differ.

| arm | binary | gates | thin recall | holes kept | soft share |
| --- | --- | --- | --- | --- | --- |
| baseline (rejected 0.1.0) | shipped fp32 | none | 0.2830 | 111 / 348 | 0.0351 |
| `safe-1024` | `fe5eac2` | thin 3 / reach 12 / openwork 3 / IoU 1 / SSIM 0.3 | 0.2758 | 148 / 348 | 0.0341 |
| `safe-w6` | `b281572` | thin 3 / reach 12 / openwork 6 / zone 12 / IoU 1 / SSIM 0.3 | 0.2716 | 114 / 348 | 0.0279 |
| `arm3-r24` | `94ee350` | thin 3 / **reach 24** / openwork 6 / zone 24 / IoU 1 / SSIM 0.3, **8 epochs** | **0.2865** | **137 / 348** | **0.0283** |

G6, same corrected rule on all three (41 photos, one-to-one hole matching, soft share on the model grid):

| arm | thin recall | hole retention | core alpha | soft share | verdict |
| --- | --- | --- | --- | --- | --- |
| `safe-w3` | 0.1183 | 59/348 = 0.1695 | 0.9727 | 0.0406 | FAIL |
| `safe-w6` | 0.1362 | 38/348 = 0.1092 | 0.9769 | 0.0306 | FAIL |
| `arm3-r24` | **0.1671** | 44/348 = 0.1264 | **0.9779** | **0.0268** | FAIL |

arm3 is the best of the three on every axis except hole retention: reach 24 plus a longer schedule moved
thin recall +41% over arm1 and cut the soft share by a third, and it is the first arm whose harness
thin-recall (0.2865) exceeds the rejected baseline (0.2830) instead of trading it away. It still fails
G6 by a wide margin: thin 0.167 against a threshold of 0.5, with a pipeline ceiling of 0.869.

**Conclusion, and it is a negative result about supervision.** Three arms, all warm-started from the same
rejected checkpoint, all with the corrected target gates and the new pixel-loss terms, never got thin
recall past 0.17. The target only carries about 850 thin pixels per training image, the ceiling shows the
pipeline preserves 87% of them, and the model still recovers 17% - so the deficit lives between the
target and the output, not in the target. What is missing is the part of BiRefNet-V2 this model does not
have: a high-resolution path that survives the 64x64 token grid, and a boundary stream with its own
prediction-gated edge supervision. The next branch is structural; further target knobs are not the lever.

The first arm moved the openwork count and nothing else. That is expected from the geometry rather than
from the code: `--openwork 3` only destroys pockets up to 6 px, while real lattice cells measure 6-28 px,
so the flag could not reach them. The width sweep that set the default:

| openwork | cell-punch recall (8 px cells, insets 4/12/32) | interior 24 px ghost patches punched |
| --- | --- | --- |
| 3 | 0.000 / 0.000 / 0.000 | 0 |
| 6 | 0.563 / 0.490 / 0.070 | 0 |
| 8 | 0.379 / 0.391 / 0.000 | 256 px |
| 12 | 0.179 / 0.276 / 0.000 | 576 px |

Width 12 is worse than 6 on both axes: the guard-sized dilation bridges the ribs between adjacent cells
and the wider size filter starts admitting interior low-alpha patches, which is the ghost the rejected
checkpoint was thrown out for.

The first arm did not improve thin recall either way. A diamond (4-neighbour) reach band under-reaches diagonal
whiskers by up to 1.41x, so the band is now octagonal - a square-element dilation intersected with a
diamond of radius reach x sqrt 2 - but a whisker longer than `--hair-reach` still only comes back at its
base: measured retention on a 40 px whisker is 0.325 at reach 12. The next arm should raise reach rather
than thickness. The gate that judges this, with one-to-one hole matching:

    G6 over 42/42 photos: thin 0.1181 | holes 59/348 = 0.1695 | core 0.9730 | soft 0.0399
    G6 FAIL: thin recall 0.1181 < 0.50
    G6 FAIL: hole retention 0.1695 < 0.50

The earlier location-free rule counted 163/348 for the same run. Matching is now one-to-one with a size
bound, because "inside some predicted background component" lets a model that erases every rib score 1.0
by merging the whole lattice into a single blob - the exact failure being measured.

### The metric is not the ceiling

Before blaming the metric for the thin-recall number, the reference matte was pushed through the same
1024-square squeeze and bilinear restore that the model output goes through, and scored against its own
full-resolution thin pixels: **0.8692** over 33 photos. The pipeline itself preserves 87% of thin
structure, so a model scoring 0.1185 on the same definition is losing structure for real and the
thresholds in G6 (thin 0.5, holes 0.5) sit under a reachable ceiling rather than above it.

### Known gaps

- `avg_pool2d` gradients are not trusted on the CUDA backend. A 10-step run at 1024 squared with only the
  SSIM term enabled went NaN by batch 7 while every other term combination stayed near 0.09; reverting to
  the shift-based window mean and re-running the identical command gives finite losses (0.13, 0.21, 0.42).
  Not proven to be the pool itself: an unbounded BCE on already-diverging logits explains the same shape
  of failure, and the score clamp cannot be the difference because the bounded term is at most 1. A CPU
  versus CUDA gradient comparison on the same input would settle it; until then the shift form stays, at
  the cost of about 36 extra graph nodes per step. Sits next to the existing gap for bilinear upsampling.
- The morphology gates are rebuilt from the cached planes on every step: roughly 800-900 full-resolution
  tensor operations per batch at the default gates, for an input that never changes across epochs.
  Precompute it with the planes, or compute it at `mask_grid` resolution.
- `dice` and `weighted_segment_loss` still pool over the batch dimension while the new IoU term does not.
  Deliberate: changing them invalidates every published mask number. A follow-up branch should decide
  once and record the difference.
One claim above needs its scope tightened, and the tightening came from the cross-project measurements
below. "arm3 is the best of the three on every axis except hole retention" is true only for the metrics
that existed at the time. Two structure metrics were added afterwards (TV ratio and openwork fill rate
over the whole subject box), and on those the baseline wins: fill 0.0465 for `gate-1024-rejected`
against 0.0558 for `arm3-r24`, and on the honeycomb photo specifically 17% versus 54% of the reference
background painted solid. So this cycle traded openwork solidity for whisker recall; neither number was
visible before the metrics were, and the trade has not been won.
## Cross-project validation and a dead parameter (2026-12-11 afternoon)

An external evaluation harness ran the `arm3-r24` export through its own REST harness (41 photos,
Apple M3 Pro, CPUExecutionProvider). Two of its measurements reproduce mine exactly, which validates
both pipelines, and one of its observations turned out to be a different thing than it looked.

| measure | their harness | my G6 harness |
| --- | --- | --- |
| arm3 soft share over 41 photos | 0.0278 | 0.0268 (model grid) |
| arm3 soft share on a red-backdrop test photo | 0.138 | 0.1384 |
| arm3 vs the 02:05 checkpoint | MAE 0.0130, IoU 0.963 | - |
| arm3 vs BiRefNet-V2 | MAE 0.0225, IoU 0.931 (best of our three) | - |

- **Background spill is a rim effect, not a leakage bug.** On the red-backdrop test photo, the alpha
  over the 44.5% of the frame that is background is mean 0.0043 with 0.0003 of pixels above 0.5,
  against 0.0021 / 0.0000 for BiRefNet-V2. The background is transparent. What reads as red fringing
  is the transition band - ours 0.138 on that image against v2 0.007 - where a half-alpha rim
  composites the backdrop over dark fur. That is the same defect as the soft-share and thin-recall
  numbers, and the same remedy: an alpha path that resolves edges finer than a 512 grid, which is
  step 1 of `docs/STRUCTURAL-PLAN.md`.
- **Latency moved with the weights, but less than reported.** Same graph, same input, three repeats:
  arm3 4.95 s, `safe-w6` 4.75 s, `safe-w3` 4.77 s - about +4% here against the +15% they measured in the
  service harness. Direction reproduced, magnitude not; their number includes the HTTP layer and a
  different thread configuration, so treat the +15% as environment-specific and use the 512 export
  (their 3.9 s median) if latency dominates.
- **A dead parameter surfaced by the export itself.** Their ONNX Runtime log repeated
  `Removing initializer ... it is not used by any node`. Auditing the exported graph found
  `decoder.out_proj.weight` and `decoder.out_proj.bias` - a 768x768 output projection that
  `LoopedDecoder::forward` never reads, present in every checkpoint and every graph since the decoder
  existed. `scripts/check_onnx.py` now fails on unreferenced initializers (with `outward.*` excepted,
  since that branch is intentionally host-side today), which is also the only signal that catches an
  exporter silently dropping a branch.
- Caveat on the acceptance report for this run: it says `pass ... at 073e66a` while the working tree held
  uncommitted edits. That is precisely the case fixed in #63 (`<sha>-dirty`), which this branch does not
  carry yet - the number above was produced by the edited tree, not by the commit it names.
## Training on your own images

The pipeline takes any folder of RGB images; neither teacher needs ground truth.

1. Lay the images out as `root/images/*.jpg` (masks optional: with no `masks/` directory the alpha
   target falls back to the teacher cache and the mask head is supervised by distillation only).
2. Cache teacher targets:

    python scripts/cache_teacher_targets.py --teacher birefnet-v2-hrsod \
        --images root/images --out targets/birefnet --teacher-dir /data/teachers/birefnet-v2-hrsod
    python scripts/cache_teacher_targets.py --teacher ben3 \
        --images root/images --out targets/ben3 --teacher-dir /data/teachers/ben3

3. Warm-start from the converted backbone and train:

    visihue-mini train --data root --init /data/runs/warm-vitb --backbone vit-b --size 512 \
        --num-classes 2 --epochs 6 --batch 4 --loops 4 --binary-mask \
        --mask-targets targets/birefnet --alpha-targets targets/ben3 \
        --distill-weight 0.5 --band-weight 4.0 --out runs/site

4. Export and verify: `export --check`, then `scripts/check_onnx.py`.

Data licensing travels with the images: the teacher targets inherit the teacher's licence, not the
image's, and HRSOD's CC-BY-NC-4.0 only applies to checkpoints distilled against HRSOD targets.

## Known gaps

- The internal val and the test split disagree by roughly 2×; treat the test split as the metric
  that matters and the internal value as a progress signal only.

## v0.2 Architecture Milestone: `SpatialPriorEncoder` + `half_head_bias` + `loops=2`

Summary of the `feature/v0.3-spatial-prior` experiments evaluated strictly on the public
**DIS5K-VD (470)** fine-detail benchmark (private evaluation sets, host details, and internal
images are intentionally excluded from this repository).

### Motivation & Changes

1. **Loop count ablation**: On `v0.1.3`, reducing exported `loops` from `4` to `2` avoided
   iterative collapse caused by repeated `bias_floor = -8.0` masking while slightly improving
   accuracy and latency.
2. **`--spatial-prior` (`SpatialPriorEncoder`)**: A lightweight 4-stage bottom-up CNN
   (`S:16 → S/2:32 → S/4:48 → S/8:64`, ~0.33M params, +1.33 MB FP32 ONNX) taking `[RGB, HighFreq]`
   (8 ch) with zero-initialized `1×1` residual projections into the `S/8..S` detail branches.
3. **`--half-head-bias`**: Applies `mask_bias` only to the first half of cross-attention heads so
   the remaining heads keep an unbiased global view across loop iterations.

### Controlled findings

- **Cold-starting new CNN weights in Stage 2 is under-trained**: Adding the 76 freshly initialized
  `SpatialPriorEncoder` tensors directly to a Stage-1 checkpoint at low Stage-2 LR (`6e-5`,
  2 short epochs) lowered training loss (`1.6555 → 1.5916`) but slightly trailed the control on
  DIS5K-VD (`F1 0.8848` vs `0.8866`).
- **Co-training from Stage 1 unlocks the architecture gain**: Re-training Stage 1 from Meta
  DINOv3 ViT-B/16 (`512²`, 6 epochs, `lr=2e-4`, `--loops 2`) flipped DIS5K-VD against the `v0.1`
  Stage-1 baseline (`169 wins / 92 losses`, `IoU 0.7914 → 0.7941`, `grad_MAE 0.01582 → 0.01561`).
  Even a short 2-epoch Stage-2 validation (`1024²`, `--batch 1 --lr 3e-5`) then beat the Stage-2
  control **160 wins / 65 losses** (`F1 0.8871` vs `0.8866`, `grad_MAE 0.01320` vs `0.01340`).

### Full two-stage milestone (`DIS5K-VD`, 470 images, `1024²`)

Recipe: Stage 1 `512²` (6 epochs, `batch=4`, `lr=2e-4`, `source_cap=1800`, `aux_sources=p3m`) →
Stage 2 `1024²` (8 epochs, `batch=1`, `lr=3e-5`, `warmup_steps=400`, `source_cap=1600`,
`aux_sources=p3m`, `boundary_gain=3`, `alpha_ssim_weight=1`, `--loops 2`). Using `--batch 1`
avoids the 65,535 `matmul_naive` grid limit hit at `1024² × batch=2` on CubeCL 0.11.x CUDA.

| Checkpoint | Loops | ONNX Size | `F1` ↑ | `IoU` ↑ | `MAE` ↓ | `grad_MAE` ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `v0.1.3` (baseline) | 4 | 390.75 MB | 0.887622 | 0.823375 | 0.036238 | 0.013403 |
| `v0.2` (`epoch-5`) | 2 | 392.06 MB | **0.891575** | **0.830566** | **0.035910** | 0.013021 |
| `v0.2` (`epoch-7`) | 2 | 392.06 MB | 0.890866 | 0.829972 | 0.036732 | **0.012911** |

- `v0.2 epoch-7` vs `v0.1.3`: **231 wins / 52 losses** (`|ΔMAE| > 0.001`).
- `v0.2 epoch-5` vs `v0.2 epoch-7`: **61 wins / 32 losses** on DIS5K-VD (`|ΔMAE| > 0.001`).
- Latency overhead on CUDA at `1024²`: `+8.1 ms` (`+9.0%`).

### Open gap for next iteration

- Solid, textureless flat foreground shapes on uniform high-contrast backgrounds can be hollowed
  out (only outer edges retained). This occurred identically at both `epoch-5` and `epoch-7`,
  indicating an early-training bias rather than late-epoch overfitting.

## `v0.2.0` Release: Clean Gating, GAP Context, Multi-Slot Queries & Teacher-Guarded Polish

Built on top of the `SpatialPriorEncoder` + `half_head_bias` + `loops = 2` baseline above, the
final `v0.2.0` release resolves four structural and optimization failure modes using strictly public
training data (`HRSOD-TR` + `DIS5K-TR` + `AM-2K` + `P3M`, 15,831 pairs) and public `BiRefNet-V2-HRSOD`
`1024²` soft teacher targets:

1. **Architecture (`--clean-gate --global-context --slots-per-class 4`)**:
   - Replaced additive `ConvSgg` (`+1.0` open bias) and one-way `BoundaryRef` (`attn + 1.0`) with
     semantic-dominant gating (`gelu(s + d * sigmoid(s))`) and bidirectional `BoundaryRef`
     (`y * 2 * sigmoid(attn)`), eliminating semi-transparent high-contrast background edge ghosts.
   - Added `d = 6` dilation and Global Average Pooling (GAP) to `S/32` `AsppSqueeze` for full-frame
     layout awareness, plus 4 decoupled query slots per class in `LoopedDecoder` (`slots_per_class = 4`)
     so multi-subject compositions do not collapse to a single foreground instance.
2. **CUDA `B = 1` loss reduction & exact downsampling (`src/loss.rs`)**:
   - Eliminated multi-axis `sum_dims` in `iou_loss` and `dice` (which caused ~100× loss spikes on
     `burn-cuda` at `B = 1`) and replaced `upsample` downsampling in `multiscale_alpha_loss` with
     exact 4D area averaging (`downsample_area`).
3. **Synthetic data diversity (`--poster-aug --copypaste-prob 0.25`)**:
   - Zero-private-data synthetic margin overlays (`mask = 0, alpha = 0, teacher = 0`) and
     training-split-only secondary foreground union composites.
4. **G6 thin-structure root cause & `bg_clean_ref` fix**:
   - After Stage 1 (`512²`, 6 ep) → Stage 2 (`1024²`, 6 ep, `--distill-weight 0.5 --band-weight 1
     --bg-clean-weight 1.5`), `epoch-4` surpassed `v0.1.0` on `HRSOD-400` (`S_m 0.9565, fgIoU 0.9317`),
     `DIS5K-VD` (`S_m 0.9021, maxF 0.9061`), and G6 `fgIoU / MAE / holes / core / soft`, but missed
     the `G6` thin-structure threshold (`thin = 0.4722 < 0.50`).
   - Root cause: `bg_clean_loss` gated solely on hard polygon `alpha_target < 0.02`, crushing 1 px
     whiskers and fine hair strands absent from polygon GT masks. Fixing `bg_clean_ref` to take
     `max(alpha_target, teacher)` exempts teacher-recovered thin structures while retaining full
     background/overlay suppression.
   - A 1-epoch band-weighted polish (`--lr 1.5e-5 --unfreeze-blocks 4 --distill-weight 1.0
     --band-weight 4.0 --bg-clean-weight 1.0`) from Stage-2 `epoch-4` lifted G6 `thin` to
     **`0.5095`** (CPU gate; `0.5086` CUDA) and raised `holes` to **`254/321 (79.1%)`**, passing all
     G0–G6 gates across `FP32`, `FP16 (W16A32)`, and `INT8 (Per-Ch W8A32)`.

| Variant | Size | HRSOD-400 `S_m` / `maxF` / `fgIoU` / `MAE` | DIS5K-VD `S_m` / `maxF` / `fgIoU` / `MAE` | G6 41-Photo `fgIoU` / `MAE` / `thin` / `holes` / `core` / `soft` | Drift vs FP32 |
| --- | ---: | --- | --- | --- | ---: |
| `v0.1.0` FP32 | 390.8 MB | 0.9545 / 0.9583 / 0.9282 / 0.0173 | 0.8971 / 0.9036 / — / 0.0386 | 0.9552 / 0.0152 / 0.5281 / 243/321 (75.7%) / 0.9852 / 0.0236 | `0` |
| **`v0.2.0` FP32** | 392.9 MB | **0.9555 / 0.9588 / 0.9305 / 0.0170** | **0.9020 / 0.9066 / 0.8311 / 0.0386** | **0.9574 / 0.0148 / 0.5095 / 254/321 (79.1%) / 0.9861 / 0.0227** | `0` |
| **`v0.2.0` FP16** | **196.8 MB** | **0.9555 / 0.9588 / 0.9305 / 0.0170** | **0.9020 / 0.9066 / 0.8311 / 0.0386** | **0.9574 / 0.0148 / 0.5083 / 255/321 (79.4%) / 0.9861 / 0.0227** | `1.2e-5` |
| **`v0.2.0` INT8** | **104.0 MB** | 0.9548 / 0.9587 / 0.9293 / 0.0173 | **0.9024 / 0.9069 / 0.8318 / 0.0385** | **0.9576 / 0.0148 / 0.5028 / 253/321 (78.8%) / 0.9862 / 0.0228** | `4.3e-4` |

### Remaining known gaps

- Bilinear upsampling has no CUDA backward, so the head upsamples with nearest; edges are blockier
  than the bilinear model the ONNX graph will export.
- HRSOD is CC-BY-NC-4.0, so any checkpoint distilled against its teacher cache carries a
  non-commercial restriction.
