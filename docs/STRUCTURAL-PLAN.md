# Structural plan: what is left after supervision was fixed

Written 2026-12-11 after three training arms with the corrected matte target and the new pixel-loss
terms. All three warm-started from the same rejected checkpoint, and all three failed ACCEPTANCE G6 on
the same two axes:

| arm | G6 thin recall | G6 hole retention | G6 soft share |
| --- | --- | --- | --- |
| `safe-w3` | 0.1183 | 0.1695 | 0.0406 |
| `safe-w6` | 0.1362 | 0.1092 | 0.0306 |
| `arm3-r24` | 0.1671 | 0.1264 | 0.0268 |

The ceiling of that measurement chain is 0.8692: pushing the reference matte itself through the same
1024-square squeeze and bilinear restore preserves 87% of its thin pixels. The target carries roughly 850
thin pixels per training image. So the model is being shown thin structure, the pipeline can keep it, and
the network recovers a sixth of it. That is an architecture problem, not a loss problem.

Two capabilities from BiRefNet-V2 (arXiv:2611.11272) are absent here.

## 1. A high-resolution path that survives the token grid

**Current state.** DINOv3 ViT-B/16 at 1024 produces 64x64 tokens. The mask head is supervised on a 256
grid and the matte on a 512 grid, both of which are upsamples of that same 64x64 field, so a 3 px rib at
1024 is a quarter of a token: no target can teach the head to draw it. `ImageStem` sees the full image but
is two convolutions deep and feeds only the alpha fusion path; the mask head and the loop never see it.

**Change.** Deepen the stem into a real high-resolution trunk and inject it at every decoder stage, gated
by semantics rather than raw:

- stem: 3 conv stages at input/2, input/4, input/8 with channel counts 32/64/128, so the /8 map carries
  lattice-scale detail (a 3 px rib at 1024 is 1.5 px at /8, still visible).
- gate: `g = sigmoid(conv1x1(token_summary))` per spatial position on the upsampled token map, and inject
  `stem * g` rather than `stem`. The paper's argument for gating is ours too: ungated injection admits
  background texture everywhere and the duck starts wearing its plate.
- route: inject into the decoder before each upsample, and give the mask head the /4 stem map as well, so
  the mask stops being a pure function of the 64x64 tokens.

**Cost.** Roughly +3-4 M parameters, +40-60% step time at 1024, and +6-9 GB peak. The 4080 SUPER has room
only when the inference containers are idle, so this trains on GPU0 overnight or on a bigger card - not
alongside production.

## 2. A boundary stream with prediction-gated edge supervision

**Current state.** `boundary_weight` raises the loss weight in a band around the *annotated* contour. A
lattice has no annotated interior contour, so its ribs get weight 1 while the outer silhouette gets 2.0.
This is why the openwork numbers never improved: nothing in the objective is looking at interior edges.

**Change.** Follow section III-D of the paper, which needs no boundary annotation:

```
E = tanh(|Lap5(Bilateral5(gray(I)))|)      # image edges, bounded, computed once per sample at load time
G_s = E * M_hat_s                          # gated by the model's own current foreground guess
L_bdr = BCE(boundary_head_s, G_s)          # per decoder stage, no stop-gradient on M_hat_s
```

- `E` is a dataset-side cache, like the teacher planes: `--edge-targets <dir>`, one float16 plane per
  image. Computing a bilateral filter inside the training step would be the second per-step morphology
  mistake this repository has already made twice.
- `L_bdr` flows into the segmentation prediction as well (no detach). That is the paper's joint-optimization
  argument, and it is the mechanism that could actually pull a rib out of a solid blob.
- the boundary head is one depthwise 3x3 conv per stage, not the current `outward` branch. Note the
  standing defect this interacts with: **export currently drops the trained `outward` residual**, so an
  unexported head would train and then silently vanish from the ONNX. Fix that first or do not build on it.

## 3. Contract and acceptance impact

- New CLI: `--edge-targets`, `--edge-weight`, `--stem-width`. Per AGENTS rule 5 both READMEs and
  ACCEPTANCE change in the same pull request.
- Graph: unchanged input, unchanged output tuple. No new outputs unless the boundary head is exposed, and
  exposing it should wait until the export path is proven round-trip safe by `scripts/check_onnx.py`.
- ACCEPTANCE G6 gains one line: **interior edge recall** (holes counted one-to-one is already the proxy;
  the direct measure is recall of `E` inside the predicted foreground). The current threshold is a
  placeholder - set it from the first structural arm rather than by wish.
- `dice` and `weighted_segment_loss` still pool over the batch dimension while the matte IoU term does
  not. Decide that in this branch: the structural arm is the one run where changing the mask objective can
  be attributed, and after it every published mask number is being re-measured anyway.

## 4. Order of work

1. Fix the export dropping the `outward` residual, with a test that loads the exported graph and compares
   against the Burn forward pass on the same input.
2. Precompute the target-side morphology (the matte target runs ~900 full-resolution tensor ops per batch
   on inputs that never change across epochs). This funds the memory and time the stem costs.
3. Cache `E` at dataset load time; add the boundary head and `L_bdr` behind `--edge-weight 0` (default
   off) so the branch is measurable one change at a time.
4. One 3-epoch arm with `--edge-weight` only. G6 hole retention is the pass criterion; if openwork does not
   move, the boundary idea is wrong here and the stem is the remaining suspect.
5. One 3-epoch arm with the gated stem only. G6 thin recall is the pass criterion.
6. Both, then a full schedule, then `scripts/acceptance.sh --level full` before any release conversation.

No step above is a reason to publish. The checkpoint from step 6 has to clear G6 on its own numbers.
