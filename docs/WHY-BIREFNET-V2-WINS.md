# Why BiRefNet-V2 wins on fine structure — and what that costs it

Written 2026-12-12 as the component comparison behind
[FINE-STRUCTURE-COMPARISON.md](FINE-STRUCTURE-COMPARISON.md) and
[STRUCTURAL-PLAN.md](STRUCTURAL-PLAN.md). The question it answers: this project
took loopxDINO's parameter sharing (arXiv:2611.29180) and dropped BiRefNet-V2's
bilateral reference (arXiv:2611.11272), so when the two mattes differ, which
component is responsible — the loop, or the missing path?

## Component inventory

| capability | BiRefNet-V2 | this model | what it buys / costs, measured here |
| --- | --- | --- | --- |
| decoder depth | per-stage decoder modules with bilateral reference branches, all trained end-to-end (312.9 M) | one shared decoder run 4 times with adaLN[t] and mask-guided bias[t-1] (9.5 M) | depth is free: "four loops reuse one decoder, so depth does not multiply parameters"; the refinement budget is a loop count, not a parameter count |
| high-res path into the prediction | image-to-pixel reference: shallow, near-full-resolution features feed the pixel-level side directly | none. Every value the decoder or the heads read passed through the 64x64 token grid first; ImageStem is two convolutions deep and feeds only the alpha fusion | thin recall 0.1047 even with every refinement conv at the 1024 grid (`capprobe-a1024`): the field, not the grid, is the limit |
| boundary stream | pixel-to-image reference plus edge-side training signal | none. `boundary_weight` raises loss near the *annotated* contour only; interior edges (lattice ribs) get weight 1 | hole retention 44/348 for the best arm; ribs averaged shut by the rank-1 base term — 34% -> 75% of reference TV when it is removed (`capprobe-convonly`) |
| inference adaptivity | fixed computation graph | host-side adaptive halting over the loop | loop count is a deploy-time quality/latency knob BiRefNet-V2 does not have |
| size | 312.9 M params; fp16 ~626 MB expected | 95.6 M params; fp16 ONNX 192.9 MB measured | 3.3x fewer parameters, only the last 4 backbone blocks (~26 M) trained at all |

## The decoupling: the loop did not take the edge detail

The loop is the wrong suspect. Three measurements separate it from the defect:

1. **Supervision was moved first and failed.** Three arms with the corrected
   matte target (`thin-hair`, `openwork`, `hair-reach` up to 24, alpha IoU +
   SSIM) never passed thin recall 0.167 against a pipeline ceiling of 0.8692.
   The target carries ~850 thin pixels per training image and the model
   recovers a sixth of them — the deficit lives between target and output.
2. **Grid resolution was moved and failed.** `capprobe-a1024` runs every
   refinement convolution at full 1024 resolution: thin 0.1090 -> 0.1047,
   per-crop high-frequency energy flat. Sampling an interpolated 64x64 token
   field more finely returns the same field.
3. **The rank-1 base was removed and half the defect moved.** Without it,
   hole retention +29% relative and soft share hits 0.0157 — numerically the
   same edge softness as BiRefNet-V2 on the same photos. Filaments stayed
   unreachable (44% of reference whisker energy for the conv-only probe *fit
   to the reference itself*), which is the representation limit, not a loss
   or head problem.

What is missing is exactly the part of BiRefNet-V2 the looped design never
had: pixels entering the decoder without first passing through the token grid,
and a boundary stream supervised where the model predicts edges, not where the
annotation has a contour. Neither is a consequence of weight sharing; both can
be added to it (STRUCTURAL-PLAN, +3-4 M parameters, zero-init so the warm
start is honest, exportable ops only).

## Where this model wins anyway

Same harness, 40-image subset (MODEL_CARD):

| axis | this model | BiRefNet-V2-HRSOD |
| --- | --- | --- |
| params | **95.6 M** | 312.9 M |
| S-measure | 0.9441 | **0.9492** |
| max F | 0.9527 | **0.9540** |
| MAE | **0.0159** | 0.0183 |
| fg IoU @0.5 | 0.8990 | **0.9327** |

- Lower MAE, lower S/F/IoU: the compact model decides the same regions with a
  softer boundary band. MAE alone flatters it (soft pixels average out); read
  it with the soft-share column of FINE-STRUCTURE-COMPARISON, not alone.
- The student is not a clone of the teacher. Gated distillation lets it differ
  where BiRefNet-V2 errs — the teacher paints foreground the annotation denies
  over 12.6% of foreground area, and the gated run keeps fgIoU on the
  disagreement subset (0.8664 vs 0.8488 ungated) instead of inheriting the
  error.
- Training cost is bounded by the frozen backbone: 30.9 GB peak at 1024
  squared, batch 1, four blocks trainable.

## Update 2026-12-12, after the 41-photo tolerance run (`b2075dd`, `face4c9`)

The ceiling probes re-rank this page's conclusions; three survive, one flips.

1. **Openwork and edge softness are a target problem, now proven at the
   ceiling.** With the reference as its training target, `capprobe-convonly`
   reaches fill 0.0127 (1/3.7 of the baseline's 0.0465), holes 0.4425 (2.9x
   baseline), core 0.9934, and soft 0.0157 — numerically BiRefNet-V2's own
   edge softness on the same photos. The conv path can already produce what
   BiRefNet-V2 produces; the training target never asked for it. (Ceiling
   probe: it saw the evaluation photos, so this is a capacity statement,
   never a quality claim.)
2. **Filaments split into two classes.** The tabby (129) reaches 0.786 at
   tolerance 16 — drawn but misplaced; the white cat (128) stays at 0.174 —
   genuinely not drawn. Every arm's thin score is eaten 1.4-2.6x by
   misplacement.
3. **The misalignment is not a global shift.** Sweeping predictions over a
   +-3 px grid gives sign-inconsistent per-image optima and a gain smaller
   than the tolerance column itself — the 64x64 semantic prior decides
   fine-structure placement alone, and it is locally wrong. Filed so nobody
   reaches for an "alignment constant" later (`face4c9`).

What changes on this page: **the reconciliation's position stands, its order
flips.** The cheap lever is asking the head for what it can already do — the
full-alpha matte target (the `--alpha-soft` gap; the ceiling table is the
evidence it will pay) — and it needs no structural change. The grafted
bilateral path (gated detail injection at input/2) remains the fix for the
128-class only. Consequence for the probe protocol: a capacity probe scored
only on unshifted thin would pass or fail for the wrong reason — it must
carry the tolerance column and the two filament classes separately
(thin, thin@tol, 129-class, 128-class), which `scripts/real_photo_gate.py`
now reports as thin@tol (`c0a0796`).

## The answer to "why this model, not BiRefNet-V2"

Not either/or. The two designs optimise different budgets, and the edge-detail
gap is attributable to one missing component that is addable:

- BiRefNet-V2 buys fine structure with a high-resolution bilateral path and a
  per-stage decoder; it pays 312.9 M parameters and a fixed graph.
- This model buys the same refinement depth for 9.5 M of decoder parameters
  and keeps a deploy-time loop knob; it pays the fine structure because the
  bilateral path was dropped, not because the loop exists.
- The way back is two-stage, cheapest first: (1) the full-alpha matte target —
  zero structural change, ceiling-proven headroom; (2) the graft
  (STRUCTURAL-PLAN step 1) for the filament class the token grid genuinely
  cannot draw. If the probe passes, the result is BiRefNet-V2's fine
  structure on roughly a third of the parameters — the position this project
  exists to hold.

Until that branch lands, the honest statement is the one in the model card:
thin structures and cluttered scenes carry the remaining gap, the gate-1024
checkpoint failed the real-photo review, and nothing from it is released.
