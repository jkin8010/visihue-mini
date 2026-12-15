# vendor/burn-onnx

Upstream [burn-onnx](https://github.com/tracel-ai/burn-onnx) 0.22.0, copied verbatim and patched
so a ViT can be exported. Referenced from the workspace `Cargo.toml` through
`[patch.crates-io]`.

Local changes, all in `src/export/lower/`:

| file | change |
| --- | --- |
| base.rs | `SwapDims`/`Permute` -> `Transpose` (perm), `Expand` -> `Expand` with a static shape tensor |
| direct.rs | `Cos`/`Sin`/`Erf`, Cast for `IntoFloat`/`IntoInt`, `Softmax`/`LogSoftmax` by axis, `Gelu` as `0.5*x*(1+erf(x/sqrt(2)))` |
| numeric.rs | `MeanDim` -> `ReduceMean`, `Clamp`/`ClampMin`/`ClampMax` -> `Clip` |
| module.rs | `LayerNorm` -> `LayerNormalization`, fused `Attention` -> MatMul/Softmax/MatMul |
| mod.rs | reports every unlifted operation in one error instead of failing on the first |
| context.rs | shape errors name the offending operation |

Re-sync with `cargo vendor`-style copy of a newer release and reapply the table above; delete this
directory and the patch entry once upstream lowers these operations.
