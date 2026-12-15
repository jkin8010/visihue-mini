"""Convert a timm safetensors DINOv3 backbone into the layout burn_dinov3 loads.

burn_dinov3::load_meta_pytorch remaps `*.attn.qkv.{weight,bias}` onto its masked-bias linear and
expects Meta naming: `blocks.N.ls1.gamma` / `ls2.gamma` and `attn.qkv.bias` + `attn.qkv.bias_mask`.
timm ships `blocks.N.gamma_1/2` and no qkv bias, so this script renames the layer scales and
supplies a zero qkv bias with an all-ones bias mask (numerically a no-op bias).

    python scripts/convert_backbone.py --src timm_vitb16_dinov3.safetensors --out dinov3_vitb16.pth
"""

from __future__ import annotations

import argparse

import torch
from safetensors.torch import load_file


def convert(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    for key, value in state.items():
        if key.endswith(".gamma_1"):
            key = key[: -len("gamma_1")] + "ls1.gamma"
        elif key.endswith(".gamma_2"):
            key = key[: -len("gamma_2")] + "ls2.gamma"
        elif key == "reg_token":
            key = "storage_tokens"
        out[key] = value
    dim = int(state["patch_embed.proj.weight"].shape[0])
    num_heads = {384: 6, 768: 12, 1024: 16}.get(dim, dim // 64)
    head_dim = dim // num_heads
    out["mask_token"] = torch.zeros(1, dim)
    out["rope_embed.periods"] = 100.0 ** (
        torch.arange(0, head_dim, 4, dtype=torch.float32) / head_dim
    )
    depth = 1 + max(int(k.split(".")[1]) for k in state if k.startswith("blocks."))
    for i in range(depth):
        out[f"blocks.{i}.attn.qkv.bias"] = torch.zeros(3 * dim)
        out[f"blocks.{i}.attn.qkv.bias_mask"] = torch.ones(3 * dim)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    state = load_file(args.src)
    converted = convert(state)
    print("in", len(state), "out", len(converted))
    for key in ("patch_embed.proj.weight", "blocks.0.ls1.gamma", "blocks.0.attn.qkv.bias"):
        print(key, tuple(converted[key].shape) if key in converted else "MISSING")
    torch.save(converted, args.out)
    print("wrote", args.out)


if __name__ == "__main__":
    main()