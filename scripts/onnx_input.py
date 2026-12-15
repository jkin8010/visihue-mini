"""Shared input normalisation for graphs loaded by the analysis scripts.

The shipped student graph takes RGB/255 with no mean/std (README.md, "Graph interface";
`scripts/infer_onnx.py` is the reference). Teacher checkpoints such as BiRefNet-V2 and BEN3 expect
ImageNet mean/std, so measuring one of those needs `VH_INPUT_NORM=imagenet`.

Before this module each script normalised with ImageNet stats unconditionally, which scored the
student under an input distribution it was never trained on.
"""

import os

import numpy as np

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

NORM = os.environ.get("VH_INPUT_NORM", "none")


def normalize(arr):
    """Normalise a float32 HxWxC image already divided by 255, the way the loaded graph expects."""
    return (arr - MEAN) / STD if NORM == "imagenet" else arr
