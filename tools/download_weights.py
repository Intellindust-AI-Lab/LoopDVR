"""
LoopDVR: Looped Transformer for Efficient Dense Visual Recognition
Copyright (c) 2026 The LoopDVR Authors.
SPDX-License-Identifier: Apache-2.0

Download inference checkpoints into the repository's weights directory.
"""

from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlretrieve
import argparse

RELEASE = "https://github.com/Siruuui/LoopDVR_Weights/releases/download/v1.0"
DEIMV2_RELEASE = "https://github.com/Siruuui/LoopDVR/releases/download/v1.1"
WEIGHTS = Path(__file__).resolve().parents[1] / "weights"


MODEL_FAMILIES = {"det": "loopdet", "seg": "loopseg", "pose": "looppose", "deimv2": "loopdeimv2"}


def download_weights(task_type: str = "all", model_size: str = "all"):
    WEIGHTS.mkdir(parents=True, exist_ok=True)
    models = MODEL_FAMILIES.values() if task_type == "all" else [MODEL_FAMILIES[task_type]]
    sizes = ("s", "m", "l", "x") if model_size == "all" else [model_size]
    for model in models:
        release_url = DEIMV2_RELEASE if model == "loopdeimv2" else RELEASE
        for size in sizes:
            path = WEIGHTS / f"{model}-{size}.pth"
            if path.is_file() and path.stat().st_size > 0:
                continue
            print(f"Downloading {path.name}...", flush=True)
            with TemporaryDirectory(dir=WEIGHTS) as tmp:
                partial = Path(tmp) / path.name
                urlretrieve(f"{release_url}/{path.name}", partial)
                if partial.stat().st_size == 0:
                    raise OSError(f"Empty checkpoint: {path.name}")
                partial.replace(path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Download LoopDVR inference checkpoints.")
    ap.add_argument("--task-type", choices=[*MODEL_FAMILIES, "all"], default="all",
                    help="Select a model family or download all families.")
    ap.add_argument("--model-size", type=str, default="all", choices="s m l x all".split(),
                    help="Size of the model to download weights for. s=small, m=medium, l=large, x=extra large")

    args = ap.parse_args()
    download_weights(task_type = args.task_type,
                     model_size= args.model_size
                     )
