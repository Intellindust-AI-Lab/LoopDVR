"""
LoopDVR: Looped Transformer for Efficient Dense Visual Recognition
Copyright (c) 2026 The LoopDVR Authors.
SPDX-License-Identifier: Apache-2.0

Download the v1.0 inference checkpoints into the repository's weights directory.
"""

from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlretrieve
import argparse

RELEASE = "https://github.com/Siruuui/LoopDVR_Weights/releases/download/v1.0"
WEIGHTS = Path(__file__).resolve().parents[1] / "weights"


def download_weights(task_type : str = "all",
                     model_size: str = "all"
                     ):
    WEIGHTS.mkdir(parents=True, exist_ok=True)
    if task_type == "all":
        models = "loopdet loopseg looppose".split()
    else:
        models = [f"loop{task_type}"]

    if model_size == "all":
        sizes = "s m l x".split()
    else:
        sizes = model_size
    for model in models:
        for size in sizes:
            path = WEIGHTS / f"{model}-{size}.pth"
            if path.is_file() and path.stat().st_size > 0:
                continue
            print(f"Downloading {path.name}...", flush=True)
            with TemporaryDirectory(dir=WEIGHTS) as tmp:
                partial = Path(tmp) / path.name
                urlretrieve(f"{RELEASE}/{path.name}", partial)
                if partial.stat().st_size == 0:
                    raise OSError(f"Empty checkpoint: {path.name}")
                partial.replace(path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(prog="LoopVDR",
                                 description="Perform detection, segmentation and pose estimation tasks on images.")
    ap.add_argument("--task-type", choices="det seg pose all".split(),
                    default="all", type=str, help="Type of image understanding task to perform. Can be: det (detection), seg (segmentation) and pose (pose estimation)")
    ap.add_argument("--model-size", type=str, default="all", choices="s m l x all".split(),
                    help="Size of the model to download weights for. s=small, m=medium, l=large, x=extra large")

    args = ap.parse_args()
    download_weights(task_type = args.task_type,
                     model_size= args.model_size
                     )
