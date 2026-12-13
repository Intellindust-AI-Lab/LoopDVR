"""
LoopDVR: Looped Transformer for Efficient Dense Visual Recognition
Copyright (c) 2026 The LoopDVR Authors.
SPDX-License-Identifier: Apache-2.0

Run a LoopDVR model on an image or video.
"""

import argparse
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from loopdvr.build import build_model, load_config
from loopdvr.inference import predict_image
from loopdvr.visualization import draw_predictions


VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".hevc"}

def run_image(model, config, input_path: Path, output_path: Path, threshold: float) -> None:
    with Image.open(input_path) as image:
        prediction = predict_image(model, config, image)
        result     = draw_predictions(image, prediction, threshold)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.save(output_path)

def run_video(model,
              config,
              input_path: Path,
              output_path: Path,
              threshold: float) -> None:
    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video file: {input_path}")

    fps          = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width        = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height       = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fourcc       = cv2.VideoWriter_fourcc(*"mp4v")
    writer       = cv2.VideoWriter(str(output_path),
                                   fourcc,
                                   fps,
                                   (width, height)
                                   )
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Could not initialize video writer for: {output_path}")

    frame_idx = 0
    try:
        while True:
            ret, frame_bgr = cap.read()
            if not ret:
                break

            frame_rgb  = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            pil_image  = Image.fromarray(frame_rgb)

            prediction = predict_image(model, config, pil_image)
            result_pil = draw_predictions(pil_image, prediction, threshold).convert("RGB")

            out_bgr    = cv2.cvtColor(np.asarray(result_pil), cv2.COLOR_RGB2BGR)
            writer.write(out_bgr)

            frame_idx += 1
            if frame_idx % 30 == 0 or (total_frames > 0 and frame_idx == total_frames):
                total_str = f"/{total_frames}" if total_frames > 0 else ""
                print(f"Processed {frame_idx}{total_str} frames...")
    finally:
        cap.release()
        writer.release()

def main():
    parser = argparse.ArgumentParser(description="Run a LoopDVR model on one image.")
    for name in ("config", "weights"):
        parser.add_argument("--" + name, required=True, type=Path)

    parser.add_argument("--input", type=Path, 
                        default="assets/image1.jpg",
                        help="Path to input image or video")
    parser.add_argument("--output", type=Path, 
                        default=None,
                        help="The output filepath of the image after processing (defaults to bboxes.jpg for images or bboxes.mp4 for videos)")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--threshold", type=float, default=0.4, help="Minimum score for display")

    args = parser.parse_args()

    if not 0 <= args.threshold <= 1:
        parser.error("--threshold must be between 0 and 1")

    is_video = args.input.suffix.lower() in VIDEO_EXTENSIONS
    output_path = args.output or Path("bboxes.mp4" if is_video else "bboxes.jpg")

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    config = load_config(args.config)
    model = build_model(config, args.weights, args.device)

    if is_video:
        run_video(model,
                  config,
                  args.input,
                  output_path,
                  args.threshold
                  )
    else:
        run_image(model,
                  config,
                  args.input,
                  output_path,
                  args.threshold
                  )
    print(f"Inference completed successfully. Output saved to {output_path.resolve()}")


if __name__ == "__main__":
    main()
