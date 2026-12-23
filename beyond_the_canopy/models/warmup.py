"""Pre-download and verify all local pretrained AI weights (BioCLIP, YOLOv8n, AST) on GPU/CPU.

Run once while online so Beyond the Canopy operates 100% offline with full species recognition.
"""

from __future__ import annotations

import os
import torch

from beyond_the_canopy.models.birdnet_adapter import BirdNETAdapter
from beyond_the_canopy.models.vision_adapter import VisionRecognitionAdapter


def main() -> None:
    os.environ.pop("BTC_LIGHTWEIGHT_MODE", None)
    print(f"PyTorch: {torch.__version__} | CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU Device: {torch.cuda.get_device_name(0)}")

    print("\n[1/2] Loading Vision Adapter (BioCLIP TreeOfLife-10M + YOLOv8n Animal Detector)...")
    vis = VisionRecognitionAdapter()
    vis.load()
    print("Vision health:", vis.health_check())

    print("\n[2/2] Loading Audio Adapter (BirdNET + Hugging Face AST AudioSet 768-dim)...")
    aud = BirdNETAdapter()
    aud.load()
    print("Audio health:", aud.health_check())


if __name__ == "__main__":
    main()
