"""Thermal & Infrared Vision adapter.

Strictly separates thermal imagery from RGB and near-infrared (NIR) imagery.
Preserves raw radiometric measurements when available, performs thermal hotspot
region analysis and metadata extraction, and NEVER claims an RGB-trained model
classified a thermal image or fabricates species labels.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import ExifTags, Image
from scipy import ndimage

from beyond_the_canopy.models.base import BaseModelAdapter, CandidatePrediction, InferenceOutput, ModelInfo


class ThermalVisionAdapter(BaseModelAdapter):
    def __init__(self) -> None:
        super().__init__()

    def load(self) -> None:
        self._loaded = True

    def get_supported_modalities(self) -> list[str]:
        return ["thermal"]

    def get_model_information(self) -> ModelInfo:
        return ModelInfo(
            model_name="thermal_vision_adapter",
            version="0.1-radiometric-region-analyzer",
            modality="thermal",
            supported_formats=["tiff", "tif", "png", "jpg", "jpeg"],
            class_coverage="Thermal radiometric metadata extraction, hotspot region detection, and thermal visualization (no fabricated RGB-trained species predictions)",
            execution_device="cpu",
            is_available=True,
            is_fallback=False,
        )

    def health_check(self) -> dict[str, Any]:
        self.ensure_loaded()
        return {"healthy": True, "model_info": self.get_model_information().to_dict()}

    def extract_embeddings(self, input_path: Path) -> np.ndarray | None:
        return None

    def predict(self, input_path: Path, metadata: dict[str, Any] | None = None) -> InferenceOutput:
        self.ensure_loaded()
        t0 = time.perf_counter()
        meta = metadata or {}

        with Image.open(input_path) as img:
            width, height = img.width, img.height
            mode = img.mode
            exif_raw = img.getexif()
            exif_dict = {ExifTags.TAGS.get(k, str(k)): str(v)[:200] for k, v in (exif_raw.items() if exif_raw else [])}

            if mode in ("I;16", "I;16B", "I;16L", "I", "F"):
                raw_arr = np.asarray(img, dtype=np.float32)
                is_radiometric = True
            else:
                raw_arr = np.asarray(img.convert("L"), dtype=np.float32)
                is_radiometric = bool(meta.get("is_radiometric", False))

        # Optional linear radiometric calibration (e.g., centi-Kelvin or Celsius scale/offset)
        scale = float(meta.get("temp_scale", 0.01 if is_radiometric and raw_arr.max() > 1000 else 1.0))
        offset = float(meta.get("temp_offset_c", -273.15 if is_radiometric and raw_arr.max() > 1000 else 0.0))

        if is_radiometric:
            temp_arr = raw_arr * scale + offset
            min_t = round(float(temp_arr.min()), 2)
            max_t = round(float(temp_arr.max()), 2)
            mean_t = round(float(temp_arr.mean()), 2)
        else:
            # Non-radiometric thermal render: do not fabricate Celsius readings
            min_t = None
            max_t = None
            mean_t = None

        # Detect thermal hotspots (regions significantly warmer/brighter than background)
        thresh = float(raw_arr.mean() + 1.8 * raw_arr.std())
        hotspot_mask = raw_arr > thresh
        labeled, n_spots = ndimage.label(hotspot_mask)
        hotspots: list[dict[str, Any]] = []
        if n_spots > 0:
            h, w = raw_arr.shape
            for sl in ndimage.find_objects(labeled)[:20]:
                if sl is None:
                    continue
                ys, xs = sl
                area = (ys.stop - ys.start) * (xs.stop - xs.start)
                if area < max(4, int(h * w * 0.001)):
                    continue
                region_peak = float(raw_arr[ys, xs].max())
                spot_info: dict[str, Any] = {
                    "bbox_norm": [
                        round(xs.start / w, 3),
                        round(ys.start / h, 3),
                        round(xs.stop / w, 3),
                        round(ys.stop / h, 3),
                    ],
                    "pixel_area": int(area),
                    "peak_raw_intensity": round(region_peak, 2),
                }
                if is_radiometric:
                    spot_info["peak_temp_c"] = round(region_peak * scale + offset, 2)
                hotspots.append(spot_info)

        features = {
            "width": width,
            "height": height,
            "color_mode": mode,
            "spectrum_type": "thermal",
            "is_radiometric": is_radiometric,
            "min_temp_c": min_t,
            "max_temp_c": max_t,
            "mean_temp_c": mean_t,
            "hotspot_regions": hotspots,
            "raw_thermal_metadata": {
                "exif": exif_dict,
                "raw_min": round(float(raw_arr.min()), 2),
                "raw_max": round(float(raw_arr.max()), 2),
                "raw_mean": round(float(raw_arr.mean()), 2),
            },
        }

        warnings = [
            "Thermal imagery is analysed strictly by the ThermalVisionAdapter and is never misrepresented as RGB photography."
        ]
        if not is_radiometric:
            warnings.append(
                "Input image lacks 16-bit/float radiometric pixel data; relative thermal hotspot regions were detected without fabricated Celsius temperatures."
            )

        preds = [
            CandidatePrediction(
                decision_category="unfamiliar_biological_pattern" if hotspots else "insufficient_evidence",
                candidate_species=None,
                scientific_name=None,
                confidence_score=0.0,
                novelty_score=0.6 if hotspots else 0.25,
                quality_score=0.85 if is_radiometric else 0.65,
                requires_human_review=bool(hotspots),
                explanation={
                    "summary": (
                        f"Thermal analysis detected {len(hotspots)} warm hotspot region(s). "
                        "No validated thermal species classifier is installed, so no species prediction was fabricated."
                    ),
                    "is_radiometric": is_radiometric,
                    "hotspot_count": len(hotspots),
                    "min_temp_c": min_t,
                    "max_temp_c": max_t,
                },
            )
        ]

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return InferenceOutput(
            model_info=self.get_model_information(),
            predictions=preds,
            features=features,
            embedding=None,
            inference_duration_ms=round(elapsed_ms, 2),
            fallback_used=None,
            warnings=warnings,
        )
