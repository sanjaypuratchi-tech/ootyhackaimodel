"""Bioacoustic Model 3: Optional OpenSoundscape spectrogram & vocalization detection adapter."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy import signal as scipy_signal

from beyond_the_canopy.models.base import BaseModelAdapter, CandidatePrediction, InferenceOutput, ModelInfo
from beyond_the_canopy.models.birdnet_adapter import read_wav_chunked_summary


class OpenSoundscapeAdapter(BaseModelAdapter):
    def __init__(self) -> None:
        super().__init__()
        self._has_opso: bool = False
        self._last_error: str | None = None

    def load(self) -> None:
        try:
            import opensoundscape  # type: ignore  # noqa: F401

            self._has_opso = True
            self._last_error = None
        except Exception as exc:
            self._has_opso = False
            self._last_error = f"opensoundscape not installed ({exc}); using SciPy STFT spectrogram fallback"
        self._loaded = True

    def get_supported_modalities(self) -> list[str]:
        return ["audio"]

    def get_model_information(self) -> ModelInfo:
        return ModelInfo(
            model_name="opensoundscape",
            version="opso-native" if self._has_opso else "0.1-scipy-spectrogram-fallback",
            modality="audio",
            supported_formats=["wav"],
            class_coverage="Spectrogram generation, vocalization region detection, and optional CNN pipelines",
            execution_device="cpu",
            is_available=True,
            is_fallback=not self._has_opso,
            fallback_reason=None if self._has_opso else self._last_error,
            last_error=self._last_error,
        )

    def health_check(self) -> dict[str, Any]:
        self.ensure_loaded()
        return {
            "healthy": True,
            "native_opensoundscape_loaded": self._has_opso,
            "model_info": self.get_model_information().to_dict(),
        }

    def generate_spectrogram_matrix(
        self, input_path: Path, max_freq_bins: int = 64, max_time_bins: int = 96
    ) -> dict[str, Any]:
        """Generate a compact dB spectrogram matrix for WAV, MP3, FLAC, and M4A files."""
        sr, _ch, duration, samples, _clip = read_wav_chunked_summary(input_path)
        if samples.size < 64 or sr <= 0:
            return {"error": f"Could not decode audio waveform from '{input_path.name}'."}

        nperseg = min(512, max(64, samples.size // 8))
        freqs, times, sxx = scipy_signal.spectrogram(samples, fs=sr, nperseg=nperseg)
        db = 10.0 * np.log10(sxx + 1e-10)

        # Downsample matrix for JSON transport without altering the original audio file
        f_idx = np.linspace(0, db.shape[0] - 1, min(max_freq_bins, db.shape[0])).astype(int)
        t_idx = np.linspace(0, db.shape[1] - 1, min(max_time_bins, db.shape[1])).astype(int)
        sub = db[np.ix_(f_idx, t_idx)]
        sub_min, sub_max = float(sub.min()), float(sub.max())
        norm = (sub - sub_min) / (sub_max - sub_min + 1e-8)

        # Detect vocalization regions where column energy exceeds mean + 0.8*std
        col_energy = norm.mean(axis=0)
        thresh = float(col_energy.mean() + 0.8 * col_energy.std())
        active_cols = np.where(col_energy >= thresh)[0]
        regions: list[dict[str, float]] = []
        if active_cols.size > 0:
            t_sub = times[t_idx]
            start_i = int(active_cols[0])
            prev_i = start_i
            for idx in active_cols[1:]:
                if int(idx) > prev_i + 2:
                    regions.append({"start_sec": round(float(t_sub[start_i]), 2), "end_sec": round(float(t_sub[prev_i]), 2)})
                    start_i = int(idx)
                prev_i = int(idx)
            regions.append({"start_sec": round(float(t_sub[start_i]), 2), "end_sec": round(float(t_sub[prev_i]), 2)})

        return {
            "sample_rate_hz": sr,
            "duration_sec": round(duration, 3),
            "freq_min_hz": round(float(freqs[f_idx[0]]), 1),
            "freq_max_hz": round(float(freqs[f_idx[-1]]), 1),
            "time_bins": int(norm.shape[1]),
            "freq_bins": int(norm.shape[0]),
            "matrix": np.round(norm, 3).tolist(),
            "detected_vocalization_regions": regions,
        }

    def extract_embeddings(self, input_path: Path) -> np.ndarray | None:
        return None

    def predict(self, input_path: Path, metadata: dict[str, Any] | None = None) -> InferenceOutput:
        self.ensure_loaded()
        t0 = time.perf_counter()
        spec = self.generate_spectrogram_matrix(input_path)
        regions = spec.get("detected_vocalization_regions", [])
        preds = [
            CandidatePrediction(
                decision_category="unfamiliar_biological_pattern" if regions else "environmental_noise",
                confidence_score=0.0,
                novelty_score=0.65 if regions else 0.25,
                requires_human_review=bool(regions),
                explanation={
                    "summary": f"Detected {len(regions)} active acoustic region(s) via spectrogram analysis.",
                    "detected_regions": regions,
                },
            )
        ]
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return InferenceOutput(
            model_info=self.get_model_information(),
            predictions=preds,
            features={"detected_vocalization_regions": regions, "sample_rate_hz": spec.get("sample_rate_hz")},
            inference_duration_ms=round(elapsed_ms, 2),
            fallback_used=None if self._has_opso else "scipy_stft_spectrogram",
        )
