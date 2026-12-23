"""Spatial Audio Localisation Engine (GCC-PHAT TDOA & Direction-of-Arrival).

Scientific rule:
- Computes Time Difference of Arrival (TDOA) and Direction of Arrival (DOA)
  ONLY when synchronized multi-channel audio (channels >= 2) AND calibrated
  microphone array geometry (spacing / coordinates) are actually supplied.
- Single-microphone or uncalibrated phone recordings NEVER fabricate coordinates
  or direction estimates.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from beyond_the_canopy.audio.atomic_pipeline import read_multichannel_audio

SPEED_OF_SOUND_M_S = 343.0


def gcc_phat_tdoa(sig1: np.ndarray, sig2: np.ndarray, sr: int, max_tau: float) -> tuple[float, float]:
    """Compute Generalized Cross-Correlation with Phase Transform (GCC-PHAT) delay in seconds."""
    n = int(2 ** math.ceil(math.log2(max(2, sig1.size + sig2.size))))
    S1 = np.fft.rfft(sig1, n=n)
    S2 = np.fft.rfft(sig2, n=n)
    R = S1 * np.conj(S2)
    denom = np.abs(R) + 1e-12
    cc = np.fft.irfft(R / denom, n=n)

    max_shift = min(int(round(max_tau * sr)) + 1, n // 2)
    cc_shifted = np.concatenate((cc[-max_shift:], cc[: max_shift + 1]))
    peak_idx = int(np.argmax(np.abs(cc_shifted)))
    shift = peak_idx - max_shift
    tau_sec = shift / float(sr)

    peak_val = float(np.abs(cc_shifted[peak_idx]))
    med_val = float(np.median(np.abs(cc_shifted))) + 1e-12
    confidence = min(1.0, max(0.0, (peak_val / med_val - 1.0) / 10.0))
    return tau_sec, round(confidence, 4)


def estimate_spatial_audio_localisation(
    path: Path,
    mic_spacing_m: float | None = None,
    array_calibrated: bool = False,
) -> dict[str, Any]:
    """Estimate acoustic direction-of-arrival only when multi-channel array geometry is valid."""
    sr, multi, _bd = read_multichannel_audio(path)
    n_channels = multi.shape[1] if multi.ndim == 2 else 1

    if n_channels < 2:
        return {
            "spatial_localisation_available": False,
            "reason": "Single-channel recording detected. Spatial TDOA/DOA localisation requires >=2 synchronized array microphones; no physical location was fabricated.",
            "channels_detected": n_channels,
            "estimated_sound_direction_deg": None,
            "confirmed_physical_location": None,
        }

    if not array_calibrated or mic_spacing_m is None or mic_spacing_m <= 0:
        return {
            "spatial_localisation_available": False,
            "reason": "Multi-channel audio detected, but calibrated microphone array geometry (mic_spacing_m) was not provided. Direction-of-arrival disabled to prevent fabricated localisation.",
            "channels_detected": n_channels,
            "estimated_sound_direction_deg": None,
            "confirmed_physical_location": None,
        }

    max_tau = mic_spacing_m / SPEED_OF_SOUND_M_S
    seg_len = min(multi.shape[0], sr * 5)
    tau_sec, conf = gcc_phat_tdoa(multi[:seg_len, 0], multi[:seg_len, 1], sr=sr, max_tau=max_tau)
    sin_theta = max(-1.0, min(1.0, (tau_sec * SPEED_OF_SOUND_M_S) / mic_spacing_m))
    doa_deg = round(math.degrees(math.asin(sin_theta)), 2)

    return {
        "spatial_localisation_available": True,
        "method": "GCC-PHAT TDOA (2-mic baseline)",
        "channels_detected": n_channels,
        "mic_spacing_m": mic_spacing_m,
        "tdoa_ms": round(tau_sec * 1000.0, 4),
        "estimated_sound_direction_deg": doa_deg,
        "spatial_confidence": conf,
        "confirmed_physical_location": None,
        "scientific_distinction": (
            "Direction-of-arrival is an estimated acoustic bearing relative to the microphone baseline, "
            "NOT a confirmed exact GPS coordinate."
        ),
    }
