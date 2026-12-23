"""Atomic-level bioacoustic analysis: multi-channel, 24 frequency bands, STFT/Mel/CQT/Wavelet, denoising & event localisation."""

from __future__ import annotations

import io
import wave
from pathlib import Path
from typing import Any

import numpy as np
from scipy import signal as scipy_signal

from beyond_the_canopy.models.birdnet_adapter import read_wav_chunked_summary

try:
    import pywt  # type: ignore

    HAS_PYWT = True
except Exception:
    pywt = None
    HAS_PYWT = False


def read_multichannel_audio(path: Path, max_frames: int = 48000 * 30) -> tuple[int, np.ndarray, int | None]:
    """Read raw audio preserving all channels and native sample rate. Returns (sr, data[samples, channels], bit_depth)."""
    ext = path.suffix.lower()
    if ext == ".wav":
        with wave.open(str(path), "rb") as wf:
            sr = wf.getframerate()
            ch = wf.getnchannels()
            sw = wf.getsampwidth()
            n_frames = min(wf.getnframes(), max_frames)
            raw = wf.readframes(n_frames)
        bit_depth = sw * 8
        if sw == 2:
            arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        elif sw == 1:
            arr = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
        elif sw == 4:
            arr = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
        else:
            arr = np.zeros(ch, dtype=np.float32)
        if ch > 1 and arr.size >= ch:
            arr = arr.reshape(-1, ch)
        else:
            arr = arr.reshape(-1, 1)
        return sr, arr, bit_depth

    sr, ch, _dur, mono, _clip = read_wav_chunked_summary(path, max_chunk_frames=max_frames)
    return sr, mono.reshape(-1, 1), None


def spectral_denoise_waveform(samples: np.ndarray, sr: int) -> tuple[np.ndarray, dict[str, Any]]:
    """Adaptive spectral-subtraction denoising preserving original audio separately.

    Estimates stationary background noise (rain/wind/hum) from the 20th percentile
    per frequency bin and applies smooth Wiener-like gain attenuation.
    Flags potentially destructive attenuation if >35% of peak tonal energy is removed.
    """
    if samples.size < 256 or sr <= 0:
        return samples.copy(), {"applied": False, "potentially_destructive": False}

    nperseg = min(512, max(64, samples.size // 4))
    _f, _t, Zxx = scipy_signal.stft(samples, fs=sr, nperseg=nperseg)
    mag = np.abs(Zxx)
    phase = np.angle(Zxx)

    # Noise floor estimate from quietest 20% of time frames per frequency bin
    noise_floor = np.percentile(mag, 20, axis=1, keepdims=True)
    snr_local = np.maximum(0.0, mag - 1.2 * noise_floor)
    gain = snr_local / (mag + 1e-8)
    gain = np.clip(gain, 0.08, 1.0)  # Gentle floor prevents musical noise artifacts

    Z_clean = (mag * gain) * np.exp(1j * phase)
    _, clean = scipy_signal.istft(Z_clean, fs=sr, nperseg=nperseg)
    clean = clean[: samples.size].astype(np.float32)

    orig_peak_energy = float(np.percentile(np.abs(samples), 98)) + 1e-8
    clean_peak_energy = float(np.percentile(np.abs(clean), 98))
    attenuation_ratio = max(0.0, 1.0 - (clean_peak_energy / orig_peak_energy))
    potentially_destructive = attenuation_ratio > 0.35

    return clean, {
        "applied": True,
        "method": "adaptive_wiener_spectral_subtraction",
        "peak_attenuation_ratio": round(attenuation_ratio, 4),
        "potentially_destructive": potentially_destructive,
        "original_preserved": True,
    }


def extract_audio_segment_wav_bytes(
    path: Path,
    start_sec: float,
    end_sec: float,
    denoised: bool = False,
) -> bytes:
    """Slice exact [start_sec, end_sec] segment from original (or denoised) audio as playable WAV bytes."""
    sr, multi, _bd = read_multichannel_audio(path, max_frames=48000 * 120)
    if sr <= 0 or multi.size == 0:
        raise ValueError("Unable to decode audio for segment playback.")
    mono = multi.mean(axis=1)
    i0 = max(0, int(round(start_sec * sr)))
    i1 = min(mono.size, int(round(end_sec * sr)))
    if i1 <= i0:
        i1 = min(mono.size, i0 + max(sr // 2, 1))
    seg = mono[i0:i1]
    if denoised:
        seg, _ = spectral_denoise_waveform(seg, sr)

    pcm = np.clip(seg * 32767.0, -32768, 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def run_atomic_audio_analysis(
    path: Path,
    num_bands: int = 24,
    window_sec: float = 1.5,
    hop_sec: float = 0.75,
) -> dict[str, Any]:
    """Perform multi-stage atomic audio decomposition without mutating original source audio."""
    sr, multi, bit_depth = read_multichannel_audio(path)
    if sr <= 0 or multi.size == 0:
        return {"error": "Could not decode audio waveform.", "source_file": path.name}

    n_samples, n_channels = multi.shape
    duration_sec = round(n_samples / float(sr), 4)
    nyquist = sr / 2.0
    mono = multi.mean(axis=1)
    clipping_ratio = float(np.mean(np.abs(mono) >= 0.99))

    # 1. Channel decomposition
    channels_info: list[dict[str, Any]] = []
    ch_names = ["left", "right"] if n_channels == 2 else [f"ch_{i}" for i in range(n_channels)]
    for c in range(n_channels):
        sig = multi[:, c]
        channels_info.append(
            {
                "channel": ch_names[c],
                "rms_energy": round(float(np.sqrt(np.mean(sig**2))), 6),
                "peak_amplitude": round(float(np.max(np.abs(sig))), 4),
                "clipping_ratio": round(float(np.mean(np.abs(sig) >= 0.99)), 5),
            }
        )

    # 2. STFT & FFT representations
    nperseg = min(1024, max(64, n_samples // 6))
    freqs, times, sxx = scipy_signal.spectrogram(mono, fs=sr, nperseg=nperseg)
    power_mean = sxx.mean(axis=1)
    fft_mag = np.abs(np.fft.rfft(mono[: min(n_samples, 65536)]))
    spectral_flux = float(np.mean(np.maximum(0.0, np.diff(np.log1p(sxx), axis=1)))) if sxx.shape[1] > 1 else 0.0

    # 3. 24+ Adaptive Frequency-Band Decomposition (respecting actual Nyquist ceiling!)
    n_bands = max(20, min(32, num_bands))
    f_min = 20.0
    f_max = max(f_min + 100.0, nyquist)
    edges = np.geomspace(f_min, f_max, n_bands + 1)

    bands_out: list[dict[str, Any]] = []
    for i in range(n_bands):
        lo, hi = float(edges[i]), float(edges[i + 1])
        mask = (freqs >= lo) & (freqs <= hi)
        if not np.any(mask):
            continue
        sub_sxx = sxx[mask, :]
        sub_f = freqs[mask]
        sub_mean = sub_sxx.mean(axis=1)
        energy = float(sub_mean.sum())
        peak_f = float(sub_f[int(np.argmax(sub_mean))])
        centroid = float(np.sum(sub_f * sub_mean) / (energy + 1e-12))
        bw = float(np.sqrt(np.sum(((sub_f - centroid) ** 2) * sub_mean) / (energy + 1e-12)))
        # Roll-off (85% cumulative band energy)
        csum = np.cumsum(sub_mean)
        ro_idx = int(np.searchsorted(csum, 0.85 * (csum[-1] + 1e-12)))
        rolloff = float(sub_f[min(ro_idx, len(sub_f) - 1)])
        med = float(np.median(sub_sxx)) + 1e-12
        snr_db = float(10.0 * np.log10((float(np.max(sub_sxx)) + 1e-12) / med))
        temporal_var = float(np.std(sub_sxx.mean(axis=0)))
        harmonicity = float(np.max(sub_mean) / (float(np.mean(sub_mean)) + 1e-12))

        if hi <= 300:
            tier = "low_frequency"
        elif hi <= 1500:
            tier = "lower_mid"
        elif hi <= 4500:
            tier = "mid_frequency"
        elif hi <= 9000:
            tier = "upper_mid"
        elif hi <= 20000:
            tier = "high_frequency"
        else:
            tier = "ultrasonic"

        bands_out.append(
            {
                "band_index": i + 1,
                "tier": tier,
                "freq_low_hz": round(lo, 1),
                "freq_high_hz": round(hi, 1),
                "spectral_energy": round(energy, 6),
                "peak_frequency_hz": round(peak_f, 1),
                "snr_db": round(snr_db, 2),
                "spectral_centroid_hz": round(centroid, 1),
                "spectral_bandwidth_hz": round(bw, 1),
                "spectral_rolloff_hz": round(rolloff, 1),
                "temporal_variation": round(temporal_var, 6),
                "harmonic_structure_ratio": round(min(50.0, harmonicity), 2),
            }
        )

    # 4. Wavelet & Log-Mel / CQT summaries
    wavelet_summary: dict[str, float] = {}
    if HAS_PYWT and pywt is not None and n_samples >= 256:
        try:
            coeffs = pywt.wavedec(mono[: min(n_samples, 32768)], "db4", level=4)
            wavelet_summary = {f"level_{idx}": round(float(np.mean(c**2)), 6) for idx, c in enumerate(coeffs)}
        except Exception:
            pass

    librosa_summary: dict[str, Any] = {}
    try:
        import librosa  # type: ignore

        mel = librosa.feature.melspectrogram(y=mono[: min(n_samples, sr * 15)], sr=sr, n_mels=64)
        log_mel = librosa.power_to_db(mel + 1e-10)
        librosa_summary["log_mel_shape"] = list(log_mel.shape)
        librosa_summary["log_mel_mean_db"] = round(float(log_mel.mean()), 2)
        if sr >= 4000 and n_samples >= 2048:
            cqt = np.abs(librosa.cqt(y=mono[: min(n_samples, sr * 6)], sr=sr, n_bins=36))
            librosa_summary["cqt_shape"] = list(cqt.shape)
            librosa_summary["cqt_peak_energy"] = round(float(cqt.max()), 4)
    except Exception:
        pass

    # 5. Denoising (keeps original intact)
    denoised_wave, denoise_meta = spectral_denoise_waveform(mono, sr)

    # 6. Overlapping-window Biological Event Segmentation
    win_n = max(64, int(round(window_sec * sr)))
    hop_n = max(32, int(round(hop_sec * sr)))
    noise_rms = float(np.percentile(np.abs(mono), 25)) + 1e-6

    events: list[dict[str, Any]] = []
    ev_idx = 0
    for start_i in range(0, max(1, n_samples - win_n + 1), hop_n):
        end_i = min(n_samples, start_i + win_n)
        seg_orig = mono[start_i:end_i]
        seg_clean = denoised_wave[start_i:end_i]
        rms_orig = float(np.sqrt(np.mean(seg_orig**2)))
        rms_clean = float(np.sqrt(np.mean(seg_clean**2)))
        seg_snr_db = float(20.0 * np.log10((rms_clean + 1e-6) / noise_rms))

        if rms_orig < 1e-4:
            continue

        # Dominant frequency of this exact window
        seg_f, seg_p = scipy_signal.welch(seg_clean, fs=sr, nperseg=min(512, len(seg_clean)))
        dom_f = float(seg_f[int(np.argmax(seg_p))]) if seg_p.size > 0 else 0.0
        geo = float(np.exp(np.mean(np.log(seg_p + 1e-12))))
        flat = min(1.0, max(0.0, geo / (float(np.mean(seg_p)) + 1e-12)))

        if flat > 0.65:
            status = "environmental_interference"
            review_reason = "broadband_background_noise"
        elif seg_snr_db < 6.0:
            status = "uncertain"
            review_reason = "low_snr_background_interference"
        else:
            status = "candidate_biological_event"
            review_reason = "clear_tonal_or_pulsed_signal"

        ev_idx += 1
        events.append(
            {
                "event_id": f"audio_event_{ev_idx:02d}",
                "source_file": path.name,
                "start_sec": round(start_i / float(sr), 2),
                "end_sec": round(end_i / float(sr), 2),
                "duration_sec": round((end_i - start_i) / float(sr), 2),
                "dominant_freq_hz": round(dom_f, 1),
                "snr_db": round(seg_snr_db, 2),
                "spectral_flatness": round(flat, 3),
                "event_confidence": round(min(0.99, max(0.1, (1.0 - flat) * min(1.0, seg_snr_db / 18.0))), 3),
                "classification_status": status,
                "review_reason": review_reason,
            }
        )
        if ev_idx >= 30:
            break

    return {
        "source_file": path.name,
        "original_preserved": True,
        "inspection": {
            "sample_rate_hz": sr,
            "nyquist_hz": round(nyquist, 1),
            "channels": n_channels,
            "bit_depth": bit_depth,
            "duration_sec": duration_sec,
            "clipping_ratio": round(clipping_ratio, 5),
            "is_ultrasonic": sr >= 96000,
            "spectral_flux": round(spectral_flux, 5),
            "fft_bins": int(fft_mag.size),
        },
        "channel_decomposition": channels_info,
        "frequency_bands_count": len(bands_out),
        "frequency_bands": bands_out,
        "time_frequency_representations": {
            "stft_shape": list(sxx.shape),
            "wavelet_energy_levels": wavelet_summary,
            **librosa_summary,
        },
        "denoising": denoise_meta,
        "biological_events": events,
    }
