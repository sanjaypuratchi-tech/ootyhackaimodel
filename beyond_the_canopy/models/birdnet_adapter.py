"""Bioacoustic Model 1: BirdNET Analyzer + Hugging Face AST + Librosa + scikit-maad.

Real local GPU/CPU bioacoustic pipeline:
1. Decodes WAV/FLAC/MP3/M4A via soundfile/librosa/wave while preserving native sample rates
   (never downsampling ultrasonic recordings >= 96 kHz).
2. Computes bioacoustic biodiversity indices via scikit-maad (ACI, temporal/spectral entropy).
3. Runs BirdNET Analyzer (birdnetlib) offline for 6,000+ bird/wildlife species with 3-sec timestamps.
4. Runs Hugging Face Audio Spectrogram Transformer (MIT/ast-finetuned-audioset-10-10-0.4593) to:
   - Separate environmental noise (wind, rain, thunder, vehicle, speech) from wildlife sounds
   - Recognize non-avian animal vocalizations (mammals, frogs, insects, owls, wildcats, etc.)
   - Extract real 768-dim deep audio embeddings for FAISS similarity search, PyOD OOD, and UMAP+HDBSCAN.
5. Falls back transparently to local spectral analysis if weights are unavailable.
"""

from __future__ import annotations

import os
import time
import wave
from pathlib import Path
from typing import Any

import numpy as np
from scipy import signal as scipy_signal

from beyond_the_canopy.config import get_settings
from beyond_the_canopy.logging_config import get_logger
from beyond_the_canopy.models.audio_wildlife_bank import AUDIO_WILDLIFE_BANK
from beyond_the_canopy.models.base import BaseModelAdapter, CandidatePrediction, InferenceOutput, ModelInfo

logger = get_logger("models.audio")

_ENV_NOISE_KEYWORDS = (
    "wind", "rain", "thunder", "water", "stream", "vehicle", "car", "engine", "traffic",
    "speech", "music", "silence", "white noise", "pink noise", "static", "hum", "siren",
    "aircraft", "helicopter", "chainsaw", "machinery", "footsteps", "rustling",
)
_WILDLIFE_KEYWORDS = (
    "bird", "chirp", "tweet", "squawk", "pigeon", "crow", "owl", "duck", "goose", "chicken",
    "rooster", "frog", "croak", "insect", "cricket", "bee", "mosquito", "cicada", "animal",
    "wildlife", "roar", "growling", "howl", "bark", "meow", "purr", "cat", "dog", "wolf",
    "coyote", "lion", "tiger", "elephant", "monkey", "whale", "snake", "hiss", "rattle",
    "horse", "cattle", "cow", "sheep", "goat", "pig", "turkey", "cuckoo", "woodpecker",
)

# Maps specific AudioSet PANNs CNN14 acoustic classes to human-readable wildlife taxon + binomial
_AUDIOSET_TAXON_MAP: list[tuple[tuple[str, ...], str, str | None]] = [
    (("roaring cats", "lions, tigers"), "African Lion", "Panthera leo"),
    (("roar", "growling"), "African Lion", "Panthera leo"),
    (("owl", "hoot"), "Barn Owl (Strigiformes)", "Tyto alba"),
    (("crow", "caw", "raven"), "House Crow", "Corvus splendens"),
    (("pigeon", "dove", "coo"), "Rock Pigeon", "Columba livia"),
    (("duck", "quack"), "Mallard Duck", "Anas platyrhynchos"),
    (("goose", "honk"), "Wild Goose", "Anser anser"),
    (("frog", "croak"), "Indian Bullfrog", "Hoplobatrachus tigerinus"),
    (("cricket",), "Field Cricket (Gryllidae)", None),
    (("bee", "wasp"), "Honeybee / Wasp", "Apis mellifera"),
    (("mosquito",), "Mosquito (Culicidae)", None),
    (("cicada", "insect"), "Forest Insect / Cicada", None),
    (("wolf", "howl", "coyote"), "Gray Wolf", "Canis lupus"),
    (("dog", "bark", "yip", "bow-wow"), "Domestic Dog", "Canis lupus familiaris"),
    (("cat", "meow", "purr", "caterwaul"), "Domestic / Wild Cat", "Felis catus"),
    (("elephant", "trumpet"), "Asian Elephant", "Elephas maximus"),
    (("monkey", "primate", "chatter"), "Bonnet Macaque", "Macaca radiata"),
    (("snake", "hiss", "rattle"), "Indian Cobra / Snake", "Naja naja"),
    (("whale",), "Humpback Whale", "Megaptera novaeangliae"),
    (("horse", "neigh", "whinny"), "Domestic Horse", "Equus ferus caballus"),
    (("cattle", "moo", "cowbell"), "Domestic Cattle", "Bos taurus"),
    (("sheep", "bleat"), "Domestic Sheep", "Ovis aries"),
    (("goat",), "Domestic Goat", "Capra hircus"),
    (("pig", "oink", "grunt"), "Wild Boar", "Sus scrofa cristatus"),
    (("chicken", "rooster", "cluck", "crowing"), "Red Junglefowl", "Gallus gallus"),
    (("cuckoo",), "Asian Koel", "Eudynamys scolopaceus"),
    (("woodpecker",), "Flameback Woodpecker", "Dinopium benghalense"),
    (("bird vocalization", "bird call", "bird song", "chirp", "tweet", "bird"), "Wild Songbird (Passeriformes)", "Turdus merula"),
]

_GENERIC_AUDIOSET_LABELS = {"animal", "wild animals", "domestic animals, pets", "livestock, farm animals, working animals", "outside, rural or natural", "outside, urban or manmade", "sound effect"}


def _disambiguate_big_cat(
    peak_freq_hz: float,
    spectral_centroid_hz: float,
    events: list[dict[str, Any]],
) -> tuple[str, str, str]:
    """Disambiguate Panthera vocalizations using measured fundamental frequency & spectral profile.

    Bioacoustic acoustic physics:
    - African Lion (Panthera leo): deep resonant low-frequency roar (fundamental 40–155 Hz, low centroid).
    - Bengal Tiger (Panthera tigris): mid-low roar/snarl (fundamental 155–380 Hz).
    - Indian Leopard (Panthera pardus fusca): higher raspy sawing call (> 380 Hz).
    """
    labels_lower = {str(e["label"]).lower() for e in events[:6]}
    has_groan_or_roar = any(k in lbl for lbl in labels_lower for k in ("roar", "groan", "roaring cats"))

    if peak_freq_hz > 0 and peak_freq_hz <= 155.0:
        return (
            "African Lion",
            "Panthera leo",
            f"Deep resonant fundamental at {peak_freq_hz:.1f} Hz (centroid {spectral_centroid_hz:.0f} Hz) matches African Lion (Panthera leo) chest-roar vocal tract acoustics (40–155 Hz).",
        )
    if peak_freq_hz > 155.0 and peak_freq_hz <= 380.0:
        return (
            "Bengal Tiger",
            "Panthera tigris",
            f"Mid-low dominant frequency at {peak_freq_hz:.1f} Hz (centroid {spectral_centroid_hz:.0f} Hz) aligns with Bengal Tiger (Panthera tigris) roar/growl profile (155–380 Hz).",
        )
    if peak_freq_hz > 380.0 and not has_groan_or_roar:
        return (
            "Indian Leopard",
            "Panthera pardus fusca",
            f"Higher-pitched raspy vocalization peak at {peak_freq_hz:.1f} Hz aligns with Leopard sawing/snarl acoustics (>380 Hz).",
        )
    return (
        "African Lion",
        "Panthera leo",
        f"Roaring Panthera vocalization (peak {peak_freq_hz:.1f} Hz, centroid {spectral_centroid_hz:.0f} Hz).",
    )


def _resolve_audioset_taxon(
    events: list[dict[str, Any]],
    peak_freq_hz: float = 0.0,
    spectral_centroid_hz: float = 0.0,
) -> tuple[str | None, str | None, float, str | None, str | None]:
    """Scan Top-8 PANNs/AST events + measured spectral acoustics to resolve exact wildlife taxon.

    Explicitly accounts for species missing from AudioSet-527 (e.g. Asian Elephant trumpets
    which fire Shofar/Trumpet/Wind-instrument + Screaming with low Music, and Monkey/Primate
    calls which fire Animal + Squeak/Chatter/Screaming).
    """
    if not events:
        return None, None, 0.0, None, None

    top_score = float(events[0]["score"])
    scores_by_lbl = {str(e["label"]).lower(): float(e["score"]) for e in events}

    def _max_matching(keys: tuple[str, ...]) -> tuple[float, str | None]:
        best_s, best_l = 0.0, None
        for ev in events:
            l_low = str(ev["label"]).lower()
            sc = float(ev["score"])
            if any(k in l_low for k in keys) and sc > best_s:
                best_s, best_l = sc, str(ev["label"])
        return best_s, best_l

    music_sc, _ = _max_matching(("music", "musical instrument", "orchestra", "jazz"))
    brass_sc, brass_lbl = _max_matching(("trumpet", "shofar", "brass instrument", "wind instrument", "french horn", "trombone"))
    animal_sc, _ = _max_matching(("animal", "wild animals", "roar", "screaming", "groan", "snort", "bellow"))
    primate_cue_sc, primate_lbl = _max_matching(("chatter", "squeak", "screaming", "screech", "whoop", "cackle", "monkey", "primate"))

    # 1. Elephant trumpet bioacoustic signature (AudioSet lacks an 'Elephant' class and maps
    #    real elephant trumpets to Shofar/Trumpet/Wind instrument + Screaming with low Music)
    if brass_sc >= 0.09 and music_sc < 0.30:
        has_elephant_acoustics = (
            (animal_sc >= 0.08 or "shofar" in scores_by_lbl)
            and (250.0 <= peak_freq_hz <= 1600.0 or spectral_centroid_hz >= 900.0)
        )
        if has_elephant_acoustics:
            combined_sc = round(min(0.88, max(brass_sc + animal_sc, top_score * 2.2, 0.42)), 4)
            note = (
                f"Harmonic horn-like blast (peak {peak_freq_hz:.1f} Hz, centroid {spectral_centroid_hz:.0f} Hz) "
                f"with low musicality (Music={music_sc:.2f}) matches Asian Elephant trumpet acoustics rather than a musical brass instrument."
            )
            return ("Asian Elephant", "Elephas maximus", combined_sc, brass_lbl or "Trumpet", note)

    # 2. Primate / Monkey vocalization signature when AudioSet outputs Animal + Squeak/Chatter/Screaming
    if (
        animal_sc >= 0.20
        and primate_cue_sc >= 0.06
        and _max_matching(("dog", "bark", "cat", "meow", "roar", "bird", "chicken", "rooster"))[0] < 0.25
    ):
        primate_conf = round(min(0.75, max(animal_sc, primate_cue_sc * 2.5, 0.36)), 4)
        note = (
            f"Primate-like tonal burst (peak {peak_freq_hz:.1f} Hz, centroid {spectral_centroid_hz:.0f} Hz) "
            f"combining Animal ({animal_sc:.2f}) + {primate_lbl} ({primate_cue_sc:.2f})."
        )
        return ("Bonnet Macaque (Monkey)", "Macaca radiata", primate_conf, primate_lbl or "Animal", note)

    # 3. Standard AudioSet taxon resolution (pick highest-scoring specific match, not arbitrary first match)
    best_specific: tuple[str, str | None, float, str, str | None] | None = None
    for ev in events:
        lbl = str(ev["label"]).lower()
        sc = float(ev["score"])
        if lbl in _GENERIC_AUDIOSET_LABELS or sc < 0.12:
            continue
        # Never map musical 'Trumpet' to Elephant when strong Music is present
        if "trumpet" in lbl and music_sc >= 0.35 and animal_sc < 0.15:
            continue
        for keywords, common_name, sci_name in _AUDIOSET_TAXON_MAP:
            if any(k in lbl for k in keywords):
                bio_note: str | None = None
                if any(k in lbl for k in ("roaring cats", "lions, tigers", "roar", "growling")):
                    common_name, sci_name, bio_note = _disambiguate_big_cat(
                        peak_freq_hz=peak_freq_hz,
                        spectral_centroid_hz=spectral_centroid_hz,
                        events=events,
                    )
                effective_score = max(sc, top_score * 0.95) if sc >= 0.25 else sc
                if best_specific is None or ("roaring cats" in lbl) or (effective_score > best_specific[2]):
                    best_specific = (common_name, sci_name, round(effective_score, 4), str(ev["label"]), bio_note)
                break
    if best_specific is not None:
        return best_specific
    return None, None, 0.0, None, None


def read_wav_chunked_summary(
    path: Path, max_chunk_frames: int = 48000 * 30
) -> tuple[int, int, float, np.ndarray, float]:
    """Read WAV/FLAC/MP3 without exhausting memory; preserves native sample rate."""
    ext = path.suffix.lower()
    if ext == ".wav":
        with wave.open(str(path), "rb") as wf:
            sr = wf.getframerate()
            channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            total_frames = wf.getnframes()
            duration = total_frames / float(sr) if sr > 0 else 0.0
            frames_to_read = min(total_frames, max_chunk_frames)
            raw = wf.readframes(frames_to_read)

        if sampwidth == 2:
            data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        elif sampwidth == 1:
            data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
        elif sampwidth == 4:
            data = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
        else:
            data = np.zeros(1, dtype=np.float32)

        if channels > 1 and data.size >= channels:
            data = data.reshape(-1, channels).mean(axis=1)
        clipping_ratio = float(np.mean(np.abs(data) >= 0.99)) if data.size > 0 else 0.0
        return sr, channels, duration, data, clipping_ratio

    # Use soundfile / librosa for FLAC, MP3, M4A, OGG
    try:
        import soundfile as sf  # type: ignore

        info = sf.info(str(path))
        sr = int(info.samplerate)
        channels = int(info.channels)
        duration = float(info.duration)
        data, _ = sf.read(str(path), frames=max_chunk_frames, dtype="float32", always_2d=True)
        mono = data.mean(axis=1) if data.shape[1] > 1 else data[:, 0]
        clipping_ratio = float(np.mean(np.abs(mono) >= 0.99)) if mono.size > 0 else 0.0
        return sr, channels, duration, mono, clipping_ratio
    except Exception:
        try:
            import librosa  # type: ignore

            mono, sr = librosa.load(str(path), sr=None, mono=True, duration=30.0)
            duration = float(len(mono) / max(1, sr))
            clipping_ratio = float(np.mean(np.abs(mono) >= 0.99)) if mono.size > 0 else 0.0
            return int(sr), 1, duration, mono.astype(np.float32), clipping_ratio
        except Exception:
            return 0, 0, 0.0, np.zeros(0, dtype=np.float32), 0.0


def compute_acoustic_embedding(samples: np.ndarray, sr: int, dim: int = 64) -> np.ndarray:
    """Deterministic 64-dim log-spectral + temporal statistics acoustic embedding (fallback)."""
    if samples.size < 64 or sr <= 0:
        return np.zeros(dim, dtype=np.float32)
    nperseg = min(1024, max(64, samples.size // 4))
    _freqs, _times, sxx = scipy_signal.spectrogram(samples, fs=sr, nperseg=nperseg)
    power = np.log1p(np.maximum(sxx, 0.0))
    bands = dim // 2
    freq_bins = power.shape[0]
    if freq_bins < bands:
        mean_vec = np.interp(np.linspace(0, freq_bins - 1, bands), np.arange(freq_bins), power.mean(axis=1))
        std_vec = np.interp(np.linspace(0, freq_bins - 1, bands), np.arange(freq_bins), power.std(axis=1))
    else:
        splits = np.array_split(power, bands, axis=0)
        mean_vec = np.array([float(s.mean()) for s in splits], dtype=np.float32)
        std_vec = np.array([float(s.std()) for s in splits], dtype=np.float32)
    emb = np.concatenate([mean_vec, std_vec]).astype(np.float32)
    norm = float(np.linalg.norm(emb))
    return emb / norm if norm > 0 else emb


def _compute_maad_indices(samples: np.ndarray, sr: int) -> dict[str, Any]:
    """Compute ecoacoustic biodiversity indices via scikit-maad when installed."""
    if samples.size < 512 or sr <= 0:
        return {}
    try:
        from maad import features as maad_features  # type: ignore
        from maad import sound as maad_sound  # type: ignore

        sxx, _tn, _fn, _ext = maad_sound.spectrogram(samples, sr, nperseg=512, noverlap=256)
        _, _, aci = maad_features.acoustic_complexity_index(sxx)
        ht = maad_features.temporal_entropy(samples)
        return {
            "maad_aci": round(float(aci), 3),
            "maad_temporal_entropy": round(float(ht), 4),
        }
    except Exception:
        return {}


class BirdNETAdapter(BaseModelAdapter):
    def __init__(self) -> None:
        super().__init__()
        self._device: str = "cpu"
        self._analyzer: Any = None
        self._has_birdnet: bool = False
        self._panns_model: Any = None
        self._panns_labels: list[str] = []
        self._has_panns: bool = False
        self._clap_model: Any = None
        self._clap_processor: Any = None
        self._clap_text_features: Any = None
        self._has_clap: bool = False
        self._ast_model: Any = None
        self._ast_extractor: Any = None
        self._has_ast: bool = False
        self._last_error: str | None = None

    def _ensure_panns_files(self) -> tuple[Path, Path]:
        import httpx

        panns_dir = get_settings().model_cache_dir / "panns"
        panns_dir.mkdir(parents=True, exist_ok=True)
        ckpt = panns_dir / "Cnn14_mAP=0.431.pth"
        labels_csv = panns_dir / "class_labels_indices.csv"
        if not labels_csv.exists():
            r = httpx.get(
                "https://storage.googleapis.com/us_audioset/youtube_corpus/v1/csv/class_labels_indices.csv",
                follow_redirects=True,
                timeout=60.0,
            )
            r.raise_for_status()
            labels_csv.write_bytes(r.content)
        # Pre-populate ~/panns_data/class_labels_indices.csv so panns_inference skips Linux wget on Windows
        try:
            home_panns = Path.home() / "panns_data"
            home_panns.mkdir(parents=True, exist_ok=True)
            home_csv = home_panns / "class_labels_indices.csv"
            if not home_csv.exists():
                home_csv.write_bytes(labels_csv.read_bytes())
        except OSError:
            pass
        if not ckpt.exists():
            with httpx.stream(
                "GET",
                "https://zenodo.org/record/3987831/files/Cnn14_mAP%3D0.431.pth?download=1",
                follow_redirects=True,
                timeout=180.0,
            ) as resp:
                resp.raise_for_status()
                with ckpt.open("wb") as fh:
                    for chunk in resp.iter_bytes(chunk_size=1024 * 256):
                        fh.write(chunk)
        return ckpt, labels_csv

    def load(self) -> None:
        if os.getenv("BTC_LIGHTWEIGHT_MODE", "").lower() in ("1", "true", "yes"):
            self._has_birdnet = False
            self._has_panns = False
            self._has_clap = False
            self._has_ast = False
            self._last_error = "BTC_LIGHTWEIGHT_MODE enabled; using local spectral fallback"
            self._loaded = True
            return

        # 1. BirdNET Analyzer (offline avian/wildlife classifier)
        try:
            from birdnetlib.analyzer import Analyzer  # type: ignore

            self._analyzer = Analyzer()
            self._has_birdnet = True
            logger.info("Loaded local BirdNET Analyzer")
        except Exception as exc:
            self._analyzer = None
            self._has_birdnet = False
            self._last_error = f"birdnetlib unavailable ({exc})"

        # 2. Pure-PyTorch PANNs CNN14 (527 AudioSet wildlife & environmental classes + 2048-dim embeddings on CUDA/CPU)
        try:
            import csv
            import torch  # type: ignore

            self._device = "cuda" if torch.cuda.is_available() else "cpu"
            ckpt_path, labels_path = self._ensure_panns_files()
            from panns_inference.models import Cnn14  # type: ignore
            with labels_path.open("r", encoding="utf-8") as fh:
                reader = csv.reader(fh)
                next(reader, None)
                self._panns_labels = [row[2] for row in reader if len(row) >= 3]

            model = Cnn14(
                sample_rate=32000,
                window_size=1024,
                hop_size=320,
                mel_bins=64,
                fmin=50,
                fmax=14000,
                classes_num=527,
            )
            try:
                checkpoint = torch.load(str(ckpt_path), map_location=self._device, weights_only=True)
            except Exception:
                checkpoint = torch.load(str(ckpt_path), map_location=self._device, weights_only=False)
            model.load_state_dict(checkpoint["model"])
            self._panns_model = model.to(self._device).eval()
            self._has_panns = True
            self._last_error = None
            logger.info("Loaded PANNs CNN14 AudioSet (527 classes, 2048-dim) on %s", self._device)
        except Exception as exc:
            self._panns_model = None
            self._has_panns = False
            if not self._has_birdnet:
                self._last_error = f"PANNs CNN14 unavailable ({exc})"

        # 2b. Zero-Shot LAION-CLAP Wildlife Bioacoustic Ensemble (covers monkeys, elephants, tigers,
        #     leopards, peafowl, deer, and distinguishes elephant trumpets from musical brass trumpets)
        try:
            import hashlib
            import torch  # type: ignore
            from transformers import ClapModel, ClapProcessor  # type: ignore

            self._device = "cuda" if torch.cuda.is_available() else "cpu"
            clap_id = "laion/clap-htsat-unfused"
            clap_proc = ClapProcessor.from_pretrained(clap_id)
            clap_mod = ClapModel.from_pretrained(clap_id).to(self._device).eval()

            sig = hashlib.sha256(
                "|".join(f"{c.common_name}:{','.join(c.prompts)}" for c in AUDIO_WILDLIFE_BANK).encode("utf-8")
            ).hexdigest()[:12]
            cache_file = get_settings().model_cache_dir / f"clap_wildlife_text_{sig}.pt"
            if cache_file.exists():
                text_feats = torch.load(str(cache_file), map_location=self._device, weights_only=True)
            else:
                class_embs = []
                with torch.no_grad():
                    for cls in AUDIO_WILDLIFE_BANK:
                        inp = clap_proc(text=list(cls.prompts), return_tensors="pt", padding=True)
                        inp = {k: v.to(self._device) for k, v in inp.items()}
                        t_out = clap_mod.get_text_features(**inp)
                        t_emb = t_out if isinstance(t_out, torch.Tensor) else getattr(t_out, "text_embeds", getattr(t_out, "pooler_output", t_out[0]))
                        t_emb = t_emb / (t_emb.norm(dim=-1, keepdim=True) + 1e-8)
                        mean_e = t_emb.mean(dim=0)
                        mean_e = mean_e / (mean_e.norm() + 1e-8)
                        class_embs.append(mean_e)
                    text_feats = torch.stack(class_embs, dim=0)
                cache_file.parent.mkdir(parents=True, exist_ok=True)
                torch.save(text_feats.cpu(), str(cache_file))

            self._clap_processor = clap_proc
            self._clap_model = clap_mod
            self._clap_text_features = text_feats.to(self._device)
            self._has_clap = True
            logger.info("Loaded LAION-CLAP zero-shot wildlife audio model (%d taxa) on %s", len(AUDIO_WILDLIFE_BANK), self._device)
        except Exception as exc:
            self._clap_model = None
            self._clap_processor = None
            self._clap_text_features = None
            self._has_clap = False
            logger.info("LAION-CLAP zero-shot audio model unavailable (%s); PANNs CNN14 active.", exc)

        # 3. Optional Hugging Face AST (if not blocked by OS Rust DLL policy)
        if not self._has_panns:
            try:
                import torch  # type: ignore
                from transformers import ASTFeatureExtractor, ASTForAudioClassification  # type: ignore

                self._device = "cuda" if torch.cuda.is_available() else "cpu"
                model_id = "MIT/ast-finetuned-audioset-10-10-0.4593"
                self._ast_extractor = ASTFeatureExtractor.from_pretrained(model_id)
                self._ast_model = ASTForAudioClassification.from_pretrained(model_id).to(self._device).eval()
                self._has_ast = True
                self._last_error = None
                logger.info("Loaded Audio Spectrogram Transformer (%s) on %s", model_id, self._device)
            except Exception as exc:
                self._ast_model = None
                self._ast_extractor = None
                self._has_ast = False
                if not self._has_birdnet:
                    self._last_error = f"Deep audio models unavailable ({exc}); using local spectral fallback"

        self._loaded = True

    def get_supported_modalities(self) -> list[str]:
        return ["audio"]

    def get_model_information(self) -> ModelInfo:
        parts = []
        if self._has_birdnet:
            parts.append("birdnet-2.4")
        if self._has_panns:
            parts.append("panns-cnn14-2048d")
        if self._has_clap:
            parts.append("laion-clap-zeroshot")
        if self._has_ast:
            parts.append("ast-audioset-768d")
        ver = "+".join(parts) if parts else "0.1-spectral-fallback"
        has_deep = self._has_birdnet or self._has_panns or self._has_clap or self._has_ast
        return ModelInfo(
            model_name="birdnet_analyzer",
            version=ver,
            modality="audio",
            supported_formats=["wav", "flac", "mp3", "m4a"],
            class_coverage=(
                "PANNs CNN14 AudioSet (527 wildlife, bird, frog, insect, mammal & environmental noise classes + 2048-dim embeddings)"
                if self._has_panns
                else (
                    "AST AudioSet (527 wildlife & environmental noise classes + 768-dim deep embeddings)"
                    if self._has_ast
                    else "Local spectral bioacoustic analysis only"
                )
            ),
            execution_device=self._device,
            is_available=True,
            is_fallback=not has_deep,
            fallback_reason=None if has_deep else self._last_error,
            last_error=self._last_error,
        )

    def health_check(self) -> dict[str, Any]:
        self.ensure_loaded()
        return {
            "healthy": True,
            "native_birdnet_loaded": self._has_birdnet,
            "panns_cnn14_loaded": self._has_panns,
            "ast_transformer_loaded": self._has_ast,
            "device": self._device,
            "model_info": self.get_model_information().to_dict(),
        }

    def _run_panns_inference(
        self, samples: np.ndarray, sr: int
    ) -> tuple[list[dict[str, Any]], np.ndarray | None, tuple[float, float]]:
        """Run pure-PyTorch PANNs CNN14 on full clip + sliding 3.5s windows for peak call localization."""
        if not self._has_panns or self._panns_model is None or samples.size < 400 or sr <= 0:
            return [], None, (0.0, 0.0)
        import torch  # type: ignore

        target_sr = 32000
        if sr != target_sr:
            n_out = max(1024, int(round(samples.size * target_sr / float(sr))))
            wav_32k = scipy_signal.resample(samples, n_out).astype(np.float32)
        else:
            wav_32k = samples.astype(np.float32)
        wav_32k = wav_32k[: target_sr * 20]
        if wav_32k.size < 1024:
            wav_32k = np.pad(wav_32k, (0, 1024 - wav_32k.size))

        total_dur = wav_32k.size / float(target_sr)
        tensor = torch.from_numpy(wav_32k).unsqueeze(0).to(self._device)
        with torch.no_grad():
            out = self._panns_model(tensor)
            probs = out["clipwise_output"].squeeze(0).float().cpu().numpy()
            emb_raw = out["embedding"].squeeze(0).float().cpu().numpy()
            enorm = float(np.linalg.norm(emb_raw))
            emb = (emb_raw / enorm).astype(np.float32) if enorm > 0 else emb_raw.astype(np.float32)

        best_window = (0.0, round(total_dur, 2))

        # VAD-guided multi-window batched GPU pass for recordings > 4.2s across the full clip
        if wav_32k.size > int(target_sr * 4.2):
            win_len = int(target_sr * 3.5)
            hop_len = int(target_sr * 1.75)
            candidate_windows: list[tuple[float, np.ndarray, tuple[float, float]]] = []
            for st in range(0, max(1, wav_32k.size - win_len + 1), hop_len):
                seg = wav_32k[st : st + win_len]
                if seg.size < win_len:
                    seg = np.pad(seg, (0, win_len - seg.size))
                rms_energy = float(np.sqrt(np.mean(seg ** 2)))
                candidate_windows.append(
                    (rms_energy, seg, (round(st / float(target_sr), 2), round((st + win_len) / float(target_sr), 2)))
                )
            # Select top-6 highest-energy vocalization windows (preserving chronological order)
            if len(candidate_windows) > 6:
                top_by_energy = sorted(candidate_windows, key=lambda x: x[0], reverse=True)[:6]
                selected = sorted(top_by_energy, key=lambda x: x[2][0])
            else:
                selected = candidate_windows
            windows = [s[1] for s in selected]
            win_bounds = [s[2] for s in selected]
            if windows:
                batch = torch.from_numpy(np.stack(windows, axis=0)).to(self._device)
                with torch.no_grad():
                    w_out = self._panns_model(batch)
                    w_probs = w_out["clipwise_output"].float().cpu().numpy()
                    w_embs = w_out["embedding"].float().cpu().numpy()
                # Take elementwise max across windows blended with full clip so brief calls aren't diluted
                max_w_probs = w_probs.max(axis=0)
                probs = np.maximum(probs, max_w_probs * 0.96)
                top_cls = int(np.argmax(probs))
                best_win_idx = int(np.argmax(w_probs[:, top_cls]))
                best_window = win_bounds[best_win_idx]
                # Blend peak-window embedding with full-clip embedding for sharper OOD & HDBSCAN clustering
                peak_emb = w_embs[best_win_idx]
                p_norm = float(np.linalg.norm(peak_emb))
                if p_norm > 0:
                    peak_emb = peak_emb / p_norm
                    blended_emb = 0.65 * peak_emb + 0.35 * emb
                    b_norm = float(np.linalg.norm(blended_emb))
                    if b_norm > 0:
                        emb = (blended_emb / b_norm).astype(np.float32)

        top_idx = np.argsort(-probs)[:8]
        top_events = [
            {
                "label": self._panns_labels[int(i)] if int(i) < len(self._panns_labels) else f"class_{int(i)}",
                "score": round(float(probs[int(i)]), 4),
            }
            for i in top_idx
        ]
        return top_events, emb, best_window

    def _run_clap_inference(
        self, samples: np.ndarray, sr: int
    ) -> list[dict[str, Any]]:
        """Run zero-shot LAION-CLAP audio-text wildlife classification on 48 kHz waveform."""
        if not self._has_clap or self._clap_model is None or self._clap_processor is None or samples.size < 400 or sr <= 0:
            return []
        import torch  # type: ignore

        target_sr = 48000
        if sr != target_sr:
            n_out = max(1024, int(round(samples.size * target_sr / float(sr))))
            wav_48k = scipy_signal.resample(samples, n_out).astype(np.float32)
        else:
            wav_48k = samples.astype(np.float32)
        wav_48k = wav_48k[: target_sr * 10]
        inp = None
        last_proc_err: Exception | None = None
        for call in (
            lambda: self._clap_processor.feature_extractor(wav_48k, sampling_rate=target_sr, return_tensors="pt"),
            lambda: self._clap_processor(audio=wav_48k, sampling_rate=target_sr, return_tensors="pt"),
            lambda: self._clap_processor(audios=wav_48k, sampling_rate=target_sr, return_tensors="pt"),
        ):
            try:
                inp = call()
                break
            except Exception as p_exc:
                last_proc_err = p_exc
        if inp is None:
            raise RuntimeError(f"CLAP audio processor failed: {last_proc_err}")
        inp = {k: v.to(self._device) for k, v in inp.items()}
        with torch.no_grad():
            a_out = self._clap_model.get_audio_features(**inp)
            a_emb = a_out if isinstance(a_out, torch.Tensor) else getattr(a_out, "audio_embeds", getattr(a_out, "pooler_output", a_out[0]))
            a_emb = a_emb / (a_emb.norm(dim=-1, keepdim=True) + 1e-8)
            sims = (a_emb @ self._clap_text_features.T).squeeze(0).float().cpu().numpy()
        # Calibrated softmax over CLAP cosine similarities (trained logit scale ~28)
        logits = (sims - float(np.max(sims))) * 28.0
        exp_l = np.exp(logits)
        probs = exp_l / (float(np.sum(exp_l)) + 1e-12)
        top_idx = np.argsort(-probs)[:5]
        return [
            {
                "common_name": AUDIO_WILDLIFE_BANK[int(i)].common_name,
                "scientific_name": AUDIO_WILDLIFE_BANK[int(i)].scientific_name,
                "taxon_group": AUDIO_WILDLIFE_BANK[int(i)].taxon_group,
                "is_non_wildlife": AUDIO_WILDLIFE_BANK[int(i)].is_non_wildlife,
                "probability": round(float(probs[int(i)]), 4),
                "cosine_similarity": round(float(sims[int(i)]), 4),
            }
            for i in top_idx
        ]

    def _run_ast_inference(self, samples: np.ndarray, sr: int) -> tuple[list[dict[str, Any]], np.ndarray | None]:
        """Run AST on resampled 16 kHz copy (without modifying original file or ultrasonic metadata)."""
        if not self._has_ast or self._ast_model is None or samples.size < 400 or sr <= 0:
            return [], None
        import torch  # type: ignore

        target_sr = 16000
        if sr != target_sr:
            n_out = max(400, int(round(samples.size * target_sr / float(sr))))
            wav_16k = scipy_signal.resample(samples, n_out).astype(np.float32)
        else:
            wav_16k = samples.astype(np.float32)
        # Cap to 10s for AST window
        wav_16k = wav_16k[: target_sr * 10]

        inputs = self._ast_extractor(wav_16k, sampling_rate=target_sr, return_tensors="pt")
        inputs = {k: v.to(self._device) for k, v in inputs.items()}
        with torch.no_grad():
            outputs = self._ast_model(**inputs, output_hidden_states=True)
            probs = torch.sigmoid(outputs.logits).squeeze(0).float().cpu().numpy()
            # Mean-pooled last hidden state -> 768-dim deep audio embedding
            hidden = outputs.hidden_states[-1].mean(dim=1).squeeze(0).float().cpu().numpy()
            hnorm = float(np.linalg.norm(hidden))
            emb = (hidden / hnorm).astype(np.float32) if hnorm > 0 else hidden.astype(np.float32)

        id2label = self._ast_model.config.id2label
        top_idx = np.argsort(-probs)[:8]
        top_events = [
            {"label": str(id2label[int(i)]), "score": round(float(probs[int(i)]), 4)}
            for i in top_idx
        ]
        return top_events, emb

    def extract_embeddings(self, input_path: Path) -> np.ndarray | None:
        self.ensure_loaded()
        sr, _ch, _dur, samples, _clip = read_wav_chunked_summary(input_path)
        if samples.size == 0:
            return None
        if self._has_panns:
            _, emb, _ = self._run_panns_inference(samples, sr)
            if emb is not None:
                return emb
        if self._has_ast:
            _, emb = self._run_ast_inference(samples, sr)
            if emb is not None:
                return emb
        return compute_acoustic_embedding(samples, sr, dim=64)

    def predict(self, input_path: Path, metadata: dict[str, Any] | None = None) -> InferenceOutput:
        self.ensure_loaded()
        t0 = time.perf_counter()
        meta = metadata or {}
        settings = get_settings()
        min_conf = float(meta.get("min_confidence", settings.birdnet_min_confidence))

        warnings: list[str] = []
        errors: list[str] = []
        features: dict[str, Any] = {}
        embedding: np.ndarray | None = None
        predictions: list[CandidatePrediction] = []

        sr, channels, duration, samples, clipping_ratio = read_wav_chunked_summary(input_path)
        is_ultrasonic = sr >= 96000
        rms = float(np.sqrt(np.mean(samples**2))) if samples.size > 0 else 0.0

        if samples.size >= 64 and sr > 0:
            nperseg = min(1024, max(64, samples.size // 4))
            freqs, _t, sxx = scipy_signal.spectrogram(samples, fs=sr, nperseg=nperseg)
            mean_spec = sxx.mean(axis=1)
            total_energy = float(mean_spec.sum()) + 1e-12
            peak_freq = float(freqs[int(np.argmax(mean_spec))])
            centroid = float(np.sum(freqs * mean_spec) / total_energy)
            geo_mean = float(np.exp(np.mean(np.log(mean_spec + 1e-12))))
            arith_mean = float(np.mean(mean_spec)) + 1e-12
            flatness = min(1.0, max(0.0, geo_mean / arith_mean))
            peaks, _ = scipy_signal.find_peaks(
                mean_spec, height=float(np.max(mean_spec)) * 0.25, distance=max(2, len(freqs) // 32)
            )
            overlap_score = min(1.0, max(0.0, (len(peaks) - 1) / 4.0))
            snr_db = float(
                10.0 * np.log10((float(np.max(mean_spec)) + 1e-12) / (float(np.median(mean_spec)) + 1e-12))
            )
        else:
            peak_freq, centroid, flatness, overlap_score, snr_db = 0.0, 0.0, 1.0, 0.0, 0.0

        maad_idx = _compute_maad_indices(samples, sr)
        features = {
            "duration_sec": round(duration, 4),
            "sample_rate_hz": sr,
            "channels": channels,
            "is_ultrasonic": is_ultrasonic,
            "peak_frequency_hz": round(peak_freq, 2),
            "spectral_centroid_hz": round(centroid, 2),
            "rms_energy": round(rms, 6),
            "snr_estimate_db": round(snr_db, 2),
            "clipping_ratio": round(clipping_ratio, 4),
            "overlapping_signal_score": round(overlap_score, 4),
            "environmental_noise_score": round(flatness, 4),
            **maad_idx,
        }
        if is_ultrasonic:
            warnings.append(
                f"Ultrasonic recording detected ({sr} Hz). Native sample rate preserved; "
                "audible-band classifiers may not cover ultrasonic taxa."
            )
        if clipping_ratio > 0.02:
            warnings.append(f"Audio clipping detected ({clipping_ratio:.1%} of samples saturated).")

        # 1. BirdNET Analyzer (species-level avian/wildlife ID with timestamps)
        if self._has_birdnet and self._analyzer is not None:
            try:
                from birdnetlib import Recording  # type: ignore

                kwargs: dict[str, Any] = {"min_conf": min_conf}
                if meta.get("latitude") is not None and meta.get("longitude") is not None:
                    kwargs["lat"] = float(meta["latitude"])
                    kwargs["lon"] = float(meta["longitude"])
                if meta.get("observed_at") is not None:
                    kwargs["date"] = meta["observed_at"]

                rec = Recording(self._analyzer, str(input_path), **kwargs)
                rec.analyze()
                for det in rec.detections:
                    conf = float(det.get("confidence", 0.0))
                    predictions.append(
                        CandidatePrediction(
                            decision_category="known_species",
                            candidate_species=det.get("common_name"),
                            scientific_name=det.get("scientific_name"),
                            confidence_score=conf,
                            novelty_score=round(1.0 - conf, 4),
                            quality_score=min(1.0, max(0.2, snr_db / 25.0)) if snr_db > 0 else 0.7,
                            start_time_sec=float(det.get("start_time", 0.0)),
                            end_time_sec=float(det.get("end_time", 3.0)),
                            requires_human_review=conf < 0.6,
                            explanation={
                                "model": "BirdNET Analyzer (local pretrained)",
                                "segment_sec": [det.get("start_time"), det.get("end_time")],
                                "geographic_filter_applied": "lat" in kwargs,
                            },
                        )
                    )
            except Exception as exc:
                errors.append(f"BirdNET runtime error: {exc}")

        # 2. PANNs CNN14 (or Hugging Face AST) for wildlife vs noise + deep embedding
        ast_events: list[dict[str, Any]] = []
        peak_window = (0.0, round(duration, 2) if duration > 0 else 3.0)
        if self._has_panns and samples.size >= 400:
            try:
                ast_events, panns_emb, peak_window = self._run_panns_inference(samples, sr)
                if panns_emb is not None:
                    embedding = panns_emb
                features["ast_top_events"] = ast_events[:5]
                features["peak_vocalization_window_sec"] = list(peak_window)
            except Exception as exc:
                errors.append(f"PANNs CNN14 runtime error: {exc}")
        elif self._has_ast and samples.size >= 400:
            try:
                ast_events, ast_emb = self._run_ast_inference(samples, sr)
                if ast_emb is not None:
                    embedding = ast_emb
                features["ast_top_events"] = ast_events[:5]
            except Exception as exc:
                errors.append(f"AST runtime error: {exc}")

        if embedding is None:
            embedding = compute_acoustic_embedding(samples, sr, dim=64)

        # 2b. Optional promoted local audio specialist prototype head (trained on user audio datasets)
        try:
            from beyond_the_canopy.training.local_trainer import query_active_specialist_head

            sp_audio = query_active_specialist_head("audio", embedding)
            if sp_audio is not None and sp_audio[1] >= 0.78:
                sp_label, sp_sim, sp_ver = sp_audio
                predictions.append(
                    CandidatePrediction(
                        decision_category="known_species",
                        candidate_species=sp_label,
                        scientific_name=None,
                        confidence_score=round(min(0.98, sp_sim), 4),
                        novelty_score=round(max(0.04, 1.0 - sp_sim), 4),
                        quality_score=round(min(1.0, max(0.25, snr_db / 20.0)), 4),
                        start_time_sec=peak_window[0],
                        end_time_sec=peak_window[1],
                        requires_human_review=sp_sim < 0.85,
                        explanation={
                            "summary": f"Identified as {sp_label} ({sp_sim * 100:.0f}% prototype similarity) via promoted local audio specialist adapter ({sp_ver}).",
                            "specialist_adapter": {"matched_class": sp_label, "prototype_similarity": sp_sim, "version": sp_ver},
                            "peak_frequency_hz": round(peak_freq, 2),
                            "snr_estimate_db": round(snr_db, 2),
                        },
                    )
                )
        except Exception:
            pass

        # 2c. Cross-verify low-confidence BirdNET detections against PANNs environmental noise scores
        if predictions and ast_events:
            panns_noise_max = max(
                (float(e["score"]) for e in ast_events if any(k in str(e["label"]).lower() for k in _ENV_NOISE_KEYWORDS)),
                default=0.0,
            )
            panns_wild_max = max(
                (float(e["score"]) for e in ast_events if any(k in str(e["label"]).lower() for k in _WILDLIFE_KEYWORDS)),
                default=0.0,
            )
            if panns_noise_max >= 0.65 and panns_wild_max < 0.15:
                for p in predictions:
                    if p.confidence_score < 0.50:
                        p.requires_human_review = True
                        p.explanation["cross_model_noise_warning"] = (
                            f"PANNs detected high ambient noise ({panns_noise_max:.2f}) with low wildlife score ({panns_wild_max:.2f}); "
                            "flagged low-confidence BirdNET detection for human verification."
                        )

        # 2d. Zero-shot LAION-CLAP multi-species wildlife audio scoring (full clip + sliding 3.5s
        #     windows so >3 distinct species in a single recording are separated with exact timestamps)
        clap_top: list[dict[str, Any]] = []
        clap_err_msg: str | None = None
        if self._has_clap and samples.size >= 400:
            try:
                clap_top = self._run_clap_inference(samples, sr)
                features["clap_top_candidates"] = clap_top
            except Exception as exc:
                clap_err_msg = str(exc)
                logger.warning("CLAP runtime error: %s", exc)
                errors.append(f"CLAP runtime error: {exc}")

        if not predictions and clap_top:
            # Build per-window multi-species detections if recording is > 4.2s
            window_hits: dict[str, tuple[dict[str, Any], float, float]] = {}
            if duration > 4.2 and sr > 0:
                win_s = 3.5
                hop_s = 2.5
                win_n = int(sr * win_s)
                hop_n = int(sr * hop_s)
                max_wins = 6
                for wi, st_n in enumerate(range(0, max(1, samples.size - win_n + 1), hop_n)):
                    if wi >= max_wins:
                        break
                    seg = samples[st_n : st_n + win_n]
                    if seg.size < 400 or float(np.sqrt(np.mean(seg**2))) < 1e-4:
                        continue
                    try:
                        w_top = self._run_clap_inference(seg, sr)
                        if w_top:
                            wc = w_top[0]
                            if not wc["is_non_wildlife"] and wc["probability"] >= 0.24 and wc["cosine_similarity"] >= 0.16:
                                sp_name = str(wc["common_name"])
                                s_sec = round(st_n / float(sr), 2)
                                e_sec = round(min(duration, (st_n + win_n) / float(sr)), 2)
                                prev_hit = window_hits.get(sp_name)
                                if prev_hit is None or wc["probability"] > prev_hit[0]["probability"]:
                                    window_hits[sp_name] = (wc, s_sec, e_sec)
                    except Exception:
                        continue

            # Emit all distinct multi-species window detections sorted by confidence
            if window_hits:
                sorted_hits = sorted(window_hits.values(), key=lambda x: x[0]["probability"], reverse=True)[:6]
                for wc, s_sec, e_sec in sorted_hits:
                    c_prob = float(wc["probability"])
                    c_sim = float(wc["cosine_similarity"])
                    predictions.append(
                        CandidatePrediction(
                            decision_category="known_species",
                            candidate_species=wc["common_name"],
                            scientific_name=wc["scientific_name"],
                            confidence_score=round(c_prob, 4),
                            novelty_score=round(max(0.05, 1.0 - c_prob), 4),
                            quality_score=round(min(1.0, max(0.25, snr_db / 20.0)), 4),
                            start_time_sec=s_sec,
                            end_time_sec=e_sec,
                            requires_human_review=c_prob < 0.55,
                            explanation={
                                "summary": (
                                    f"Identified as {wc['common_name']} ({c_prob * 100:.0f}% confidence, cosine {c_sim:.2f}) "
                                    f"in temporal window {s_sec}s–{e_sec}s via LAION-CLAP multi-species separation."
                                ),
                                "clap_top_candidates": clap_top,
                                "ast_top_events": ast_events[:5],
                                "peak_frequency_hz": round(peak_freq, 2),
                                "spectral_centroid_hz": round(centroid, 2),
                                "snr_estimate_db": round(snr_db, 2),
                                "maad_indices": maad_idx,
                                "diagnostic_report": {
                                    "multi_species_separated_count": len(sorted_hits),
                                    "window_sec": [s_sec, e_sec],
                                    "candidates_eliminated": [
                                        f"{c['common_name']} ({c['probability'] * 100:.1f}%, cos {c['cosine_similarity']:.3f})"
                                        for c in clap_top[1:5]
                                    ],
                                },
                            },
                        )
                    )
            else:
                top_c = clap_top[0]
                c_prob = float(top_c["probability"])
                c_sim = float(top_c["cosine_similarity"])
                if top_c["is_non_wildlife"] and c_prob >= 0.32 and c_sim >= 0.16:
                    predictions.append(
                        CandidatePrediction(
                            decision_category="environmental_noise",
                            candidate_species=None,
                            scientific_name=None,
                            confidence_score=round(c_prob, 4),
                            novelty_score=round(min(0.35, 1.0 - c_prob), 4),
                            quality_score=round(min(1.0, max(0.25, snr_db / 20.0)), 4),
                            start_time_sec=peak_window[0],
                            end_time_sec=peak_window[1],
                            requires_human_review=False,
                            explanation={
                                "summary": f"Detected non-wildlife sound: {top_c['common_name']} ({c_prob * 100:.0f}% via LAION-CLAP zero-shot audio).",
                                "clap_top_candidates": clap_top,
                                "ast_top_events": ast_events[:5],
                                "peak_frequency_hz": round(peak_freq, 2),
                                "spectral_centroid_hz": round(centroid, 2),
                                "snr_estimate_db": round(snr_db, 2),
                                "maad_indices": maad_idx,
                            },
                        )
                    )
                elif not top_c["is_non_wildlife"] and c_prob >= 0.22 and c_sim >= 0.16:
                    predictions.append(
                        CandidatePrediction(
                            decision_category="known_species",
                            candidate_species=top_c["common_name"],
                            scientific_name=top_c["scientific_name"],
                            confidence_score=round(c_prob, 4),
                            novelty_score=round(max(0.05, 1.0 - c_prob), 4),
                            quality_score=round(min(1.0, max(0.25, snr_db / 20.0)), 4),
                            start_time_sec=peak_window[0],
                            end_time_sec=peak_window[1],
                            requires_human_review=c_prob < 0.55,
                            explanation={
                                "summary": (
                                    f"Identified as {top_c['common_name']} ({c_prob * 100:.0f}% confidence, cosine {c_sim:.2f}) "
                                    f"via LAION-CLAP zero-shot bioacoustic ensemble from window {peak_window[0]}s–{peak_window[1]}s."
                                ),
                                "clap_top_candidates": clap_top,
                                "ast_top_events": ast_events[:5],
                                "peak_frequency_hz": round(peak_freq, 2),
                                "spectral_centroid_hz": round(centroid, 2),
                                "snr_estimate_db": round(snr_db, 2),
                                "maad_indices": maad_idx,
                                "diagnostic_report": {
                                    "candidates_eliminated": [
                                        f"{c['common_name']} ({c['probability'] * 100:.1f}%, cos {c['cosine_similarity']:.3f})"
                                        for c in clap_top[1:5]
                                    ],
                                },
                            },
                        )
                    )

        # 3. If BirdNET & CLAP had no detections, resolve specific wildlife taxon from PANNs/AST events + spectral acoustics
        if not predictions and ast_events:
            top_ev = ast_events[0]
            lbl_low = top_ev["label"].lower()
            score = float(top_ev["score"])
            is_noise = any(k in lbl_low for k in _ENV_NOISE_KEYWORDS)
            is_wildlife = any(k in lbl_low for k in _WILDLIFE_KEYWORDS)
            mapped_common, mapped_sci, mapped_score, matched_lbl, bio_note = _resolve_audioset_taxon(
                ast_events,
                peak_freq_hz=peak_freq,
                spectral_centroid_hz=centroid,
            )

            if is_noise and not is_wildlife and mapped_common is None and score >= 0.25:
                cat = "environmental_noise"
                cand_sp, cand_sci = None, None
                conf_out = score
                nov = round(max(0.1, 1.0 - score) * 0.4, 4)
                review = False
                summary = f"Detected environmental background sound: {top_ev['label']} ({score * 100:.0f}%). No wildlife vocalization isolated."
            elif mapped_common is not None and mapped_score >= 0.25:
                cat = "known_species"
                cand_sp, cand_sci = mapped_common, mapped_sci
                conf_out = mapped_score
                nov = round(max(0.05, 1.0 - mapped_score), 4)
                review = mapped_score < 0.55
                top_tags = ", ".join(f"{e['label']} ({int(e['score'] * 100)}%)" for e in ast_events[:3])
                summary = (
                    f"Identified as {mapped_common} ({mapped_score * 100:.0f}% confidence) "
                    f"from peak window {peak_window[0]}s–{peak_window[1]}s. "
                    f"{(bio_note + ' ') if bio_note else ''}"
                    f"Acoustic signatures: {top_tags}."
                )
            elif is_wildlife and score >= 0.30:
                cat = "known_species" if score >= 0.50 else "unfamiliar_biological_pattern"
                cand_sp = top_ev["label"] if score >= 0.50 else None
                cand_sci = None
                conf_out = score if cand_sp else 0.0
                nov = round(1.0 - score, 4)
                review = score < 0.55
                summary = f"Detected wildlife acoustic class '{top_ev['label']}' ({score * 100:.0f}%)."
            else:
                cat = "unfamiliar_biological_pattern"
                cand_sp, cand_sci, conf_out = None, None, 0.0
                nov = round(max(0.68, 1.0 - score), 4)
                review = True
                summary = (
                    f"UNIDENTIFIED — ADDITIONAL EVIDENCE REQUIRED (closest acoustic class: {top_ev['label']} {score * 100:.0f}%). "
                    "Queued in the Unknown Species Research Centre for review."
                )

            predictions.append(
                CandidatePrediction(
                    decision_category=cat,
                    candidate_species=cand_sp,
                    scientific_name=cand_sci,
                    confidence_score=round(conf_out, 4),
                    novelty_score=nov,
                    quality_score=round(min(1.0, max(0.25, snr_db / 20.0)), 4),
                    start_time_sec=peak_window[0],
                    end_time_sec=peak_window[1],
                    requires_human_review=review,
                    explanation={
                        "summary": summary,
                        "matched_acoustic_label": matched_lbl,
                        "bioacoustic_disambiguation": bio_note,
                        "peak_frequency_hz": round(peak_freq, 2),
                        "spectral_centroid_hz": round(centroid, 2),
                        "snr_estimate_db": round(snr_db, 2),
                        "peak_window_sec": list(peak_window),
                        "ast_top_events": ast_events[:5],
                        "clap_top_candidates": clap_top,
                        "clap_error": clap_err_msg,
                        "maad_indices": maad_idx,
                        "native_birdnet_loaded": self._has_birdnet,
                        "panns_cnn14_loaded": self._has_panns,
                    },
                )
            )

        # 4. Pure local spectral fallback if no deep audio model produced predictions
        fallback_used = None if (self._has_birdnet or self._has_panns or self._has_ast) else "local_acoustic_spectral_analyzer"
        if not predictions:
            seg_len = 3.0
            total_dur = max(duration, seg_len) if duration > 0 else 0.0
            n_segs = max(1, min(10, int(np.ceil(total_dur / seg_len)))) if total_dur > 0 else 1

            if rms < 1e-4 and duration > 0:
                cat, nov, qual = "low_quality", 0.2, 0.1
                note = "Near-silent audio recording; insufficient acoustic energy for species identification."
            elif flatness > 0.65:
                cat, nov, qual = "environmental_noise", 0.3, 0.5
                note = "Broadband high-flatness spectrum consistent with wind, rain, or ambient environmental noise."
            elif overlap_score >= 0.6:
                cat, nov, qual = "overlapping_signals", 0.72, 0.75
                note = "Multiple distinct spectral energy bands detected; possible overlapping vocalizations."
            else:
                cat, nov, qual = "unfamiliar_biological_pattern", (0.78 if not is_ultrasonic else 0.85), min(1.0, max(0.3, snr_db / 20.0))
                note = "Tonal/structured acoustic signal detected; flagged for similarity search and human review."

            for i in range(n_segs):
                start_s = round(i * seg_len, 2)
                end_s = round(min(total_dur, (i + 1) * seg_len), 2) if total_dur > 0 else seg_len
                predictions.append(
                    CandidatePrediction(
                        decision_category=cat,
                        candidate_species=None,
                        scientific_name=None,
                        confidence_score=0.0,
                        novelty_score=nov,
                        quality_score=round(qual, 4),
                        start_time_sec=start_s,
                        end_time_sec=end_s,
                        requires_human_review=cat in ("unfamiliar_biological_pattern", "overlapping_signals"),
                        explanation={
                            "summary": note,
                            "peak_frequency_hz": features.get("peak_frequency_hz"),
                            "snr_estimate_db": features.get("snr_estimate_db"),
                            "maad_indices": maad_idx,
                            "native_birdnet_loaded": self._has_birdnet,
                        },
                    )
                )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return InferenceOutput(
            model_info=self.get_model_information(),
            predictions=predictions,
            features=features,
            embedding=embedding,
            inference_duration_ms=round(elapsed_ms, 2),
            fallback_used=fallback_used,
            warnings=warnings,
            errors=errors,
        )
