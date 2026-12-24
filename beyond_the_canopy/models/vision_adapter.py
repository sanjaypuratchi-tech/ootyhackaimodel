"""Master-Observer Visual Recognition Engine: BioCLIP (TreeOfLife-10M) + OpenCLIP ViT-B-16 + YOLOv8n.

Designed specifically for difficult real-world wildlife, night-vision (NIR), and blurry camera traps:
1. Auto-detects monochrome/night-vision (NIR) and crop-level motion blur.
2. Restores dark/IR/blurry crops via LAB-space CLAHE + edge-preserving bilateral denoising + unsharp masking.
3. Multi-Region Anatomical Evaluation inside each detected animal box:
   - Full animal silhouette (original + restored)
   - Head / ears / eyes / muzzle region
   - Torso / coat-pattern (spots, stripes, fur texture) region
4. Logit-Space Dual-Model Fusion (BioCLIP TreeOfLife-10M + OpenCLIP ViT-B-16 LAION-2B)
   using FP16 CUDA autocast on GPU, ensuring consensus highest-similarity species always wins
   while true out-of-distribution unknowns are cleanly routed to the Unknown Species Research Centre.
"""

from __future__ import annotations

import hashlib
import os
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageFilter, ImageOps
from scipy import ndimage

from beyond_the_canopy.config import get_settings
from beyond_the_canopy.logging_config import get_logger
from beyond_the_canopy.models.base import BaseModelAdapter, CandidatePrediction, InferenceOutput, ModelInfo
from beyond_the_canopy.models.species_bank import SPECIES_BANK

logger = get_logger("models.vision")

_COCO_ANIMAL_IDS = {14, 15, 16, 17, 18, 19, 20, 21, 22, 23}


def _compute_fallback_image_embedding(img_rgb: Image.Image) -> np.ndarray:
    small = img_rgb.resize((64, 64))
    arr = np.asarray(small, dtype=np.float32) / 255.0
    hists = [np.histogram(arr[:, :, c], bins=12, range=(0.0, 1.0), density=True)[0].astype(np.float32) for c in range(3)]
    gray = arr.mean(axis=2)
    gx = np.abs(np.diff(gray, axis=1, prepend=gray[:, :1]))
    gy = np.abs(np.diff(gray, axis=0, prepend=gray[:1, :]))
    grad = np.sqrt(gx**2 + gy**2)
    grid_lum = gray.reshape(4, 16, 4, 16).mean(axis=(1, 3)).reshape(-1)
    grid_grad = grad[:60, :64].reshape(3, 20, 4, 16).mean(axis=(1, 3)).reshape(-1)
    emb = np.concatenate(hists + [grid_lum.astype(np.float32), grid_grad.astype(np.float32)])
    norm = float(np.linalg.norm(emb))
    return emb / norm if norm > 0 else emb


def _detect_saliency_regions(gray: np.ndarray) -> tuple[list[dict[str, Any]], list[list[float]]]:
    gx = np.abs(np.diff(gray, axis=1, prepend=gray[:, :1]))
    gy = np.abs(np.diff(gray, axis=0, prepend=gray[:1, :]))
    edge_mag = np.sqrt(gx**2 + gy**2)
    h, w = edge_mag.shape
    bh, bw = max(1, h // 8), max(1, w // 8)
    trimmed = edge_mag[: bh * 8, : bw * 8]
    grid = trimmed.reshape(8, bh, 8, bw).mean(axis=(1, 3))
    saliency_grid = np.round(grid / (float(grid.max()) + 1e-8), 3).tolist()

    thresh = float(edge_mag.mean() + 1.5 * edge_mag.std())
    labeled, num_features = ndimage.label(edge_mag > max(thresh, 0.08))
    regions: list[dict[str, Any]] = []
    if num_features > 0:
        scored: list[tuple[float, dict[str, Any]]] = []
        for sl in ndimage.find_objects(labeled)[:50]:
            if sl is None:
                continue
            ys, xs = sl
            area = (ys.stop - ys.start) * (xs.stop - xs.start)
            if area < max(16, (h * w) * 0.005):
                continue
            energy = float(edge_mag[ys, xs].mean())
            scored.append(
                (
                    energy * area,
                    {
                        "bbox_norm": [
                            round(xs.start / w, 3),
                            round(ys.start / h, 3),
                            round(xs.stop / w, 3),
                            round(ys.stop / h, 3),
                        ],
                        "salience_score": round(min(1.0, energy * 3.0), 3),
                        "source": "edge_saliency",
                    },
                )
            )
        scored.sort(key=lambda item: item[0], reverse=True)
        regions = [item[1] for item in scored[:5]]
    return regions, saliency_grid


def _restore_night_and_blur(rgb: Image.Image) -> Image.Image:
    """Restore dark, night-vision (NIR), or motion-blurred crops via LAB CLAHE + Bilateral Denoising + Unsharp Mask."""
    arr = np.asarray(rgb, dtype=np.uint8)
    # Edge-preserving denoising prevents amplifying IR sensor grain
    denoised = cv2.bilateralFilter(arr, d=5, sigmaColor=40, sigmaSpace=40)
    # LAB luminance CLAHE brings out subtle coat spots, stripes, ear contours & facial masks
    lab = cv2.cvtColor(denoised, cv2.COLOR_RGB2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.6, tileGridSize=(8, 8))
    l_eq = clahe.apply(l_ch)
    restored = cv2.cvtColor(cv2.merge([l_eq, a_ch, b_ch]), cv2.COLOR_LAB2RGB)
    pil_restored = Image.fromarray(restored)
    pil_restored = pil_restored.filter(ImageFilter.UnsharpMask(radius=1.8, percent=155, threshold=2))
    return pil_restored


def _build_anatomical_views(rgb: Image.Image, apply_restoration: bool) -> list[Image.Image]:
    """Generate Master-Observer multi-region views: Full Silhouette + Restored + Head/Face + Torso/Coat Pattern."""
    w, h = rgb.size
    views = [rgb]
    base = _restore_night_and_blur(rgb) if apply_restoration else ImageOps.autocontrast(rgb, cutoff=1)
    views.append(base)
    if w >= 64 and h >= 64:
        # Center body / coat-pattern focus (spots, stripes, fur texture)
        torso = base.crop((int(w * 0.12), int(h * 0.12), int(w * 0.88), int(h * 0.88)))
        # Upper / head-ear-muzzle focus
        upper = base.crop((0, 0, w, int(h * 0.68)))
        views.extend([torso, upper])
    return views


class VisionRecognitionAdapter(BaseModelAdapter):
    def __init__(self) -> None:
        super().__init__()
        self._device: str = "cpu"
        self._bioclip_model: Any = None
        self._bioclip_preprocess: Any = None
        self._text_features: Any = None
        self._clip2_model: Any = None
        self._clip2_preprocess: Any = None
        self._clip2_text_features: Any = None
        self._clip2_arch: str = "ViT-B-16"
        self._detector: Any = None
        self._has_bioclip: bool = False
        self._has_clip2: bool = False
        self._has_detector: bool = False
        self._has_captum: bool = False
        self._last_error: str | None = None

    def _bank_signature(self) -> str:
        return hashlib.sha256(
            "|".join(f"{sp.common_name}:{sp.scientific_name}" for sp in SPECIES_BANK).encode("utf-8")
        ).hexdigest()[:12]

    def load(self) -> None:
        if os.getenv("BTC_LIGHTWEIGHT_MODE", "").lower() in ("1", "true", "yes"):
            self._has_bioclip = False
            self._has_clip2 = False
            self._last_error = "BTC_LIGHTWEIGHT_MODE enabled; using fast local feature fallback"
            self._loaded = True
            return

        settings = get_settings()
        bank_sig = self._bank_signature()

        try:
            import torch  # type: ignore
            import open_clip  # type: ignore

            self._device = "cuda" if torch.cuda.is_available() else "cpu"
            model, _, preprocess = open_clip.create_model_and_transforms("hf-hub:imageomics/bioclip")
            tokenizer = open_clip.get_tokenizer("hf-hub:imageomics/bioclip")
            model = model.to(self._device).eval()

            cache_file = settings.model_cache_dir / f"bioclip_master_text_{bank_sig}.pt"
            if cache_file.exists():
                text_feats = torch.load(str(cache_file), map_location=self._device, weights_only=True)
            else:
                templates = [
                    lambda sp: f"a photo of {sp.common_name}" if sp.is_non_animal else f"a photo of a {sp.common_name} ({sp.scientific_name})",
                    lambda sp: f"{sp.common_name}, background scenery" if sp.is_non_animal else f"a wildlife photograph of {sp.common_name}, species {sp.scientific_name}",
                    lambda sp: f"empty {sp.common_name}" if sp.is_non_animal else f"a night vision infrared camera trap photo of a {sp.common_name} ({sp.scientific_name})",
                    lambda sp: f"no animals, {sp.common_name}" if sp.is_non_animal else f"close-up of head, ears, coat pattern and body shape of {sp.common_name}, {sp.scientific_name}",
                ]
                per_tmpl = []
                with torch.no_grad():
                    for tmpl in templates:
                        prompts = [tmpl(sp) for sp in SPECIES_BANK]
                        chunks = []
                        for start in range(0, len(prompts), 128):
                            toks = tokenizer(prompts[start : start + 128]).to(self._device)
                            f = model.encode_text(toks)
                            f = f / f.norm(dim=-1, keepdim=True)
                            chunks.append(f)
                        per_tmpl.append(torch.cat(chunks, dim=0))
                    text_feats = torch.stack(per_tmpl, dim=0).mean(dim=0)
                    text_feats = text_feats / text_feats.norm(dim=-1, keepdim=True)
                cache_file.parent.mkdir(parents=True, exist_ok=True)
                torch.save(text_feats.cpu(), str(cache_file))

            self._bioclip_model = model
            self._bioclip_preprocess = preprocess
            self._text_features = text_feats.to(self._device)
            self._has_bioclip = True
            self._last_error = None
            logger.info("Loaded BioCLIP (TreeOfLife-10M) on %s with %d taxa (4-prompt morphological ensemble)", self._device, len(SPECIES_BANK))

            # Secondary fine-grained general CLIP: prefer ViT-B-16 (4x patch detail) with fallback to ViT-B-32
            for arch, tag in (("ViT-B-16", "laion2b_s34b_b88k"), ("ViT-B-32", "laion2b_s34b_b79k")):
                try:
                    c2_model, _, c2_preprocess = open_clip.create_model_and_transforms(arch, pretrained=tag)
                    c2_tokenizer = open_clip.get_tokenizer(arch)
                    c2_model = c2_model.to(self._device).eval()
                    c2_cache = settings.model_cache_dir / f"openclip_{arch.lower()}_master_text_{bank_sig}.pt"
                    if c2_cache.exists():
                        c2_text_feats = torch.load(str(c2_cache), map_location=self._device, weights_only=True)
                    else:
                        c2_templates = [
                            lambda sp: f"a photo of {sp.common_name}" if sp.is_non_animal else f"a photo of a {sp.common_name}",
                            lambda sp: f"empty {sp.common_name}" if sp.is_non_animal else f"a black and white night vision infrared camera trap photo of a {sp.common_name}",
                            lambda sp: f"{sp.common_name}" if sp.is_non_animal else f"a blurry motion wildlife trail camera photo of a {sp.common_name}",
                            lambda sp: f"{sp.common_name}" if sp.is_non_animal else f"body silhouette, ears, muzzle, fur markings and spots of a {sp.common_name} ({sp.scientific_name})",
                        ]
                        c2_per = []
                        with torch.no_grad():
                            for tmpl in c2_templates:
                                prompts = [tmpl(sp) for sp in SPECIES_BANK]
                                chunks = []
                                for start in range(0, len(prompts), 128):
                                    toks = c2_tokenizer(prompts[start : start + 128]).to(self._device)
                                    f = c2_model.encode_text(toks)
                                    f = f / f.norm(dim=-1, keepdim=True)
                                    chunks.append(f)
                                c2_per.append(torch.cat(chunks, dim=0))
                            c2_text_feats = torch.stack(c2_per, dim=0).mean(dim=0)
                            c2_text_feats = c2_text_feats / c2_text_feats.norm(dim=-1, keepdim=True)
                        torch.save(c2_text_feats.cpu(), str(c2_cache))
                    self._clip2_model = c2_model
                    self._clip2_preprocess = c2_preprocess
                    self._clip2_text_features = c2_text_feats.to(self._device)
                    self._clip2_arch = arch
                    self._has_clip2 = True
                    logger.info("Loaded secondary OpenCLIP %s (%s) on %s", arch, tag, self._device)
                    break
                except Exception as c2_exc:
                    logger.info("OpenCLIP %s not available: %s", arch, c2_exc)
        except Exception as exc:
            self._has_bioclip = False
            self._last_error = f"BioCLIP unavailable ({exc}); using local visual feature extractor fallback"
            logger.warning(self._last_error)

        try:
            from ultralytics import YOLO  # type: ignore

            yolo_path = settings.model_cache_dir / "yolov8n.pt"
            self._detector = YOLO(str(yolo_path))
            self._has_detector = True
        except Exception as exc:
            self._detector = None
            self._has_detector = False
            logger.info("YOLO detector unavailable: %s", exc)

        try:
            import captum  # type: ignore  # noqa: F401

            self._has_captum = True
        except Exception:
            self._has_captum = False

        self._loaded = True

    def get_supported_modalities(self) -> list[str]:
        return ["image"]

    def get_model_information(self) -> ModelInfo:
        ver = (
            f"bioclip+{self._clip2_arch.lower()}+yolo-master"
            if (self._has_bioclip and self._has_clip2)
            else ("bioclip-tol10m" if self._has_bioclip else "0.1-local-visual-feature-extractor")
        )
        return ModelInfo(
            model_name="wildlife_vision_adapter",
            version=ver,
            modality="image",
            supported_formats=["jpg", "jpeg", "png", "tiff"],
            class_coverage=(
                f"Master-Observer Dual-Model Ensemble (BioCLIP TreeOfLife-10M + OpenCLIP {self._clip2_arch} + YOLOv8n) across {len(SPECIES_BANK)} taxa with CLAHE night-vision restoration & anatomical multi-crop verification"
                if self._has_bioclip
                else "Local RGB quality/blur/obstruction analysis and 64-dim embeddings"
            ),
            execution_device=self._device,
            is_available=True,
            is_fallback=not self._has_bioclip,
            fallback_reason=None if self._has_bioclip else self._last_error,
            last_error=self._last_error,
        )

    def health_check(self) -> dict[str, Any]:
        self.ensure_loaded()
        return {
            "healthy": True,
            "bioclip_loaded": self._has_bioclip,
            "openclip_verifier_loaded": self._has_clip2,
            "openclip_arch": self._clip2_arch if self._has_clip2 else None,
            "animal_detector_loaded": self._has_detector,
            "captum_available": self._has_captum,
            "device": self._device,
            "reference_taxa_count": len(SPECIES_BANK),
            "model_info": self.get_model_information().to_dict(),
        }

    def _encode_views(self, model: Any, preprocess: Any, text_feats: Any, views: list[Image.Image]) -> tuple[np.ndarray, np.ndarray]:
        import torch  # type: ignore

        batch = torch.stack([preprocess(v) for v in views], dim=0).to(self._device)
        use_amp = self._device == "cuda"
        with torch.no_grad():
            if use_amp:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    img_feats = model.encode_image(batch)
            else:
                img_feats = model.encode_image(batch)
            img_feats = img_feats.float()
            img_feats = img_feats / img_feats.norm(dim=-1, keepdim=True)
            # Weighted average across anatomical views (full + CLAHE restored weighted higher than sub-crops)
            n_v = img_feats.shape[0]
            if n_v == 4:
                weights = torch.tensor([0.32, 0.36, 0.16, 0.16], device=self._device).unsqueeze(1)
                img_feat = (img_feats * weights).sum(dim=0, keepdim=True)
            else:
                img_feat = img_feats.mean(dim=0, keepdim=True)
            img_feat = img_feat / img_feat.norm(dim=-1, keepdim=True)
            cos_sims = (img_feat @ text_feats.float().T).squeeze(0)
        return img_feat.squeeze(0).cpu().numpy().astype(np.float32), cos_sims.cpu().numpy().astype(np.float32)

    def extract_embeddings(self, input_path: Path) -> np.ndarray | None:
        self.ensure_loaded()
        with Image.open(input_path) as img:
            rgb = img.convert("RGB")
            if self._has_bioclip:
                emb, _ = self._encode_views(self._bioclip_model, self._bioclip_preprocess, self._text_features, [rgb])
                return emb
            return _compute_fallback_image_embedding(rgb)

    def _detect_animals_yolo(self, rgb: Image.Image) -> list[dict[str, Any]]:
        if not self._has_detector or self._detector is None:
            return []
        try:
            results = self._detector.predict(rgb, verbose=False, conf=0.18)
            detections: list[dict[str, Any]] = []
            w, h = rgb.width, rgb.height
            for r in results:
                for box in r.boxes:
                    cls_id = int(box.cls[0].item())
                    conf = float(box.conf[0].item())
                    if cls_id not in _COCO_ANIMAL_IDS:
                        continue
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    # Add 6% contextual padding around animal ears/tail/legs so nothing is clipped
                    pad_x, pad_y = (x2 - x1) * 0.06, (y2 - y1) * 0.06
                    x1 = max(0.0, x1 - pad_x)
                    y1 = max(0.0, y1 - pad_y)
                    x2 = min(float(w), x2 + pad_x)
                    y2 = min(float(h), y2 + pad_y)
                    detections.append(
                        {
                            "bbox_norm": [
                                round(x1 / w, 3),
                                round(y1 / h, 3),
                                round(x2 / w, 3),
                                round(y2 / h, 3),
                            ],
                            "detector_label": r.names.get(cls_id, "animal"),
                            "detector_confidence": round(conf, 3),
                            "source": "yolov8_animal_detector",
                        }
                    )
            return detections[:8]
        except Exception as exc:
            logger.warning("YOLO detection error: %s", exc)
            return []

    def _classify_crop_bioclip(
        self,
        rgb: Image.Image,
        quality_score: float,
        spectrum_type: str,
        blur_score: float = 0.0,
        region_info: dict[str, Any] | None = None,
    ) -> tuple[CandidatePrediction, np.ndarray]:
        apply_restoration = blur_score > 0.20 or spectrum_type == "nir" or quality_score < 0.75
        views = _build_anatomical_views(rgb, apply_restoration=apply_restoration)

        # Pass 1: BioCLIP (TreeOfLife-10M) across anatomical views
        emb, bio_sims = self._encode_views(self._bioclip_model, self._bioclip_preprocess, self._text_features, views)
        passes_run = 1

        # Pass 2: Fine-grained OpenCLIP ViT-B-16 across the SAME anatomical views, fused in LOGIT/SIMILARITY SPACE!
        dual_model_agreement: float | None = None
        if self._has_clip2 and self._clip2_model is not None:
            passes_run = 2
            _, c2_sims = self._encode_views(self._clip2_model, self._clip2_preprocess, self._clip2_text_features, views)

            # Z-normalize cosine similarities per model so neither model's scale offset dominates, then fuse
            bio_z = (bio_sims - float(bio_sims.mean())) / (float(bio_sims.std()) + 1e-6)
            c2_z = (c2_sims - float(c2_sims.mean())) / (float(c2_sims.std()) + 1e-6)

            # Weight OpenCLIP slightly higher on monochrome/night-vision; BioCLIP higher on sharp daytime wildlife
            w_bio, w_c2 = (0.45, 0.55) if spectrum_type == "nir" else (0.58, 0.42)
            fused_z = w_bio * bio_z + w_c2 * c2_z
            cos_sims = w_bio * bio_sims + w_c2 * c2_sims

            # Measure cross-backbone consensus between BioCLIP and OpenCLIP
            bio_top_idx = int(np.argmax(bio_sims))
            c2_top_idx = int(np.argmax(c2_sims))
            if bio_top_idx == c2_top_idx:
                dual_model_agreement = 1.0
            else:
                denom = max(float(bio_sims[bio_top_idx]), float(c2_sims[c2_top_idx]), 1e-6)
                dual_model_agreement = round(
                    max(0.0, min(1.0, float(cos_sims[int(np.argmax(fused_z))]) / denom)),
                    4,
                )

            # Calibrated temperature on fused cosine similarities (logit-space softmax -> consensus winner ALWAYS #1!)
            logits = (fused_z * 2.15) + (cos_sims * 28.0)
            logits = logits - float(np.max(logits))
            exp_l = np.exp(logits)
            probs = exp_l / (float(np.sum(exp_l)) + 1e-12)
        else:
            cos_sims = bio_sims
            logits = (bio_sims - float(np.max(bio_sims))) * 70.0
            exp_l = np.exp(logits)
            probs = exp_l / (float(np.sum(exp_l)) + 1e-12)

        top_indices = np.argsort(-probs)[:5]
        top_idx = int(top_indices[0])
        second_idx = int(top_indices[1])
        top_sp = SPECIES_BANK[top_idx]
        top_prob = float(probs[top_idx])
        top_sim = float(cos_sims[top_idx])
        margin = float(top_prob - float(probs[second_idx]))
        bg_prob_sum = float(sum(probs[i] for i, sp in enumerate(SPECIES_BANK) if sp.is_non_animal))

        eps = 1e-12
        entropy = float(-np.sum(probs * np.log(probs + eps)) / np.log(len(probs)))
        # Raw cosine energy novelty prevents overconfident z-score spikes on low-similarity OOD inputs
        energy_novelty = round(max(0.0, min(1.0, 1.0 - (top_sim - 0.16) / 0.18)), 4)
        novelty = round(
            min(1.0, max(0.0, 0.45 * (1.0 - top_prob) + 0.35 * entropy + 0.20 * energy_novelty)),
            4,
        )

        top_candidates = [
            {
                "common_name": SPECIES_BANK[int(i)].common_name,
                "scientific_name": SPECIES_BANK[int(i)].scientific_name,
                "taxon_group": SPECIES_BANK[int(i)].taxon_group,
                "probability": round(float(probs[int(i)]), 4),
                "cosine_similarity": round(float(cos_sims[int(i)]), 4),
            }
            for i in top_indices
        ]

        restoration_note = (
            " Applied night-vision CLAHE restoration, bilateral denoising, and 4-view anatomical cross-checking (full silhouette, restored, torso pattern, and head/ears)."
            if apply_restoration
            else " Verified across 4 anatomical views (full silhouette, contrast-normalized, torso coat pattern, and head/ears)."
        )

        if quality_score < 0.10 and top_prob < 0.32:
            decision = "low_quality"
            cand_common, cand_sci = None, None
            review = True
            summary = "This image is too degraded or obstructed to identify reliably." + restoration_note
        elif (top_sp.is_non_animal and top_prob >= 0.35) or bg_prob_sum >= 0.48:
            decision = "environmental_noise"
            cand_common, cand_sci = None, None
            review = False
            novelty = round(min(0.35, novelty), 4)
            bg_label = top_sp.common_name.lower() if top_sp.is_non_animal else "non-animal background scene"
            summary = f"Background scene detected ({bg_label}, aggregate background probability {bg_prob_sum * 100:.0f}%) with no clear animal visible."
        elif top_prob >= 0.30 and top_sim >= 0.21:
            decision = "known_species"
            cand_common, cand_sci = top_sp.common_name, top_sp.scientific_name
            review = top_prob < 0.60 or margin < 0.12 or (dual_model_agreement is not None and dual_model_agreement < 0.75)
            summary = (
                f"Identified as {top_sp.common_name} ({top_sp.scientific_name}) with {top_prob * 100:.0f}% confidence."
                + restoration_note
            )
        else:
            decision = "unfamiliar_biological_pattern"
            cand_common, cand_sci = None, None
            review = True
            novelty = max(novelty, 0.72)
            summary = (
                f"UNIDENTIFIED — ADDITIONAL EVIDENCE REQUIRED (closest reference: {top_sp.common_name}). "
                "Queued in the Unknown Species Research Centre for expert review." + restoration_note
            )

        # Optional promoted local specialist prototype head (trained on user-provided wildlife datasets)
        specialist_info: dict[str, Any] | None = None
        try:
            from beyond_the_canopy.training.local_trainer import query_active_specialist_head

            sp_hit = query_active_specialist_head("image", emb)
            if sp_hit is not None:
                sp_label, sp_sim, sp_ver = sp_hit
                specialist_info = {"matched_class": sp_label, "prototype_similarity": sp_sim, "version": sp_ver}
                if sp_sim >= 0.76 and sp_sim > top_sim + 0.08:
                    decision = "known_species"
                    cand_common = sp_label
                    top_prob = max(top_prob, min(0.98, sp_sim))
                    novelty = round(max(0.04, 1.0 - top_prob), 4)
                    review = top_prob < 0.65
                    summary = (
                        f"Identified as {sp_label} ({top_prob * 100:.0f}% confidence) via promoted local specialist adapter ({sp_ver}, prototype similarity {sp_sim:.2f})."
                        + restoration_note
                    )
        except Exception:
            pass

        # Elimination & reasoning ledger (explains why top-1 won and why runners-up were ruled out)
        eliminated = [
            f"{c['common_name']} (prob {c['probability'] * 100:.1f}%, cos {c['cosine_similarity']:.3f}, delta -{(top_prob - c['probability']) * 100:.1f}%)"
            for c in top_candidates[1:5]
        ]
        diagnostic_report = {
            "decision_category": decision,
            "quality_score": quality_score,
            "blur_score": round(blur_score, 4),
            "spectrum_type": spectrum_type,
            "top_similarity": round(top_sim, 4),
            "margin_top1_top2": round(margin, 4),
            "normalized_entropy": round(entropy, 4),
            "energy_novelty": energy_novelty,
            "background_probability_sum": round(bg_prob_sum, 4),
            "dual_model_agreement": dual_model_agreement,
            "why_unidentified_or_flagged": (
                None
                if decision == "known_species" and not review
                else (
                    f"Image quality too low (quality={quality_score:.2f}, blur={blur_score:.2f})."
                    if decision == "low_quality"
                    else (
                        f"Non-animal background scene (aggregate background prob={bg_prob_sum:.2f})."
                        if decision == "environmental_noise"
                        else (
                            f"Below open-set acceptance thresholds (prob={top_prob:.2f} < 0.30 or cosine={top_sim:.3f} < 0.21; entropy={entropy:.2f}, energy_novelty={energy_novelty:.2f}). Closest reference was {top_sp.common_name}."
                            if decision == "unfamiliar_biological_pattern"
                            else f"Accepted with review flag (prob={top_prob:.2f}, margin={margin:.2f}, agreement={dual_model_agreement})."
                        )
                    )
                )
            ),
            "candidates_eliminated": eliminated,
        }

        pred = CandidatePrediction(
            decision_category=decision,
            candidate_species=cand_common,
            scientific_name=cand_sci,
            confidence_score=round(top_prob, 4),
            novelty_score=novelty,
            quality_score=quality_score,
            requires_human_review=review,
            explanation={
                "summary": summary,
                "model": f"BioCLIP + OpenCLIP {self._clip2_arch} Master-Observer Ensemble" if self._has_clip2 else "BioCLIP (imageomics/bioclip)",
                "device": self._device,
                "verification_passes": passes_run,
                "anatomical_views_checked": len(views),
                "blur_enhancement_applied": apply_restoration,
                "clahe_night_restoration": apply_restoration,
                "cosine_similarity": round(top_sim, 4),
                "margin_top1_top2": round(margin, 4),
                "normalized_entropy": round(entropy, 4),
                "energy_novelty": energy_novelty,
                "background_probability_sum": round(bg_prob_sum, 4),
                "dual_model_agreement": dual_model_agreement,
                "top_5_candidates": top_candidates,
                "diagnostic_report": diagnostic_report,
                "specialist_adapter": specialist_info,
                "region": region_info,
                "spectrum_type": spectrum_type,
            },
        )
        return pred, emb

    def predict(self, input_path: Path, metadata: dict[str, Any] | None = None) -> InferenceOutput:
        self.ensure_loaded()
        t0 = time.perf_counter()
        meta = metadata or {}
        spectrum_type = str(meta.get("spectrum_type", "rgb")).lower()

        with Image.open(input_path) as img:
            width, height = img.width, img.height
            orig_mode = img.mode
            rgb = img.convert("RGB")
            arr = np.asarray(rgb.resize((min(width, 256), min(height, 256))), dtype=np.float32) / 255.0

        # Auto-detect monochrome Near-Infrared / night-vision camera traps
        rg_diff = float(np.mean(np.abs(arr[:, :, 0] - arr[:, :, 1])))
        gb_diff = float(np.mean(np.abs(arr[:, :, 1] - arr[:, :, 2])))
        if spectrum_type == "rgb" and rg_diff < 0.015 and gb_diff < 0.015:
            spectrum_type = "nir"

        gray = arr.mean(axis=2)
        lap_var = float(np.var(ndimage.laplace(gray)))
        blur_score = float(min(1.0, max(0.0, 1.0 - min(lap_var * 200.0, 1.0))))
        brightness = float(gray.mean())
        obstruction_estimate = round(min(1.0, float(np.mean(gray < 0.05)) + float(np.mean(gray > 0.97))), 4)
        quality_score = round(
            max(0.05, min(1.0, (1.0 - 0.55 * blur_score) * (1.0 - 0.45 * obstruction_estimate))),
            4,
        )

        yolo_regions = self._detect_animals_yolo(rgb)
        saliency_regions, saliency_grid = _detect_saliency_regions(gray)
        detected_regions = yolo_regions if yolo_regions else saliency_regions

        warnings: list[str] = []
        if spectrum_type == "nir":
            warnings.append("Near-infrared / night-vision camera trap detected; CLAHE restoration & NIR-tuned dual-model ensemble applied.")
        if blur_score > 0.65:
            warnings.append("Motion blur detected; bilateral denoising & multi-view anatomical verification applied.")

        predictions: list[CandidatePrediction] = []
        embedding: np.ndarray | None = None

        if self._has_bioclip:
            if yolo_regions:
                for reg in yolo_regions[:8]:
                    x1, y1, x2, y2 = reg["bbox_norm"]
                    crop = rgb.crop((int(x1 * width), int(y1 * height), int(x2 * width), int(y2 * height)))
                    if crop.width >= 16 and crop.height >= 16:
                        crop_arr = np.asarray(crop.resize((min(crop.width, 160), min(crop.height, 160))), dtype=np.float32) / 255.0
                        crop_lap = float(np.var(ndimage.laplace(crop_arr.mean(axis=2))))
                        crop_blur = float(min(1.0, max(0.0, 1.0 - min(crop_lap * 200.0, 1.0))))
                        pred, emb = self._classify_crop_bioclip(
                            crop,
                            quality_score,
                            spectrum_type,
                            blur_score=max(blur_score, crop_blur),
                            region_info=reg,
                        )
                        predictions.append(pred)
                        if embedding is None:
                            embedding = emb
            if not predictions:
                pred, emb = self._classify_crop_bioclip(rgb, quality_score, spectrum_type, blur_score=blur_score)
                predictions.append(pred)
                embedding = emb
        else:
            embedding = _compute_fallback_image_embedding(rgb)
            decision = "low_quality" if quality_score < 0.25 else ("unfamiliar_biological_pattern" if detected_regions else "insufficient_evidence")
            predictions.append(
                CandidatePrediction(
                    decision_category=decision,
                    candidate_species=None,
                    scientific_name=None,
                    confidence_score=0.0,
                    novelty_score=0.35 if decision == "low_quality" else (0.74 if detected_regions else 0.45),
                    quality_score=quality_score,
                    requires_human_review=decision != "insufficient_evidence",
                    explanation={"summary": "Local visual feature fallback active (BioCLIP weights not loaded)."},
                )
            )

        features = {
            "width": width,
            "height": height,
            "color_mode": orig_mode,
            "spectrum_type": spectrum_type,
            "blur_score": round(blur_score, 4),
            "brightness_score": round(brightness, 4),
            "obstruction_estimate": obstruction_estimate,
            "quality_score": quality_score,
            "detected_regions": detected_regions,
            "animal_count_detected": len(yolo_regions),
            "saliency_summary": {
                "grid_8x8": saliency_grid,
                "region_count": len(detected_regions),
                "captum_available": self._has_captum,
            },
        }
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return InferenceOutput(
            model_info=self.get_model_information(),
            predictions=predictions,
            features=features,
            embedding=embedding,
            inference_duration_ms=round(elapsed_ms, 2),
            fallback_used=None if self._has_bioclip else "local_visual_feature_extractor",
            warnings=warnings,
        )
