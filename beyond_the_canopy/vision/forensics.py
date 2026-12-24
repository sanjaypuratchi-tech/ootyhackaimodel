"""Deep visual & anatomical forensic decomposition (PART D & E).

Generates 25 complementary visual diagnostic representations (color spaces, spatial frequency,
FFT, Wavelet, Gabor, LBP texture, Canny/Sobel edges, contours, multi-scale anatomical patches)
and keeps body-condition / anatomical inspection strictly separate from species classification.
Never infers hidden skull anatomy or internal stomach fullness from an exterior camera photo.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

try:
    import pywt  # type: ignore

    HAS_PYWT = True
except Exception:
    pywt = None
    HAS_PYWT = False


def run_visual_forensic_analysis(
    image_path: Path,
    detected_bboxes: list[list[float]] | None = None,
    input_modality_hint: str = "exterior_photograph",
) -> dict[str, Any]:
    """Produce structured multi-component visual decomposition, patch map, and cautious anatomical checks."""
    with Image.open(image_path) as img:
        orig_w, orig_h = img.width, img.height
        rgb = np.asarray(img.convert("RGB"), dtype=np.uint8)

    # Work on a bounded copy while preserving original untouched
    scale = min(1.0, 512.0 / max(orig_w, orig_h))
    work = cv2.resize(rgb, (max(32, int(orig_w * scale)), max(32, int(orig_h * scale)))) if scale < 1.0 else rgb
    h, w, _ = work.shape

    # --- A. 10 Color Representations ---
    r_ch, g_ch, b_ch = work[:, :, 0], work[:, :, 1], work[:, :, 2]
    hsv = cv2.cvtColor(work, cv2.COLOR_RGB2HSV)
    lab = cv2.cvtColor(work, cv2.COLOR_RGB2LAB)
    gray = cv2.cvtColor(work, cv2.COLOR_RGB2GRAY)

    color_reps = {
        "rgb_mean": [round(float(r_ch.mean()), 2), round(float(g_ch.mean()), 2), round(float(b_ch.mean()), 2)],
        "red_channel_std": round(float(r_ch.std()), 2),
        "green_channel_std": round(float(g_ch.std()), 2),
        "blue_channel_std": round(float(b_ch.std()), 2),
        "hsv_mean": [round(float(hsv[:, :, 0].mean()), 2), round(float(hsv[:, :, 1].mean()), 2), round(float(hsv[:, :, 2].mean()), 2)],
        "hue_std": round(float(hsv[:, :, 0].std()), 2),
        "saturation_mean": round(float(hsv[:, :, 1].mean()), 2),
        "value_exposure_mean": round(float(hsv[:, :, 2].mean()), 2),
        "cielab_mean": [round(float(lab[:, :, 0].mean()), 2), round(float(lab[:, :, 1].mean()), 2), round(float(lab[:, :, 2].mean()), 2)],
        "grayscale_contrast_std": round(float(gray.std()), 2),
    }

    # --- B. 8 Frequency & Texture Representations ---
    g_f = gray.astype(np.float32) / 255.0
    low_freq = cv2.GaussianBlur(g_f, (15, 15), 4.0)
    med_freq = cv2.GaussianBlur(g_f, (5, 5), 1.2) - low_freq
    high_freq = g_f - cv2.GaussianBlur(g_f, (5, 5), 1.2)

    fft_mag = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(g_f))))
    gabor_k = cv2.getGaborKernel((15, 15), 3.0, np.pi / 4.0, 8.0, 0.5, 0, ktype=cv2.CV_32F)
    gabor_resp = cv2.filter2D(g_f, cv2.CV_32F, gabor_k)

    # Lightweight Local Binary Pattern (8-neighbor center comparison)
    c_pix = gray[1:-1, 1:-1]
    lbp = (
        ((gray[:-2, :-2] >= c_pix).astype(np.uint8) << 7)
        | ((gray[:-2, 1:-1] >= c_pix).astype(np.uint8) << 6)
        | ((gray[:-2, 2:] >= c_pix).astype(np.uint8) << 5)
        | ((gray[1:-1, 2:] >= c_pix).astype(np.uint8) << 4)
        | ((gray[2:, 2:] >= c_pix).astype(np.uint8) << 3)
        | ((gray[2:, 1:-1] >= c_pix).astype(np.uint8) << 2)
        | ((gray[2:, :-2] >= c_pix).astype(np.uint8) << 1)
        | ((gray[1:-1, :-2] >= c_pix).astype(np.uint8))
    )

    wavelet_energy = {}
    if HAS_PYWT and pywt is not None:
        try:
            cA, (cH, cV, cD) = pywt.dwt2(g_f, "haar")
            wavelet_energy = {
                "approx_energy": round(float(np.mean(cA**2)), 5),
                "horiz_detail_energy": round(float(np.mean(cH**2)), 5),
                "vert_detail_energy": round(float(np.mean(cV**2)), 5),
                "diag_detail_energy": round(float(np.mean(cD**2)), 5),
            }
        except Exception:
            pass

    freq_texture_reps = {
        "low_spatial_freq_energy": round(float(np.mean(low_freq**2)), 5),
        "medium_spatial_freq_energy": round(float(np.mean(med_freq**2)), 5),
        "high_spatial_freq_energy": round(float(np.mean(high_freq**2)), 5),
        "fft_log_magnitude_mean": round(float(fft_mag.mean()), 4),
        "wavelet_haar_2d": wavelet_energy,
        "gabor_texture_energy": round(float(np.mean(np.abs(gabor_resp))), 5),
        "lbp_uniformity_std": round(float(lbp.std()), 2),
        "laplacian_sharpness_var": round(float(cv2.Laplacian(gray, cv2.CV_64F).var()), 2),
    }

    # --- C. 7 Shape, Structural & Patch Representations ---
    canny = cv2.Canny(gray, 70, 160)
    sobelx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    sobely = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    sobel_mag = np.sqrt(sobelx**2 + sobely**2)
    contours, _ = cv2.findContours(canny, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    major_contours = sorted([cv2.contourArea(c) for c in contours], reverse=True)[:5]

    # Multi-scale overlapping anatomical patch map (maps strictly back to source normalized coordinates!)
    target_box = detected_bboxes[0] if detected_bboxes else [0.0, 0.0, 1.0, 1.0]
    bx1, by1, bx2, by2 = [max(0.0, min(1.0, float(v))) for v in target_box]
    bw, bh = max(0.05, bx2 - bx1), max(0.05, by2 - by1)

    anatomical_patches = [
        {"region_name": "head_and_face_upper", "bbox_norm": [round(bx1, 3), round(by1, 3), round(bx1 + bw * 0.55, 3), round(by1 + bh * 0.45, 3)]},
        {"region_name": "torso_and_dorsal", "bbox_norm": [round(bx1 + bw * 0.2, 3), round(by1 + bh * 0.25, 3), round(bx1 + bw * 0.85, 3), round(by1 + bh * 0.75, 3)]},
        {"region_name": "limbs_and_ventral", "bbox_norm": [round(bx1 + bw * 0.15, 3), round(by1 + bh * 0.60, 3), round(bx2, 3), round(by2, 3)]},
        {"region_name": "posterior_and_tail", "bbox_norm": [round(bx1 + bw * 0.55, 3), round(by1 + bh * 0.20, 3), round(bx2, 3), round(by1 + bh * 0.85, 3)]},
    ]
    for patch in anatomical_patches:
        px1, py1, px2, py2 = patch["bbox_norm"]
        sub_g = gray[int(py1 * h) : max(int(py1 * h) + 2, int(py2 * h)), int(px1 * w) : max(int(px1 * w) + 2, int(px2 * w))]
        sub_edge = canny[int(py1 * h) : max(int(py1 * h) + 2, int(py2 * h)), int(px1 * w) : max(int(px1 * w) + 2, int(px2 * w))]
        patch["local_sharpness"] = round(float(cv2.Laplacian(sub_g, cv2.CV_64F).var()), 2) if sub_g.size > 4 else 0.0
        patch["edge_density"] = round(float(np.mean(sub_edge > 0)), 4) if sub_edge.size > 0 else 0.0
        patch["quality_status"] = "clear" if patch["local_sharpness"] >= 40.0 else "low_clarity_or_blurred"

    shape_reps = {
        "canny_edge_density": round(float(np.mean(canny > 0)), 4),
        "sobel_gradient_mean": round(float(sobel_mag.mean()), 2),
        "contour_count": len(contours),
        "top_contour_areas_px": [round(float(a), 1) for a in major_contours],
        "source_bbox_norm": [round(bx1, 3), round(by1, 3), round(bx2, 3), round(by2, 3)],
        "bbox_aspect_ratio": round(bw / bh, 3),
        "anatomical_patches": anatomical_patches,
    }

    # --- C2. Coat Pattern, Markings & Individual Re-ID Signature (stripes, spots, scars/anomalies) ---
    sx1, sy1, sx2, sy2 = int(bx1 * w), int(by1 * h), max(int(bx1 * w) + 4, int(bx2 * w)), max(int(by1 * h) + 4, int(by2 * h))
    subj_gray = gray[sy1:sy2, sx1:sx2]
    subj_sobelx = sobelx[sy1:sy2, sx1:sx2]
    subj_sobely = sobely[sy1:sy2, sx1:sx2]
    angles = np.arctan2(subj_sobely, subj_sobelx)
    mag_sub = np.sqrt(subj_sobelx**2 + subj_sobely**2)
    orient_hist, _ = np.histogram(angles, bins=8, range=(-np.pi, np.pi), weights=mag_sub)
    orient_probs = orient_hist / (float(orient_hist.sum()) + 1e-8)
    orient_entropy = float(-np.sum(orient_probs * np.log(orient_probs + 1e-12)) / np.log(8.0))
    # Distinct high-contrast local anomalies (potential natural coat markings, spots, or surface scars for re-ID)
    local_mean = cv2.GaussianBlur(subj_gray.astype(np.float32), (11, 11), 3.0)
    local_diff = np.abs(subj_gray.astype(np.float32) - local_mean)
    thresh_val = float(local_diff.mean() + 2.4 * local_diff.std())
    marking_mask = (local_diff > max(18.0, thresh_val)).astype(np.uint8) * 255
    mark_contours, _ = cv2.findContours(marking_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    distinctive_marks = [
        {
            "bbox_norm": [
                round((sx1 + cv2.boundingRect(c)[0]) / float(w), 3),
                round((sy1 + cv2.boundingRect(c)[1]) / float(h), 3),
                round((sx1 + cv2.boundingRect(c)[0] + cv2.boundingRect(c)[2]) / float(w), 3),
                round((sy1 + cv2.boundingRect(c)[1] + cv2.boundingRect(c)[3]) / float(h), 3),
            ],
            "area_px": round(float(cv2.contourArea(c)), 1),
        }
        for c in sorted(mark_contours, key=cv2.contourArea, reverse=True)[:8]
        if cv2.contourArea(c) >= 12.0
    ]
    pattern_style = (
        "directional_stripes_or_bands"
        if orient_entropy < 0.72 and float(np.mean(np.abs(gabor_resp))) > 0.025
        else ("spotted_or_rosette_texture" if float(lbp.std()) > 55.0 else "uniform_or_diffuse_coat")
    )
    coat_and_marking_signature = {
        "pattern_classification": pattern_style,
        "orientation_entropy": round(orient_entropy, 4),
        "gabor_pattern_strength": round(float(np.mean(np.abs(gabor_resp))), 5),
        "distinctive_marking_candidates": distinctive_marks,
        "marking_count": len(distinctive_marks),
        "reid_note": (
            "Distinctive coat patterns and localized high-contrast surface markings are extracted as geometric "
            "re-identification cues across camera traps (not a clinical injury diagnosis)."
        ),
    }

    # --- D. Skull / Anatomical Structure & Body-Condition Guardrails (PART D.5.4 & PART E) ---
    is_osteology = input_modality_hint in ("skull_reference", "ct_radiograph", "dental_morphology")
    body_type_profile = (
        "elongated_quadruped_or_reptile"
        if (bw / bh) > 1.45
        else ("tall_or_upright_silhouette" if (bw / bh) < 0.72 else "compact_or_frontal_silhouette")
    )
    anatomical_assessment = {
        "skull_comparison_available": is_osteology,
        "skull_comparison_note": (
            "Osteological/radiographic input indicated; structural contour landmarks extracted."
            if is_osteology
            else "Skull & dental comparison unavailable: hidden internal skull anatomy cannot be inferred from an ordinary exterior wildlife photograph."
        ),
        "external_proportions": {
            "subject_aspect_ratio": round(bw / bh, 3),
            "body_silhouette_type": body_type_profile,
            "calibrated_body_length_cm": None,
            "scale_calibration_note": "Physical length estimation requires calibrated camera distance/scale reference.",
        },
        "body_condition_and_health": {
            "species_id_independent": True,
            "visible_injury_claim": "unverified_requires_veterinary_review",
            "internal_stomach_fullness": "not_observable_from_standard_camera_image",
            "clinical_disclaimer": (
                "An animal's health, internal fullness, or injury cannot be diagnosed from a single camera photograph "
                "without validated species-specific body-condition models and expert veterinary verification."
            ),
        },
    }

    return {
        "source_dimensions": {"width": orig_w, "height": orig_h},
        "representations_generated": 25,
        "color_representations": color_reps,
        "frequency_and_texture_representations": freq_texture_reps,
        "shape_and_patch_representations": shape_reps,
        "coat_and_marking_signature": coat_and_marking_signature,
        "anatomical_and_condition_module": anatomical_assessment,
    }
