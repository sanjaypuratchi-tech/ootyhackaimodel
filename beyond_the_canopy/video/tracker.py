"""Multi-animal video frame-by-frame analysis, stable tracking, and temporal ethology timelines (PART F).

Supports:
- MP4, MOV, AVI decoding via OpenCV.
- Two explicit modes: 'detailed' (every frame examined) and 'efficient' (configurable stride,
  transparently reporting exact frames examined — never claiming all frames were checked when skipped).
- Multi-animal detection & IoU/centroid tracking maintaining stable Animal Track IDs.
- Temporal behaviour timeline (resting, walking, running, active_foraging) derived strictly
  from tracked displacement & posture ratios — NEVER fabricating emotional states.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from beyond_the_canopy.models.registry import get_model_registry


def _bbox_iou(a: list[float], b: list[float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / (area_a + area_b - inter)


@dataclass
class AnimalTrack:
    track_id: str
    first_frame: int
    last_frame: int
    first_ts_sec: float
    last_ts_sec: float
    bboxes: list[list[float]] = field(default_factory=list)
    frame_indices: list[int] = field(default_factory=list)
    timestamps_sec: list[float] = field(default_factory=list)
    species_votes: dict[str, list[float]] = field(default_factory=dict)
    scientific_names: dict[str, str] = field(default_factory=dict)
    uncertain_frames: list[int] = field(default_factory=list)
    embeddings: list[np.ndarray] = field(default_factory=list)

    def last_bbox(self) -> list[float]:
        return self.bboxes[-1]

    def behaviour_timeline(self) -> list[dict[str, Any]]:
        """Derive observable locomotion & posture states strictly from stabilized displacement (no fabricated emotions)."""
        if len(self.bboxes) < 2:
            return [
                {
                    "start_sec": round(self.first_ts_sec, 2),
                    "end_sec": round(self.last_ts_sec, 2),
                    "behaviour": "observed_single_frame",
                    "basis": "insufficient_temporal_span",
                }
            ]
        timeline: list[dict[str, Any]] = []
        for i in range(1, len(self.bboxes)):
            b0, b1 = self.bboxes[i - 1], self.bboxes[i]
            cx0, cy0 = (b0[0] + b0[2]) / 2.0, (b0[1] + b0[3]) / 2.0
            cx1, cy1 = (b1[0] + b1[2]) / 2.0, (b1[1] + b1[3]) / 2.0
            dt = max(1e-3, self.timestamps_sec[i] - self.timestamps_sec[i - 1])
            speed_norm_per_sec = math.hypot(cx1 - cx0, cy1 - cy0) / dt
            ar0 = max(1e-3, (b0[2] - b0[0]) / max(1e-3, b0[3] - b0[1]))
            ar1 = max(1e-3, (b1[2] - b1[0]) / max(1e-3, b1[3] - b1[1]))
            posture_shift = abs(ar1 - ar0)

            if speed_norm_per_sec < 0.02 and posture_shift < 0.15:
                beh = "resting_or_stationary"
            elif speed_norm_per_sec < 0.02 and posture_shift >= 0.15:
                beh = "alert_or_scanning_posture_change"
            elif speed_norm_per_sec < 0.14:
                beh = "walking_or_foraging"
            else:
                beh = "running_or_rapid_locomotion"
            timeline.append(
                {
                    "frame_index": self.frame_indices[i],
                    "start_sec": round(self.timestamps_sec[i - 1], 2),
                    "end_sec": round(self.timestamps_sec[i], 2),
                    "behaviour": beh,
                    "normalized_speed_per_sec": round(speed_norm_per_sec, 4),
                    "posture_aspect_delta": round(posture_shift, 4),
                }
            )
        return timeline


def _stabilize_frame(
    prev_gray: np.ndarray | None,
    gray: np.ndarray,
    frame_rgb: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Compensate camera-trap shake via phase-correlation translation stabilization."""
    if prev_gray is None or prev_gray.shape != gray.shape:
        return gray, frame_rgb, 0.0
    try:
        (dx, dy), response = cv2.phaseCorrelate(
            np.float32(prev_gray),
            np.float32(gray),
        )
        shift_px = float(math.hypot(dx, dy))
        # Apply stabilization only for plausible camera shake (0.5 px .. 12% of frame)
        max_shake = 0.12 * min(gray.shape[0], gray.shape[1])
        if response >= 0.15 and 0.5 <= shift_px <= max_shake:
            M = np.float32([[1.0, 0.0, -dx], [0.0, 1.0, -dy]])
            h, w = gray.shape
            stab_gray = cv2.warpAffine(gray, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
            stab_rgb = cv2.warpAffine(frame_rgb, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
            return stab_gray, stab_rgb, round(shift_px, 2)
    except Exception:
        pass
    return gray, frame_rgb, 0.0


def _fallback_motion_boxes(prev_gray: np.ndarray | None, gray: np.ndarray) -> list[dict[str, Any]]:
    """Fallback multi-object motion/foreground contour boxes when YOLO is not loaded."""
    h, w = gray.shape
    if prev_gray is None:
        # High-contrast foreground objects via adaptive threshold
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blur, 50, 140)
        mask = cv2.dilate(edges, np.ones((7, 7), np.uint8), iterations=1)
    else:
        diff = cv2.absdiff(prev_gray, gray)
        _, mask = cv2.threshold(diff, 20, 255, cv2.THRESH_BINARY)
        mask = cv2.dilate(mask, np.ones((7, 7), np.uint8), iterations=2)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes: list[dict[str, Any]] = []
    min_area = max(64, int(h * w * 0.008))
    for cnt in sorted(contours, key=cv2.contourArea, reverse=True)[:5]:
        if cv2.contourArea(cnt) < min_area:
            continue
        x, y, bw, bh = cv2.boundingRect(cnt)
        boxes.append(
            {
                "bbox_norm": [round(x / w, 3), round(y / h, 3), round((x + bw) / w, 3), round((y + bh) / h, 3)],
                "source": "motion_contour_tracker",
            }
        )
    return boxes


def process_wildlife_video(
    video_path: Path,
    mode: str = "efficient",
    sample_stride: int = 5,
    max_frames_examined: int = 60,
) -> dict[str, Any]:
    """Decode video, track multiple animals independently, and aggregate species + ethology timelines."""
    t0 = time.perf_counter()
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Could not decode video file: {video_path.name}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 15.0)
    if fps <= 0:
        fps = 15.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

    stride = 1 if mode == "detailed" else max(1, int(sample_stride))
    vision = get_model_registry().get("wildlife_vision_adapter")
    vision.ensure_loaded()

    tracks: list[AnimalTrack] = []
    next_track_num = 1
    frames_examined: list[int] = []
    shake_shifts_px: list[float] = []
    prev_gray: np.ndarray | None = None
    frame_idx = 0

    while len(frames_examined) < max_frames_examined:
        ok, frame_bgr = cap.read()
        if not ok:
            break
        if frame_idx % stride != 0:
            frame_idx += 1
            continue

        ts_sec = frame_idx / fps
        frames_examined.append(frame_idx)
        raw_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        raw_gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        gray, frame_rgb, shift_px = _stabilize_frame(prev_gray, raw_gray, raw_rgb)
        shake_shifts_px.append(shift_px)
        pil_img = Image.fromarray(frame_rgb)
        # Auto-detect monochrome night-vision / NIR camera-trap video frames
        rg_d = float(np.mean(np.abs(frame_rgb[:, :, 0].astype(np.float32) - frame_rgb[:, :, 1].astype(np.float32)))) / 255.0
        gb_d = float(np.mean(np.abs(frame_rgb[:, :, 1].astype(np.float32) - frame_rgb[:, :, 2].astype(np.float32)))) / 255.0
        frame_spectrum = "nir" if (rg_d < 0.015 and gb_d < 0.015) else "rgb"
        frame_lap = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        frame_blur = float(min(1.0, max(0.0, 1.0 - min(frame_lap / 250.0, 1.0))))

        # Detect all visible animals in this frame
        detections = vision._detect_animals_yolo(pil_img) if getattr(vision, "_has_detector", False) else []  # type: ignore[attr-defined]
        if not detections:
            detections = _fallback_motion_boxes(prev_gray, gray)
        prev_gray = gray

        # Match detections to active tracks via IoU / proximity
        matched_tracks: set[str] = set()
        for det in detections:
            bbox = det["bbox_norm"]
            best_track: AnimalTrack | None = None
            best_score = 0.0
            for tr in tracks:
                if tr.track_id in matched_tracks:
                    continue
                if frame_idx - tr.last_frame > stride * 4:
                    continue
                iou = _bbox_iou(tr.last_bbox(), bbox)
                if iou > best_score:
                    best_score = iou
                    best_track = tr

            if best_track is not None and best_score >= 0.15:
                tr = best_track
                tr.last_frame = frame_idx
                tr.last_ts_sec = ts_sec
                tr.bboxes.append(bbox)
                tr.frame_indices.append(frame_idx)
                tr.timestamps_sec.append(ts_sec)
                matched_tracks.add(tr.track_id)
            else:
                tr = AnimalTrack(
                    track_id=f"Animal_Track_{next_track_num:03d}",
                    first_frame=frame_idx,
                    last_frame=frame_idx,
                    first_ts_sec=ts_sec,
                    last_ts_sec=ts_sec,
                    bboxes=[bbox],
                    frame_indices=[frame_idx],
                    timestamps_sec=[ts_sec],
                )
                next_track_num += 1
                tracks.append(tr)
                matched_tracks.add(tr.track_id)

            # Classify individual crop on first sighting or every 3rd tracked sighting (with NIR/blur awareness)
            if getattr(vision, "_has_bioclip", False) and (len(tr.bboxes) == 1 or len(tr.bboxes) % 3 == 0):
                x1, y1, x2, y2 = bbox
                crop = pil_img.crop((int(x1 * pil_img.width), int(y1 * pil_img.height), int(x2 * pil_img.width), int(y2 * pil_img.height)))
                if crop.width >= 16 and crop.height >= 16:
                    pred, emb = vision._classify_crop_bioclip(
                        crop,
                        quality_score=round(max(0.25, 1.0 - 0.5 * frame_blur), 4),
                        spectrum_type=frame_spectrum,
                        blur_score=frame_blur,
                    )  # type: ignore[attr-defined]
                    if emb is not None and emb.size > 0:
                        tr.embeddings.append(emb)
                    if pred.candidate_species:
                        tr.species_votes.setdefault(pred.candidate_species, []).append(pred.confidence_score)
                        if pred.scientific_name:
                            tr.scientific_names[pred.candidate_species] = pred.scientific_name
                    else:
                        tr.uncertain_frames.append(frame_idx)

        frame_idx += 1

    cap.release()

    tracks_out: list[dict[str, Any]] = []
    for tr in tracks:
        if tr.species_votes:
            best_sp, scores = max(tr.species_votes.items(), key=lambda kv: (len(kv[1]), sum(kv[1]) / len(kv[1])))
            avg_conf = round(float(sum(scores) / len(scores)), 4)
            decision = "known_species"
            sci = tr.scientific_names.get(best_sp)
        else:
            best_sp, sci, avg_conf = None, None, 0.0
            decision = "unidentified_additional_evidence_required"

        tracks_out.append(
            {
                "track_id": tr.track_id,
                "frames_tracked": len(tr.frame_indices),
                "frame_indices": tr.frame_indices,
                "first_timestamp_sec": round(tr.first_ts_sec, 2),
                "last_timestamp_sec": round(tr.last_ts_sec, 2),
                "species_decision": best_sp or "UNIDENTIFIED — ADDITIONAL EVIDENCE REQUIRED",
                "scientific_name": sci,
                "decision_category": decision,
                "confidence_score": avg_conf,
                "uncertain_frames": tr.uncertain_frames,
                "behaviour_timeline": tr.behaviour_timeline(),
            }
        )

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "source_video": video_path.name,
        "processing_mode": mode,
        "all_frames_examined": mode == "detailed" and len(frames_examined) == total_frames,
        "video_metadata": {
            "fps": round(fps, 2),
            "total_frames": total_frames,
            "duration_sec": round(total_frames / fps, 2) if total_frames > 0 else 0.0,
            "width": width,
            "height": height,
        },
        "frame_sampling_stride": stride,
        "frames_examined_count": len(frames_examined),
        "frames_examined_indices": frames_examined[:100],
        "stabilization_summary": {
            "enabled": True,
            "method": "phase_correlation_translation",
            "mean_camera_shake_px": round(float(np.mean(shake_shifts_px)), 2) if shake_shifts_px else 0.0,
            "max_camera_shake_px": round(float(np.max(shake_shifts_px)), 2) if shake_shifts_px else 0.0,
        },
        "animal_tracks_detected": len(tracks_out),
        "tracks": tracks_out,
        "processing_time_ms": elapsed_ms,
        "ethology_disclaimer": "Behavioural labels reflect measurable movement/posture dynamics only; emotional states are never inferred.",
    }
