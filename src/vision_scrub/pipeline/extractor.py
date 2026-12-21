from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import logging
from pathlib import Path
import threading

import cv2
import numpy as np
from scenedetect import ContentDetector, SceneManager, open_video

from vision_scrub.anchors import BaseAnchorDetector, create_anchor_detector
from vision_scrub.anchors.base import clamp_bbox, expand_bbox
from vision_scrub.schemas import Detection, JobCancelledError, TargetSpec, Tracklet, TrackletFrame

logger = logging.getLogger(__name__)


def compute_video_hash(video_path: Path) -> str:
    """Fast deterministic hash using first 1 MB + file size + mtime."""
    stat = video_path.stat()
    h = hashlib.sha256()
    h.update(f"{stat.st_size}:{int(stat.st_mtime)}".encode("utf-8"))
    with video_path.open("rb") as f:
        h.update(f.read(1024 * 1024))
    return h.hexdigest()[:16]


def _make_cache_key(
    video_hash: str,
    anchor: str,
    temporal_mode: str,
    sample_fps: float,
    min_roi_px: int,
    max_keyframes: int,
) -> str:
    raw = f"{video_hash}|{anchor}|{temporal_mode}|{sample_fps:.2f}|{min_roi_px}|{max_keyframes}"
    safe_anchor = "".join(c if c.isalnum() or c == "_" else "_" for c in anchor)[:28]
    digest = hashlib.sha1(raw.encode("utf-8")).hexdigest()[:10]
    return f"{video_hash}_{safe_anchor}_{digest}"


def _iou(box_a: tuple[int, int, int, int], box_b: tuple[int, int, int, int]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(1, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1, (bx2 - bx1) * (by2 - by1))
    return inter / float(area_a + area_b - inter)


def _laplacian_sharpness(crop_bgr: np.ndarray) -> float:
    if crop_bgr.size == 0:
        return 0.0
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def detect_shots(video_path: Path, duration_s: float, threshold: float = 27.0) -> list[tuple[float, float]]:
    """Detect shot boundaries with PySceneDetect, falling back to a single shot."""
    try:
        video = open_video(str(video_path))
        manager = SceneManager()
        manager.add_detector(ContentDetector(threshold=threshold))
        manager.detect_scenes(video=video, show_progress=False)
        scenes = manager.get_scene_list()
        if scenes:
            return [(s[0].get_seconds(), s[1].get_seconds()) for s in scenes]
    except Exception as exc:
        logger.warning("PySceneDetect failed on %s (%s); using single shot.", video_path.name, exc)
    return [(0.0, max(0.0, duration_s))]


def get_video_info(video_path: Path) -> tuple[float, int, float, int, int]:
    """Return (fps, frame_count, duration_s, width, height)."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    cap.release()
    duration_s = frame_count / fps if fps > 0 else 0.0
    return fps, frame_count, duration_s, width, height


@dataclass
class _RawObservation:
    frame_index: int
    timestamp: float
    bbox: tuple[int, int, int, int]
    context_bbox: tuple[int, int, int, int]
    sharpness: float
    crop_bgr: np.ndarray
    context_bgr: np.ndarray
    landmarks: list[float] | None = None


@dataclass
class _ActiveTrack:
    track_id: int
    shot_id: int
    last_bbox: tuple[int, int, int, int]
    last_sample_idx: int
    observations: list[_RawObservation] = field(default_factory=list)


def _select_keyframes(
    observations: list[_RawObservation],
    max_keyframes: int,
    temporal_mode: str,
) -> list[_RawObservation]:
    if len(observations) <= max_keyframes:
        return sorted(observations, key=lambda o: o.timestamp)

    if temporal_mode == "dynamic":
        bins = np.array_split(observations, max_keyframes)
        chosen = [max(b, key=lambda o: o.sharpness) for b in bins if len(b) > 0]
        return sorted(chosen, key=lambda o: o.timestamp)

    # Static mode: prefer sharpest frames, spread across time bins when long
    if len(observations) >= max_keyframes * 2:
        bins = np.array_split(observations, max_keyframes)
        chosen = [max(b, key=lambda o: o.sharpness) for b in bins if len(b) > 0]
        return sorted(chosen, key=lambda o: o.timestamp)

    top = sorted(observations, key=lambda o: o.sharpness, reverse=True)[:max_keyframes]
    return sorted(top, key=lambda o: o.timestamp)


def extract_video_tracklets(
    video_path: str | Path,
    target: TargetSpec,
    cache_dir: str | Path = "cache",
    detector: BaseAnchorDetector | None = None,
    force: bool = False,
    iou_threshold: float = 0.25,
    max_missed_samples: int = 2,
    cancel_event: threading.Event | None = None,
) -> list[Tracklet]:
    """Extract and cache anchor tracklets from a single video."""
    if cancel_event is not None and cancel_event.is_set():
        raise JobCancelledError("Job cancelled before tracklet extraction.")
    vpath = Path(video_path).resolve()
    if not vpath.exists():
        raise FileNotFoundError(f"Video not found: {vpath}")

    video_hash = compute_video_hash(vpath)
    cache_key = _make_cache_key(
        video_hash=video_hash,
        anchor=target.anchor,
        temporal_mode=target.temporal_mode,
        sample_fps=target.sample_fps,
        min_roi_px=target.min_roi_px,
        max_keyframes=target.max_keyframes,
    )
    tracklet_root = Path(cache_dir) / "tracklets" / cache_key
    manifest_file = tracklet_root / "manifest.json"

    if manifest_file.exists() and not force:
        logger.info("Cache HIT for %s (%s)", vpath.name, cache_key)
        raw = json.loads(manifest_file.read_text(encoding="utf-8"))
        return [Tracklet.model_validate(item) for item in raw]

    logger.info("Extracting tracklets for %s (anchor=%s, fps=%.2f)", vpath.name, target.anchor, target.sample_fps)
    fps, frame_count, duration_s, img_w, img_h = get_video_info(vpath)
    shots = detect_shots(vpath, duration_s)

    owns_detector = detector is None
    active_detector = detector if detector is not None else create_anchor_detector(target.anchor)

    cap = cv2.VideoCapture(str(vpath))
    step = max(1, int(round(fps / max(0.1, target.sample_fps))))
    finished_tracks: list[_ActiveTrack] = []
    next_track_id = 0

    try:
        for shot_id, (shot_start, shot_end) in enumerate(shots):
            start_frame = max(0, int(round(shot_start * fps)))
            end_frame = min(frame_count - 1, int(round(shot_end * fps))) if frame_count > 0 else start_frame
            active_tracks: list[_ActiveTrack] = []
            sample_idx = 0

            cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
            frame_idx = start_frame
            while frame_idx <= end_frame:
                ok, frame_bgr = cap.read()
                if not ok:
                    break
                if (frame_idx - start_frame) % step == 0:
                    if cancel_event is not None and cancel_event.is_set():
                        raise JobCancelledError("Job cancelled during tracklet extraction.")
                    ts = frame_idx / fps if fps > 0 else 0.0
                    detections: list[Detection] = active_detector.detect(frame_bgr)

                    # Greedy IoU matching against currently active tracks in this shot
                    matched_track_indices: set[int] = set()
                    for det in detections:
                        bbox = clamp_bbox(det.bbox, img_w, img_h)
                        ctx_bbox = clamp_bbox(
                            det.context_bbox if det.context_bbox else expand_bbox(bbox, img_w, img_h, scale=1.8),
                            img_w,
                            img_h,
                        )
                        crop = frame_bgr[bbox[1] : bbox[3], bbox[0] : bbox[2]].copy()
                        ctx_crop = frame_bgr[ctx_bbox[1] : ctx_bbox[3], ctx_bbox[0] : ctx_bbox[2]].copy()
                        obs = _RawObservation(
                            frame_index=frame_idx,
                            timestamp=ts,
                            bbox=bbox,
                            context_bbox=ctx_bbox,
                            sharpness=_laplacian_sharpness(crop),
                            crop_bgr=crop,
                            context_bgr=ctx_crop,
                            landmarks=det.landmarks,
                        )

                        best_iou = iou_threshold
                        best_t_idx = -1
                        for t_idx, trk in enumerate(active_tracks):
                            if t_idx in matched_track_indices:
                                continue
                            score = _iou(trk.last_bbox, bbox)
                            if score >= best_iou:
                                best_iou = score
                                best_t_idx = t_idx

                        if best_t_idx >= 0:
                            trk = active_tracks[best_t_idx]
                            trk.observations.append(obs)
                            trk.last_bbox = bbox
                            trk.last_sample_idx = sample_idx
                            matched_track_indices.add(best_t_idx)
                        else:
                            active_tracks.append(
                                _ActiveTrack(
                                    track_id=next_track_id,
                                    shot_id=shot_id,
                                    last_bbox=bbox,
                                    last_sample_idx=sample_idx,
                                    observations=[obs],
                                )
                            )
                            matched_track_indices.add(len(active_tracks) - 1)
                            next_track_id += 1

                    # Close stale tracks
                    still_active: list[_ActiveTrack] = []
                    for trk in active_tracks:
                        if sample_idx - trk.last_sample_idx > max_missed_samples:
                            finished_tracks.append(trk)
                        else:
                            still_active.append(trk)
                    active_tracks = still_active
                    sample_idx += 1

                frame_idx += 1

            finished_tracks.extend(active_tracks)
    finally:
        cap.release()
        if owns_detector:
            active_detector.close()

    # Persist keyframes and manifest
    tracklet_root.mkdir(parents=True, exist_ok=True)
    tracklets: list[Tracklet] = []
    half_sample = 0.5 / max(0.1, target.sample_fps)

    for trk in sorted(finished_tracks, key=lambda t: (t.shot_id, t.observations[0].timestamp)):
        if not trk.observations:
            continue
        tracklet_id = f"{video_hash}_s{trk.shot_id}_t{trk.track_id}"
        t_dir = tracklet_root / tracklet_id
        t_dir.mkdir(parents=True, exist_ok=True)

        chosen = _select_keyframes(trk.observations, target.max_keyframes, target.temporal_mode)
        sharpest = max(chosen, key=lambda o: o.sharpness)

        max_min_dim = max(min(o.bbox[2] - o.bbox[0], o.bbox[3] - o.bbox[1]) for o in trk.observations)
        observable = max_min_dim >= target.min_roi_px
        unobservable_reason = None if observable else f"roi_too_small ({max_min_dim}px < {target.min_roi_px}px)"

        ctx_path = t_dir / "context.jpg"
        cv2.imwrite(str(ctx_path), sharpest.context_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])

        keyframes: list[TrackletFrame] = []
        for idx, obs in enumerate(chosen):
            crop_path = t_dir / f"crop_{idx}.jpg"
            cv2.imwrite(str(crop_path), obs.crop_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            keyframes.append(
                TrackletFrame(
                    frame_index=obs.frame_index,
                    timestamp=round(obs.timestamp, 3),
                    bbox=obs.bbox,
                    context_bbox=obs.context_bbox,
                    sharpness=round(obs.sharpness, 2),
                    crop_path=str(crop_path.resolve()),
                    context_path=str(ctx_path.resolve()),
                    landmarks=obs.landmarks,
                )
            )

        start_ts = max(0.0, trk.observations[0].timestamp - half_sample)
        end_ts = min(duration_s, trk.observations[-1].timestamp + half_sample) if duration_s > 0 else trk.observations[-1].timestamp

        tracklets.append(
            Tracklet(
                tracklet_id=tracklet_id,
                video_path=str(vpath),
                video_hash=video_hash,
                anchor=target.anchor,
                shot_id=trk.shot_id,
                track_id=trk.track_id,
                start_ts=round(start_ts, 3),
                end_ts=round(max(start_ts + 0.1, end_ts), 3),
                fps=round(fps, 3),
                frame_count=len(trk.observations),
                observable=observable,
                unobservable_reason=unobservable_reason,
                keyframes=keyframes,
                bbox_timeline=[(round(o.timestamp, 3), *o.bbox) for o in trk.observations],
                context_path=str(ctx_path.resolve()),
            )
        )

    manifest_file.write_text(
        json.dumps([t.model_dump() for t in tracklets], indent=2),
        encoding="utf-8",
    )
    logger.info("Extracted %d tracklets (%d observable) from %s", len(tracklets), sum(t.observable for t in tracklets), vpath.name)
    return tracklets
