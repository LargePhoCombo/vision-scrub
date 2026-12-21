from __future__ import annotations

from dataclasses import dataclass, field
import logging
from pathlib import Path

import cv2
import numpy as np

from vision_scrub.pipeline.embeddings import BaseEmbedder
from vision_scrub.pipeline.extractor import get_video_info
from vision_scrub.pipeline.tier2_trainer import Tier2Classifier
from vision_scrub.schemas import TargetSpec, Tracklet, VerificationResult

logger = logging.getLogger(__name__)


@dataclass
class MergedInterval:
    source_video: str
    start_ts: float
    end_ts: float
    confidence: float
    visibility: str
    rationale: str
    tracklet_ids: list[str] = field(default_factory=list)
    evidence_crops: list[str] = field(default_factory=list)


def _refine_dynamic_span(
    tracklet: Tracklet,
    target: TargetSpec,
    classifier: Tier2Classifier,
    embedder: BaseEmbedder,
    threshold: float = 0.5,
) -> list[tuple[float, float]]:
    """Densely score frames inside a dynamic tracklet to trim transient event boundaries."""
    cap = cv2.VideoCapture(tracklet.video_path)
    if not cap.isOpened():
        return [(tracklet.start_ts, tracklet.end_ts)]

    # Use average bbox of keyframes for fast crop scoring if no dense detector provided
    x1 = int(np.mean([kf.bbox[0] for kf in tracklet.keyframes]))
    y1 = int(np.mean([kf.bbox[1] for kf in tracklet.keyframes]))
    x2 = int(np.mean([kf.bbox[2] for kf in tracklet.keyframes]))
    y2 = int(np.mean([kf.bbox[3] for kf in tracklet.keyframes]))

    step = max(0.08, target.refine_step_seconds)
    timestamps = np.arange(tracklet.start_ts, tracklet.end_ts + 1e-6, step)
    if len(timestamps) < 2:
        cap.release()
        return [(tracklet.start_ts, tracklet.end_ts)]

    crops: list[np.ndarray] = []
    valid_ts: list[float] = []
    for ts in timestamps:
        cap.set(cv2.CAP_PROP_POS_MSEC, float(ts) * 1000.0)
        ok, frame = cap.read()
        if not ok:
            continue
        h, w = frame.shape[:2]
        cx1, cy1 = max(0, x1), max(0, y1)
        cx2, cy2 = min(w, max(cx1 + 1, x2)), min(h, max(cy1 + 1, y2))
        crops.append(frame[cy1:cy2, cx1:cx2])
        valid_ts.append(float(ts))
    cap.release()

    if not crops:
        return [(tracklet.start_ts, tracklet.end_ts)]

    embs = embedder.embed_bgr_arrays(crops)
    # Build feature matching classifier expectation (mean + zeros if dynamic delta used)
    if classifier.temporal_mode == "dynamic":
        zeros = np.zeros_like(embs)
        feats = np.concatenate([embs, zeros], axis=1)
    else:
        feats = embs

    if feats.shape[1] != classifier.feature_dim:
        # Landmarks or dim mismatch -> skip dense refinement gracefully
        return [(tracklet.start_ts, tracklet.end_ts)]

    # L2 normalize rows
    norms = np.linalg.norm(feats, axis=1, keepdims=True)
    feats = feats / np.maximum(norms, 1e-8)
    probs = classifier.predict_proba(feats)

    spans: list[tuple[float, float]] = []
    in_span = False
    span_start = 0.0
    last_t = 0.0
    for ts, p in zip(valid_ts, probs):
        if p >= threshold:
            if not in_span:
                span_start = ts
                in_span = True
            last_t = ts
        elif in_span:
            spans.append((span_start, last_t + step * 0.5))
            in_span = False
    if in_span:
        spans.append((span_start, last_t + step * 0.5))

    return spans if spans else [(tracklet.start_ts, tracklet.end_ts)]


def refine_and_merge_intervals(
    tracklets: list[Tracklet],
    results_by_id: dict[str, VerificationResult],
    target: TargetSpec,
    classifier: Tier2Classifier | None = None,
    embedder: BaseEmbedder | None = None,
) -> list[MergedInterval]:
    """Convert verified positive tracklets into padded, merged per-video time intervals."""
    by_video: dict[str, list[MergedInterval]] = {}
    durations: dict[str, float] = {}

    for t in tracklets:
        res = results_by_id.get(t.tracklet_id)
        if res is None or not res.present or res.confidence < target.verifier.min_confidence:
            continue

        if t.video_path not in durations:
            try:
                _, _, dur, _, _ = get_video_info(Path(t.video_path))
            except Exception:
                dur = t.end_ts + target.pad_seconds
            durations[t.video_path] = dur

        dur = durations[t.video_path]
        if (
            target.refine_boundaries
            and target.temporal_mode == "dynamic"
            and classifier is not None
            and embedder is not None
        ):
            spans = _refine_dynamic_span(t, target, classifier, embedder)
        else:
            spans = [(t.start_ts, t.end_ts)]

        evidence = [kf.crop_path for kf in t.keyframes[:2] if Path(kf.crop_path).exists()]
        for s_ts, e_ts in spans:
            padded_s = max(0.0, s_ts - target.pad_seconds)
            padded_e = min(dur, e_ts + target.pad_seconds) if dur > 0 else e_ts + target.pad_seconds
            if padded_e <= padded_s:
                continue
            by_video.setdefault(t.video_path, []).append(
                MergedInterval(
                    source_video=t.video_path,
                    start_ts=round(padded_s, 3),
                    end_ts=round(padded_e, 3),
                    confidence=res.confidence,
                    visibility=res.visibility,
                    rationale=res.rationale,
                    tracklet_ids=[t.tracklet_id],
                    evidence_crops=evidence,
                )
            )

    merged_all: list[MergedInterval] = []
    for video_path in sorted(by_video.keys()):
        intervals = sorted(by_video[video_path], key=lambda x: x.start_ts)
        current = intervals[0]
        for nxt in intervals[1:]:
            if nxt.start_ts <= current.end_ts + target.merge_gap_seconds:
                current.end_ts = max(current.end_ts, nxt.end_ts)
                current.confidence = max(current.confidence, nxt.confidence)
                current.tracklet_ids.extend(nxt.tracklet_ids)
                for crop in nxt.evidence_crops:
                    if crop not in current.evidence_crops and len(current.evidence_crops) < 4:
                        current.evidence_crops.append(crop)
                if nxt.rationale and nxt.rationale not in current.rationale:
                    current.rationale = f"{current.rationale}; {nxt.rationale}"[:400]
            else:
                merged_all.append(current)
                current = nxt
        merged_all.append(current)

    return merged_all
