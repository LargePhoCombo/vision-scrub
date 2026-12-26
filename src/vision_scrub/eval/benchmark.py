from __future__ import annotations

import json
from pathlib import Path
import yaml
from pydantic import BaseModel, Field

from vision_scrub.schemas import RunManifest


class GroundTruthSegment(BaseModel):
    video: str
    start_ts: float
    end_ts: float
    label: str = "positive"


class EvalMetrics(BaseModel):
    precision: float
    recall: float
    f1: float
    tp: int
    fp: int
    fn: int
    mean_boundary_drift_s: float
    vlm_calls: int
    total_clips: int
    runtime_s: float = 0.0
    false_positives: list[dict] = Field(default_factory=list)
    false_negatives: list[dict] = Field(default_factory=list)


def load_ground_truth(path: str | Path) -> list[GroundTruthSegment]:
    p = Path(path)
    raw = yaml.safe_load(p.read_text(encoding="utf-8")) if p.suffix in {".yaml", ".yml"} else json.loads(p.read_text(encoding="utf-8"))
    segments = raw.get("segments", raw) if isinstance(raw, dict) else raw
    return [GroundTruthSegment.model_validate(s) for s in segments]


def _interval_iou(a_start: float, a_end: float, b_start: float, b_end: float) -> float:
    inter = max(0.0, min(a_end, b_end) - max(a_start, b_start))
    union = max(a_end, b_end) - min(a_start, b_start)
    return inter / union if union > 0 else 0.0


def evaluate_manifest(
    manifest: RunManifest,
    ground_truth: list[GroundTruthSegment],
    iou_threshold: float = 0.5,
    runtime_s: float = 0.0,
) -> EvalMetrics:
    """Score a RunManifest against ground-truth intervals (Precision, Recall, F1, boundary drift)."""
    matched_gt: set[int] = set()
    drifts: list[float] = []
    fps: list[dict] = []

    for clip in manifest.clips:
        clip_video = Path(clip.source_video).name
        best_iou = 0.0
        best_idx: int | None = None
        for idx, gt in enumerate(ground_truth):
            if idx in matched_gt:
                continue
            if Path(gt.video).name != clip_video:
                continue
            iou = _interval_iou(clip.start_ts, clip.end_ts, gt.start_ts, gt.end_ts)
            if iou >= iou_threshold and iou > best_iou:
                best_iou = iou
                best_idx = idx

        if best_idx is not None:
            matched_gt.add(best_idx)
            gt = ground_truth[best_idx]
            drifts.append((abs(clip.start_ts - gt.start_ts) + abs(clip.end_ts - gt.end_ts)) / 2.0)
        else:
            fps.append(
                {
                    "clip_id": clip.clip_id,
                    "video": clip_video,
                    "start_ts": clip.start_ts,
                    "end_ts": clip.end_ts,
                    "confidence": clip.confidence,
                    "rationale": clip.rationale,
                    "evidence_crops": clip.evidence_crops[:2],
                }
            )

    fns = [
        {
            "video": Path(gt.video).name,
            "start_ts": gt.start_ts,
            "end_ts": gt.end_ts,
            "label": gt.label,
        }
        for idx, gt in enumerate(ground_truth)
        if idx not in matched_gt
    ]

    tp = len(matched_gt)
    fp = len(fps)
    fn = len(fns)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 1.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 1.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    mean_drift = sum(drifts) / len(drifts) if drifts else 0.0
    vlm_calls = sum(1 for r in manifest.results if r.source == "vlm")

    return EvalMetrics(
        precision=round(precision, 4),
        recall=round(recall, 4),
        f1=round(f1, 4),
        tp=tp,
        fp=fp,
        fn=fn,
        mean_boundary_drift_s=round(mean_drift, 3),
        vlm_calls=vlm_calls,
        total_clips=len(manifest.clips),
        runtime_s=round(runtime_s, 2),
        false_positives=fps,
        false_negatives=fns,
    )
