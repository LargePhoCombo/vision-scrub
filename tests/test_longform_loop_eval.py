from __future__ import annotations

import os
from pathlib import Path
import subprocess
import time

import cv2
import numpy as np
import yaml

from vision_scrub.eval.benchmark import GroundTruthSegment, evaluate_manifest
from vision_scrub.loop.config import LoopConfig
from vision_scrub.loop.runner import run_loop_batch
from vision_scrub.pipeline.dedup import deduplicate_tracklets, fanout_cluster_results
from vision_scrub.pipeline.embeddings import ColorHogEmbedder
from vision_scrub.pipeline.router import run_pipeline
from vision_scrub.pipeline.storage import enforce_storage_limit
from vision_scrub.schemas import ClipSegment, RunManifest, TargetSpec, Tracklet, VerificationResult
from vision_scrub.verifiers.base import MockVerifier


def _make_video(
    out_path: Path,
    duration_s: float = 10.0,
    fps: float = 15.0,
    red_interval: tuple[float, float] = (5.0, 6.2),
    blue_interval: tuple[float, float] = (1.0, 3.0),
) -> Path:
    w, h = 320, 240
    raw = out_path.with_suffix(".avi")
    writer = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"MJPG"), fps, (w, h))
    for i in range(int(round(duration_s * fps))):
        t = i / fps
        frame = np.full((h, w, 3), 235, dtype=np.uint8)
        if red_interval[0] <= t <= red_interval[1]:
            cv2.circle(frame, (160, 120), 42, (20, 20, 235), -1)
            cv2.circle(frame, (160, 120), 42, (10, 10, 10), 2)
        elif blue_interval[0] <= t <= blue_interval[1]:
            cv2.circle(frame, (90, 120), 42, (235, 30, 20), -1)
            cv2.circle(frame, (90, 120), 42, (10, 10, 10), 2)
        writer.write(frame)
    writer.release()
    proc = subprocess.run(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(raw), "-c:v", "libx264", "-pix_fmt", "yuv420p", str(out_path),
        ],
        capture_output=True, text=True, check=False,
    )
    raw.unlink(missing_ok=True)
    assert proc.returncode == 0, proc.stderr
    return out_path


def _dummy_tracklet(tid: str) -> Tracklet:
    return Tracklet(
        tracklet_id=tid,
        video_path="v.mp4",
        video_hash="abc",
        anchor="face",
        shot_id=0,
        track_id=0,
        start_ts=0.0,
        end_ts=1.0,
        fps=30.0,
        frame_count=1,
    )


def test_dedup_and_fanout() -> None:
    tracklets = [_dummy_tracklet("t1"), _dummy_tracklet("t2"), _dummy_tracklet("t3")]
    feats = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.99, 0.05, 0.0],  # near-identical to t1
            [0.0, 1.0, 0.0],    # distinct
        ],
        dtype=np.float32,
    )
    reps, clusters = deduplicate_tracklets(tracklets, feats, similarity_threshold=0.95)
    assert [r.tracklet_id for r in reps] == ["t1", "t3"]
    assert clusters["t1"] == ["t1", "t2"]
    assert clusters["t3"] == ["t3"]

    rep_results = {
        "t1": VerificationResult(tracklet_id="t1", present=True, confidence=0.9, rationale="hit"),
        "t3": VerificationResult(tracklet_id="t3", present=False, confidence=0.8, rationale="miss"),
    }
    expanded = fanout_cluster_results(rep_results, clusters)
    assert expanded["t2"].present is True
    assert expanded["t2"].tracklet_id == "t2"
    assert "[dedup:t1]" in expanded["t2"].rationale
    assert expanded["t3"].present is False


def test_storage_limit_pruning(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    runs.mkdir()
    old_dir = runs / "iter_001"
    new_dir = runs / "iter_002"
    old_dir.mkdir()
    new_dir.mkdir()
    (old_dir / "blob.bin").write_bytes(b"x" * 2048)
    os.utime(old_dir, (time.time() - 3600, time.time() - 3600))
    (new_dir / "blob.bin").write_bytes(b"y" * 2048)

    info = enforce_storage_limit(
        managed_dirs=[runs],
        prune_root=runs,
        max_storage_gb=0.000001,  # force prune
        keep_names={"iter_002"},
    )
    assert "iter_001" in info["pruned"]
    assert not old_dir.exists()
    assert new_dir.exists()


def test_eval_benchmark_metrics() -> None:
    manifest = RunManifest(
        run_id="r1",
        target_name="t",
        target_description="d",
        anchor="face",
        tier_used=0,
        videos=["video1.mp4"],
        total_tracklets=2,
        observable_tracklets=2,
        verified_positive_tracklets=2,
        clips=[
            ClipSegment(
                clip_id="c1",
                source_video="/tmp/video1.mp4",
                output_clip="/tmp/c1.mp4",
                start_ts=1.0,
                end_ts=3.0,
                duration_s=2.0,
                confidence=0.9,
                visibility="clear",
                rationale="ok",
            ),
            ClipSegment(
                clip_id="c2",
                source_video="/tmp/video1.mp4",
                output_clip="/tmp/c2.mp4",
                start_ts=8.0,
                end_ts=9.0,
                duration_s=1.0,
                confidence=0.7,
                visibility="clear",
                rationale="false alarm",
            ),
        ],
        results=[
            VerificationResult(tracklet_id="a", present=True, confidence=0.9, source="vlm"),
            VerificationResult(tracklet_id="b", present=True, confidence=0.7, source="vlm"),
        ],
    )
    gt = [
        GroundTruthSegment(video="video1.mp4", start_ts=1.2, end_ts=2.8),  # TP (IoU = 1.6/2.0 = 0.8)
        GroundTruthSegment(video="video1.mp4", start_ts=5.0, end_ts=6.0),  # FN
    ]
    m = evaluate_manifest(manifest, gt, iou_threshold=0.5, runtime_s=4.2)
    assert m.tp == 1
    assert m.fp == 1
    assert m.fn == 1
    assert m.precision == 0.5
    assert m.recall == 0.5
    assert m.f1 == 0.5
    assert abs(m.mean_boundary_drift_s - 0.2) < 1e-3
    assert m.vlm_calls == 2
    assert len(m.false_positives) == 1
    assert len(m.false_negatives) == 1


def test_longform_router_dedup_and_cap(tmp_path: Path) -> None:
    vid = _make_video(tmp_path / "lf.mp4")
    target = TargetSpec(
        name="lf_cap",
        description="Red marker with longform cap",
        anchor="color_blob",
        tier=0,
        sample_fps=2.0,
        min_roi_px=40,
        verifier={"provider": "mock", "use_planner": False},
        longform={"enabled": True, "dedup_similarity_threshold": 0.90, "max_vlm_calls": 1},
    )
    mv = MockVerifier()
    manifest = run_pipeline(
        videos=[vid],
        target=target,
        cache_dir=tmp_path / "cache",
        output_dir=tmp_path / "outputs",
        verifier=mv,
        embedder=ColorHogEmbedder(),
        skip_export=True,
    )
    assert mv.calls <= 1
    assert sum(1 for r in manifest.results if r.source == "vlm") <= 1


def test_two_pass_with_longform_dedup(tmp_path: Path) -> None:
    vid = _make_video(tmp_path / "tp_lf.mp4")
    target = TargetSpec(
        name="tp_lf",
        description="Red marker two-pass + longform",
        anchor="color_blob",
        tier=0,
        min_roi_px=40,
        verifier={"provider": "mock", "use_planner": False},
        two_pass={
            "enabled": True,
            "pass1_fps": 2.0,
            "pass2_fps": 4.0,
            "window_seconds": 2.0,
            "window_overlap_seconds": 0.5,
            "grid_size": 4,
        },
        longform={"enabled": True, "dedup_similarity_threshold": 0.95, "max_vlm_calls": 20},
    )
    manifest = run_pipeline(
        videos=[vid],
        target=target,
        cache_dir=tmp_path / "cache",
        output_dir=tmp_path / "outputs",
        verifier=MockVerifier(),
        embedder=ColorHogEmbedder(),
        skip_export=True,
    )
    assert manifest.two_pass_used is True
    assert manifest.pass1_windows_count >= 1
    assert manifest.verified_positive_tracklets >= 1


def test_loop_batch_and_checkpoint_report(tmp_path: Path) -> None:
    vid = _make_video(tmp_path / "loop_vid.mp4")
    target_yaml = tmp_path / "target.yaml"
    target_spec = TargetSpec(
        name="loop_red",
        description="Red marker for loop test",
        anchor="color_blob",
        tier=0,
        min_roi_px=40,
        pad_seconds=0.2,
        verifier={"provider": "mock", "use_planner": False},
        two_pass={
            "enabled": True,
            "pass1_fps": 2.0,
            "pass2_fps": 4.0,
            "window_seconds": 2.0,
            "window_overlap_seconds": 0.5,
            "grid_size": 4,
        },
    )
    target_yaml.write_text(yaml.safe_dump(target_spec.model_dump(mode="json")), encoding="utf-8")

    gt_yaml = tmp_path / "gt.yaml"
    gt_yaml.write_text(
        yaml.safe_dump({"segments": [{"video": "loop_vid.mp4", "start_ts": 5.0, "end_ts": 6.2}]}),
        encoding="utf-8",
    )

    loop_cfg = LoopConfig(
        mode="local",
        target_config=str(target_yaml),
        videos=[str(vid)],
        ground_truth=str(gt_yaml),
        runs_dir=str(tmp_path / "runs"),
        cache_dir=str(tmp_path / "cache"),
        outputs_dir=str(tmp_path / "outputs"),
        checkpoint_every=2,
        max_storage_gb=50.0,
    )
    results, report_path = run_loop_batch(loop_cfg, iterations=2, verifier=MockVerifier())
    assert len(results) == 2
    assert report_path.exists()
    text = report_path.read_text(encoding="utf-8")
    assert "Pass 1 Win" in text
    assert "Latest Error Breakdown" in text
    assert "Pass 1 Near-Misses" in text
    assert "iter_001" in text and "iter_002" in text
