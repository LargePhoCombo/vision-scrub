from __future__ import annotations

import json
from pathlib import Path
import subprocess

import cv2
import numpy as np
import pytest

from vision_scrub.anchors.mediapipe_anchor import MediaPipeAnchorDetector
from vision_scrub.pipeline.embeddings import ColorHogEmbedder, extract_tracklet_feature, max_exemplar_similarity
from vision_scrub.pipeline.extractor import extract_video_tracklets
from vision_scrub.pipeline.router import run_pipeline
from vision_scrub.pipeline.tier2_trainer import Tier2Classifier
from vision_scrub.schemas import TargetSpec
from vision_scrub.verifiers.base import MockVerifier


def _write_synthetic_video(
    out_path: Path,
    duration_s: float = 6.0,
    fps: float = 15.0,
    size: tuple[int, int] = (320, 240),
    red_interval: tuple[float, float] = (1.5, 3.0),
    blue_interval: tuple[float, float] = (4.0, 5.2),
) -> Path:
    """Create a valid H.264 MP4 with a bright red marker in red_interval and blue marker elsewhere."""
    w, h = size
    raw_path = out_path.with_suffix(".avi")
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    writer = cv2.VideoWriter(str(raw_path), fourcc, fps, (w, h))
    n_frames = int(round(duration_s * fps))
    for i in range(n_frames):
        t = i / fps
        frame = np.full((h, w, 3), 235, dtype=np.uint8)
        if red_interval[0] <= t <= red_interval[1]:
            # Bright red circle with crisp dark outline for high sharpness
            cv2.circle(frame, (160, 120), 42, (20, 20, 235), -1)
            cv2.circle(frame, (160, 120), 42, (10, 10, 10), 2)
        elif blue_interval[0] <= t <= blue_interval[1]:
            # Distractor blue circle
            cv2.circle(frame, (90, 120), 42, (235, 30, 20), -1)
            cv2.circle(frame, (90, 120), 42, (10, 10, 10), 2)
        writer.write(frame)
    writer.release()

    proc = subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(raw_path),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(out_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    raw_path.unlink(missing_ok=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Failed to encode synthetic video: {proc.stderr}")
    return out_path


@pytest.fixture(scope="module")
def synthetic_videos(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    base = tmp_path_factory.mktemp("synth_videos")
    v1 = _write_synthetic_video(
        base / "video1.mp4", red_interval=(1.5, 3.0), blue_interval=(4.2, 5.4)
    )
    v2 = _write_synthetic_video(
        base / "video2.mp4", red_interval=(3.5, 5.0), blue_interval=(0.5, 1.8)
    )
    return v1, v2


def test_extractor_and_cache_hit(synthetic_videos: tuple[Path, Path], tmp_path: Path) -> None:
    v1, _ = synthetic_videos
    target = TargetSpec(
        name="red_marker",
        description="Bright red circle",
        anchor="color_blob",
        sample_fps=4.0,
        min_roi_px=40,
        max_keyframes=3,
    )
    cache_dir = tmp_path / "cache"
    t_first = extract_video_tracklets(v1, target, cache_dir=cache_dir)
    assert len(t_first) == 2
    assert all(t.observable for t in t_first)

    # Confirm cache hit returns identical tracklet IDs
    t_second = extract_video_tracklets(v1, target, cache_dir=cache_dir)
    assert [t.tracklet_id for t in t_second] == [t.tracklet_id for t in t_first]


def test_tier0_end_to_end_export(synthetic_videos: tuple[Path, Path], tmp_path: Path) -> None:
    v1, v2 = synthetic_videos
    target = TargetSpec(
        name="red_marker_t0",
        description="Bright red circle marker",
        anchor="color_blob",
        tier=0,
        sample_fps=4.0,
        min_roi_px=40,
        max_keyframes=3,
        pad_seconds=0.25,
        merge_gap_seconds=0.5,
        verifier={"provider": "mock", "min_confidence": 0.5, "use_planner": False},
    )
    verifier = MockVerifier()
    manifest = run_pipeline(
        videos=[v1, v2],
        target=target,
        cache_dir=tmp_path / "cache",
        output_dir=tmp_path / "outputs",
        verifier=verifier,
    )

    assert manifest.tier_used == 0
    assert manifest.total_tracklets == 4
    assert manifest.verified_positive_tracklets == 2
    assert len(manifest.clips) == 2

    # Check clip files exist and are valid non-empty MP4s (normal + side-by-side crop)
    for clip in manifest.clips:
        cpath = Path(clip.output_clip)
        assert cpath.exists()
        assert cpath.stat().st_size > 1000
        cap = cv2.VideoCapture(str(cpath))
        assert cap.isOpened()
        normal_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        normal_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        assert cap.get(cv2.CAP_PROP_FRAME_COUNT) > 5
        cap.release()

        assert clip.side_by_side_clip is not None
        spath = Path(clip.side_by_side_clip)
        assert spath.exists()
        assert spath.stat().st_size > 1000
        scap = cv2.VideoCapture(str(spath))
        assert scap.isOpened()
        sbs_w = int(scap.get(cv2.CAP_PROP_FRAME_WIDTH))
        assert sbs_w == (normal_w - (normal_w % 2)) + 4 + (normal_h - (normal_h % 2))
        assert scap.get(cv2.CAP_PROP_FRAME_COUNT) > 5
        scap.release()

    # Check timestamps match [1.5, 3.0] and [3.5, 5.0] within padding/sampling tolerance
    by_src = {Path(c.source_video).name: c for c in manifest.clips}
    assert abs(by_src["video1.mp4"].start_ts - 1.25) < 0.45
    assert abs(by_src["video1.mp4"].end_ts - 3.25) < 0.45
    assert abs(by_src["video2.mp4"].start_ts - 3.25) < 0.45
    assert abs(by_src["video2.mp4"].end_ts - 5.25) < 0.45

    manifest_file = tmp_path / "outputs" / manifest.run_id / "manifest.json"
    assert manifest_file.exists()
    parsed = json.loads(manifest_file.read_text(encoding="utf-8"))
    assert len(parsed["clips"]) == 2


def test_tier1_exemplar_similarity_ranking(synthetic_videos: tuple[Path, Path], tmp_path: Path) -> None:
    v1, _ = synthetic_videos
    # Save a pure red exemplar image
    ex_path = tmp_path / "red_exemplar.jpg"
    ex_img = np.full((64, 64, 3), (20, 20, 235), dtype=np.uint8)
    cv2.imwrite(str(ex_path), ex_img)

    target = TargetSpec(
        name="red_marker_t1",
        description="Red marker matching exemplar",
        anchor="color_blob",
        tier=1,
        sample_fps=4.0,
        min_roi_px=40,
        exemplars={"positive": [str(ex_path)]},
        tier2={"embedder": "color_hog"},
        verifier={"provider": "mock", "use_planner": False},
    )
    tracklets = extract_video_tracklets(v1, target, cache_dir=tmp_path / "cache")
    embedder = ColorHogEmbedder()
    ex_emb = embedder.embed_images([ex_path])

    scored = [
        (t.start_ts, max_exemplar_similarity(t, ex_emb, embedder))
        for t in tracklets
    ]
    scored.sort(key=lambda x: x[1], reverse=True)
    # Top-ranked tracklet must be the red marker (~1.5s), not the blue distractor (~4.2s)
    assert scored[0][0] < 3.0
    assert scored[0][1] > scored[1][1]


def test_tier2_classifier_train_save_load_and_uncertainty(synthetic_videos: tuple[Path, Path], tmp_path: Path) -> None:
    v1, v2 = synthetic_videos
    target = TargetSpec(
        name="red_marker_t2",
        description="Red marker Tier 2",
        anchor="color_blob",
        tier=2,
        sample_fps=4.0,
        min_roi_px=40,
        tier2={
            "embedder": "color_hog",
            "classifier_path": str(tmp_path / "red_clf.joblib"),
            "min_positive_labels": 2,
            "min_negative_labels": 2,
        },
        verifier={"provider": "mock", "use_planner": False},
    )
    tracklets = extract_video_tracklets(v1, target, cache_dir=tmp_path / "cache")
    tracklets += extract_video_tracklets(v2, target, cache_dir=tmp_path / "cache")
    embedder = ColorHogEmbedder()
    X = np.stack([extract_tracklet_feature(t, embedder) for t in tracklets], axis=0)
    # Label based on known intervals: v1 red ~1.5s, v2 red ~3.5s
    y = np.array(
        [
            1
            if (
                (Path(t.video_path).name == "video1.mp4" and t.start_ts < 3.0)
                or (Path(t.video_path).name == "video2.mp4" and t.start_ts > 2.5)
            )
            else 0
            for t in tracklets
        ],
        dtype=np.int32,
    )

    clf = Tier2Classifier(embedder_name=embedder.name).fit(X, y)
    assert clf.cv_f1 >= 0.9
    clf_path = clf.save(tmp_path / "red_clf.joblib")
    loaded = Tier2Classifier.load(clf_path)
    probs = loaded.predict_proba(X)
    assert probs.shape == (len(tracklets),)
    assert np.all(probs[y == 1] > 0.5)
    assert np.all(probs[y == 0] < 0.5)

    uncertain = loaded.select_uncertain(X, [t.tracklet_id for t in tracklets], k=2)
    assert len(uncertain) == 2

    # Run Tier 2 pipeline using the saved classifier directly (skipping export for speed)
    manifest = run_pipeline(
        videos=[v1, v2],
        target=target,
        cache_dir=tmp_path / "cache",
        output_dir=tmp_path / "outputs",
        verifier=MockVerifier(),
        embedder=embedder,
        skip_export=True,
    )
    assert manifest.tier_used == 2
    assert manifest.verified_positive_tracklets == 2


def test_mediapipe_anchor_instantiation() -> None:
    detector = MediaPipeAnchorDetector(anchor="face_nose")
    assert detector._backend in {"solutions", "tasks", "haar", "unavailable"}
    detector.close()


def test_gradio_app_builds(tmp_path: Path) -> None:
    import gradio as gr
    from vision_scrub.ui.app import build_app

    demo = build_app(
        cache_dir=tmp_path / "cache",
        output_dir=tmp_path / "outputs",
        classifiers_dir=tmp_path / "classifiers",
    )
    assert isinstance(demo, gr.Blocks)


def test_pipeline_cancellation(synthetic_videos: tuple[Path, Path], tmp_path: Path) -> None:
    import threading
    from vision_scrub.schemas import JobCancelledError

    v1, _ = synthetic_videos
    cancel_ev = threading.Event()
    cancel_ev.set()
    target = TargetSpec(
        name="cancel_test",
        description="Should cancel immediately",
        anchor="color_blob",
        tier=0,
        verifier={"provider": "mock", "use_planner": False},
    )
    with pytest.raises(JobCancelledError):
        run_pipeline(
            videos=[v1],
            target=target,
            cache_dir=tmp_path / "cache",
            output_dir=tmp_path / "outputs",
            verifier=MockVerifier(),
            cancel_event=cancel_ev,
        )


def test_preset_discovery(tmp_path: Path) -> None:
    from vision_scrub.schemas import RunManifest
    from vision_scrub.ui.app import discover_presets

    out_dir = tmp_path / "outputs"
    # Run 1: with full target_spec.json
    r1 = out_dir / "full_preset_20260101"
    r1.mkdir(parents=True)
    spec1 = TargetSpec(
        name="full_preset",
        description="Full preset desc",
        anchor="face_nose",
        tier=1,
        sample_fps=3.5,
    )
    (r1 / "target_spec.json").write_text(spec1.model_dump_json(indent=2), encoding="utf-8")
    m1 = RunManifest(
        run_id="full_preset_20260101",
        target_name="full_preset",
        target_description="Full preset desc",
        anchor="face_nose",
        tier_used=1,
        videos=[],
        total_tracklets=0,
        observable_tracklets=0,
        verified_positive_tracklets=0,
    )
    (r1 / "manifest.json").write_text(m1.model_dump_json(indent=2), encoding="utf-8")

    # Run 2: manifest.json only (older run fallback)
    r2 = out_dir / "legacy_preset_20260101"
    r2.mkdir(parents=True)
    m2 = RunManifest(
        run_id="legacy_preset_20260101",
        target_name="legacy_preset",
        target_description="Legacy desc",
        anchor="hands",
        tier_used=0,
        videos=[],
        total_tracklets=0,
        observable_tracklets=0,
        verified_positive_tracklets=0,
    )
    (r2 / "manifest.json").write_text(m2.model_dump_json(indent=2), encoding="utf-8")

    presets = discover_presets(out_dir, configs_dir=tmp_path / "missing_configs")
    keys = list(presets.keys())
    assert any("full_preset" in k for k in keys)
    assert any("legacy_preset" in k for k in keys)
    full_entry = next(v for k, v in presets.items() if "full_preset" in k)
    assert full_entry.sample_fps == 3.5
    assert full_entry.anchor == "face_nose"


def test_two_pass_brief_sparse_event(tmp_path: Path) -> None:
    vid = _write_synthetic_video(
        tmp_path / "sparse_12s.mp4",
        duration_s=12.0,
        fps=15.0,
        red_interval=(6.2, 6.9),
        blue_interval=(1.0, 3.5),
    )
    target = TargetSpec(
        name="brief_red_flash",
        description="Brief red circular marker flash",
        anchor="color_blob",
        tier=0,
        min_roi_px=40,
        pad_seconds=0.25,
        merge_gap_seconds=0.5,
        verifier={"provider": "mock", "min_confidence": 0.5, "use_planner": False},
        two_pass={
            "enabled": True,
            "pass1_fps": 3.0,
            "pass2_fps": 6.0,
            "window_seconds": 2.0,
            "window_overlap_seconds": 0.5,
            "grid_size": 4,
            "candidate_pad_seconds": 0.5,
            "candidate_merge_gap_seconds": 1.0,
        },
    )
    manifest = run_pipeline(
        videos=[vid],
        target=target,
        cache_dir=tmp_path / "cache",
        output_dir=tmp_path / "outputs",
        verifier=MockVerifier(),
    )
    assert manifest.two_pass_used is True
    assert manifest.pass1_windows_count == 1
    assert len(manifest.clips) == 1
    clip = manifest.clips[0]
    assert clip.start_ts <= 6.2 + 0.15
    assert clip.end_ts >= 6.9 - 0.15
    assert clip.side_by_side_clip is not None
    assert Path(clip.side_by_side_clip).exists()
    assert len(manifest.near_misses) >= 1


def test_two_pass_tier1_near_misses(tmp_path: Path) -> None:
    vid = _write_synthetic_video(
        tmp_path / "sparse_t1.mp4",
        duration_s=12.0,
        fps=15.0,
        red_interval=(6.2, 6.9),
        blue_interval=(1.0, 3.5),
    )
    ex_path = tmp_path / "red_exemplar.jpg"
    cv2.imwrite(str(ex_path), np.full((64, 64, 3), (20, 20, 235), dtype=np.uint8))

    target = TargetSpec(
        name="brief_red_t1",
        description="Red marker matching exemplar",
        anchor="color_blob",
        tier=1,
        min_roi_px=40,
        exemplars={"positive": [str(ex_path)]},
        tier2={"embedder": "color_hog"},
        verifier={"provider": "mock", "min_confidence": 0.5, "use_planner": False},
        two_pass={
            "enabled": True,
            "pass1_fps": 3.0,
            "pass2_fps": 6.0,
            "window_seconds": 2.0,
            "window_overlap_seconds": 0.5,
            "tier1_top_fraction": 0.20,
            "tier1_min_similarity": 0.85,
            "max_near_misses": 10,
        },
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
    assert manifest.verified_positive_tracklets >= 1
    assert len(manifest.near_misses) >= 1
    assert all(np.isfinite(nm.score) for nm in manifest.near_misses)
