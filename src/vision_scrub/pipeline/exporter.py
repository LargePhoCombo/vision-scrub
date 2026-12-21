from __future__ import annotations

import logging
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading
from typing import Callable

import cv2
import numpy as np

from vision_scrub.pipeline.refiner import MergedInterval
from vision_scrub.schemas import ClipSegment, JobCancelledError, Tracklet

logger = logging.getLogger(__name__)

_NVENC_AVAILABLE: bool | None = None


def has_ffmpeg() -> bool:
    return shutil.which("ffmpeg") is not None


def has_nvenc() -> bool:
    """Probe whether ffmpeg supports usable h264_nvenc on this host (cached)."""
    global _NVENC_AVAILABLE
    if _NVENC_AVAILABLE is not None:
        return _NVENC_AVAILABLE
    if not has_ffmpeg():
        _NVENC_AVAILABLE = False
        return False
    try:
        proc = subprocess.run(
            ["ffmpeg", "-hide_banner", "-encoders"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if "h264_nvenc" not in proc.stdout:
            _NVENC_AVAILABLE = False
            return False
        # Verify NVENC actually initializes (a binary compiled with nvenc still fails without a GPU)
        test = subprocess.run(
            [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "lavfi",
                "-i",
                "color=black:s=128x128:d=0.1",
                "-c:v",
                "h264_nvenc",
                "-f",
                "null",
                "-",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        _NVENC_AVAILABLE = test.returncode == 0
    except Exception:
        _NVENC_AVAILABLE = False
    return _NVENC_AVAILABLE


def _build_bbox_lookup(
    tracklets: list[Tracklet],
) -> list[tuple[int, float, tuple[int, int, int, int]]]:
    """Collect (shot_id, timestamp, bbox) entries from tracklets sorted by timestamp."""
    entries: list[tuple[int, float, tuple[int, int, int, int]]] = []
    for t in tracklets:
        if t.bbox_timeline:
            for item in t.bbox_timeline:
                ts, x1, y1, x2, y2 = item
                entries.append((t.shot_id, float(ts), (int(x1), int(y1), int(x2), int(y2))))
        else:
            # Backward-compatible fallback for tracklet caches written before bbox_timeline
            for kf in t.keyframes:
                entries.append((t.shot_id, float(kf.timestamp), kf.bbox))
    entries.sort(key=lambda e: e[1])
    return entries


def _interpolate_bbox(
    timeline: list[tuple[int, float, tuple[int, int, int, int]]],
    t_sec: float,
) -> tuple[int, tuple[float, float, float, float]]:
    """Return (shot_id, interpolated_bbox) at t_sec, snapping across shot cuts."""
    if len(timeline) == 1 or t_sec <= timeline[0][1]:
        shot_id, _, b = timeline[0]
        return shot_id, (float(b[0]), float(b[1]), float(b[2]), float(b[3]))
    if t_sec >= timeline[-1][1]:
        shot_id, _, b = timeline[-1]
        return shot_id, (float(b[0]), float(b[1]), float(b[2]), float(b[3]))

    # Find bracketing pair
    lo, hi = 0, len(timeline) - 1
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if timeline[mid][1] <= t_sec:
            lo = mid
        else:
            hi = mid

    s0, t0, b0 = timeline[lo]
    s1, t1, b1 = timeline[hi]
    if s0 != s1 or abs(t1 - t0) < 1e-6:
        # Snap to nearer entry across a shot boundary
        if abs(t_sec - t0) <= abs(t1 - t_sec):
            return s0, (float(b0[0]), float(b0[1]), float(b0[2]), float(b0[3]))
        return s1, (float(b1[0]), float(b1[1]), float(b1[2]), float(b1[3]))

    alpha = max(0.0, min(1.0, (t_sec - t0) / (t1 - t0)))
    return s0, (
        b0[0] + (b1[0] - b0[0]) * alpha,
        b0[1] + (b1[1] - b0[1]) * alpha,
        b0[2] + (b1[2] - b0[2]) * alpha,
        b0[3] + (b1[3] - b0[3]) * alpha,
    )


def _square_crop_from_bbox(
    frame_bgr: np.ndarray,
    bbox: tuple[float, float, float, float],
    out_size: int,
    pad_scale: float = 1.25,
) -> np.ndarray:
    """Crop a square region centered on bbox (no aspect distortion) and resize to out_size."""
    img_h, img_w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = bbox
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    side = max(bw, bh) * pad_scale
    side = min(side, float(max(img_w, img_h)))

    # If the square side fits within the frame, shift to keep inside bounds without clipping
    max_fit = float(min(img_w, img_h))
    if side <= max_fit:
        sx1 = int(round(cx - side / 2.0))
        sy1 = int(round(cy - side / 2.0))
        sx1 = max(0, min(int(round(img_w - side)), sx1))
        sy1 = max(0, min(int(round(img_h - side)), sy1))
        sx2 = min(img_w, sx1 + max(1, int(round(side))))
        sy2 = min(img_h, sy1 + max(1, int(round(side))))
        crop = frame_bgr[sy1:sy2, sx1:sx2]
    else:
        # Larger than shortest frame dim: clamp and pad cleanly to square
        sx1 = max(0, int(round(cx - side / 2.0)))
        sy1 = max(0, int(round(cy - side / 2.0)))
        sx2 = min(img_w, int(round(cx + side / 2.0)))
        sy2 = min(img_h, int(round(cy + side / 2.0)))
        raw = frame_bgr[sy1:sy2, sx1:sx2]
        rh, rw = raw.shape[:2]
        sq = max(rh, rw, 1)
        crop = np.zeros((sq, sq, 3), dtype=np.uint8)
        ox = (sq - rw) // 2
        oy = (sq - rh) // 2
        crop[oy : oy + rh, ox : ox + rw] = raw

    if crop.size == 0:
        return np.zeros((out_size, out_size, 3), dtype=np.uint8)
    interp = cv2.INTER_CUBIC if crop.shape[0] < out_size else cv2.INTER_AREA
    return cv2.resize(crop, (out_size, out_size), interpolation=interp)


def export_side_by_side_clip(
    normal_clip_path: Path,
    sbs_clip_path: Path,
    interval: MergedInterval,
    tracklets: list[Tracklet],
    use_nvenc: bool = False,
    pad_scale: float = 1.25,
    ema_alpha: float = 0.35,
    cancel_event: threading.Event | None = None,
) -> Path:
    """Render a side-by-side MP4: (left: normal view | right: tracked close-up crop)."""
    timeline = _build_bbox_lookup(tracklets)
    if not timeline:
        raise ValueError(f"No bbox timeline available for side-by-side clip {sbs_clip_path.name}")

    cap = cv2.VideoCapture(str(normal_clip_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open clip for side-by-side rendering: {normal_clip_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    raw_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    raw_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    if raw_w <= 0 or raw_h <= 0:
        cap.release()
        raise RuntimeError(f"Invalid frame dimensions in {normal_clip_path}")

    out_h = raw_h - (raw_h % 2)
    left_w = raw_w - (raw_w % 2)
    right_w = out_h  # square close-up panel matching video height (guaranteed even)
    divider = 4
    out_w = left_w + divider + right_w

    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{out_w}x{out_h}",
        "-r",
        f"{fps:.3f}",
        "-i",
        "pipe:0",
        "-i",
        str(normal_clip_path),
        "-map",
        "0:v:0",
        "-map",
        "1:a?",
    ]
    if use_nvenc:
        cmd += ["-c:v", "h264_nvenc", "-preset", "p4", "-cq", "20"]
    else:
        cmd += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "18"]
    cmd += [
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "copy",
        "-shortest",
        "-movflags",
        "+faststart",
        str(sbs_clip_path),
    ]

    divider_bar = np.full((out_h, divider, 3), (40, 40, 40), dtype=np.uint8)
    prev_shot: int | None = None
    smooth_bbox: tuple[float, float, float, float] | None = None

    # Use a temporary file for stderr so pipe buffers cannot deadlock on Windows
    with tempfile.TemporaryFile() as stderr_file:
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=stderr_file,
        )
        assert proc.stdin is not None
        idx = 0
        cancelled = False
        try:
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    cancelled = True
                    raise JobCancelledError("Job cancelled during side-by-side clip export.")
                ok, frame = cap.read()
                if not ok:
                    break
                left = frame[:out_h, :left_w]
                abs_ts = interval.start_ts + (idx / fps if fps > 0 else 0.0)
                shot_id, target_bbox = _interpolate_bbox(timeline, abs_ts)

                if prev_shot != shot_id or smooth_bbox is None:
                    smooth_bbox = target_bbox
                    prev_shot = shot_id
                else:
                    smooth_bbox = tuple(
                        prev_c + ema_alpha * (tgt_c - prev_c)
                        for prev_c, tgt_c in zip(smooth_bbox, target_bbox)
                    )  # type: ignore[assignment]

                right = _square_crop_from_bbox(left, smooth_bbox, right_w, pad_scale=pad_scale)
                combined = np.hstack((left, divider_bar, right))
                proc.stdin.write(combined.tobytes())
                idx += 1
        except BrokenPipeError:
            pass
        finally:
            cap.release()
            try:
                proc.stdin.close()
            except Exception:
                pass
            if cancelled:
                try:
                    proc.terminate()
                except Exception:
                    pass
            ret = proc.wait()

        if cancelled:
            sbs_clip_path.unlink(missing_ok=True)
            raise JobCancelledError("Job cancelled during side-by-side clip export.")
        if ret != 0:
            stderr_file.seek(0)
            err = stderr_file.read().decode("utf-8", errors="replace").strip()
            raise RuntimeError(
                f"ffmpeg failed rendering side-by-side clip {sbs_clip_path.name}: {err}"
            )

    return sbs_clip_path


def export_clips(
    intervals: list[MergedInterval],
    target_name: str,
    clips_dir: str | Path,
    fast_copy: bool = False,
    tracklets_by_id: dict[str, Tracklet] | None = None,
    side_by_side: bool = True,
    progress_cb: Callable[[int, int, str], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> list[ClipSegment]:
    """Cut merged intervals into individual MP4 clips (and optional side-by-side crop clips)."""
    if not has_ffmpeg():
        raise RuntimeError("ffmpeg is not installed or not on PATH.")

    out_dir = Path(clips_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    use_nvenc = (not fast_copy) and has_nvenc()
    safe_name = "".join(c if c.isalnum() or c == "_" else "_" for c in target_name)

    segments: list[ClipSegment] = []
    total_clips = len(intervals)
    for idx, interval in enumerate(intervals, start=1):
        if cancel_event is not None and cancel_event.is_set():
            raise JobCancelledError("Job cancelled before exporting next clip.")
        clip_id = f"{safe_name}_{idx:03d}"
        if progress_cb is not None:
            progress_cb(idx - 1, total_clips, f"Exporting clip {idx}/{total_clips} ({clip_id})...")
        out_path = out_dir / f"{clip_id}.mp4"
        duration = max(0.05, interval.end_ts - interval.start_ts)

        cmd = [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-ss",
            f"{interval.start_ts:.3f}",
            "-i",
            interval.source_video,
            "-t",
            f"{duration:.3f}",
        ]

        if fast_copy:
            cmd += ["-c", "copy"]
        else:
            vcodec = "h264_nvenc" if use_nvenc else "libx264"
            if use_nvenc:
                cmd += ["-c:v", vcodec, "-preset", "p4", "-cq", "20"]
            else:
                cmd += ["-c:v", vcodec, "-preset", "veryfast", "-crf", "18"]
            cmd += [
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-movflags",
                "+faststart",
            ]

        cmd.append(str(out_path))
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(
                f"ffmpeg failed exporting {out_path.name} from {interval.source_video}: {proc.stderr.strip()}"
            )

        sbs_clip_str: str | None = None
        if side_by_side and tracklets_by_id:
            matching = [
                tracklets_by_id[tid]
                for tid in interval.tracklet_ids
                if tid in tracklets_by_id
            ]
            if matching:
                sbs_path = out_dir / f"{clip_id}_sbs.mp4"
                export_side_by_side_clip(
                    normal_clip_path=out_path,
                    sbs_clip_path=sbs_path,
                    interval=interval,
                    tracklets=matching,
                    use_nvenc=use_nvenc,
                    cancel_event=cancel_event,
                )
                sbs_clip_str = str(sbs_path.resolve())
                logger.info("Exported side-by-side %s", sbs_path.name)

        segments.append(
            ClipSegment(
                clip_id=clip_id,
                source_video=interval.source_video,
                output_clip=str(out_path.resolve()),
                side_by_side_clip=sbs_clip_str,
                start_ts=round(interval.start_ts, 3),
                end_ts=round(interval.end_ts, 3),
                duration_s=round(duration, 3),
                confidence=round(interval.confidence, 4),
                visibility=interval.visibility,
                rationale=interval.rationale,
                tracklet_ids=interval.tracklet_ids,
                evidence_crops=interval.evidence_crops,
            )
        )
        logger.info(
            "Exported %s (%.2fs - %.2fs, conf=%.2f)",
            out_path.name,
            interval.start_ts,
            interval.end_ts,
            interval.confidence,
        )
        if progress_cb is not None:
            progress_cb(idx, total_clips, f"Exported clip {idx}/{total_clips} ({clip_id})")

    return segments
