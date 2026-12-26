from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
import logging
from pathlib import Path
import threading
from typing import Callable

import numpy as np

from vision_scrub.pipeline.dedup import deduplicate_tracklets
from vision_scrub.pipeline.embeddings import (
    BaseEmbedder,
    create_embedder,
    extract_tracklet_feature,
    max_exemplar_similarity,
)
from vision_scrub.pipeline.exporter import export_clips
from vision_scrub.pipeline.extractor import extract_video_tracklets, get_video_info
from vision_scrub.pipeline.refiner import refine_and_merge_intervals
from vision_scrub.pipeline.tier2_trainer import Tier2Classifier
from vision_scrub.schemas import (
    CandidateWindow,
    JobCancelledError,
    NearMiss,
    RunManifest,
    TargetSpec,
    Tracklet,
    VerificationResult,
)
from vision_scrub.verifiers import BaseVerifier, create_verifier

logger = logging.getLogger(__name__)


def _sharpest_crop(tracklet: Tracklet) -> tuple[str | None, float]:
    valid = [kf for kf in tracklet.keyframes if Path(kf.crop_path).exists()]
    if not valid:
        return None, tracklet.start_ts
    best = max(valid, key=lambda kf: kf.sharpness)
    return best.crop_path, best.timestamp


def _merge_candidate_windows(
    flagged: list[tuple[Tracklet, float, str]],
    pad_seconds: float,
    merge_gap_seconds: float,
) -> list[CandidateWindow]:
    by_video: dict[str, list[tuple[Tracklet, float, str]]] = {}
    for t, score, reason in flagged:
        by_video.setdefault(t.video_path, []).append((t, score, reason))

    durations: dict[str, float] = {}
    windows: list[CandidateWindow] = []
    win_idx = 1

    for vpath in sorted(by_video.keys()):
        try:
            _, _, dur, _, _ = get_video_info(Path(vpath))
        except Exception:
            dur = 0.0
        durations[vpath] = dur

        raw_spans: list[dict] = []
        for t, score, reason in sorted(by_video[vpath], key=lambda item: item[0].start_ts):
            s = max(0.0, t.start_ts - pad_seconds)
            e = min(dur, t.end_ts + pad_seconds) if dur > 0 else t.end_ts + pad_seconds
            if e <= s:
                continue
            raw_spans.append(
                {
                    "start": s,
                    "end": e,
                    "score": score,
                    "reason": reason,
                    "ids": [t.tracklet_id],
                }
            )

        if not raw_spans:
            continue

        cur = raw_spans[0]
        for nxt in raw_spans[1:]:
            if nxt["start"] <= cur["end"] + merge_gap_seconds:
                cur["end"] = max(cur["end"], nxt["end"])
                cur["score"] = max(cur["score"], nxt["score"])
                cur["ids"].extend(nxt["ids"])
                if nxt["reason"] and nxt["reason"] not in cur["reason"]:
                    cur["reason"] = f"{cur['reason']}; {nxt['reason']}"[:300]
            else:
                windows.append(
                    CandidateWindow(
                        window_id=f"w{win_idx:03d}",
                        video_path=vpath,
                        start_ts=round(cur["start"], 3),
                        end_ts=round(cur["end"], 3),
                        pass1_score=round(float(cur["score"]), 4),
                        pass1_reason=cur["reason"],
                        source_tracklet_ids=cur["ids"],
                    )
                )
                win_idx += 1
                cur = nxt

        windows.append(
            CandidateWindow(
                window_id=f"w{win_idx:03d}",
                video_path=vpath,
                start_ts=round(cur["start"], 3),
                end_ts=round(cur["end"], 3),
                pass1_score=round(float(cur["score"]), 4),
                pass1_reason=cur["reason"],
                source_tracklet_ids=cur["ids"],
            )
        )
        win_idx += 1

    return windows


def run_two_pass_pipeline(
    videos: list[str | Path],
    target: TargetSpec,
    cache_dir: str | Path = "cache",
    output_dir: str | Path = "outputs",
    force_extract: bool = False,
    fast_copy: bool = False,
    verifier: BaseVerifier | None = None,
    embedder: BaseEmbedder | None = None,
    classifier: Tier2Classifier | None = None,
    skip_export: bool = False,
    progress_cb: Callable[[float, str], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> RunManifest:
    """Unified Two-Pass (Coarse -> Fine) scrubbing pipeline.

    Pass 1: Extract overlapping micro-windows at pass1_fps (high recall so brief traits
            aren't averaged away inside long shots) and triage via contact-sheet grids
            (Tier 0) or fast embedding scoring (Tier 1 / Tier 2), recording top rejected
            near-misses for recall auditing.
    Pass 2: Re-extract dense native-resolution bursts ONLY inside Pass 1 candidate
            windows at pass2_fps, run strict multi-frame VLM verification, refine
            boundaries, and export normal + side-by-side clips.
    """

    def _check_cancel(stage: str = "two-pass pipeline") -> None:
        if cancel_event is not None and cancel_event.is_set():
            raise JobCancelledError(f"Job cancelled during {stage}.")

    def _emit(frac: float, msg: str) -> None:
        if progress_cb is not None:
            progress_cb(max(0.0, min(1.0, float(frac))), msg)

    _check_cancel("startup")
    tp = target.two_pass
    video_paths = [Path(v).resolve() for v in videos]
    tier = target.resolved_tier()
    run_id = f"{target.name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    run_dir = Path(output_dir) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    # ---------- PASS 1: High-Recall Micro-Window Triage ----------
    p1_spec = target.model_copy(
        update={
            "sample_fps": float(tp.pass1_fps),
            "max_keyframes": min(2, target.max_keyframes),
        }
    )
    p1_tracklets: list[Tracklet] = []
    n_videos = max(1, len(video_paths))
    for v_idx, vp in enumerate(video_paths):
        _check_cancel("Pass 1 extraction")
        _emit(
            0.02 + 0.22 * (v_idx / n_videos),
            f"Pass 1/2: Slicing micro-windows (video {v_idx + 1}/{len(video_paths)}: {vp.name} @ {tp.pass1_fps:.1f} FPS)...",
        )
        p1_tracklets.extend(
            extract_video_tracklets(
                video_path=vp,
                target=p1_spec,
                cache_dir=cache_dir,
                force=force_extract,
                cancel_event=cancel_event,
                max_tracklet_seconds=float(tp.window_seconds),
                overlap_seconds=float(tp.window_overlap_seconds),
            )
        )

    p1_observable = [t for t in p1_tracklets if t.observable]
    _emit(
        0.26,
        f"Pass 1/2: Triaging {len(p1_observable)} micro-window(s) (of {len(p1_tracklets)} total)...",
    )

    active_verifier = verifier if verifier is not None else create_verifier(target.verifier)
    active_embedder = embedder
    active_classifier = classifier
    pos_ex = [p for p in target.exemplars.positive if Path(p).exists()]
    neg_ex = [p for p in target.exemplars.negative if Path(p).exists()]

    if (
        tier == 2
        and active_classifier is None
        and target.tier2.classifier_path
        and Path(target.tier2.classifier_path).exists()
    ):
        active_classifier = Tier2Classifier.load(target.tier2.classifier_path)
        logger.info(
            "Loaded Tier2Classifier for Pass 1 triage from %s (CV F1=%.3f)",
            target.tier2.classifier_path,
            active_classifier.cv_f1,
        )

    flagged: list[tuple[Tracklet, float, str]] = []
    rejected_scored: list[NearMiss] = []
    max_vlm = target.longform.max_vlm_calls if target.longform.enabled else None
    vlm_used = 0

    if tier == 2 and active_classifier is not None and p1_observable:
        # Fast Tier 2 linear-probe Pass 1 triage
        _check_cancel("Pass 1 Tier 2 scoring")
        if active_embedder is None:
            active_embedder = create_embedder(target.tier2.embedder, target.tier2.dinov2_model)
        feats = np.stack(
            [
                extract_tracklet_feature(
                    t,
                    active_embedder,
                    use_hand_landmarks=target.tier2.use_hand_landmarks,
                    temporal_mode=target.temporal_mode,
                )
                for t in p1_observable
            ],
            axis=0,
        )
        probs = active_classifier.predict_proba(feats)
        for t, p in zip(p1_observable, probs):
            pf = float(p)
            crop_p, _ = _sharpest_crop(t)
            if pf >= tp.tier2_recall_threshold:
                flagged.append((t, pf, f"tier2_p={pf:.3f}"))
            elif crop_p:
                rejected_scored.append(
                    NearMiss(
                        tracklet_id=t.tracklet_id,
                        video_path=t.video_path,
                        start_ts=t.start_ts,
                        end_ts=t.end_ts,
                        score=round(pf, 4),
                        crop_path=crop_p,
                        reason=f"below_tier2_recall_thresh ({pf:.3f} < {tp.tier2_recall_threshold:.2f})",
                    )
                )
        rejected_scored.sort(key=lambda nm: nm.score, reverse=True)

    elif tier == 1 and pos_ex and p1_observable:
        # Fast Tier 1 exemplar-similarity Pass 1 triage
        _check_cancel("Pass 1 Tier 1 similarity")
        if active_embedder is None:
            active_embedder = create_embedder(target.tier2.embedder, target.tier2.dinov2_model)
        ex_embs = active_embedder.embed_images(pos_ex)
        scored = [(t, max_exemplar_similarity(t, ex_embs, active_embedder)) for t in p1_observable]
        scored.sort(key=lambda item: item[1], reverse=True)
        top_k = max(1, int(round(len(scored) * tp.tier1_top_fraction)))
        for rank, (t, sim) in enumerate(scored):
            crop_p, _ = _sharpest_crop(t)
            if sim >= tp.tier1_min_similarity or rank < top_k:
                flagged.append((t, sim, f"exemplar_sim={sim:.3f}"))
            elif crop_p:
                rejected_scored.append(
                    NearMiss(
                        tracklet_id=t.tracklet_id,
                        video_path=t.video_path,
                        start_ts=t.start_ts,
                        end_ts=t.end_ts,
                        score=round(sim, 4),
                        crop_path=crop_p,
                        reason=f"below_tier1_recall_band (sim={sim:.3f})",
                    )
                )

    elif p1_observable:
        # Tier 0 (or Tier 2 without saved classifier): Contact-sheet grid VLM Pass 1 triage
        p1_triage_pool = p1_observable
        p1_clusters: dict[str, list[str]] | None = None
        t_by_id = {t.tracklet_id: t for t in p1_observable}

        if target.longform.enabled and len(p1_observable) > 1:
            _check_cancel("Pass 1 dedup")
            if active_embedder is None:
                active_embedder = create_embedder(target.tier2.embedder, target.tier2.dinov2_model)
            feats = np.stack(
                [
                    extract_tracklet_feature(
                        t,
                        active_embedder,
                        use_hand_landmarks=target.tier2.use_hand_landmarks,
                        temporal_mode=target.temporal_mode,
                    )
                    for t in p1_observable
                ],
                axis=0,
            )
            p1_triage_pool, p1_clusters = deduplicate_tracklets(
                p1_observable,
                feats,
                similarity_threshold=target.longform.dedup_similarity_threshold,
            )
            logger.info(
                "Pass 1 long-form dedup reduced %d micro-window(s) -> %d representative(s).",
                len(p1_observable),
                len(p1_triage_pool),
            )

        grid_size = max(1, int(tp.grid_size))
        crop_items: list[tuple[Tracklet, str, float]] = []
        for t in p1_triage_pool:
            crop_p, best_ts = _sharpest_crop(t)
            if crop_p:
                crop_items.append((t, crop_p, best_ts))

        batches = [crop_items[i : i + grid_size] for i in range(0, len(crop_items), grid_size)]
        if max_vlm is not None and len(batches) > max_vlm:
            logger.info(
                "Long-form max_vlm_calls=%d capping Pass 1 triage grids %d -> %d.",
                max_vlm,
                len(batches),
                max_vlm,
            )
            batches = batches[: max(0, max_vlm)]
        total_batches = max(1, len(batches))

        def _expand_flagged(rep_t: Tracklet, reason: str) -> None:
            if p1_clusters and rep_t.tracklet_id in p1_clusters:
                for mid in p1_clusters[rep_t.tracklet_id]:
                    mt = t_by_id.get(mid)
                    if mt is not None:
                        tag = reason if mid == rep_t.tracklet_id else f"[dedup:{rep_t.tracklet_id}] {reason}"
                        flagged.append((mt, 0.75, tag))
            else:
                flagged.append((rep_t, 0.75, reason))

        def _run_grid(batch: list[tuple[Tracklet, str, float]]):
            indexed = [(idx + 1, cp, ts) for idx, (_, cp, ts) in enumerate(batch)]
            nums, reasons = active_verifier.triage_grid(target, indexed)
            return batch, nums, reasons

        workers = max(1, target.verifier.max_concurrency)
        done_batches = 0
        if workers == 1 or len(batches) <= 1:
            for batch in batches:
                _check_cancel("Pass 1 grid triage")
                b_items, nums, reasons = _run_grid(batch)
                vlm_used += 1
                for idx, (t, cp, _) in enumerate(b_items, start=1):
                    if idx in nums:
                        _expand_flagged(t, reasons.get(idx, "flagged_in_pass1_grid"))
                    else:
                        rejected_scored.append(
                            NearMiss(
                                tracklet_id=t.tracklet_id,
                                video_path=t.video_path,
                                start_ts=t.start_ts,
                                end_ts=t.end_ts,
                                score=0.0,
                                crop_path=cp,
                                reason="unflagged_in_pass1_grid",
                            )
                        )
                done_batches += 1
                _emit(
                    0.26 + 0.20 * (done_batches / total_batches),
                    f"Pass 1/2: Triaged contact sheet {done_batches}/{total_batches} ({len(flagged)} possible)...",
                )
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = [pool.submit(_run_grid, b) for b in batches]
                for fut in as_completed(futures):
                    _check_cancel("Pass 1 grid triage")
                    b_items, nums, reasons = fut.result()
                    vlm_used += 1
                    for idx, (t, cp, _) in enumerate(b_items, start=1):
                        if idx in nums:
                            _expand_flagged(t, reasons.get(idx, "flagged_in_pass1_grid"))
                        else:
                            rejected_scored.append(
                                NearMiss(
                                    tracklet_id=t.tracklet_id,
                                    video_path=t.video_path,
                                    start_ts=t.start_ts,
                                    end_ts=t.end_ts,
                                    score=0.0,
                                    crop_path=cp,
                                    reason="unflagged_in_pass1_grid",
                                )
                            )
                    done_batches += 1
                    _emit(
                        0.26 + 0.20 * (done_batches / total_batches),
                        f"Pass 1/2: Triaged contact sheet {done_batches}/{total_batches} ({len(flagged)} possible)...",
                    )

    near_misses = rejected_scored[: max(0, int(tp.max_near_misses))]
    candidates = _merge_candidate_windows(
        flagged=flagged,
        pad_seconds=float(tp.candidate_pad_seconds),
        merge_gap_seconds=float(tp.candidate_merge_gap_seconds),
    )
    _emit(
        0.48,
        f"Pass 1/2 complete: {len(candidates)} candidate window(s) from {len(p1_observable)} micro-window(s).",
    )
    logger.info(
        "Pass 1 complete: %d candidate window(s) from %d observable micro-window(s) (%d near-miss(es) logged).",
        len(candidates),
        len(p1_observable),
        len(near_misses),
    )

    if not candidates:
        manifest = RunManifest(
            run_id=run_id,
            target_name=target.name,
            target_description=target.description,
            anchor=target.anchor,
            tier_used=tier,
            videos=[str(v) for v in video_paths],
            total_tracklets=len(p1_tracklets),
            observable_tracklets=len(p1_observable),
            verified_positive_tracklets=0,
            two_pass_used=True,
            pass1_windows_count=0,
            pass1_candidates=[],
            near_misses=near_misses,
            clips=[],
            results=[],
        )
        manifest_path = run_dir / "manifest.json"
        manifest_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
        (run_dir / "target_spec.json").write_text(target.model_dump_json(indent=2), encoding="utf-8")
        _emit(1.0, "Done! Pass 1 found no candidate windows.")
        return manifest

    # ---------- PASS 2: Dense High-Precision Scrub Inside Candidate Windows ----------
    windows_by_video: dict[str, list[tuple[float, float]]] = {}
    for w in candidates:
        windows_by_video.setdefault(w.video_path, []).append((w.start_ts, w.end_ts))

    p2_spec = target.model_copy(
        update={
            "sample_fps": float(tp.pass2_fps),
            "max_keyframes": max(4, target.max_keyframes),
        }
    )
    p2_tracklets: list[Tracklet] = []
    v_items = list(windows_by_video.items())
    for idx, (vpath, wins) in enumerate(v_items):
        _check_cancel("Pass 2 extraction")
        _emit(
            0.50 + 0.16 * (idx / max(1, len(v_items))),
            f"Pass 2/2: Dense burst inside {len(wins)} window(s) of {Path(vpath).name} @ {tp.pass2_fps:.1f} FPS...",
        )
        p2_tracklets.extend(
            extract_video_tracklets(
                video_path=vpath,
                target=p2_spec,
                cache_dir=cache_dir,
                force=force_extract,
                cancel_event=cancel_event,
                time_windows=wins,
            )
        )

    results_by_id: dict[str, VerificationResult] = {}
    p2_observable: list[Tracklet] = []
    for t in p2_tracklets:
        if not t.observable:
            results_by_id[t.tracklet_id] = VerificationResult(
                tracklet_id=t.tracklet_id,
                present=False,
                confidence=0.0,
                visibility="unobservable",
                rationale=t.unobservable_reason or "unobservable",
                tier_used=tier,
                source="unobservable",
            )
        else:
            p2_observable.append(t)

    _check_cancel("Pass 2 rubric planning")
    rubric = None
    if target.verifier.use_planner and p2_observable:
        _emit(0.67, "Pass 2/2: Planning visual rubric...")
        rubric = active_verifier.plan_rubric(target)

    # Strict multi-frame verification on every Pass 2 burst tracklet (respecting max_vlm_calls)
    p2_verify_pool = p2_observable
    if max_vlm is not None:
        remaining_vlm = max(0, max_vlm - vlm_used)
        if len(p2_observable) > remaining_vlm:
            logger.info(
                "Long-form max_vlm_calls=%d reached in Pass 2: capping %d -> %d tracklet(s).",
                max_vlm,
                len(p2_observable),
                remaining_vlm,
            )
            p2_verify_pool = p2_observable[:remaining_vlm]
            for skipped in p2_observable[remaining_vlm:]:
                results_by_id[skipped.tracklet_id] = VerificationResult(
                    tracklet_id=skipped.tracklet_id,
                    present=False,
                    confidence=0.0,
                    visibility="clear",
                    rationale=f"skipped_max_vlm_calls ({max_vlm})",
                    tier_used=tier,
                    source="tier2_auto_reject",
                )
        vlm_used += len(p2_verify_pool)

    _emit(0.69, f"Pass 2/2: Strictly verifying {len(p2_verify_pool)} burst tracklet(s)...")
    workers = max(1, target.verifier.max_concurrency)
    total_p2 = max(1, len(p2_verify_pool))
    if workers == 1 or len(p2_verify_pool) <= 1:
        for done_i, t in enumerate(p2_verify_pool, start=1):
            _check_cancel("Pass 2 verification")
            results_by_id[t.tracklet_id] = active_verifier.verify_tracklet(
                target=target,
                tracklet=t,
                rubric=rubric,
                positive_exemplars=pos_ex,
                negative_exemplars=neg_ex,
            )
            _emit(
                0.69 + 0.16 * (done_i / total_p2),
                f"Pass 2/2: Verified tracklet {done_i}/{total_p2}...",
            )
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(
                    active_verifier.verify_tracklet,
                    target,
                    t,
                    rubric,
                    pos_ex,
                    neg_ex,
                ): t.tracklet_id
                for t in p2_verify_pool
            }
            done_i = 0
            for fut in as_completed(futures):
                _check_cancel("Pass 2 verification")
                tid = futures[fut]
                results_by_id[tid] = fut.result()
                done_i += 1
                _emit(
                    0.69 + 0.16 * (done_i / total_p2),
                    f"Pass 2/2: Verified tracklet {done_i}/{total_p2}...",
                )

    # Stage 3: Boundary Refinement & Clip Export
    _check_cancel("boundary refinement")
    _emit(0.86, "Pass 2/2: Refining & merging confirmed clip boundaries...")
    merged_intervals = refine_and_merge_intervals(
        tracklets=p2_tracklets,
        results_by_id=results_by_id,
        target=target,
        classifier=active_classifier,
        embedder=active_embedder,
    )

    def _export_cb(done: int, total: int, msg: str) -> None:
        _emit(0.88 + 0.10 * (done / max(1, total)), f"Pass 2/2: {msg}")

    clips = (
        []
        if skip_export
        else export_clips(
            intervals=merged_intervals,
            target_name=target.name,
            clips_dir=run_dir / "clips",
            fast_copy=fast_copy,
            tracklets_by_id={t.tracklet_id: t for t in p2_tracklets},
            side_by_side=target.side_by_side_crop,
            progress_cb=_export_cb,
            cancel_event=cancel_event,
        )
    )
    _emit(1.0, f"Done! Two-Pass exported {len(clips)} clip(s) from {len(candidates)} candidate window(s).")

    ordered_results = [results_by_id[t.tracklet_id] for t in p2_tracklets if t.tracklet_id in results_by_id]
    manifest = RunManifest(
        run_id=run_id,
        target_name=target.name,
        target_description=target.description,
        anchor=target.anchor,
        tier_used=tier,
        videos=[str(v) for v in video_paths],
        total_tracklets=len(p2_tracklets),
        observable_tracklets=len(p2_observable),
        verified_positive_tracklets=sum(1 for r in ordered_results if r.present),
        two_pass_used=True,
        pass1_windows_count=len(candidates),
        pass1_candidates=candidates,
        near_misses=near_misses,
        clips=clips,
        results=ordered_results,
    )

    manifest_path = run_dir / "manifest.json"
    manifest_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    (run_dir / "target_spec.json").write_text(target.model_dump_json(indent=2), encoding="utf-8")
    logger.info(
        "Two-Pass complete: %d clip(s) exported from %d candidate window(s). Manifest: %s",
        len(clips),
        len(candidates),
        manifest_path,
    )
    return manifest
