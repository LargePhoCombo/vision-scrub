from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
import json
import logging
from pathlib import Path
import threading
from typing import Callable

import numpy as np

from vision_scrub.pipeline.embeddings import (
    BaseEmbedder,
    create_embedder,
    extract_tracklet_feature,
    max_exemplar_similarity,
)
from vision_scrub.pipeline.exporter import export_clips
from vision_scrub.pipeline.extractor import extract_video_tracklets
from vision_scrub.pipeline.refiner import refine_and_merge_intervals
from vision_scrub.pipeline.tier2_trainer import Tier2Classifier
from vision_scrub.schemas import JobCancelledError, RunManifest, TargetSpec, Tracklet, VerificationResult
from vision_scrub.verifiers import BaseVerifier, create_verifier

logger = logging.getLogger(__name__)


def _verify_batch(
    tracklets: list[Tracklet],
    target: TargetSpec,
    verifier: BaseVerifier,
    rubric,
    pos_exemplars: list[str],
    neg_exemplars: list[str],
    on_item_done: Callable[[int, int], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> dict[str, VerificationResult]:
    results: dict[str, VerificationResult] = {}
    total = len(tracklets)
    if not tracklets:
        return results

    workers = max(1, target.verifier.max_concurrency)
    if workers == 1 or len(tracklets) == 1:
        for done_idx, t in enumerate(tracklets, start=1):
            if cancel_event is not None and cancel_event.is_set():
                raise JobCancelledError("Job cancelled during VLM verification.")
            results[t.tracklet_id] = verifier.verify_tracklet(
                target=target,
                tracklet=t,
                rubric=rubric,
                positive_exemplars=pos_exemplars,
                negative_exemplars=neg_exemplars,
            )
            if on_item_done is not None:
                on_item_done(done_idx, total)
        return results

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(
                verifier.verify_tracklet,
                target,
                t,
                rubric,
                pos_exemplars,
                neg_exemplars,
            ): t.tracklet_id
            for t in tracklets
        }
        done_count = 0
        for fut in as_completed(futures):
            if cancel_event is not None and cancel_event.is_set():
                for pending in futures:
                    pending.cancel()
                raise JobCancelledError("Job cancelled during VLM verification.")
            tid = futures[fut]
            results[tid] = fut.result()
            done_count += 1
            if on_item_done is not None:
                on_item_done(done_count, total)
    return results


def _build_feature_matrix(
    tracklets: list[Tracklet],
    embedder: BaseEmbedder,
    target: TargetSpec,
) -> np.ndarray:
    rows = [
        extract_tracklet_feature(
            t,
            embedder,
            use_hand_landmarks=target.tier2.use_hand_landmarks,
            temporal_mode=target.temporal_mode,
        )
        for t in tracklets
    ]
    return np.stack(rows, axis=0) if rows else np.zeros((0, 0), dtype=np.float32)


def run_pipeline(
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
    """End-to-end Tier 0/1/2 scrubbing pipeline: extract -> verify -> refine -> cut clips."""
    def _check_cancel(stage: str = "pipeline") -> None:
        if cancel_event is not None and cancel_event.is_set():
            raise JobCancelledError(f"Job cancelled during {stage}.")

    def _emit(frac: float, msg: str) -> None:
        if progress_cb is not None:
            progress_cb(max(0.0, min(1.0, float(frac))), msg)

    def _make_verify_cb(start_f: float, end_f: float, label: str = "Verifying"):
        def _cb(done: int, total: int) -> None:
            frac = start_f + (end_f - start_f) * (done / max(1, total))
            _emit(frac, f"Stage 2/3: {label} tracklet {done}/{total} with VLM...")
        return _cb

    _check_cancel("startup")
    video_paths = [Path(v).resolve() for v in videos]
    tier = target.resolved_tier()
    run_id = f"{target.name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    run_dir = Path(output_dir) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    # Stage 1: Extract or load cached tracklets
    all_tracklets: list[Tracklet] = []
    n_videos = max(1, len(video_paths))
    for v_idx, vp in enumerate(video_paths):
        _check_cancel("tracklet extraction")
        _emit(
            0.02 + 0.26 * (v_idx / n_videos),
            f"Stage 1/3: Extracting tracklets (video {v_idx + 1}/{len(video_paths)}: {vp.name})...",
        )
        all_tracklets.extend(
            extract_video_tracklets(
                video_path=vp,
                target=target,
                cache_dir=cache_dir,
                force=force_extract,
                cancel_event=cancel_event,
            )
        )
    _emit(0.30, f"Stage 1/3: Loaded {len(all_tracklets)} tracklet(s).")

    results_by_id: dict[str, VerificationResult] = {}
    observable: list[Tracklet] = []
    for t in all_tracklets:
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
            observable.append(t)

    active_verifier = verifier if verifier is not None else create_verifier(target.verifier)
    _check_cancel("rubric planning")
    rubric = None
    if target.verifier.use_planner and observable:
        _emit(0.32, "Stage 2/3: Planning visual rubric...")
        rubric = active_verifier.plan_rubric(target)
    pos_ex = [p for p in target.exemplars.positive if Path(p).exists()]
    neg_ex = [p for p in target.exemplars.negative if Path(p).exists()]

    active_embedder = embedder
    active_classifier = classifier

    # Stage 2: Tier Routing
    _check_cancel("verification")
    if tier == 0:
        _emit(0.38, f"Stage 2/3: Verifying {len(observable)} tracklet(s) with VLM...")
        results_by_id.update(
            _verify_batch(
                observable,
                target,
                active_verifier,
                rubric,
                pos_ex,
                neg_ex,
                on_item_done=_make_verify_cb(0.38, 0.75),
                cancel_event=cancel_event,
            )
        )

    elif tier == 1:
        sims: dict[str, float] = {}
        if pos_ex and observable:
            _emit(0.35, "Stage 2/3: Computing exemplar similarity embeddings...")
            if active_embedder is None:
                active_embedder = create_embedder(
                    target.tier2.embedder, target.tier2.dinov2_model
                )
            ex_embs = active_embedder.embed_images(pos_ex)
            for t in observable:
                sims[t.tracklet_id] = max_exemplar_similarity(t, ex_embs, active_embedder)
            observable_sorted = sorted(
                observable, key=lambda t: sims.get(t.tracklet_id, 0.0), reverse=True
            )
        else:
            observable_sorted = observable

        _emit(0.38, f"Stage 2/3: Verifying {len(observable_sorted)} tracklet(s) with VLM...")
        batch_res = _verify_batch(
            observable_sorted,
            target,
            active_verifier,
            rubric,
            pos_ex,
            neg_ex,
            on_item_done=_make_verify_cb(0.38, 0.75),
            cancel_event=cancel_event,
        )
        for tid, res in batch_res.items():
            res.exemplar_similarity = round(sims[tid], 4) if tid in sims else None
            results_by_id[tid] = res

    elif tier == 2:
        if observable:
            _emit(0.35, "Stage 2/3: Computing embeddings & Tier 2 scores...")
            if active_embedder is None:
                active_embedder = create_embedder(
                    target.tier2.embedder, target.tier2.dinov2_model
                )

            if (
                active_classifier is None
                and target.tier2.classifier_path
                and Path(target.tier2.classifier_path).exists()
            ):
                active_classifier = Tier2Classifier.load(target.tier2.classifier_path)
                logger.info(
                    "Loaded saved Tier2Classifier from %s (CV F1=%.3f)",
                    target.tier2.classifier_path,
                    active_classifier.cv_f1,
                )

            to_score = observable
            # Auto-distill if no pre-trained classifier exists
            if active_classifier is None:
                sample_n = max(
                    8, int(round(len(observable) * target.tier2.auto_distill_fraction))
                )
                sample_n = min(sample_n, len(observable))
                rng = np.random.default_rng(42)
                sample_indices = set(
                    rng.choice(len(observable), size=sample_n, replace=False).tolist()
                )
                sample_tracklets = [observable[i] for i in sorted(sample_indices)]
                remaining_tracklets = [
                    observable[i] for i in range(len(observable)) if i not in sample_indices
                ]

                _emit(0.38, f"Stage 2/3: Auto-distilling on {len(sample_tracklets)} sample tracklet(s)...")
                sample_res = _verify_batch(
                    sample_tracklets,
                    target,
                    active_verifier,
                    rubric,
                    pos_ex,
                    neg_ex,
                    on_item_done=_make_verify_cb(0.38, 0.55, label="Auto-distill"),
                    cancel_event=cancel_event,
                )
                results_by_id.update(sample_res)

                y_sample = np.array(
                    [1 if sample_res[t.tracklet_id].present else 0 for t in sample_tracklets],
                    dtype=np.int32,
                )
                n_pos = int(np.sum(y_sample == 1))
                n_neg = int(np.sum(y_sample == 0))
                if (
                    n_pos >= target.tier2.min_positive_labels
                    and n_neg >= target.tier2.min_negative_labels
                ):
                    X_sample = _build_feature_matrix(sample_tracklets, active_embedder, target)
                    active_classifier = Tier2Classifier(
                        embedder_name=active_embedder.name,
                        use_hand_landmarks=target.tier2.use_hand_landmarks,
                        temporal_mode=target.temporal_mode,
                    ).fit(X_sample, y_sample)
                    if target.tier2.classifier_path:
                        active_classifier.save(target.tier2.classifier_path)
                    to_score = remaining_tracklets
                else:
                    logger.info(
                        "Auto-distill sample lacked class balance (pos=%d, neg=%d); verifying remaining directly with VLM.",
                        n_pos,
                        n_neg,
                    )
                    results_by_id.update(
                        _verify_batch(
                            remaining_tracklets,
                            target,
                            active_verifier,
                            rubric,
                            pos_ex,
                            neg_ex,
                            on_item_done=_make_verify_cb(0.55, 0.75),
                            cancel_event=cancel_event,
                        )
                    )
                    to_score = []

            if active_classifier is not None and to_score:
                _check_cancel("Tier 2 scoring")
                _emit(0.52, f"Stage 2/3: Scoring {len(to_score)} tracklet(s) locally with Tier 2 classifier...")
                X_all = _build_feature_matrix(to_score, active_embedder, target)
                probs = active_classifier.predict_proba(X_all)
                borderline: list[Tracklet] = []
                prob_map: dict[str, float] = {}

                for t, p in zip(to_score, probs):
                    prob_f = float(p)
                    prob_map[t.tracklet_id] = prob_f
                    if prob_f < target.tier2.auto_reject_below:
                        results_by_id[t.tracklet_id] = VerificationResult(
                            tracklet_id=t.tracklet_id,
                            present=False,
                            confidence=round(1.0 - prob_f, 4),
                            visibility="clear",
                            rationale=f"tier2_auto_reject (p={prob_f:.3f})",
                            tier_used=2,
                            tier2_score=round(prob_f, 4),
                            source="tier2_auto_reject",
                        )
                    elif prob_f >= target.tier2.auto_accept_above:
                        results_by_id[t.tracklet_id] = VerificationResult(
                            tracklet_id=t.tracklet_id,
                            present=True,
                            confidence=round(prob_f, 4),
                            visibility="clear",
                            rationale=f"tier2_auto_accept (p={prob_f:.3f})",
                            tier_used=2,
                            tier2_score=round(prob_f, 4),
                            source="tier2_auto_accept",
                        )
                    else:
                        borderline.append(t)

                if borderline:
                    _emit(0.58, f"Stage 2/3: Verifying {len(borderline)} borderline tracklet(s) with VLM...")
                    b_res = _verify_batch(
                        borderline,
                        target,
                        active_verifier,
                        rubric,
                        pos_ex,
                        neg_ex,
                        on_item_done=_make_verify_cb(0.58, 0.75, label="Borderline"),
                        cancel_event=cancel_event,
                    )
                    for tid, res in b_res.items():
                        res.tier2_score = round(prob_map[tid], 4)
                        res.tier_used = 2
                        results_by_id[tid] = res

    # Stage 3: Boundary Refinement & Clip Export
    _check_cancel("boundary refinement")
    _emit(0.78, "Stage 3/3: Refining & merging clip boundaries...")
    merged_intervals = refine_and_merge_intervals(
        tracklets=all_tracklets,
        results_by_id=results_by_id,
        target=target,
        classifier=active_classifier,
        embedder=active_embedder,
    )

    def _export_cb(done: int, total: int, msg: str) -> None:
        frac = 0.80 + 0.18 * (done / max(1, total))
        _emit(frac, f"Stage 3/3: {msg}")

    clips = (
        []
        if skip_export
        else export_clips(
            intervals=merged_intervals,
            target_name=target.name,
            clips_dir=run_dir / "clips",
            fast_copy=fast_copy,
            tracklets_by_id={t.tracklet_id: t for t in all_tracklets},
            side_by_side=target.side_by_side_crop,
            progress_cb=_export_cb,
            cancel_event=cancel_event,
        )
    )
    _emit(1.0, f"Done! Exported {len(clips)} clip(s).")

    ordered_results = [results_by_id[t.tracklet_id] for t in all_tracklets if t.tracklet_id in results_by_id]
    manifest = RunManifest(
        run_id=run_id,
        target_name=target.name,
        target_description=target.description,
        anchor=target.anchor,
        tier_used=tier,
        videos=[str(v) for v in video_paths],
        total_tracklets=len(all_tracklets),
        observable_tracklets=len(observable),
        verified_positive_tracklets=sum(1 for r in ordered_results if r.present),
        clips=clips,
        results=ordered_results,
    )

    manifest_path = run_dir / "manifest.json"
    manifest_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    (run_dir / "target_spec.json").write_text(target.model_dump_json(indent=2), encoding="utf-8")
    logger.info("Run complete: %d clip(s) exported. Manifest: %s", len(clips), manifest_path)
    return manifest
