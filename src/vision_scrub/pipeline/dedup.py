from __future__ import annotations

import numpy as np

from vision_scrub.schemas import Tracklet, VerificationResult


def deduplicate_tracklets(
    tracklets: list[Tracklet],
    features: np.ndarray,
    similarity_threshold: float = 0.92,
) -> tuple[list[Tracklet], dict[str, list[str]]]:
    """Greedy cosine-similarity clustering to avoid verifying near-identical tracklets.

    Returns:
        representatives: Tracklets to send to the verifier.
        clusters: Mapping of representative tracklet_id -> list of all member tracklet_ids.
    """
    if len(tracklets) <= 1 or features.size == 0:
        return tracklets, {t.tracklet_id: [t.tracklet_id] for t in tracklets}

    norms = np.linalg.norm(features, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    normed = features / norms

    rep_indices: list[int] = []
    rep_vecs: list[np.ndarray] = []
    clusters: dict[str, list[str]] = {}

    for idx, t in enumerate(tracklets):
        vec = normed[idx]
        assigned_rep: str | None = None
        if rep_vecs:
            sims = np.dot(np.stack(rep_vecs, axis=0), vec)
            best_i = int(np.argmax(sims))
            if float(sims[best_i]) >= similarity_threshold:
                assigned_rep = tracklets[rep_indices[best_i]].tracklet_id

        if assigned_rep is None:
            rep_indices.append(idx)
            rep_vecs.append(vec)
            clusters[t.tracklet_id] = [t.tracklet_id]
        else:
            clusters[assigned_rep].append(t.tracklet_id)

    representatives = [tracklets[i] for i in rep_indices]
    return representatives, clusters


def fanout_cluster_results(
    rep_results: dict[str, VerificationResult],
    clusters: dict[str, list[str]],
) -> dict[str, VerificationResult]:
    """Propagate representative verification results to all members of each cluster."""
    expanded: dict[str, VerificationResult] = {}
    for rep_id, members in clusters.items():
        if rep_id not in rep_results:
            continue
        base = rep_results[rep_id]
        for member_id in members:
            if member_id == rep_id:
                expanded[member_id] = base
            else:
                expanded[member_id] = base.model_copy(
                    update={
                        "tracklet_id": member_id,
                        "rationale": f"[dedup:{rep_id}] {base.rationale}",
                    }
                )
    return expanded
