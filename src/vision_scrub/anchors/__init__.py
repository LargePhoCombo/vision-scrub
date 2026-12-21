from __future__ import annotations

from vision_scrub.anchors.base import (
    BaseAnchorDetector,
    ColorBlobAnchorDetector,
    FullFrameAnchorDetector,
)
from vision_scrub.anchors.mediapipe_anchor import MediaPipeAnchorDetector


def create_anchor_detector(anchor: str, device: str = "auto") -> BaseAnchorDetector:
    """Factory creating an anchor detector from a TargetSpec anchor string."""
    normalized = anchor.strip()
    if normalized in {"face", "face_nose", "hands", "hands_fingertips"}:
        return MediaPipeAnchorDetector(anchor=normalized)
    if normalized.startswith("open_vocab:"):
        prompt = normalized.split(":", 1)[1].strip()
        if not prompt:
            raise ValueError("open_vocab anchor requires a prompt, e.g. 'open_vocab:coffee mug'")
        from vision_scrub.anchors.grounding_dino import GroundingDINOAnchorDetector

        return GroundingDINOAnchorDetector(prompt=prompt, device=device)
    if normalized == "full_frame":
        return FullFrameAnchorDetector()
    if normalized == "color_blob":
        return ColorBlobAnchorDetector()
    raise ValueError(
        f"Unknown anchor {anchor!r}. Expected face, face_nose, hands, hands_fingertips, "
        "full_frame, color_blob, or 'open_vocab:<prompt>'."
    )


__all__ = [
    "BaseAnchorDetector",
    "ColorBlobAnchorDetector",
    "FullFrameAnchorDetector",
    "MediaPipeAnchorDetector",
    "create_anchor_detector",
]
