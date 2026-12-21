from __future__ import annotations

from pathlib import Path
from typing import Literal
import yaml
from pydantic import BaseModel, Field


AnchorType = Literal[
    "face",
    "face_nose",
    "hands",
    "hands_fingertips",
    "full_frame",
    "color_blob",
]  # Also supports arbitrary "open_vocab:<prompt>" strings via str


class JobCancelledError(Exception):
    """Raised when a running scrub or extraction job is cancelled by the user."""


class ExemplarConfig(BaseModel):
    positive: list[str] = Field(default_factory=list)
    negative: list[str] = Field(default_factory=list)


class Tier2Config(BaseModel):
    classifier_path: str | None = None
    embedder: Literal["auto", "dinov2", "color_hog"] = "auto"
    dinov2_model: str = "facebook/dinov2-small"
    use_hand_landmarks: bool = True
    auto_reject_below: float = 0.15
    auto_accept_above: float = 0.98
    auto_distill_fraction: float = 0.2
    min_positive_labels: int = 4
    min_negative_labels: int = 4


class VerifierConfig(BaseModel):
    provider: Literal["gemini", "openai_compat", "mock"] = "gemini"
    model: str = "gemini-3.5-flash-lite"
    base_url: str | None = None
    api_key_env: str | None = None
    min_confidence: float = 0.65
    max_concurrency: int = 4
    temperature: float = 0.0
    use_planner: bool = True


class TargetSpec(BaseModel):
    name: str
    description: str
    anchor: str = "face"
    temporal_mode: Literal["static", "dynamic"] = "static"
    tier: Literal[0, 1, 2, "auto"] = "auto"
    sample_fps: float = 2.0
    min_roi_px: int = 48
    max_keyframes: int = 4
    pad_seconds: float = 0.5
    merge_gap_seconds: float = 1.0
    side_by_side_crop: bool = True
    refine_boundaries: bool = True
    refine_step_seconds: float = 0.25
    exemplars: ExemplarConfig = Field(default_factory=ExemplarConfig)
    tier2: Tier2Config = Field(default_factory=Tier2Config)
    verifier: VerifierConfig = Field(default_factory=VerifierConfig)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "TargetSpec":
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        return cls.model_validate(data)

    def resolved_tier(self) -> int:
        if self.tier != "auto":
            return int(self.tier)
        if self.tier2.classifier_path and Path(self.tier2.classifier_path).exists():
            return 2
        if self.exemplars.positive:
            return 1
        return 0


class VisualRubric(BaseModel):
    summary: str
    positive_cues: list[str] = Field(default_factory=list)
    negative_lookalikes: list[str] = Field(default_factory=list)
    lighting_or_occlusion_notes: str = ""


class Detection(BaseModel):
    bbox: tuple[int, int, int, int]  # (x1, y1, x2, y2) in native frame pixels
    context_bbox: tuple[int, int, int, int] | None = None
    score: float = 1.0
    label: str = ""
    landmarks: list[float] | None = None  # Flattened wrist-normalized 3D landmarks (e.g. 63 floats for hand)


class TrackletFrame(BaseModel):
    frame_index: int
    timestamp: float
    bbox: tuple[int, int, int, int]
    context_bbox: tuple[int, int, int, int]
    sharpness: float
    crop_path: str
    context_path: str | None = None
    landmarks: list[float] | None = None


class Tracklet(BaseModel):
    tracklet_id: str
    video_path: str
    video_hash: str
    anchor: str
    shot_id: int
    track_id: int
    start_ts: float
    end_ts: float
    fps: float
    frame_count: int
    observable: bool = True
    unobservable_reason: str | None = None
    keyframes: list[TrackletFrame] = Field(default_factory=list)
    bbox_timeline: list[tuple[float, int, int, int, int]] = Field(default_factory=list)
    context_path: str | None = None


class VerificationResult(BaseModel):
    tracklet_id: str
    present: bool
    confidence: float = Field(ge=0.0, le=1.0)
    visibility: Literal["clear", "blurry", "occluded", "unobservable"] = "clear"
    rationale: str = ""
    tier_used: int = 0
    tier2_score: float | None = None
    exemplar_similarity: float | None = None
    source: Literal["vlm", "tier2_auto_reject", "tier2_auto_accept", "unobservable"] = "vlm"


class ClipSegment(BaseModel):
    clip_id: str
    source_video: str
    output_clip: str
    side_by_side_clip: str | None = None
    start_ts: float
    end_ts: float
    duration_s: float
    confidence: float
    visibility: str
    rationale: str
    tracklet_ids: list[str] = Field(default_factory=list)
    evidence_crops: list[str] = Field(default_factory=list)


class RunManifest(BaseModel):
    run_id: str
    target_name: str
    target_description: str
    anchor: str
    tier_used: int
    videos: list[str]
    total_tracklets: int
    observable_tracklets: int
    verified_positive_tracklets: int
    clips: list[ClipSegment] = Field(default_factory=list)
    results: list[VerificationResult] = Field(default_factory=list)
