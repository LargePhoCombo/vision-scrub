from __future__ import annotations

from abc import ABC, abstractmethod
import io
import json
import re
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
from PIL import Image, ImageDraw

from vision_scrub.schemas import TargetSpec, Tracklet, VerificationResult, VisualRubric

_JSON_BLOCK_RE = re.compile(r"\{.*\}", re.DOTALL)


def extract_json_dict(raw_text: str) -> dict:
    """Parse JSON from a model reply, tolerating markdown fences or surrounding prose."""
    text = raw_text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        data = json.loads(text)
        if isinstance(data, dict):
            return data
    except json.JSONDecodeError:
        pass
    match = _JSON_BLOCK_RE.search(text)
    if match:
        try:
            data = json.loads(match.group(0))
            if isinstance(data, dict):
                return data
        except json.JSONDecodeError:
            pass
    return {}


def make_contact_sheet(
    image_paths: list[str | Path],
    timestamps: list[float] | None = None,
    tile_size: int = 256,
) -> Image.Image:
    """Stitch sequential crops into a labeled horizontal filmstrip for dynamic traits."""
    tiles: list[Image.Image] = []
    for idx, p in enumerate(image_paths):
        img = Image.open(p).convert("RGB")
        img.thumbnail((tile_size, tile_size))
        canvas = Image.new("RGB", (tile_size, tile_size + 24), (20, 20, 20))
        ox = (tile_size - img.width) // 2
        oy = (tile_size - img.height) // 2
        canvas.paste(img, (ox, oy))
        draw = ImageDraw.Draw(canvas)
        label = f"{timestamps[idx]:.2f}s" if (timestamps and idx < len(timestamps)) else f"#{idx+1}"
        draw.text((8, tile_size + 5), label, fill=(240, 240, 240))
        tiles.append(canvas)

    if not tiles:
        return Image.new("RGB", (tile_size, tile_size), (0, 0, 0))

    cols = min(len(tiles), 4)
    rows = (len(tiles) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * tile_size, rows * (tile_size + 24)), (15, 15, 15))
    for i, tile in enumerate(tiles):
        r, c = divmod(i, cols)
        sheet.paste(tile, (c * tile_size, r * (tile_size + 24)))
    return sheet


def make_numbered_triage_grid(
    items: list[tuple[int, str, float]],
    tile_size: int = 240,
) -> Image.Image:
    """Stitch candidate crops into a numbered, timestamped contact-sheet grid for Pass 1 triage."""
    if not items:
        return Image.new("RGB", (tile_size, tile_size), (0, 0, 0))

    label_h = 28
    tiles: list[Image.Image] = []
    for tile_num, path, ts in items:
        img = Image.open(path).convert("RGB")
        img.thumbnail((tile_size, tile_size))
        canvas = Image.new("RGB", (tile_size, tile_size + label_h), (24, 24, 24))
        ox = (tile_size - img.width) // 2
        oy = (tile_size - img.height) // 2
        canvas.paste(img, (ox, oy))
        draw = ImageDraw.Draw(canvas)
        draw.rectangle([0, tile_size, tile_size, tile_size + label_h], fill=(10, 10, 10))
        draw.text((8, tile_size + 7), f"#{tile_num}   {ts:.2f}s", fill=(255, 220, 80))
        tiles.append(canvas)

    n = len(tiles)
    cols = 2 if n <= 4 else (3 if n <= 9 else 4)
    rows = (n + cols - 1) // cols
    pad = 4
    sheet_w = cols * tile_size + (cols - 1) * pad
    sheet_h = rows * (tile_size + label_h) + (rows - 1) * pad
    sheet = Image.new("RGB", (sheet_w, sheet_h), (55, 55, 55))
    for i, tile in enumerate(tiles):
        r, c = divmod(i, cols)
        sheet.paste(tile, (c * (tile_size + pad), r * (tile_size + label_h + pad)))
    return sheet


def build_pass1_triage_prompt(target: TargetSpec, num_tiles: int) -> str:
    return (
        "You are performing a FAST HIGH-RECALL PASS 1 TRIAGE on a video contact sheet.\n"
        f"Target characteristic: {target.description}\n"
        f"Anchor region: {target.anchor}\n"
        f"The image shows {num_tiles} numbered tiles (#1 through #{num_tiles}), each labeled with its number and timestamp.\n\n"
        "Instructions:\n"
        "- Flag EVERY tile that MIGHT possibly show the target characteristic.\n"
        "- Err strongly on the side of HIGH RECALL: include maybes, brief glances, small details, or slightly blurry tiles.\n"
        "- Only omit a tile if the target characteristic is clearly NOT present.\n"
        "- Respond ONLY with valid JSON:\n"
        '{"flagged_tiles": [1, 3], "reasons": {"1": "short reason", "3": "short reason"}}'
    )


def image_to_jpeg_bytes(img: Image.Image, quality: int = 90) -> bytes:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def build_planner_prompt(target: TargetSpec) -> str:
    return (
        "You are a computer-vision verification planner. "
        "Break the target visual characteristic below into concrete, observable visual cues "
        "and common false-positive lookalikes.\n\n"
        f"Target name: {target.name}\n"
        f"Anchor region: {target.anchor}\n"
        f"Temporal mode: {target.temporal_mode}\n"
        f"Description: {target.description}\n\n"
        "Respond ONLY with valid JSON matching this schema:\n"
        "{\n"
        '  "summary": "short 1-sentence visual check",\n'
        '  "positive_cues": ["cue 1", "cue 2"],\n'
        '  "negative_lookalikes": ["lookalike 1", "lookalike 2"],\n'
        '  "lighting_or_occlusion_notes": "how to check lighting/shadows/blur"\n'
        "}"
    )


def build_verifier_prompt(
    target: TargetSpec,
    rubric: VisualRubric | None,
    n_pos_exemplars: int,
    n_neg_exemplars: int,
    has_context: bool,
    is_filmstrip: bool,
) -> str:
    lines = [
        "You are a precise visual verification inspector.",
        f"Target characteristic: {target.description}",
        f"Anchor region cropped: {target.anchor} (mode: {target.temporal_mode})",
    ]
    if rubric:
        lines.append(f"Visual check summary: {rubric.summary}")
        if rubric.positive_cues:
            lines.append("Positive cues: " + "; ".join(rubric.positive_cues))
        if rubric.negative_lookalikes:
            lines.append("Watch out for lookalikes: " + "; ".join(rubric.negative_lookalikes))
        if rubric.lighting_or_occlusion_notes:
            lines.append(f"Lighting/occlusion check: {rubric.lighting_or_occlusion_notes}")

    lines.append("\nImages provided in order:")
    if n_pos_exemplars > 0:
        lines.append(f"- First {n_pos_exemplars} image(s): POSITIVE reference exemplar(s) of the target.")
    if n_neg_exemplars > 0:
        lines.append(f"- Next {n_neg_exemplars} image(s): NEGATIVE reference exemplar(s) (NOT the target).")
    if is_filmstrip:
        lines.append("- Candidate: a chronological filmstrip of cropped frames from the same tracklet.")
    else:
        lines.append("- Candidate: high-resolution keyframe crop(s) from the same tracklet.")
    if has_context:
        lines.append("- Final image: wider context frame showing ambient lighting and surrounding scene.")

    lines.append(
        "\nRules:\n"
        "- Use the context frame to avoid lighting/shadow illusions.\n"
        "- Require visual evidence across the candidate crop(s); do not guess if blurry or occluded.\n"
        '- Set visibility to "clear", "blurry", or "occluded".\n'
        "- Respond ONLY with valid JSON:\n"
        '{"present": true/false, "confidence": 0.0-1.0, "visibility": "clear|blurry|occluded", "rationale": "short concrete reason"}'
    )
    return "\n".join(lines)


class BaseVerifier(ABC):
    """Swappable multimodal verifier interface (Gemini API, local vLLM, or Mock)."""

    def plan_rubric(self, target: TargetSpec) -> VisualRubric:
        return VisualRubric(
            summary=target.description,
            positive_cues=[target.description],
            negative_lookalikes=["shadows", "motion blur", "compression artifacts"],
            lighting_or_occlusion_notes="Compare tight crop against wider context frame for lighting consistency.",
        )

    @abstractmethod
    def verify_tracklet(
        self,
        target: TargetSpec,
        tracklet: Tracklet,
        rubric: VisualRubric | None = None,
        positive_exemplars: list[str] | None = None,
        negative_exemplars: list[str] | None = None,
    ) -> VerificationResult:
        """Verify whether the target characteristic is clearly present in the tracklet."""

    @abstractmethod
    def health_check(self) -> tuple[bool, str]:
        """Verify connectivity, multimodal image support, and JSON output."""

    def triage_grid(
        self,
        target: TargetSpec,
        items: list[tuple[int, str, float]],
    ) -> tuple[set[int], dict[int, str]]:
        """Pass 1 high-recall triage on a numbered contact sheet."""
        return {num for num, _, _ in items}, {}

    def _parse_triage_grid(
        self, raw_text: str, valid_nums: set[int]
    ) -> tuple[set[int], dict[int, str]]:
        data = extract_json_dict(raw_text)
        flagged: set[int] = set()
        raw_flagged = data.get("flagged_tiles", [])
        if isinstance(raw_flagged, list):
            for item in raw_flagged:
                try:
                    num = int(str(item).lstrip("#").strip())
                    if num in valid_nums:
                        flagged.add(num)
                except (TypeError, ValueError):
                    continue
        reasons: dict[int, str] = {}
        raw_reasons = data.get("reasons", {})
        if isinstance(raw_reasons, dict):
            for k, v in raw_reasons.items():
                try:
                    num = int(str(k).lstrip("#").strip())
                    if num in valid_nums:
                        reasons[num] = str(v).strip()
                except (TypeError, ValueError):
                    continue
        return flagged, reasons

    def _parse_verification(
        self, tracklet_id: str, raw_text: str, tier_used: int
    ) -> VerificationResult:
        data = extract_json_dict(raw_text)
        present = bool(data.get("present", False))
        try:
            confidence = max(0.0, min(1.0, float(data.get("confidence", 0.0))))
        except (TypeError, ValueError):
            confidence = 0.0
        vis = str(data.get("visibility", "clear")).lower()
        if vis not in {"clear", "blurry", "occluded", "unobservable"}:
            vis = "clear"
        rationale = str(data.get("rationale", "")).strip() or raw_text[:200]
        return VerificationResult(
            tracklet_id=tracklet_id,
            present=present,
            confidence=confidence,
            visibility=vis,  # type: ignore[arg-type]
            rationale=rationale,
            tier_used=tier_used,
            source="vlm",
        )


class MockVerifier(BaseVerifier):
    """Deterministic local verifier for smoke tests without API keys or GPU."""

    def __init__(self, predicate: Callable[[Tracklet], tuple[bool, float, str]] | None = None) -> None:
        self.predicate = predicate
        self.calls: int = 0

    def verify_tracklet(
        self,
        target: TargetSpec,
        tracklet: Tracklet,
        rubric: VisualRubric | None = None,
        positive_exemplars: list[str] | None = None,
        negative_exemplars: list[str] | None = None,
    ) -> VerificationResult:
        self.calls += 1
        if self.predicate is not None:
            present, conf, rationale = self.predicate(tracklet)
        else:
            # Default heuristic: check strong red dominance in crop keyframes (for red-marker smoke tests)
            scores: list[float] = []
            for kf in tracklet.keyframes:
                img = cv2.imread(kf.crop_path)
                if img is None or img.size == 0:
                    continue
                b, g, r = cv2.split(img.astype(np.float32))
                red_mask = (r > 140) & (r - g > 60) & (r - b > 60)
                scores.append(float(np.mean(red_mask)))
            mean_score = float(np.mean(scores)) if scores else 0.0
            present = mean_score >= 0.10
            conf = min(0.99, max(0.05, mean_score * 2.5 if present else 1.0 - mean_score))
            rationale = f"mock_red_ratio={mean_score:.3f}"

        return VerificationResult(
            tracklet_id=tracklet.tracklet_id,
            present=present,
            confidence=round(conf, 4),
            visibility="clear",
            rationale=rationale,
            tier_used=target.resolved_tier(),
            source="vlm",
        )

    def triage_grid(
        self,
        target: TargetSpec,
        items: list[tuple[int, str, float]],
    ) -> tuple[set[int], dict[int, str]]:
        """Lenient Pass 1 mock triage using red-dominance ratio (>= 0.06)."""
        self.calls += 1
        flagged: set[int] = set()
        reasons: dict[int, str] = {}
        for num, path, _ in items:
            img = cv2.imread(path)
            if img is None or img.size == 0:
                continue
            b, g, r = cv2.split(img.astype(np.float32))
            red_mask = (r > 140) & (r - g > 60) & (r - b > 60)
            ratio = float(np.mean(red_mask))
            if ratio >= 0.06:
                flagged.add(num)
                reasons[num] = f"mock_triage_red_ratio={ratio:.3f}"
        return flagged, reasons

    def health_check(self) -> tuple[bool, str]:
        return True, "MockVerifier ready (no external model configured)."
