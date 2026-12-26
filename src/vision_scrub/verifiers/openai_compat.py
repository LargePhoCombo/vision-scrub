from __future__ import annotations

import base64
import logging
import os
from pathlib import Path
import time

from PIL import Image

from vision_scrub.schemas import TargetSpec, Tracklet, VerifierConfig, VerificationResult, VisualRubric
from vision_scrub.verifiers.base import (
    BaseVerifier,
    build_pass1_triage_prompt,
    build_planner_prompt,
    build_verifier_prompt,
    extract_json_dict,
    image_to_jpeg_bytes,
    make_contact_sheet,
    make_numbered_triage_grid,
)

logger = logging.getLogger(__name__)


def _img_to_data_url(img: Image.Image) -> str:
    b64 = base64.b64encode(image_to_jpeg_bytes(img, quality=90)).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


class OpenAICompatibleVerifier(BaseVerifier):
    """Verifier connecting to local vLLM (Gemma 3 27B / Qwen2.5-VL-32B/72B), OpenAI, or OpenRouter."""

    def __init__(self, cfg: VerifierConfig) -> None:
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError("openai package is required for OpenAICompatibleVerifier.") from exc

        base_url = cfg.base_url or os.getenv("VLLM_BASE_URL", "http://localhost:8000/v1")
        api_key = os.getenv(cfg.api_key_env, "") if cfg.api_key_env else os.getenv("VLLM_API_KEY", "EMPTY")
        self.cfg = cfg
        self.base_url = base_url
        self.model = cfg.model or os.getenv("VLLM_MODEL", "google/gemma-3-27b-it")
        self._client = OpenAI(base_url=base_url, api_key=api_key or "EMPTY")

    def _chat_with_retry(self, content_parts: list[dict], max_retries: int = 3) -> str:
        last_exc: Exception | None = None
        for attempt in range(max_retries):
            try:
                resp = self._client.chat.completions.create(
                    model=self.model,
                    messages=[{"role": "user", "content": content_parts}],
                    temperature=self.cfg.temperature,
                    max_tokens=512,
                )
                return resp.choices[0].message.content or ""
            except Exception as exc:
                last_exc = exc
                wait = 1.5 ** (attempt + 1)
                logger.warning(
                    "OpenAI-compat call failed (attempt %d/%d): %s. Retrying in %.1fs",
                    attempt + 1,
                    max_retries,
                    exc,
                    wait,
                )
                time.sleep(wait)
        raise RuntimeError(f"OpenAI-compat call failed after {max_retries} attempts: {last_exc}") from last_exc

    def plan_rubric(self, target: TargetSpec) -> VisualRubric:
        raw = self._chat_with_retry([{"type": "text", "text": build_planner_prompt(target)}])
        data = extract_json_dict(raw)
        if not data:
            return super().plan_rubric(target)
        return VisualRubric(
            summary=str(data.get("summary", target.description)),
            positive_cues=[str(x) for x in data.get("positive_cues", [])],
            negative_lookalikes=[str(x) for x in data.get("negative_lookalikes", [])],
            lighting_or_occlusion_notes=str(data.get("lighting_or_occlusion_notes", "")),
        )

    def verify_tracklet(
        self,
        target: TargetSpec,
        tracklet: Tracklet,
        rubric: VisualRubric | None = None,
        positive_exemplars: list[str] | None = None,
        negative_exemplars: list[str] | None = None,
    ) -> VerificationResult:
        pos_paths = [p for p in (positive_exemplars or []) if Path(p).exists()]
        neg_paths = [p for p in (negative_exemplars or []) if Path(p).exists()]
        crop_paths = [kf.crop_path for kf in tracklet.keyframes if Path(kf.crop_path).exists()]
        timestamps = [kf.timestamp for kf in tracklet.keyframes if Path(kf.crop_path).exists()]
        has_context = bool(tracklet.context_path and Path(tracklet.context_path).exists())
        is_filmstrip = target.temporal_mode == "dynamic" and len(crop_paths) > 1

        prompt = build_verifier_prompt(
            target=target,
            rubric=rubric,
            n_pos_exemplars=len(pos_paths),
            n_neg_exemplars=len(neg_paths),
            has_context=has_context,
            is_filmstrip=is_filmstrip,
        )

        parts: list[dict] = [{"type": "text", "text": prompt}]
        for p in pos_paths + neg_paths:
            parts.append({"type": "image_url", "image_url": {"url": _img_to_data_url(Image.open(p))}})
        if is_filmstrip:
            sheet = make_contact_sheet(crop_paths, timestamps)
            parts.append({"type": "image_url", "image_url": {"url": _img_to_data_url(sheet)}})
        else:
            for p in crop_paths:
                parts.append({"type": "image_url", "image_url": {"url": _img_to_data_url(Image.open(p))}})
        if has_context and tracklet.context_path:
            parts.append(
                {"type": "image_url", "image_url": {"url": _img_to_data_url(Image.open(tracklet.context_path))}}
            )

        raw = self._chat_with_retry(parts)
        return self._parse_verification(tracklet.tracklet_id, raw, target.resolved_tier())

    def triage_grid(
        self,
        target: TargetSpec,
        items: list[tuple[int, str, float]],
    ) -> tuple[set[int], dict[int, str]]:
        if not items:
            return set(), {}
        grid = make_numbered_triage_grid(items)
        parts: list[dict] = [
            {"type": "text", "text": build_pass1_triage_prompt(target, len(items))},
            {"type": "image_url", "image_url": {"url": _img_to_data_url(grid)}},
        ]
        raw = self._chat_with_retry(parts)
        return self._parse_triage_grid(raw, {num for num, _, _ in items})

    def health_check(self) -> tuple[bool, str]:
        try:
            test_img = Image.new("RGB", (64, 64), (220, 20, 20))
            parts = [
                {
                    "type": "text",
                    "text": 'What primary color fills this square? Reply ONLY JSON: {"color": "..."}',
                },
                {"type": "image_url", "image_url": {"url": _img_to_data_url(test_img)}},
            ]
            raw = self._chat_with_retry(parts, max_retries=2)
            data = extract_json_dict(raw)
            color = str(data.get("color", "")).lower()
            if "red" in color:
                return True, f"vLLM/OpenAI-compat ({self.model} @ {self.base_url}) vision + JSON OK."
            return False, (
                f"Model {self.model} @ {self.base_url} responded unexpectedly (check vision tower): "
                f"{raw[:200]}"
            )
        except Exception as exc:
            return False, f"vLLM/OpenAI-compat ({self.model} @ {self.base_url}) health check failed: {exc}"
