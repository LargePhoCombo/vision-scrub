from __future__ import annotations

import logging
import os
from pathlib import Path
import re
import threading
import time

from PIL import Image

from vision_scrub.schemas import TargetSpec, Tracklet, VerifierConfig, VerificationResult, VisualRubric
from vision_scrub.verifiers.base import (
    BaseVerifier,
    build_pass1_triage_prompt,
    build_planner_prompt,
    build_verifier_prompt,
    extract_json_dict,
    make_contact_sheet,
    make_numbered_triage_grid,
)

logger = logging.getLogger(__name__)


class GeminiVerifier(BaseVerifier):
    """Hybrid verifier powered by Google Gemini API (google-genai SDK)."""

    def __init__(self, cfg: VerifierConfig) -> None:
        try:
            from google import genai
            from google.genai import types
        except ImportError as exc:
            raise RuntimeError("google-genai is required for GeminiVerifier.") from exc

        api_key = os.getenv(cfg.api_key_env or "GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError(
                f"Missing API key environment variable: {cfg.api_key_env or 'GEMINI_API_KEY'}. "
                "Set it in .env or your shell environment."
            )
        self.cfg = cfg
        self.model = cfg.model or os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
        self._types = types
        self._client = genai.Client(api_key=api_key)
        self._rate_lock = threading.Lock()
        self._last_call_ts = 0.0

    def _wait_for_rate_limit(self) -> None:
        rpm = self.cfg.requests_per_minute
        if not rpm or rpm <= 0:
            return
        min_interval = 60.0 / float(rpm)
        with self._rate_lock:
            now = time.monotonic()
            wait = min_interval - (now - self._last_call_ts)
            if wait > 0:
                time.sleep(wait)
            self._last_call_ts = time.monotonic()

    def _generate_with_retry(self, contents: list, max_retries: int = 5) -> str:
        last_exc: Exception | None = None
        for attempt in range(max_retries):
            self._wait_for_rate_limit()
            try:
                resp = self._client.models.generate_content(
                    model=self.model,
                    contents=contents,
                    config=self._types.GenerateContentConfig(
                        temperature=self.cfg.temperature,
                        response_mime_type="application/json",
                    ),
                )
                return resp.text or ""
            except Exception as exc:
                last_exc = exc
                msg = str(exc)
                # Daily quota exhaustion will not recover within short retries
                if "GenerateRequestsPerDay" in msg:
                    raise RuntimeError(f"Gemini daily quota exhausted: {msg}") from exc
                is_rate_limit = ("429" in msg) or ("RESOURCE_EXHAUSTED" in msg)
                # Do not waste retries on non-transient client/auth/model errors
                if not is_rate_limit and (
                    re.search(r"(?:'code':\s*|HTTP/1\.[01]\s+)(?:400|401|403|404)\b", msg)
                    or any(
                        tok in msg
                        for tok in (
                            "NOT_FOUND",
                            "UNAUTHENTICATED",
                            "PERMISSION_DENIED",
                            "INVALID_ARGUMENT",
                        )
                    )
                ):
                    raise RuntimeError(f"Gemini call failed (non-retryable): {msg}") from exc
                delay_match = re.search(r"retryDelay['\"]?\s*[:=]\s*['\"]?(\d+(?:\.\d+)?)s", msg)
                if not delay_match:
                    delay_match = re.search(r"retry in (\d+(?:\.\d+)?)s", msg, re.IGNORECASE)
                if delay_match:
                    wait = float(delay_match.group(1)) + 1.5
                else:
                    wait = min(30.0, 2.0 ** (attempt + 1))
                logger.warning(
                    "Gemini call failed (attempt %d/%d): %s. Retrying in %.1fs",
                    attempt + 1,
                    max_retries,
                    msg[:180],
                    wait,
                )
                time.sleep(wait)
        raise RuntimeError(f"Gemini call failed after {max_retries} attempts: {last_exc}") from last_exc

    def plan_rubric(self, target: TargetSpec) -> VisualRubric:
        prompt = build_planner_prompt(target)
        raw = self._generate_with_retry([prompt])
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

        contents: list = [prompt]
        for p in pos_paths:
            contents.append(Image.open(p).convert("RGB"))
        for p in neg_paths:
            contents.append(Image.open(p).convert("RGB"))
        if is_filmstrip:
            contents.append(make_contact_sheet(crop_paths, timestamps))
        else:
            for p in crop_paths:
                contents.append(Image.open(p).convert("RGB"))
        if has_context and tracklet.context_path:
            contents.append(Image.open(tracklet.context_path).convert("RGB"))

        raw = self._generate_with_retry(contents)
        return self._parse_verification(tracklet.tracklet_id, raw, target.resolved_tier())

    def triage_grid(
        self,
        target: TargetSpec,
        items: list[tuple[int, str, float]],
    ) -> tuple[set[int], dict[int, str]]:
        if not items:
            return set(), {}
        grid = make_numbered_triage_grid(items)
        prompt = build_pass1_triage_prompt(target, len(items))
        raw = self._generate_with_retry([prompt, grid])
        return self._parse_triage_grid(raw, {num for num, _, _ in items})

    def health_check(self) -> tuple[bool, str]:
        try:
            test_img = Image.new("RGB", (64, 64), (220, 20, 20))
            prompt = 'What primary color fills this square? Reply ONLY JSON: {"color": "..."}'
            raw = self._generate_with_retry([prompt, test_img], max_retries=2)
            data = extract_json_dict(raw)
            color = str(data.get("color", "")).lower()
            if "red" in color:
                return True, f"Gemini ({self.model}) vision + JSON OK (detected '{color}')."
            return False, f"Gemini ({self.model}) responded unexpectedly: {raw[:200]}"
        except Exception as exc:
            return False, f"Gemini ({self.model}) health check failed: {exc}"
