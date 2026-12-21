from __future__ import annotations

from vision_scrub.schemas import VerifierConfig
from vision_scrub.verifiers.base import BaseVerifier, MockVerifier


def create_verifier(cfg: VerifierConfig) -> BaseVerifier:
    if cfg.provider == "mock":
        return MockVerifier()
    if cfg.provider == "gemini":
        from vision_scrub.verifiers.gemini_verifier import GeminiVerifier

        return GeminiVerifier(cfg)
    if cfg.provider == "openai_compat":
        from vision_scrub.verifiers.openai_compat import OpenAICompatibleVerifier

        return OpenAICompatibleVerifier(cfg)
    raise ValueError(f"Unknown verifier provider: {cfg.provider!r}")


__all__ = ["BaseVerifier", "MockVerifier", "create_verifier"]
