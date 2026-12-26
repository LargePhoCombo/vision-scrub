from __future__ import annotations

from pathlib import Path
from typing import Literal
import yaml
from pydantic import BaseModel, Field


class RunPodSSHConfig(BaseModel):
    host: str = ""
    port: int = 22
    user: str = "root"
    key_path: str = "~/.ssh/id_ed25519"
    remote_dir: str = "/workspace/vision-scrub"
    auto_stop_pod_id: str | None = None


class LoopConfig(BaseModel):
    mode: Literal["local", "runpod_ssh"] = "local"
    target_config: str = "configs/longform_hybrid_gemini.yaml"
    videos: list[str] = Field(default_factory=list)
    ground_truth: str | None = None
    runs_dir: str = "runs"
    cache_dir: str = "cache"
    outputs_dir: str = "outputs"
    checkpoint_every: int = 3
    max_storage_gb: float = 50.0
    runpod: RunPodSSHConfig = Field(default_factory=RunPodSSHConfig)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "LoopConfig":
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        return cls.model_validate(data)
