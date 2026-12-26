from __future__ import annotations

import logging
from pathlib import Path
import shutil

logger = logging.getLogger(__name__)


def dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def enforce_storage_limit(
    managed_dirs: list[Path],
    prune_root: Path,
    max_storage_gb: float = 50.0,
    keep_names: set[str] | None = None,
) -> dict[str, float | list[str]]:
    """Enforce a local storage budget (default 50 GB) by pruning oldest non-protected run dirs."""
    keep_names = keep_names or set()
    limit_bytes = int(max_storage_gb * (1024**3))
    total_bytes = sum(dir_size_bytes(d) for d in managed_dirs)
    pruned: list[str] = []

    if total_bytes <= limit_bytes or not prune_root.exists():
        return {
            "total_gb": round(total_bytes / (1024**3), 3),
            "limit_gb": max_storage_gb,
            "pruned": pruned,
        }

    candidates = sorted(
        [p for p in prune_root.iterdir() if p.is_dir() and p.name not in keep_names],
        key=lambda p: p.stat().st_mtime,
    )
    for cand in candidates:
        if total_bytes <= limit_bytes:
            break
        sz = dir_size_bytes(cand)
        logger.info("Storage budget (%.1f GB) exceeded; pruning %s (%.2f MB)", max_storage_gb, cand, sz / (1024**2))
        shutil.rmtree(cand, ignore_errors=True)
        total_bytes = max(0, total_bytes - sz)
        pruned.append(cand.name)

    return {
        "total_gb": round(total_bytes / (1024**3), 3),
        "limit_gb": max_storage_gb,
        "pruned": pruned,
    }
