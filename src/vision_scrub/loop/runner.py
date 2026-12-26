from __future__ import annotations

import difflib
import json
import logging
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import time
import urllib.request

from vision_scrub.eval.benchmark import EvalMetrics, evaluate_manifest, load_ground_truth
from vision_scrub.loop.config import LoopConfig
from vision_scrub.pipeline.router import run_pipeline
from vision_scrub.pipeline.storage import enforce_storage_limit
from vision_scrub.schemas import RunManifest, TargetSpec
from vision_scrub.verifiers import BaseVerifier

logger = logging.getLogger(__name__)


def _next_iteration_index(runs_dir: Path) -> int:
    if not runs_dir.exists():
        return 1
    existing = [
        int(p.name.split("_")[1])
        for p in runs_dir.iterdir()
        if p.is_dir() and p.name.startswith("iter_") and p.name.split("_")[1].isdigit()
    ]
    return (max(existing) + 1) if existing else 1


def _run_remote_iteration(cfg: LoopConfig, iter_dir: Path) -> tuple[RunManifest, float]:
    """Sync code/config to RunPod via SSH, execute vscrub, and pull back manifest + outputs."""
    rp = cfg.runpod
    if not rp.host:
        raise ValueError("runpod.host must be set when mode='runpod_ssh'.")

    ssh_base = ["ssh", "-i", str(Path(rp.key_path).expanduser()), "-p", str(rp.port), f"{rp.user}@{rp.host}"]
    scp_base = ["scp", "-i", str(Path(rp.key_path).expanduser()), "-P", str(rp.port)]

    # Sync target config to pod
    remote_cfg = f"{rp.remote_dir}/{cfg.target_config}"
    subprocess.run([*scp_base, cfg.target_config, f"{rp.user}@{rp.host}:{remote_cfg}"], check=True)

    remote_out = f"{rp.remote_dir}/outputs/{iter_dir.name}"
    videos_arg = " ".join(shlex.quote(v) for v in cfg.videos)
    remote_cmd = (
        f"cd {shlex.quote(rp.remote_dir)} && "
        f"uv run vscrub run --config {shlex.quote(cfg.target_config)} "
        f"--output-dir {shlex.quote(remote_out)} {videos_arg}"
    )

    t0 = time.perf_counter()
    subprocess.run([*ssh_base, remote_cmd], check=True)
    runtime_s = time.perf_counter() - t0

    # Pull back manifest & outputs
    out_local = iter_dir / "outputs"
    out_local.mkdir(parents=True, exist_ok=True)
    subprocess.run([*scp_base, "-r", f"{rp.user}@{rp.host}:{remote_out}/.", str(out_local)], check=True)

    manifests = list(out_local.rglob("manifest.json"))
    if not manifests:
        raise FileNotFoundError(f"No manifest.json returned from RunPod in {out_local}")
    manifest = RunManifest.model_validate_json(manifests[0].read_text(encoding="utf-8"))
    return manifest, runtime_s


def _maybe_auto_stop_runpod(pod_id: str | None) -> bool:
    if not pod_id:
        return False
    api_key = os.getenv("RUNPOD_API_KEY", "").strip()
    if not api_key:
        logger.warning("auto_stop_pod_id=%s set, but RUNPOD_API_KEY is missing; skipping auto-stop.", pod_id)
        return False
    try:
        payload = {
            "query": "mutation PodStop($input: PodStopInput!) { podStop(input: $input) { id desiredStatus } }",
            "variables": {"input": {"podId": pod_id}},
        }
        req = urllib.request.Request(
            f"https://api.runpod.io/graphql?api_key={api_key}",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "User-Agent": "vision-scrub/0.1"},
        )
        with urllib.request.urlopen(req, timeout=20) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        logger.info("Auto-stopped RunPod pod %s at checkpoint: %s", pod_id, data.get("data"))
        return True
    except Exception as exc:
        logger.warning("Failed to auto-stop RunPod pod %s: %s", pod_id, exc)
        return False


def run_single_iteration(
    cfg: LoopConfig,
    verifier: BaseVerifier | None = None,
) -> dict:
    """Run one vscrub iteration (local or RunPod SSH), evaluate it, and enforce 50 GB budget."""
    runs_dir = Path(cfg.runs_dir)
    runs_dir.mkdir(parents=True, exist_ok=True)
    idx = _next_iteration_index(runs_dir)
    iter_name = f"iter_{idx:03d}"
    iter_dir = runs_dir / iter_name
    iter_dir.mkdir(parents=True, exist_ok=True)

    # Snapshot input TargetSpec YAML for reproducible diffs
    shutil.copy2(cfg.target_config, iter_dir / "target_config.yaml")

    if cfg.mode == "runpod_ssh":
        manifest, runtime_s = _run_remote_iteration(cfg, iter_dir)
    else:
        target = TargetSpec.from_yaml(cfg.target_config)
        t0 = time.perf_counter()
        manifest = run_pipeline(
            videos=[Path(v) for v in cfg.videos],
            target=target,
            cache_dir=Path(cfg.cache_dir),
            output_dir=iter_dir / "outputs",
            verifier=verifier,
        )
        runtime_s = time.perf_counter() - t0

    (iter_dir / "manifest.json").write_text(manifest.model_dump_json(indent=2), encoding="utf-8")

    metrics: EvalMetrics | None = None
    if cfg.ground_truth and Path(cfg.ground_truth).exists():
        gt = load_ground_truth(cfg.ground_truth)
        metrics = evaluate_manifest(manifest, gt, runtime_s=runtime_s)
        (iter_dir / "metrics.json").write_text(metrics.model_dump_json(indent=2), encoding="utf-8")

    storage_info = enforce_storage_limit(
        managed_dirs=[runs_dir, Path(cfg.outputs_dir), Path(cfg.cache_dir)],
        prune_root=runs_dir,
        max_storage_gb=cfg.max_storage_gb,
        keep_names={iter_name},
    )

    summary = {
        "iteration": iter_name,
        "runtime_s": round(runtime_s, 2),
        "clips": len(manifest.clips),
        "vlm_calls": sum(1 for r in manifest.results if r.source == "vlm"),
        "two_pass_used": manifest.two_pass_used,
        "pass1_windows_count": manifest.pass1_windows_count,
        "near_misses": [nm.model_dump() for nm in manifest.near_misses[:5]],
        "metrics": metrics.model_dump() if metrics else None,
        "storage": storage_info,
    }
    (iter_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def write_checkpoint_report(runs_dir: Path, last_n: int = 3) -> Path:
    """Generate a human-in-the-loop checkpoint report comparing the last N iterations."""
    iters = sorted(
        [p for p in runs_dir.iterdir() if p.is_dir() and p.name.startswith("iter_")],
        key=lambda p: p.name,
    )[-last_n:]

    summaries: list[dict] = []
    for p in iters:
        summaries.append(json.loads((p / "summary.json").read_text(encoding="utf-8")))

    any_two_pass = any(s.get("two_pass_used") for s in summaries)
    lines = [
        f"# vscrub Checkpoint Report (Last {len(iters)} Iterations)",
        "",
        "## 1. Iteration Comparison",
    ]
    if any_two_pass:
        lines += [
            "| Iteration | F1 | Precision | Recall | Drift (s) | Pass 1 Win | Clips | VLM Calls | Runtime (s) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    else:
        lines += [
            "| Iteration | F1 | Precision | Recall | Drift (s) | Clips | VLM Calls | Runtime (s) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]

    for s in summaries:
        m = s.get("metrics") or {}
        if any_two_pass:
            p1_cell = f"{s.get('pass1_windows_count', '-')}" if s.get("two_pass_used") else "-"
            lines.append(
                f"| `{s['iteration']}` | {m.get('f1', '-')} | {m.get('precision', '-')} | "
                f"{m.get('recall', '-')} | {m.get('mean_boundary_drift_s', '-')} | "
                f"{p1_cell} | {s['clips']} | {s['vlm_calls']} | {s['runtime_s']} |"
            )
        else:
            lines.append(
                f"| `{s['iteration']}` | {m.get('f1', '-')} | {m.get('precision', '-')} | "
                f"{m.get('recall', '-')} | {m.get('mean_boundary_drift_s', '-')} | "
                f"{s['clips']} | {s['vlm_calls']} | {s['runtime_s']} |"
            )

    if len(iters) >= 2:
        prev_cfg = (iters[-2] / "target_config.yaml").read_text(encoding="utf-8").splitlines()
        curr_cfg = (iters[-1] / "target_config.yaml").read_text(encoding="utf-8").splitlines()
        diff = list(difflib.unified_diff(prev_cfg, curr_cfg, fromfile=iters[-2].name, tofile=iters[-1].name, lineterm=""))
        lines += ["", "## 2. Latest Config Diff", "```diff", *(diff or ["# No config changes"]), "```"]

    latest_s = summaries[-1] if summaries else {}
    latest_m = (latest_s.get("metrics") or {}) if latest_s else {}
    if latest_m:
        fps = latest_m.get("false_positives", [])
        fns = latest_m.get("false_negatives", [])
        lines += [
            "",
            f"## 3. Latest Error Breakdown (`{latest_s['iteration']}`)",
            f"- **False Positives:** {len(fps)}",
        ]
        for fp in fps[:5]:
            lines.append(
                f"  - `{fp.get('video', '?')}` {fp.get('start_ts', 0):.2f}s–{fp.get('end_ts', 0):.2f}s "
                f"(conf={fp.get('confidence', 0):.2f}): {fp.get('rationale', '')[:120]}"
            )
        lines.append(f"- **False Negatives:** {len(fns)}")
        for fn in fns[:5]:
            lines.append(
                f"  - `{fn.get('video', '?')}` {fn.get('start_ts', 0):.2f}s–{fn.get('end_ts', 0):.2f}s "
                f"(label=`{fn.get('label', 'positive')}`)"
            )

    near_misses = latest_s.get("near_misses") or []
    if near_misses:
        lines += ["", "## 4. Pass 1 Near-Misses (Recall Audit)"]
        for nm in near_misses[:5]:
            lines.append(
                f"- `{Path(nm.get('video_path', '')).name}` {nm.get('start_ts', 0):.2f}s–{nm.get('end_ts', 0):.2f}s "
                f"| score=`{nm.get('score', 0):.3f}` | crop: `{nm.get('crop_path', '')}`"
            )

    lines += [
        "",
        "## 5. Decision Needed",
        "Reply with one of: **Continue (next 3 iterations)**, **Revert to `iter_XXX`**, **Adjust target/rubric**, or **Stop**.",
    ]

    report_path = runs_dir / f"checkpoint_{iters[-1].name if iters else 'empty'}.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_path


def run_loop_batch(
    cfg: LoopConfig,
    iterations: int | None = None,
    verifier: BaseVerifier | None = None,
) -> tuple[list[dict], Path]:
    """Run N iterations (default: cfg.checkpoint_every = 3) and pause with a checkpoint report."""
    n = iterations or cfg.checkpoint_every
    results = [run_single_iteration(cfg, verifier=verifier) for _ in range(n)]
    report_path = write_checkpoint_report(Path(cfg.runs_dir), last_n=n)
    if cfg.runpod.auto_stop_pod_id:
        _maybe_auto_stop_runpod(cfg.runpod.auto_stop_pod_id)
    return results, report_path
