from __future__ import annotations

import logging
from pathlib import Path
from typing import Annotated

from dotenv import load_dotenv
from rich.console import Console
from rich.table import Table
import typer

from vision_scrub.pipeline.extractor import extract_video_tracklets
from vision_scrub.pipeline.router import run_pipeline
from vision_scrub.schemas import TargetSpec
from vision_scrub.verifiers import create_verifier

load_dotenv()
app = typer.Typer(
    name="vscrub",
    help="Modular coarse-to-fine video characteristic scrubbing agent (Tier 0 / 1 / 2).",
    no_args_is_help=True,
)
console = Console()


def _setup_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )


@app.command()
def run(
    videos: Annotated[list[Path], typer.Argument(help="Input video file(s) to scrub.")],
    config: Annotated[Path, typer.Option("--config", "-c", help="Path to TargetSpec YAML config.")],
    output_dir: Annotated[Path, typer.Option("--output-dir", "-o", help="Output directory for clips & manifest.")] = Path("outputs"),
    cache_dir: Annotated[Path, typer.Option("--cache-dir", help="Tracklet cache directory.")] = Path("cache"),
    force_extract: Annotated[bool, typer.Option("--force-extract", help="Ignore tracklet cache.")] = False,
    fast_copy: Annotated[bool, typer.Option("--fast-copy", help="Use ffmpeg -c copy instead of frame-accurate encode.")] = False,
    no_side_by_side: Annotated[bool, typer.Option("--no-side-by-side", help="Skip rendering side-by-side close-up crop videos.")] = False,
    two_pass: Annotated[bool, typer.Option("--two-pass", help="Enable Two-Pass (Coarse -> Fine + micro-windows) mode.")] = False,
    pass1_fps: Annotated[float | None, typer.Option("--pass1-fps", help="Pass 1 triage FPS (implies --two-pass settings).")] = None,
    pass2_fps: Annotated[float | None, typer.Option("--pass2-fps", help="Pass 2 dense burst FPS.")] = None,
    window_seconds: Annotated[float | None, typer.Option("--window-seconds", help="Pass 1 micro-window length (seconds).")] = None,
    verbose: Annotated[bool, typer.Option("--verbose", "-v", help="Enable debug logs.")] = False,
) -> None:
    """Run end-to-end video scrubbing and export matching clips + manifest.json."""
    _setup_logging(verbose)
    target = TargetSpec.from_yaml(config)
    if no_side_by_side:
        target.side_by_side_crop = False
    if two_pass:
        target.two_pass.enabled = True
    if pass1_fps is not None:
        target.two_pass.pass1_fps = pass1_fps
    if pass2_fps is not None:
        target.two_pass.pass2_fps = pass2_fps
    if window_seconds is not None:
        target.two_pass.window_seconds = window_seconds
    manifest = run_pipeline(
        videos=videos,
        target=target,
        cache_dir=cache_dir,
        output_dir=output_dir,
        force_extract=force_extract,
        fast_copy=fast_copy,
    )

    tp_info = (
        f" | Two-Pass: {manifest.pass1_windows_count} candidate window(s), "
        f"{len(manifest.near_misses)} near-miss(es)"
        if manifest.two_pass_used
        else ""
    )
    console.print(
        f"\n[bold green]Done![/bold green] Target: [cyan]{manifest.target_name}[/cyan] "
        f"(Tier {manifest.tier_used}) | Tracklets: {manifest.total_tracklets} "
        f"({manifest.observable_tracklets} observable, {manifest.verified_positive_tracklets} positive)"
        f"{tp_info} | Clips exported: [bold]{len(manifest.clips)}[/bold]"
    )

    if manifest.clips:
        table = Table(title=f"Exported Clips ({manifest.run_id})")
        table.add_column("Clip", style="cyan")
        table.add_column("Side-by-Side", style="magenta")
        table.add_column("Source Video")
        table.add_column("Span (s)", justify="right")
        table.add_column("Conf", justify="right")
        table.add_column("Visibility")
        for clip in manifest.clips:
            table.add_row(
                Path(clip.output_clip).name,
                Path(clip.side_by_side_clip).name if clip.side_by_side_clip else "-",
                Path(clip.source_video).name,
                f"{clip.start_ts:.2f} – {clip.end_ts:.2f}",
                f"{clip.confidence:.2f}",
                clip.visibility,
            )
        console.print(table)


@app.command()
def extract(
    videos: Annotated[list[Path], typer.Argument(help="Input video file(s).")],
    config: Annotated[Path, typer.Option("--config", "-c", help="Path to TargetSpec YAML config.")],
    cache_dir: Annotated[Path, typer.Option("--cache-dir", help="Tracklet cache directory.")] = Path("cache"),
    force: Annotated[bool, typer.Option("--force", help="Rebuild cache even if present.")] = False,
    verbose: Annotated[bool, typer.Option("--verbose", "-v")] = False,
) -> None:
    """Pre-warm the Stage 1 tracklet cache without running a VLM verifier."""
    _setup_logging(verbose)
    target = TargetSpec.from_yaml(config)
    total = 0
    for vp in videos:
        tracklets = extract_video_tracklets(vp, target, cache_dir=cache_dir, force=force)
        total += len(tracklets)
        console.print(f"[green]{vp.name}[/green]: {len(tracklets)} tracklet(s) ({sum(t.observable for t in tracklets)} observable)")
    console.print(f"Total cached tracklets: [bold]{total}[/bold]")


@app.command("app")
def app_cmd(
    host: Annotated[str, typer.Option("--host", help="Bind host address.")] = "127.0.0.1",
    port: Annotated[int, typer.Option("--port", help="HTTP port for the web app.")] = 7860,
    share: Annotated[bool, typer.Option("--share", help="Create a public Gradio share link.")] = False,
    cache_dir: Annotated[Path, typer.Option("--cache-dir", help="Tracklet cache directory.")] = Path("cache"),
    output_dir: Annotated[Path, typer.Option("--output-dir", "-o", help="Output directory for clips & manifests.")] = Path("outputs"),
    classifiers_dir: Annotated[Path, typer.Option("--classifiers-dir", help="Directory for saved Tier 2 classifiers.")] = Path("classifiers"),
    verbose: Annotated[bool, typer.Option("--verbose", "-v", help="Enable debug logs.")] = False,
) -> None:
    """Launch the full local multi-tab Vision Scrub Studio web app (Gemini <-> RunPod toggle)."""
    _setup_logging(verbose)
    from vision_scrub.ui.app import launch_app

    launch_app(
        host=host,
        port=port,
        share=share,
        cache_dir=cache_dir,
        output_dir=output_dir,
        classifiers_dir=classifiers_dir,
    )


@app.command()
def ui(
    videos: Annotated[list[Path], typer.Argument(help="Input video file(s) for labeling & scrubbing.")],
    config: Annotated[Path, typer.Option("--config", "-c", help="Path to TargetSpec YAML config.")],
    cache_dir: Annotated[Path, typer.Option("--cache-dir")] = Path("cache"),
    output_dir: Annotated[Path, typer.Option("--output-dir", "-o")] = Path("outputs"),
    host: Annotated[str, typer.Option("--host")] = "0.0.0.0",
    port: Annotated[int, typer.Option("--port")] = 7860,
    share: Annotated[bool, typer.Option("--share")] = False,
    verbose: Annotated[bool, typer.Option("--verbose", "-v")] = False,
) -> None:
    """Launch the interactive Gradio Tier 2 active-learning UI."""
    _setup_logging(verbose)
    from vision_scrub.ui.label_app import launch_label_ui

    target = TargetSpec.from_yaml(config)
    launch_label_ui(
        videos=videos,
        target=target,
        cache_dir=cache_dir,
        output_dir=output_dir,
        host=host,
        port=port,
        share=share,
    )


@app.command()
def health(
    config: Annotated[Path, typer.Option("--config", "-c", help="Path to TargetSpec YAML config.")],
    verbose: Annotated[bool, typer.Option("--verbose", "-v")] = False,
) -> None:
    """Check verifier connectivity, multimodal vision-tower integrity, and JSON output."""
    _setup_logging(verbose)
    target = TargetSpec.from_yaml(config)
    verifier = create_verifier(target.verifier)
    ok, msg = verifier.health_check()
    if ok:
        console.print(f"[bold green]OK:[/bold green] {msg}")
    else:
        console.print(f"[bold red]FAIL:[/bold red] {msg}")
        raise typer.Exit(code=1)


@app.command("eval")
def eval_cmd(
    manifest_path: Annotated[Path, typer.Argument(help="Path to manifest.json to score.")],
    ground_truth: Annotated[Path, typer.Option("--ground-truth", "-g", help="Ground truth YAML/JSON file.")],
    iou: Annotated[float, typer.Option("--iou", help="IoU threshold for a True Positive.")] = 0.5,
) -> None:
    """Score a RunManifest against ground-truth intervals (Precision, Recall, F1, boundary drift)."""
    from vision_scrub.eval.benchmark import evaluate_manifest, load_ground_truth
    from vision_scrub.schemas import RunManifest

    manifest = RunManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
    gt = load_ground_truth(ground_truth)
    metrics = evaluate_manifest(manifest, gt, iou_threshold=iou)
    console.print_json(metrics.model_dump_json(indent=2))


@app.command("loop")
def loop_cmd(
    config: Annotated[Path, typer.Option("--config", "-c", help="Path to LoopConfig YAML.")] = Path("configs/loop_hybrid_gemini.yaml"),
    iterations: Annotated[int | None, typer.Option("--iterations", "-n", help="Override checkpoint_every iterations.")] = None,
    verbose: Annotated[bool, typer.Option("--verbose", "-v")] = False,
) -> None:
    """Run a checkpointed batch of vscrub iterations (default: 3) and generate a comparison report."""
    _setup_logging(verbose)
    from vision_scrub.loop.config import LoopConfig
    from vision_scrub.loop.runner import run_loop_batch

    loop_cfg = LoopConfig.from_yaml(config)
    results, report_path = run_loop_batch(loop_cfg, iterations=iterations)
    console.print(f"[bold green]Checkpoint reached[/bold green] after {len(results)} iteration(s).")
    console.print(f"Report written to: [cyan]{report_path}[/cyan]")


if __name__ == "__main__":
    app()
