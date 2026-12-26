from __future__ import annotations

import logging
import os
from pathlib import Path
import re
import threading

from dotenv import load_dotenv
import gradio as gr
import numpy as np

logger = logging.getLogger(__name__)

from vision_scrub.pipeline.embeddings import create_embedder, extract_tracklet_feature
from vision_scrub.pipeline.extractor import extract_video_tracklets
from vision_scrub.pipeline.router import run_pipeline
from vision_scrub.pipeline.tier2_trainer import Tier2Classifier
from vision_scrub.schemas import (
    ExemplarConfig,
    JobCancelledError,
    LongFormConfig,
    RunManifest,
    TargetSpec,
    Tier2Config,
    Tracklet,
    TwoPassConfig,
    VerifierConfig,
)
from vision_scrub.verifiers import create_verifier

_BACKEND_GEMINI = "Gemini API (Local/Hybrid)"
_BACKEND_RUNPOD = "Dedicated RunPod Pod (vLLM)"
_VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".avi", ".webm"}


def _list_classifiers(classifiers_dir: Path) -> list[str]:
    if not classifiers_dir.exists():
        return []
    return sorted(str(p.resolve()) for p in classifiers_dir.glob("*.joblib"))


def _list_runs(output_dir: Path) -> list[str]:
    if not output_dir.exists():
        return []
    manifests = list(output_dir.glob("*/manifest.json"))
    manifests.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return [str(m.parent.name) for m in manifests]


def discover_presets(
    output_dir: Path,
    configs_dir: Path = Path("configs"),
) -> dict[str, TargetSpec]:
    """Discover TargetSpec presets from recent runs (newest first) and YAML configs."""
    presets: dict[str, TargetSpec] = {}
    seen_recent_names: set[str] = set()

    if output_dir.exists():
        manifests = list(output_dir.glob("*/manifest.json"))
        manifests.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        for mpath in manifests:
            try:
                spec_path = mpath.parent / "target_spec.json"
                if spec_path.exists():
                    spec = TargetSpec.model_validate_json(spec_path.read_text(encoding="utf-8"))
                else:
                    manifest = RunManifest.model_validate_json(mpath.read_text(encoding="utf-8"))
                    spec = TargetSpec(
                        name=manifest.target_name,
                        description=manifest.target_description,
                        anchor=manifest.anchor,
                        tier=manifest.tier_used if manifest.tier_used in (0, 1, 2) else 0,
                    )
                if spec.name in seen_recent_names:
                    continue
                seen_recent_names.add(spec.name)
                label = f"[Recent Run] {spec.name} (Tier {spec.resolved_tier()}, {spec.anchor})"
                presets[label] = spec
            except Exception as exc:
                logger.warning("Skipping run preset %s: %s", mpath, exc)

    if configs_dir.exists():
        yaml_files = sorted(configs_dir.glob("*.yaml")) + sorted(configs_dir.glob("examples/*.yaml"))
        for ypath in yaml_files:
            try:
                spec = TargetSpec.from_yaml(ypath)
                label = f"[Config] {spec.name} (Tier {spec.resolved_tier()}, {spec.anchor})"
                if label not in presets:
                    presets[label] = spec
            except Exception as exc:
                logger.warning("Skipping config preset %s: %s", ypath, exc)

    return presets


def _split_anchor_for_ui(anchor: str) -> tuple[str, str]:
    if anchor.startswith("open_vocab:"):
        return "open_vocab", anchor.split(":", 1)[1].strip()
    if anchor in {"face", "face_nose", "hands", "hands_fingertips", "full_frame"}:
        return anchor, ""
    return "open_vocab", anchor


def _resolve_videos(path_text: str, uploaded_files: list | None) -> list[Path]:
    found: list[Path] = []
    seen: set[str] = set()

    def _add(p: Path) -> None:
        rp = p.resolve()
        key = str(rp).lower()
        if rp.exists() and rp.is_file() and rp.suffix.lower() in _VIDEO_EXTS and key not in seen:
            seen.add(key)
            found.append(rp)

    if path_text:
        tokens = [tok.strip().strip('"').strip("'") for tok in re.split(r"[\r\n,;]+", path_text)]
        for tok in tokens:
            if not tok:
                continue
            p = Path(tok)
            if p.is_dir():
                for child in sorted(p.rglob("*")):
                    _add(child)
            elif p.is_file():
                _add(p)

    for item in uploaded_files or []:
        f_path = item if isinstance(item, (str, Path)) else getattr(item, "name", None)
        if f_path:
            _add(Path(f_path))

    return found


def _resolve_file_list(uploaded_files: list | None) -> list[str]:
    paths: list[str] = []
    for item in uploaded_files or []:
        f_path = item if isinstance(item, (str, Path)) else getattr(item, "name", None)
        if f_path and Path(f_path).exists():
            paths.append(str(Path(f_path).resolve()))
    return paths


def _resolve_anchor(anchor: str, open_vocab_prompt: str) -> str:
    if anchor == "open_vocab":
        prompt = (open_vocab_prompt or "").strip()
        if not prompt:
            raise ValueError("Please enter an object prompt when anchor is set to 'open_vocab'.")
        return f"open_vocab:{prompt}"
    return anchor


def _build_verifier_config(
    backend_mode: str,
    gemini_model: str,
    gemini_api_key: str,
    runpod_url: str,
    runpod_model: str,
    runpod_api_key: str,
    min_confidence: float = 0.65,
) -> VerifierConfig:
    if backend_mode == _BACKEND_RUNPOD:
        url = (runpod_url or "").strip()
        if not url:
            raise ValueError("Please enter your RunPod vLLM endpoint URL (e.g. https://<pod>-8000.proxy.runpod.net/v1).")
        key_val = (runpod_api_key or "EMPTY").strip()
        os.environ["_VSCRUB_TMP_RUNPOD_KEY"] = key_val
        return VerifierConfig(
            provider="openai_compat",
            base_url=url,
            model=(runpod_model or "mlabonne/gemma-3-27b-it-abliterated").strip(),
            api_key_env="_VSCRUB_TMP_RUNPOD_KEY",
            min_confidence=float(min_confidence),
        )

    # Gemini API mode
    key_override = (gemini_api_key or "").strip()
    if key_override:
        os.environ["_VSCRUB_TMP_GEMINI_KEY"] = key_override
        key_env: str | None = "_VSCRUB_TMP_GEMINI_KEY"
    else:
        key_env = "GEMINI_API_KEY"

    return VerifierConfig(
        provider="gemini",
        model=(gemini_model or "gemini-3.5-flash-lite").strip(),
        api_key_env=key_env,
        min_confidence=float(min_confidence),
    )


def _manifest_to_table(manifest: RunManifest) -> list[list]:
    rows: list[list] = []
    for c in manifest.clips:
        rows.append(
            [
                c.clip_id,
                Path(c.source_video).name,
                f"{c.start_ts:.2f} – {c.end_ts:.2f}",
                round(c.duration_s, 2),
                round(c.confidence, 2),
                c.visibility,
                Path(c.side_by_side_clip).name if c.side_by_side_clip else "-",
            ]
        )
    return rows


def _pick_clip_video(manifest: RunManifest, clip_id: str | None, view_mode: str) -> tuple[str | None, str, list[str]]:
    if not manifest.clips:
        return None, "No clips exported for this run.", []
    chosen = next((c for c in manifest.clips if c.clip_id == clip_id), manifest.clips[0])
    if view_mode == "Side-by-Side" and chosen.side_by_side_clip and Path(chosen.side_by_side_clip).exists():
        vpath = chosen.side_by_side_clip
    else:
        vpath = chosen.output_clip if Path(chosen.output_clip).exists() else None
    crops = [p for p in chosen.evidence_crops if Path(p).exists()]
    info = (
        f"**{chosen.clip_id}** | Span: `{chosen.start_ts:.2f}s – {chosen.end_ts:.2f}s` "
        f"({chosen.duration_s:.2f}s) | Conf: `{chosen.confidence:.2f}` | "
        f"Visibility: `{chosen.visibility}`\n\n**Rationale:** {chosen.rationale}"
    )
    return vpath, info, crops


def build_app(
    cache_dir: str | Path = "cache",
    output_dir: str | Path = "outputs",
    classifiers_dir: str | Path = "classifiers",
) -> gr.Blocks:
    """Build the full local multi-tab Vision Scrub Gradio web app."""
    load_dotenv()
    cache_path = Path(cache_dir)
    out_path = Path(output_dir)
    clf_path = Path(classifiers_dir)
    default_input_dir = str(Path("input").resolve()) if Path("input").exists() else ""

    # Automatically upgrade deprecated gemini-2.5-flash from older .env files
    env_gemini_model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
    if env_gemini_model == "gemini-2.5-flash":
        env_gemini_model = "gemini-3.5-flash-lite"

    # Shared cooperative cancel event for active UI jobs
    cancel_state: dict[str, threading.Event] = {"event": threading.Event()}

    def _new_cancel_event() -> threading.Event:
        ev = threading.Event()
        cancel_state["event"] = ev
        return ev

    def _abort_job() -> str:
        cancel_state["event"].set()
        return "**CANCELLING...** Stopping active job cleanly."

    with gr.Blocks(title="Vision Scrub — Local Studio") as demo:
        gr.Markdown(
            "# Vision Scrub Studio\n"
            "Modular coarse-to-fine video characteristic scrubbing (Tier 0 / Tier 1 / Tier 2) "
            "with instant switching between **Gemini API** and a **Dedicated RunPod Pod (vLLM)**."
        )

        # Automatically default to RunPod backend when running on-pod
        default_backend = (
            _BACKEND_RUNPOD
            if (
                os.getenv("DEFAULT_BACKEND", "").lower() == "runpod"
                or (os.getenv("VLLM_BASE_URL") and not os.getenv("GEMINI_API_KEY"))
            )
            else _BACKEND_GEMINI
        )
        is_gemini_default = default_backend == _BACKEND_GEMINI

        # Persistent Backend Toggle Header
        with gr.Group():
            backend_mode = gr.Radio(
                choices=[_BACKEND_GEMINI, _BACKEND_RUNPOD],
                value=default_backend,
                label="Verifier Backend",
            )
            with gr.Row(visible=is_gemini_default) as gemini_row:
                gemini_model = gr.Textbox(
                    label="Gemini Model",
                    value=env_gemini_model,
                    scale=2,
                )
                gemini_api_key = gr.Textbox(
                    label="GEMINI_API_KEY (loaded from .env)",
                    value=os.getenv("GEMINI_API_KEY", ""),
                    type="password",
                    placeholder="Paste key or set in .env",
                    scale=3,
                )
            with gr.Row(visible=not is_gemini_default) as runpod_row:
                runpod_url = gr.Textbox(
                    label="RunPod vLLM Endpoint URL",
                    value=os.getenv("VLLM_BASE_URL", "https://<pod-id>-8000.proxy.runpod.net/v1"),
                    scale=3,
                )
                runpod_model = gr.Textbox(
                    label="RunPod Model ID",
                    value=os.getenv("VLLM_MODEL", "mlabonne/gemma-3-27b-it-abliterated"),
                    scale=2,
                )
                runpod_api_key = gr.Textbox(
                    label="API Key (usually EMPTY)",
                    value=os.getenv("VLLM_API_KEY", "EMPTY"),
                    type="password",
                    scale=1,
                )
            with gr.Row():
                health_btn = gr.Button("Test Connection (Health Check)", variant="secondary", scale=1)
                health_status = gr.Markdown("Ready. Select your backend and run a health check anytime.")

        def _toggle_backend_rows(mode: str):
            is_gemini = mode == _BACKEND_GEMINI
            return gr.update(visible=is_gemini), gr.update(visible=not is_gemini)

        backend_mode.change(
            _toggle_backend_rows,
            inputs=[backend_mode],
            outputs=[gemini_row, runpod_row],
        )

        def _run_health_check(mode, g_model, g_key, rp_url, rp_model, rp_key):
            try:
                cfg = _build_verifier_config(mode, g_model, g_key, rp_url, rp_model, rp_key)
                verifier = create_verifier(cfg)
                ok, msg = verifier.health_check()
                return f"**{'OK' if ok else 'FAIL'}:** {msg}"
            except Exception as exc:
                return f"**ERROR:** {exc}"

        health_btn.click(
            _run_health_check,
            inputs=[backend_mode, gemini_model, gemini_api_key, runpod_url, runpod_model, runpod_api_key],
            outputs=[health_status],
        )

        # Hold loaded manifest state for Tab 1 and Tab 3
        tab1_manifest_state = gr.State(None)
        tab3_manifest_state = gr.State(None)
        tier2_session_state = gr.State(None)

        with gr.Tabs():
            # ---------------- TAB 1: SCRUB VIDEOS ----------------
            with gr.Tab("1. Scrub Videos (Tier 0 / 1 / 2)"):
                initial_presets = discover_presets(out_path)
                with gr.Row():
                    t1_preset_dd = gr.Dropdown(
                        choices=list(initial_presets.keys()),
                        value=None,
                        label="Load Target Preset (Recent Runs & Configs)",
                        scale=4,
                    )
                    t1_preset_refresh = gr.Button("Refresh Presets", scale=1)
                with gr.Row():
                    with gr.Column(scale=2):
                        t1_path_input = gr.Textbox(
                            label="Video Folder or File Path(s)",
                            value=default_input_dir,
                            placeholder="e.g. C:\\path\\to\\videos (one or more paths separated by newline or comma)",
                            lines=2,
                        )
                        t1_uploads = gr.File(
                            label="Or Upload Video(s)",
                            file_count="multiple",
                            file_types=["video"],
                        )
                    with gr.Column(scale=2):
                        t1_name = gr.Textbox(label="Target Name", value="face_wrinkles")
                        t1_desc = gr.Textbox(
                            label="Target Description",
                            value="A person's face showing clearly visible facial wrinkles (forehead lines, crow's feet, or deep expression creases).",
                            lines=2,
                        )
                        with gr.Row():
                            t1_anchor = gr.Dropdown(
                                choices=["face", "face_nose", "hands", "hands_fingertips", "full_frame", "open_vocab"],
                                value="face",
                                label="Anchor Region",
                            )
                            t1_open_vocab = gr.Textbox(
                                label="Open-Vocab Prompt (if anchor=open_vocab)",
                                placeholder="e.g. coffee mug",
                            )

                with gr.Row():
                    t1_tier = gr.Radio(choices=["0", "1", "2"], value="0", label="Tier")
                    t1_temporal = gr.Radio(choices=["static", "dynamic"], value="static", label="Temporal Mode")
                    t1_fps = gr.Slider(0.5, 6.0, value=2.0, step=0.5, label="Sample FPS")
                    t1_min_conf = gr.Slider(0.3, 0.95, value=0.65, step=0.05, label="Min Confidence")

                with gr.Row():
                    t1_sbs = gr.Checkbox(value=True, label="Export Side-by-Side Close-Up Video (*_sbs.mp4)")
                    t1_force = gr.Checkbox(value=False, label="Force Re-Extract (ignore cache)")
                    t1_two_pass = gr.Checkbox(
                        value=False,
                        label="Two-Pass Mode (Coarse -> Fine for Long / Brief-Event Videos)",
                    )

                with gr.Accordion("Two-Pass Settings (Pass 1 Micro-Window Triage -> Pass 2 Dense Burst)", open=False):
                    with gr.Row():
                        t1_p1_fps = gr.Slider(0.5, 6.0, value=2.0, step=0.5, label="Pass 1 Triage FPS")
                        t1_p2_fps = gr.Slider(2.0, 12.0, value=6.0, step=1.0, label="Pass 2 Burst FPS")
                        t1_win_s = gr.Slider(0.5, 5.0, value=2.0, step=0.5, label="Micro-Window (s)")
                    with gr.Row():
                        t1_win_ov = gr.Slider(0.0, 2.0, value=0.5, step=0.25, label="Window Overlap (s)")
                        t1_grid_size = gr.Slider(4, 16, value=9, step=1, label="Pass 1 Grid Size (Tier 0)")
                    with gr.Row():
                        t1_longform = gr.Checkbox(
                            value=False,
                            label="Long-Form Mode (inline shot detect + dedup + VLM cap)",
                        )
                        t1_dedup_thresh = gr.Slider(0.80, 0.99, value=0.92, step=0.01, label="Dedup Similarity")
                        t1_max_vlm = gr.Number(value=0, precision=0, label="Max VLM Calls (0 = unlimited)")

                with gr.Accordion("Tier 1 Options — Visual Exemplars (1–5 reference images)", open=False):
                    with gr.Row():
                        t1_pos_ex = gr.File(label="Positive Exemplars", file_count="multiple", file_types=["image"])
                        t1_neg_ex = gr.File(label="Negative Exemplars (optional)", file_count="multiple", file_types=["image"])

                with gr.Accordion("Tier 2 Options — Saved Classifier (.joblib)", open=False):
                    with gr.Row():
                        t1_clf_dd = gr.Dropdown(
                            choices=_list_classifiers(clf_path),
                            value=None,
                            label="Classifier Path (leave blank for Auto-Distill)",
                            scale=4,
                        )
                        t1_clf_refresh = gr.Button("Refresh", scale=1)
                    with gr.Row():
                        t1_reject = gr.Slider(0.0, 0.5, value=0.15, step=0.05, label="Auto-Reject Below")
                        t1_accept = gr.Slider(0.5, 1.0, value=0.95, step=0.05, label="Auto-Accept Above")

                t1_clf_refresh.click(
                    lambda: gr.update(choices=_list_classifiers(clf_path)),
                    outputs=[t1_clf_dd],
                )

                def _load_t1_preset(label: str | None):
                    if not label:
                        return (gr.update(),) * 21
                    spec = discover_presets(out_path).get(label)
                    if spec is None:
                        return (gr.update(),) * 21
                    ui_anchor, ov_prompt = _split_anchor_for_ui(spec.anchor)
                    clf_choices = _list_classifiers(clf_path)
                    clf_val = spec.tier2.classifier_path if spec.tier2.classifier_path in clf_choices else (
                        str(Path(spec.tier2.classifier_path).resolve())
                        if spec.tier2.classifier_path and Path(spec.tier2.classifier_path).exists()
                        else None
                    )
                    if clf_val and clf_val not in clf_choices:
                        clf_choices.append(clf_val)
                    return (
                        spec.name,
                        spec.description,
                        ui_anchor,
                        ov_prompt,
                        str(spec.resolved_tier()),
                        spec.temporal_mode,
                        spec.sample_fps,
                        spec.verifier.min_confidence,
                        spec.side_by_side_crop,
                        gr.update(choices=clf_choices, value=clf_val),
                        spec.tier2.auto_reject_below,
                        spec.tier2.auto_accept_above,
                        spec.two_pass.enabled,
                        spec.two_pass.pass1_fps,
                        spec.two_pass.pass2_fps,
                        spec.two_pass.window_seconds,
                        spec.two_pass.window_overlap_seconds,
                        spec.two_pass.grid_size,
                        spec.longform.enabled,
                        spec.longform.dedup_similarity_threshold,
                        spec.longform.max_vlm_calls or 0,
                    )

                def _refresh_t1_presets():
                    return gr.update(choices=list(discover_presets(out_path).keys()))

                t1_preset_refresh.click(_refresh_t1_presets, outputs=[t1_preset_dd])
                t1_preset_dd.change(
                    _load_t1_preset,
                    inputs=[t1_preset_dd],
                    outputs=[
                        t1_name, t1_desc, t1_anchor, t1_open_vocab,
                        t1_tier, t1_temporal, t1_fps, t1_min_conf, t1_sbs,
                        t1_clf_dd, t1_reject, t1_accept,
                        t1_two_pass, t1_p1_fps, t1_p2_fps, t1_win_s, t1_win_ov, t1_grid_size,
                        t1_longform, t1_dedup_thresh, t1_max_vlm,
                    ],
                )

                with gr.Row():
                    t1_run_btn = gr.Button("Run Scrub", variant="primary", scale=3)
                    t1_cancel_btn = gr.Button("Cancel / Abort Job", variant="stop", scale=1)
                t1_status = gr.Markdown("")
                t1_table = gr.Dataframe(
                    headers=["Clip ID", "Source Video", "Span (s)", "Dur (s)", "Conf", "Visibility", "Side-by-Side"],
                    interactive=False,
                )
                with gr.Row():
                    t1_clip_dd = gr.Dropdown(label="Select Clip to Preview", choices=[], scale=3)
                    t1_view_mode = gr.Radio(
                        choices=["Side-by-Side", "Normal"],
                        value="Side-by-Side",
                        label="View Mode",
                        scale=1,
                    )
                t1_video = gr.Video(label="Preview Player")
                t1_clip_info = gr.Markdown("")

                def _run_scrub(
                    mode, g_model, g_key, rp_url, rp_model, rp_key,
                    path_text, uploads, name, desc, anchor, ov_prompt,
                    tier_str, temporal, fps, min_conf, sbs, force,
                    tp_enabled, p1_fps, p2_fps, win_s, win_ov, grid_sz,
                    lf_enabled, dedup_thresh, max_vlm,
                    pos_ex_files, neg_ex_files, clf_file, reject_b, accept_a,
                    progress=gr.Progress(track_tqdm=False),
                ):
                    try:
                        cancel_ev = _new_cancel_event()
                        progress(0.0, desc="Resolving input videos...")
                        videos = _resolve_videos(path_text, uploads)
                        if not videos:
                            return (
                                None,
                                "**ERROR:** No valid video files found. Enter a folder/file path or upload a video.",
                                [],
                                gr.update(choices=[], value=None),
                                None,
                                "",
                                gr.update(),
                            )
                        resolved_anchor = _resolve_anchor(anchor, ov_prompt)
                        v_cfg = _build_verifier_config(mode, g_model, g_key, rp_url, rp_model, rp_key, min_conf)
                        target = TargetSpec(
                            name=(name or "target").strip().replace(" ", "_"),
                            description=(desc or name).strip(),
                            anchor=resolved_anchor,
                            temporal_mode=temporal,
                            tier=int(tier_str),
                            sample_fps=float(fps),
                            side_by_side_crop=bool(sbs),
                            exemplars=ExemplarConfig(
                                positive=_resolve_file_list(pos_ex_files),
                                negative=_resolve_file_list(neg_ex_files),
                            ),
                            tier2=Tier2Config(
                                classifier_path=clf_file or None,
                                auto_reject_below=float(reject_b),
                                auto_accept_above=float(accept_a),
                            ),
                            verifier=v_cfg,
                            two_pass=TwoPassConfig(
                                enabled=bool(tp_enabled),
                                pass1_fps=float(p1_fps),
                                pass2_fps=float(p2_fps),
                                window_seconds=float(win_s),
                                window_overlap_seconds=float(win_ov),
                                grid_size=int(grid_sz),
                            ),
                            longform=LongFormConfig(
                                enabled=bool(lf_enabled),
                                dedup_similarity_threshold=float(dedup_thresh),
                                max_vlm_calls=int(max_vlm) if (max_vlm and int(max_vlm) > 0) else None,
                            ),
                        )
                        manifest = run_pipeline(
                            videos=videos,
                            target=target,
                            cache_dir=cache_path,
                            output_dir=out_path,
                            force_extract=bool(force),
                            progress_cb=lambda f, d: progress(f, desc=d),
                            cancel_event=cancel_ev,
                        )
                        rows = _manifest_to_table(manifest)
                        choices = [c.clip_id for c in manifest.clips]
                        first_id = choices[0] if choices else None
                        vpath, info, _ = _pick_clip_video(manifest, first_id, "Side-by-Side" if sbs else "Normal")
                        tp_note = (
                            f" | Two-Pass: `{manifest.pass1_windows_count}` candidate window(s), "
                            f"`{len(manifest.near_misses)}` near-miss(es)"
                            if manifest.two_pass_used
                            else ""
                        )
                        status = (
                            f"**Done!** Run `{manifest.run_id}` | Backend: `{v_cfg.provider}` (`{v_cfg.model}`) | "
                            f"Tracklets: `{manifest.total_tracklets}` (`{manifest.verified_positive_tracklets}` positive)"
                            f"{tp_note} | Clips exported: **`{len(manifest.clips)}`**"
                        )
                        return (
                            manifest,
                            status,
                            rows,
                            gr.update(choices=choices, value=first_id),
                            vpath,
                            info,
                            gr.update(choices=list(discover_presets(out_path).keys())),
                        )
                    except JobCancelledError:
                        return None, "**CANCELLED:** Job aborted by user.", [], gr.update(choices=[], value=None), None, "", gr.update()
                    except Exception as exc:
                        return None, f"**ERROR:** {exc}", [], gr.update(choices=[], value=None), None, "", gr.update()

                t1_run_evt = t1_run_btn.click(
                    _run_scrub,
                    inputs=[
                        backend_mode, gemini_model, gemini_api_key, runpod_url, runpod_model, runpod_api_key,
                        t1_path_input, t1_uploads, t1_name, t1_desc, t1_anchor, t1_open_vocab,
                        t1_tier, t1_temporal, t1_fps, t1_min_conf, t1_sbs, t1_force,
                        t1_two_pass, t1_p1_fps, t1_p2_fps, t1_win_s, t1_win_ov, t1_grid_size,
                        t1_longform, t1_dedup_thresh, t1_max_vlm,
                        t1_pos_ex, t1_neg_ex, t1_clf_dd, t1_reject, t1_accept,
                    ],
                    outputs=[tab1_manifest_state, t1_status, t1_table, t1_clip_dd, t1_video, t1_clip_info, t1_preset_dd],
                    show_progress="full",
                )
                t1_cancel_btn.click(
                    _abort_job,
                    outputs=[t1_status],
                    cancels=[t1_run_evt],
                )

                def _update_t1_preview(manifest: RunManifest | None, clip_id: str | None, view_mode: str):
                    if manifest is None:
                        return None, ""
                    vpath, info, _ = _pick_clip_video(manifest, clip_id, view_mode)
                    return vpath, info

                t1_clip_dd.change(_update_t1_preview, inputs=[tab1_manifest_state, t1_clip_dd, t1_view_mode], outputs=[t1_video, t1_clip_info])
                t1_view_mode.change(_update_t1_preview, inputs=[tab1_manifest_state, t1_clip_dd, t1_view_mode], outputs=[t1_video, t1_clip_info])

            # ---------------- TAB 2: TRAIN TIER 2 CLASSIFIER ----------------
            with gr.Tab("2. Train Tier 2 Classifier (Active Learning)"):
                with gr.Row():
                    t2_preset_dd = gr.Dropdown(
                        choices=list(initial_presets.keys()),
                        value=None,
                        label="Load Target Preset (Recent Runs & Configs)",
                        scale=4,
                    )
                    t2_preset_refresh = gr.Button("Refresh Presets", scale=1)
                with gr.Row():
                    t2_path_input = gr.Textbox(
                        label="Video Folder or File Path(s)",
                        value=default_input_dir,
                        lines=2,
                        scale=2,
                    )
                    t2_uploads = gr.File(label="Or Upload Video(s)", file_count="multiple", file_types=["video"], scale=2)
                with gr.Row():
                    t2_name = gr.Textbox(label="Classifier Name", value="custom_trait")
                    t2_desc = gr.Textbox(label="Description", value="Custom visual characteristic trained with active learning.")
                    t2_anchor = gr.Dropdown(
                        choices=["face", "face_nose", "hands", "hands_fingertips", "full_frame", "open_vocab"],
                        value="face",
                        label="Anchor",
                    )
                    t2_open_vocab = gr.Textbox(label="Open-Vocab Prompt", placeholder="optional")
                    t2_temporal = gr.Radio(choices=["static", "dynamic"], value="static", label="Mode")
                    t2_fps = gr.Slider(0.5, 6.0, value=2.0, step=0.5, label="FPS")

                t2_load_btn = gr.Button("Load / Extract Tracklets", variant="primary")
                t2_stats = gr.Markdown("Load tracklets above to start click-to-label active learning.")
                t2_meta = gr.Markdown("")

                with gr.Row():
                    t2_gallery = gr.Gallery(label="High-Res Candidate Crops", columns=3, height=320)
                    t2_context = gr.Image(label="Context Frame (Lighting / Scene)", type="filepath", height=320)

                with gr.Row():
                    t2_btn_pos = gr.Button("Positive (Yes)", variant="primary")
                    t2_btn_neg = gr.Button("Negative (No)", variant="stop")
                    t2_btn_skip = gr.Button("Skip / Unclear")

                with gr.Row():
                    t2_btn_train = gr.Button("Train Classifier & Pick Uncertain", scale=2)
                    t2_btn_export = gr.Button("Run Full Scrub & Export Clips", variant="primary", scale=2)
                    t2_cancel_btn = gr.Button("Cancel / Abort Job", variant="stop", scale=1)

                t2_status = gr.Markdown("")

                def _t2_stats_str(sess: dict | None) -> str:
                    if not sess:
                        return "No tracklets loaded yet."
                    pos = sum(1 for v in sess["labels"].values() if v == 1)
                    neg = sum(1 for v in sess["labels"].values() if v == 0)
                    rem = len(sess["tracklets"]) - len(sess["labels"]) - len(sess["skipped"])
                    clf: Tier2Classifier | None = sess["classifier"]
                    cinfo = (
                        f"Trained (CV F1={clf.cv_f1:.3f}, P={clf.cv_precision:.3f}, R={clf.cv_recall:.3f})"
                        if clf
                        else "Not trained yet"
                    )
                    return (
                        f"**Target:** `{sess['target'].name}` ({sess['target'].anchor}) | "
                        f"**Embedder:** `{sess['embedder'].name}` | "
                        f"**Pos:** {pos} | **Neg:** {neg} | **Unlabeled:** {rem} | **Classifier:** {cinfo}"
                    )

                def _t2_render(sess: dict | None):
                    if not sess:
                        return [], None, "", _t2_stats_str(None)
                    tid = sess["current_id"]
                    if tid is None:
                        return [], None, "All tracklets reviewed! Train the classifier or run full scrub.", _t2_stats_str(sess)
                    t: Tracklet = sess["tracklets"][sess["id_to_idx"][tid]]
                    crops = [kf.crop_path for kf in t.keyframes if Path(kf.crop_path).exists()]
                    ctx = t.context_path if (t.context_path and Path(t.context_path).exists()) else None
                    meta = (
                        f"`{t.tracklet_id}` | Video: `{Path(t.video_path).name}` | "
                        f"Span: **{t.start_ts:.2f}s – {t.end_ts:.2f}s** ({t.frame_count} samples)"
                    )
                    return crops, ctx, meta, _t2_stats_str(sess)

                def _t2_load(path_text, uploads, name, desc, anchor, ov_prompt, temporal, fps, progress=gr.Progress(track_tqdm=False)):
                    try:
                        cancel_ev = _new_cancel_event()
                        progress(0.02, desc="Finding videos...")
                        videos = _resolve_videos(path_text, uploads)
                        if not videos:
                            return None, "**ERROR:** No valid video files found.", "", [], None
                        resolved_anchor = _resolve_anchor(anchor, ov_prompt)
                        target = TargetSpec(
                            name=(name or "custom_trait").strip().replace(" ", "_"),
                            description=(desc or name).strip(),
                            anchor=resolved_anchor,
                            temporal_mode=temporal,
                            tier=2,
                            sample_fps=float(fps),
                        )
                        all_t: list[Tracklet] = []
                        for idx, vp in enumerate(videos):
                            progress(
                                0.05 + 0.55 * (idx / max(1, len(videos))),
                                desc=f"Extracting tracklets ({idx + 1}/{len(videos)}: {vp.name})...",
                            )
                            all_t.extend(
                                extract_video_tracklets(
                                    vp, target, cache_dir=cache_path, cancel_event=cancel_ev
                                )
                            )
                        obs = [t for t in all_t if t.observable]
                        if not obs:
                            return None, "No observable tracklets found.", "", [], None
                        progress(0.65, desc="Loading embedder...")
                        embedder = create_embedder(target.tier2.embedder, target.tier2.dinov2_model)
                        feat_rows = []
                        for i, t in enumerate(obs):
                            progress(
                                0.70 + 0.28 * (i / max(1, len(obs))),
                                desc=f"Computing embedding {i + 1}/{len(obs)}...",
                            )
                            feat_rows.append(
                                extract_tracklet_feature(
                                    t, embedder,
                                    use_hand_landmarks=target.tier2.use_hand_landmarks,
                                    temporal_mode=target.temporal_mode,
                                )
                            )
                        feats = np.stack(feat_rows, axis=0)
                        progress(1.0, desc=f"Loaded {len(obs)} observable tracklet(s).")
                        sess = {
                            "videos": videos,
                            "target": target,
                            "tracklets": obs,
                            "embedder": embedder,
                            "features": feats,
                            "id_to_idx": {t.tracklet_id: i for i, t in enumerate(obs)},
                            "labels": {},
                            "skipped": set(),
                            "queue": [t.tracklet_id for t in obs],
                            "current_id": obs[0].tracklet_id,
                            "classifier": None,
                        }
                        crops, ctx, meta, stats = _t2_render(sess)
                        return sess, stats, meta, crops, ctx
                    except JobCancelledError:
                        return None, "**CANCELLED:** Tracklet loading aborted by user.", "", [], None
                    except Exception as exc:
                        return None, f"**ERROR:** {exc}", "", [], None

                t2_load_evt = t2_load_btn.click(
                    _t2_load,
                    inputs=[t2_path_input, t2_uploads, t2_name, t2_desc, t2_anchor, t2_open_vocab, t2_temporal, t2_fps],
                    outputs=[tier2_session_state, t2_stats, t2_meta, t2_gallery, t2_context],
                    show_progress="full",
                )

                def _load_t2_preset(label: str | None):
                    if not label:
                        return (gr.update(),) * 6
                    spec = discover_presets(out_path).get(label)
                    if spec is None:
                        return (gr.update(),) * 6
                    ui_anchor, ov_prompt = _split_anchor_for_ui(spec.anchor)
                    return spec.name, spec.description, ui_anchor, ov_prompt, spec.temporal_mode, spec.sample_fps

                t2_preset_refresh.click(
                    lambda: gr.update(choices=list(discover_presets(out_path).keys())),
                    outputs=[t2_preset_dd],
                )
                t2_preset_dd.change(
                    _load_t2_preset,
                    inputs=[t2_preset_dd],
                    outputs=[t2_name, t2_desc, t2_anchor, t2_open_vocab, t2_temporal, t2_fps],
                )

                def _t2_label(sess: dict | None, label: int | None):
                    if not sess:
                        return None, [], None, "", "Load tracklets first."
                    cur = sess["current_id"]
                    if cur is not None:
                        if label is None:
                            sess["skipped"].add(cur)
                        else:
                            sess["labels"][cur] = label
                    done = set(sess["labels"].keys()) | sess["skipped"]
                    nxt = next((tid for tid in sess["queue"] if tid not in done), None)
                    if nxt is None:
                        nxt = next((t.tracklet_id for t in sess["tracklets"] if t.tracklet_id not in done), None)
                    sess["current_id"] = nxt
                    crops, ctx, meta, stats = _t2_render(sess)
                    return sess, crops, ctx, meta, stats

                t2_btn_pos.click(lambda s: _t2_label(s, 1), inputs=[tier2_session_state], outputs=[tier2_session_state, t2_gallery, t2_context, t2_meta, t2_stats])
                t2_btn_neg.click(lambda s: _t2_label(s, 0), inputs=[tier2_session_state], outputs=[tier2_session_state, t2_gallery, t2_context, t2_meta, t2_stats])
                t2_btn_skip.click(lambda s: _t2_label(s, None), inputs=[tier2_session_state], outputs=[tier2_session_state, t2_gallery, t2_context, t2_meta, t2_stats])

                def _t2_train(sess: dict | None):
                    if not sess:
                        return None, "Load tracklets first.", [], None, "", "No tracklets loaded.", gr.update()
                    labels: dict[str, int] = sess["labels"]
                    pos = sum(1 for v in labels.values() if v == 1)
                    neg = sum(1 for v in labels.values() if v == 0)
                    if pos < 2 or neg < 2:
                        crops, ctx, meta, stats = _t2_render(sess)
                        return sess, f"Need at least 2 positive & 2 negative labels (have pos={pos}, neg={neg}).", crops, ctx, meta, stats, gr.update()

                    ids = list(labels.keys())
                    X = sess["features"][[sess["id_to_idx"][i] for i in ids]]
                    y = np.array([labels[i] for i in ids], dtype=np.int32)
                    clf = Tier2Classifier(
                        embedder_name=sess["embedder"].name,
                        use_hand_landmarks=sess["target"].tier2.use_hand_landmarks,
                        temporal_mode=sess["target"].temporal_mode,
                    ).fit(X, y)
                    sess["classifier"] = clf
                    save_file = clf_path / f"{sess['target'].name}.joblib"
                    clf.save(save_file)
                    sess["target"].tier2.classifier_path = str(save_file.resolve())

                    done = set(labels.keys()) | sess["skipped"]
                    unlabeled = [t.tracklet_id for t in sess["tracklets"] if t.tracklet_id not in done]
                    if unlabeled:
                        X_un = sess["features"][[sess["id_to_idx"][i] for i in unlabeled]]
                        ranked = clf.select_uncertain(X_un, unlabeled, k=len(unlabeled))
                        sess["queue"] = ranked
                        sess["current_id"] = ranked[0]

                    msg = (
                        f"Saved `{save_file}` — CV F1={clf.cv_f1:.3f}, Precision={clf.cv_precision:.3f}, Recall={clf.cv_recall:.3f}. "
                        "Queue prioritized by uncertainty for active learning."
                    )
                    crops, ctx, meta, stats = _t2_render(sess)
                    return sess, msg, crops, ctx, meta, stats, gr.update(choices=_list_classifiers(clf_path))

                t2_btn_train.click(
                    _t2_train,
                    inputs=[tier2_session_state],
                    outputs=[tier2_session_state, t2_status, t2_gallery, t2_context, t2_meta, t2_stats, t1_clf_dd],
                    show_progress="full",
                )

                def _t2_export(
                    sess: dict | None,
                    mode,
                    g_model,
                    g_key,
                    rp_url,
                    rp_model,
                    rp_key,
                    progress=gr.Progress(track_tqdm=False),
                ):
                    if not sess or sess.get("classifier") is None:
                        return "Train the Tier 2 classifier first (label >= 2 pos & >= 2 neg)."
                    try:
                        cancel_ev = _new_cancel_event()
                        progress(0.02, desc="Starting Tier 2 full scrub...")
                        v_cfg = _build_verifier_config(mode, g_model, g_key, rp_url, rp_model, rp_key)
                        target: TargetSpec = sess["target"]
                        target.verifier = v_cfg
                        target.tier = 2
                        manifest = run_pipeline(
                            videos=sess["videos"],
                            target=target,
                            cache_dir=cache_path,
                            output_dir=out_path,
                            embedder=sess["embedder"],
                            classifier=sess["classifier"],
                            progress_cb=lambda f, d: progress(f, desc=d),
                            cancel_event=cancel_ev,
                        )
                        lines = [
                            f"**Exported {len(manifest.clips)} clip(s)** (run `{manifest.run_id}`, backend `{v_cfg.provider}`):"
                        ]
                        for c in manifest.clips:
                            sbs = Path(c.side_by_side_clip).name if c.side_by_side_clip else "-"
                            lines.append(f"- `{Path(c.output_clip).name}` | SBS: `{sbs}` ({c.start_ts:.2f}s – {c.end_ts:.2f}s, conf={c.confidence:.2f})")
                        return "\n".join(lines)
                    except JobCancelledError:
                        return "**CANCELLED:** Job aborted by user."
                    except Exception as exc:
                        return f"**ERROR:** {exc}"

                t2_export_evt = t2_btn_export.click(
                    _t2_export,
                    inputs=[tier2_session_state, backend_mode, gemini_model, gemini_api_key, runpod_url, runpod_model, runpod_api_key],
                    outputs=[t2_status],
                    show_progress="full",
                )
                t2_cancel_btn.click(
                    _abort_job,
                    outputs=[t2_status],
                    cancels=[t2_load_evt, t2_export_evt],
                )

            # ---------------- TAB 3: PAST RUNS & CLIP VIEWER ----------------
            with gr.Tab("3. Past Runs & Clip Viewer"):
                with gr.Row():
                    t3_run_dd = gr.Dropdown(
                        choices=_list_runs(out_path),
                        value=_list_runs(out_path)[0] if _list_runs(out_path) else None,
                        label="Saved Run",
                        scale=4,
                    )
                    t3_refresh = gr.Button("Refresh Runs", scale=1)
                t3_summary = gr.Markdown("")
                t3_table = gr.Dataframe(
                    headers=["Clip ID", "Source Video", "Span (s)", "Dur (s)", "Conf", "Visibility", "Side-by-Side"],
                    interactive=False,
                )
                with gr.Row():
                    t3_clip_dd = gr.Dropdown(label="Select Clip", choices=[], scale=3)
                    t3_view_mode = gr.Radio(
                        choices=["Side-by-Side", "Normal"],
                        value="Side-by-Side",
                        label="View Mode",
                        scale=1,
                    )
                with gr.Row():
                    t3_video = gr.Video(label="Clip Player", scale=3)
                    t3_evidence = gr.Gallery(label="Evidence Crops", columns=2, height=300, scale=1)
                t3_clip_info = gr.Markdown("")
                with gr.Accordion("Pass 1 Near-Misses (Recall Audit)", open=False):
                    t3_near_misses = gr.Gallery(
                        label="Top Rejected Pass 1 Crops (audit for brief missed events)",
                        columns=5,
                        height=240,
                    )

                def _near_miss_gallery(manifest: RunManifest) -> list[tuple[str, str]]:
                    items: list[tuple[str, str]] = []
                    for nm in manifest.near_misses:
                        if Path(nm.crop_path).exists():
                            caption = f"{nm.start_ts:.2f}s-{nm.end_ts:.2f}s | s={nm.score:.2f}"
                            items.append((nm.crop_path, caption))
                    return items

                def _load_run(run_id: str | None, view_mode: str):
                    if not run_id:
                        return None, "No saved runs found yet.", [], gr.update(choices=[], value=None), None, "", [], []
                    mpath = out_path / run_id / "manifest.json"
                    if not mpath.exists():
                        return None, f"Manifest not found: `{mpath}`", [], gr.update(choices=[], value=None), None, "", [], []
                    manifest = RunManifest.model_validate_json(mpath.read_text(encoding="utf-8"))
                    tp_note = (
                        f" | **Two-Pass:** `{manifest.pass1_windows_count}` candidate window(s), "
                        f"`{len(manifest.near_misses)}` near-miss(es)"
                        if manifest.two_pass_used
                        else ""
                    )
                    summary = (
                        f"**Run:** `{manifest.run_id}` | **Target:** `{manifest.target_name}` (Tier {manifest.tier_used}, `{manifest.anchor}`) | "
                        f"**Tracklets:** `{manifest.total_tracklets}` (`{manifest.verified_positive_tracklets}` positive)"
                        f"{tp_note} | **Clips:** `{len(manifest.clips)}`"
                    )
                    rows = _manifest_to_table(manifest)
                    choices = [c.clip_id for c in manifest.clips]
                    first_id = choices[0] if choices else None
                    vpath, info, crops = _pick_clip_video(manifest, first_id, view_mode)
                    nm_items = _near_miss_gallery(manifest)
                    return manifest, summary, rows, gr.update(choices=choices, value=first_id), vpath, info, crops, nm_items

                def _refresh_runs(view_mode: str):
                    runs = _list_runs(out_path)
                    first = runs[0] if runs else None
                    manifest, summary, rows, clip_upd, vpath, info, crops, nm_items = _load_run(first, view_mode)
                    return gr.update(choices=runs, value=first), manifest, summary, rows, clip_upd, vpath, info, crops, nm_items

                def _update_t3_preview(manifest: RunManifest | None, clip_id: str | None, view_mode: str):
                    if manifest is None:
                        return None, "", []
                    return _pick_clip_video(manifest, clip_id, view_mode)

                t3_refresh.click(
                    _refresh_runs,
                    inputs=[t3_view_mode],
                    outputs=[t3_run_dd, tab3_manifest_state, t3_summary, t3_table, t3_clip_dd, t3_video, t3_clip_info, t3_evidence, t3_near_misses],
                )
                t3_run_dd.change(
                    _load_run,
                    inputs=[t3_run_dd, t3_view_mode],
                    outputs=[tab3_manifest_state, t3_summary, t3_table, t3_clip_dd, t3_video, t3_clip_info, t3_evidence, t3_near_misses],
                )
                t3_clip_dd.change(
                    _update_t3_preview,
                    inputs=[tab3_manifest_state, t3_clip_dd, t3_view_mode],
                    outputs=[t3_video, t3_clip_info, t3_evidence],
                )
                t3_view_mode.change(
                    _update_t3_preview,
                    inputs=[tab3_manifest_state, t3_clip_dd, t3_view_mode],
                    outputs=[t3_video, t3_clip_info, t3_evidence],
                )

                demo.load(
                    _load_run,
                    inputs=[t3_run_dd, t3_view_mode],
                    outputs=[tab3_manifest_state, t3_summary, t3_table, t3_clip_dd, t3_video, t3_clip_info, t3_evidence, t3_near_misses],
                )

    return demo


def launch_app(
    host: str = "127.0.0.1",
    port: int = 7860,
    share: bool = False,
    cache_dir: str | Path = "cache",
    output_dir: str | Path = "outputs",
    classifiers_dir: str | Path = "classifiers",
) -> None:
    """Launch the full local Vision Scrub Studio web app."""
    demo = build_app(
        cache_dir=cache_dir,
        output_dir=output_dir,
        classifiers_dir=classifiers_dir,
    )
    allowed = [
        str(Path.cwd().resolve()),
        str(Path(cache_dir).resolve()),
        str(Path(output_dir).resolve()),
    ]
    demo.launch(server_name=host, server_port=port, share=share, allowed_paths=allowed)
