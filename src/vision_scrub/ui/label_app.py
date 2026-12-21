from __future__ import annotations

from pathlib import Path
import numpy as np

from vision_scrub.pipeline.embeddings import create_embedder, extract_tracklet_feature
from vision_scrub.pipeline.extractor import extract_video_tracklets
from vision_scrub.pipeline.router import run_pipeline
from vision_scrub.pipeline.tier2_trainer import Tier2Classifier
from vision_scrub.schemas import TargetSpec, Tracklet


def launch_label_ui(
    videos: list[str | Path],
    target: TargetSpec,
    cache_dir: str | Path = "cache",
    output_dir: str | Path = "outputs",
    host: str = "0.0.0.0",
    port: int = 7860,
    share: bool = False,
) -> None:
    """Launch a lightweight Gradio click-to-label + active learning UI for Tier 2."""
    import gradio as gr

    video_paths = [Path(v).resolve() for v in videos]
    all_tracklets: list[Tracklet] = []
    for vp in video_paths:
        all_tracklets.extend(
            extract_video_tracklets(vp, target, cache_dir=cache_dir)
        )
    observable = [t for t in all_tracklets if t.observable]
    if not observable:
        raise RuntimeError("No observable tracklets found in the provided videos.")

    embedder = create_embedder(target.tier2.embedder, target.tier2.dinov2_model)
    features = np.stack(
        [
            extract_tracklet_feature(
                t,
                embedder,
                use_hand_landmarks=target.tier2.use_hand_landmarks,
                temporal_mode=target.temporal_mode,
            )
            for t in observable
        ],
        axis=0,
    )
    id_to_idx = {t.tracklet_id: i for i, t in enumerate(observable)}

    state: dict = {
        "labels": {},  # tracklet_id -> 1 | 0
        "skipped": set(),
        "queue": [t.tracklet_id for t in observable],
        "current_id": observable[0].tracklet_id,
        "classifier": None,
    }

    def _stats_text() -> str:
        pos = sum(1 for v in state["labels"].values() if v == 1)
        neg = sum(1 for v in state["labels"].values() if v == 0)
        rem = len(observable) - len(state["labels"]) - len(state["skipped"])
        clf: Tier2Classifier | None = state["classifier"]
        clf_info = (
            f"Trained (CV F1={clf.cv_f1:.3f}, P={clf.cv_precision:.3f}, R={clf.cv_recall:.3f})"
            if clf
            else "Not trained yet"
        )
        return (
            f"**Target:** `{target.name}` ({target.anchor})  |  "
            f"**Positive:** {pos}  |  **Negative:** {neg}  |  "
            f"**Unlabeled:** {rem}  |  **Classifier:** {clf_info}"
        )

    def _render_tracklet(tid: str | None):
        if tid is None:
            return [], None, "All tracklets reviewed! Train the classifier or run full scrub.", _stats_text()
        t = observable[id_to_idx[tid]]
        gallery = [kf.crop_path for kf in t.keyframes if Path(kf.crop_path).exists()]
        ctx = t.context_path if (t.context_path and Path(t.context_path).exists()) else None
        meta = (
            f"`{t.tracklet_id}` | Video: `{Path(t.video_path).name}` | "
            f"Span: **{t.start_ts:.2f}s – {t.end_ts:.2f}s** ({t.frame_count} samples)"
        )
        return gallery, ctx, meta, _stats_text()

    def _pick_next() -> str | None:
        done = set(state["labels"].keys()) | state["skipped"]
        for tid in state["queue"]:
            if tid not in done:
                return tid
        for t in observable:
            if t.tracklet_id not in done:
                return t.tracklet_id
        return None

    def _apply_label(label: int | None):
        cur = state["current_id"]
        if cur is not None:
            if label is None:
                state["skipped"].add(cur)
            else:
                state["labels"][cur] = label
        nxt = _pick_next()
        state["current_id"] = nxt
        return _render_tracklet(nxt)

    def _train_and_prioritize():
        labels: dict[str, int] = state["labels"]
        pos = sum(1 for v in labels.values() if v == 1)
        neg = sum(1 for v in labels.values() if v == 0)
        if pos < 2 or neg < 2:
            return f"Need at least 2 positive and 2 negative labels to train (have pos={pos}, neg={neg}).", *_render_tracklet(state["current_id"])

        ids = list(labels.keys())
        X = features[[id_to_idx[i] for i in ids]]
        y = np.array([labels[i] for i in ids], dtype=np.int32)
        clf = Tier2Classifier(
            embedder_name=embedder.name,
            use_hand_landmarks=target.tier2.use_hand_landmarks,
            temporal_mode=target.temporal_mode,
        ).fit(X, y)
        state["classifier"] = clf

        save_path = target.tier2.classifier_path or f"classifiers/{target.name}.joblib"
        clf.save(save_path)

        # Prioritize most uncertain unlabeled tracklets for active learning
        done = set(labels.keys()) | state["skipped"]
        unlabeled_ids = [t.tracklet_id for t in observable if t.tracklet_id not in done]
        if unlabeled_ids:
            X_un = features[[id_to_idx[i] for i in unlabeled_ids]]
            ranked = clf.select_uncertain(X_un, unlabeled_ids, k=len(unlabeled_ids))
            state["queue"] = ranked
            state["current_id"] = ranked[0]

        msg = (
            f"Saved Tier 2 classifier to `{save_path}` — "
            f"CV F1={clf.cv_f1:.3f}, Precision={clf.cv_precision:.3f}, Recall={clf.cv_recall:.3f}. "
            "Queue re-ordered by uncertainty for active learning."
        )
        return msg, *_render_tracklet(state["current_id"])

    def _run_export():
        clf: Tier2Classifier | None = state["classifier"]
        if clf is None:
            return "Train the Tier 2 classifier first (or label >=2 pos & >=2 neg)."
        target.tier = 2
        manifest = run_pipeline(
            videos=video_paths,
            target=target,
            cache_dir=cache_dir,
            output_dir=output_dir,
            embedder=embedder,
            classifier=clf,
        )
        lines = [
            f"Exported **{len(manifest.clips)}** clip(s) from {manifest.total_tracklets} tracklets:",
        ]
        for c in manifest.clips:
            lines.append(f"- `{Path(c.output_clip).name}` ({c.start_ts:.2f}s – {c.end_ts:.2f}s, conf={c.confidence:.2f})")
        return "\n".join(lines)

    with gr.Blocks(title=f"Vision Scrub — Tier 2 Labeling ({target.name})") as demo:
        gr.Markdown(f"## Vision Scrub — Tier 2 Active Learning UI\n{target.description}")
        stats_md = gr.Markdown(_stats_text())
        meta_md = gr.Markdown("")

        with gr.Row():
            crops_gallery = gr.Gallery(label="High-Res Candidate Crops", columns=3, height=320)
            ctx_image = gr.Image(label="Context Frame (Lighting / Scene)", type="filepath", height=320)

        with gr.Row():
            btn_pos = gr.Button("Positive (Yes)", variant="primary")
            btn_neg = gr.Button("Negative (No)", variant="stop")
            btn_skip = gr.Button("Skip / Unclear")

        with gr.Row():
            btn_train = gr.Button("Train Classifier & Pick Uncertain")
            btn_export = gr.Button("Run Full Scrub & Export Clips", variant="primary")

        status_md = gr.Markdown("")

        demo.load(
            lambda: _render_tracklet(state["current_id"]),
            outputs=[crops_gallery, ctx_image, meta_md, stats_md],
        )
        btn_pos.click(lambda: _apply_label(1), outputs=[crops_gallery, ctx_image, meta_md, stats_md])
        btn_neg.click(lambda: _apply_label(0), outputs=[crops_gallery, ctx_image, meta_md, stats_md])
        btn_skip.click(lambda: _apply_label(None), outputs=[crops_gallery, ctx_image, meta_md, stats_md])
        btn_train.click(_train_and_prioritize, outputs=[status_md, crops_gallery, ctx_image, meta_md, stats_md])
        btn_export.click(_run_export, outputs=[status_md])

    demo.launch(server_name=host, server_port=port, share=share)
