# Vision Scrub (`vscrub`)

Modular coarse-to-fine video characteristic scrubbing agent. Given a list of videos and a target characteristic (Tier 0 text, Tier 1 visual exemplars, or Tier 2 lightweight trained classifier), `vscrub` locates exact timestamps and exports frame-accurate `.mp4` clips + a `manifest.json`.

## Quick Start (Local ThinkPad + Gemini API)

```powershell
# 1. Create environment & install core deps (add --extra ml for DINOv2 + Grounding DINO)
uv sync --extra dev
# Or with DINOv2 + Grounding DINO:
# uv sync --extra ml --extra dev

# 2. Configure your Gemini API key
copy .env.example .env
# Edit .env and set GEMINI_API_KEY=...

# 3. Run Tier 0 / Tier 1 / Tier 2 scrubbing on videos
uv run vscrub run --config configs/examples/mole_on_nose.yaml path/to/video1.mp4 path/to/video2.mp4

# 4. Launch the Tier 2 interactive click-to-label Gradio UI (for novel/obscure traits)
uv run vscrub ui --config configs/examples/obscure_hand_pose.yaml path/to/video1.mp4
```

## Switching to Self-Hosted RunPod (RTX 5090 / RTX PRO 6000)

In any target YAML config, switch the verifier block from `gemini` to `openai_compat`:

```yaml
verifier:
  provider: openai_compat
  base_url: http://localhost:8000/v1
  model: mlabonne/gemma-3-27b-it-abliterated # or Qwen/Qwen2.5-VL-32B-Instruct
```

See `deploy/setup_runpod.sh` and `deploy/Dockerfile` for one-command RunPod Blackwell setup.
