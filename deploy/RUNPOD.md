# RunPod Blackwell Deployment Guide (`vision-scrub`)

This image bundles **`vllm/vllm-openai:latest`** (Blackwell CUDA 12.8+ ready), **`ffmpeg`**, **`DINOv2` + `Grounding DINO`**, and **Vision Scrub Studio** (Gradio) in one container. System Python runs `vLLM`, while Vision Scrub runs isolated in `/app/.venv` via `uv`.

---

## 1. Build the Image (No Local Docker Needed)

Because Docker isn't installed on the ThinkPad, use the included GitHub Actions workflow ([build-runpod-image.yml](../.github/workflows/build-runpod-image.yml)):

1. Push this repository to GitHub (private or public).
2. Go to **Actions → Build RunPod Docker Image → Run workflow**.
3. Wait for it to finish. Your image will be published to:
   ```text
   ghcr.io/<your-github-username>/vision-scrub-runpod:latest
   ```
   *(If the repo is private, create a GitHub Classic Token with `read:packages` and add it as Container Registry Credentials in RunPod.)*

---

## 2. Create the RunPod Pod Template

| Field | Value |
| :--- | :--- |
| **Container Image** | `ghcr.io/<your-github-username>/vision-scrub-runpod:latest` |
| **Container Disk** | `40 GB` |
| **Volume Disk (Persistent)** | `80–150 GB` mounted at `/workspace` (stores model weights, tracklet cache, `.joblib` classifiers, and exported clips) |
| **Expose HTTP Ports** | `7860,8000` (`7860` = Vision Scrub Studio UI, `8000` = vLLM API) |
| **Expose TCP Ports** | `22` (SSH) |
| **Recommended GPU** | **RTX 5090 (32 GB)** *(sweet spot)* or **RTX PRO 6000 Blackwell (96 GB)** *(full precision / 72B)* |

### Environment Variables

#### Option A — RTX 5090 (32 GB, quantized 27B/32B)
```text
START_VLLM=true
VLLM_MODEL=mlabonne/gemma-3-27b-it-abliterated
VLLM_MAX_MODEL_LEN=8192
VLLM_GPU_MEM=0.80
VLLM_EXTRA_ARGS=--quantization fp8
HF_TOKEN=<your_hf_token_if_gated>
```
*(Or swap `VLLM_MODEL=Qwen/Qwen2.5-VL-32B-Instruct-AWQ` and omit `--quantization fp8`.)*

#### Option B — RTX PRO 6000 Blackwell (96 GB, full BF16 / 72B)
```text
START_VLLM=true
VLLM_MODEL=mlabonne/gemma-3-27b-it-abliterated
VLLM_MAX_MODEL_LEN=8192
VLLM_GPU_MEM=0.85
VLLM_EXTRA_ARGS=--dtype bfloat16
HF_TOKEN=<your_hf_token_if_gated>
```

---

## 3. Use It (Two Ways)

### Way 1 — Directly in the Pod Browser UI (Fastest)
1. Click **Connect → HTTP Service [Port 7860]** in RunPod.
2. In **Verifier Backend**, switch to **Dedicated RunPod Pod (vLLM)**.
3. Set Endpoint URL to `http://127.0.0.1:8000/v1` and click **Test Connection (Health Check)**. *(Wait ~1–3 minutes on first boot while `/workspace/vllm.log` finishes loading weights.)*
4. Upload videos (or point to `/workspace/videos`) and run Tier 0 / 1 / 2 with hardware **`h264_nvenc`** side-by-side clip export.

### Way 2 — Local ThinkPad UI → Remote RunPod GPU Verifier
1. Run `uv run vscrub app` on your ThinkPad.
2. Switch **Verifier Backend** to **Dedicated RunPod Pod (vLLM)**.
3. Set Endpoint URL to `https://<pod-id>-8000.proxy.runpod.net/v1`.
4. Click **Test Connection (Health Check)** to verify vision-tower + JSON output.

### Checking vLLM Logs on the Pod
```bash
tail -f /workspace/vllm.log
```
