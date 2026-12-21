#!/usr/bin/env bash
set -euo pipefail

echo "=== Vision Scrub — RunPod Blackwell Setup ==="

if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader
  COMPUTE_CAP="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n1 | tr -d ' ')"
  CUDA_VER="$(nvidia-smi | grep -oE 'CUDA Version: [0-9]+\.[0-9]+' | awk '{print $3}' || echo 'unknown')"
  echo "Detected CUDA Version: ${CUDA_VER} | Compute Capability: ${COMPUTE_CAP}"
  if [[ "${COMPUTE_CAP}" == "12.0" ]]; then
    CUDA_MAJOR="$(echo "${CUDA_VER}" | cut -d. -f1)"
    CUDA_MINOR="$(echo "${CUDA_VER}" | cut -d. -f2)"
    if [[ "${CUDA_MAJOR}" -lt 12 || ( "${CUDA_MAJOR}" -eq 12 && "${CUDA_MINOR}" -lt 8 ) ]]; then
      echo "WARNING: Blackwell GPU (sm_120: RTX 5090 / RTX PRO 6000) requires CUDA 12.8+ and PyTorch 2.7+!"
    fi
  fi
else
  echo "WARNING: nvidia-smi not found (CPU mode)."
fi

# Persistent dirs on RunPod Network Volume
mkdir -p /workspace/vision_cache /workspace/vision_outputs /workspace/vision_classifiers /workspace/hf_cache
export HF_HOME=/workspace/hf_cache

# Ensure ffmpeg is installed
if ! command -v ffmpeg >/dev/null 2>&1; then
  apt-get update && apt-get install -y --no-install-recommends ffmpeg libgl1 libglib2.0-0
fi

# Install uv if missing
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

# Install vision-scrub with full ML extras (DINOv2 + Grounding DINO)
uv sync --extra ml --extra dev

cat <<'EOF'

=== Setup Complete ===

1) Start local vLLM verifier (example for RTX 5090 32GB or RTX PRO 6000 96GB):
   # RTX 5090 (32GB) - quantized 27B/32B:
   vllm serve mlabonne/gemma-3-27b-it-abliterated --quantization fp8 --max-model-len 8192 --gpu-memory-utilization 0.80 --port 8000
   # OR Qwen2.5-VL-32B:
   vllm serve Qwen/Qwen2.5-VL-32B-Instruct-AWQ --max-model-len 8192 --gpu-memory-utilization 0.80 --port 8000

   # RTX PRO 6000 Blackwell (96GB) - full precision:
   vllm serve mlabonne/gemma-3-27b-it-abliterated --dtype bfloat16 --max-model-len 8192 --gpu-memory-utilization 0.85 --port 8000

2) Verify vision-tower + JSON output BEFORE running a batch:
   uv run vscrub health --config configs/examples/mole_on_nose.yaml

3) Launch Vision Scrub Studio (expose RunPod HTTP port 7860) or run CLI directly:
   uv run vscrub app --host 0.0.0.0 --port 7860 --cache-dir /workspace/vision_cache --output-dir /workspace/vision_outputs --classifiers-dir /workspace/vision_classifiers
   uv run vscrub run --config configs/examples/mole_on_nose.yaml --cache-dir /workspace/vision_cache --output-dir /workspace/vision_outputs /workspace/videos/*.mp4
EOF
