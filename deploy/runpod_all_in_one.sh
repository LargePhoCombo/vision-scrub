#!/usr/bin/env bash
set -euo pipefail

echo "=== Vision Scrub — All-in-One RunPod GPU Bootstrap ==="
mkdir -p /workspace/llama_bin /workspace/llama_cache /workspace/hf_cache \
         /workspace/vision_cache /workspace/vision_outputs /workspace/vision_classifiers /workspace/videos

export HF_HOME=/workspace/hf_cache
export LLAMA_CACHE=/workspace/llama_cache
export DEFAULT_BACKEND=runpod
export VLLM_BASE_URL=http://127.0.0.1:8000/v1
export VLLM_MODEL="${VLLM_MODEL:-unseen-gemma-4-26b}"
export VLLM_API_KEY="${VLLM_API_KEY:-EMPTY}"
export PATH="$HOME/.local/bin:${PATH}"

LLAMA_TAG="${LLAMA_TAG:-b13581}"
LLAMA_URL="https://github.com/ggml-org/llama.cpp/releases/download/${LLAMA_TAG}/llama-${LLAMA_TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz"
CUDART_URL="https://github.com/ggml-org/llama.cpp/releases/download/${LLAMA_TAG}/cudart-llama-${LLAMA_TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz"

# 1. Install prebuilt CUDA 12.8 llama-server into persistent /workspace/llama_bin
LLAMA_SERVER="$(find /workspace/llama_bin -maxdepth 3 -type f -name 'llama-server' 2>/dev/null | head -n1 || true)"
if [[ -z "${LLAMA_SERVER}" ]]; then
  echo "Downloading llama.cpp CUDA 12.8 binaries (${LLAMA_TAG}) ..."
  curl -L --fail --retry 3 "${LLAMA_URL}" -o /tmp/llama.tar.gz
  curl -L --fail --retry 3 "${CUDART_URL}" -o /tmp/cudart.tar.gz
  tar -xzf /tmp/llama.tar.gz -C /workspace/llama_bin
  tar -xzf /tmp/cudart.tar.gz -C /workspace/llama_bin
  rm -f /tmp/llama.tar.gz /tmp/cudart.tar.gz
  LLAMA_SERVER="$(find /workspace/llama_bin -maxdepth 3 -type f -name 'llama-server' | head -n1)"
  chmod +x "${LLAMA_SERVER}"
fi

LLAMA_DIR="$(dirname "${LLAMA_SERVER}")"
EXTRA_LIBS="$(find /workspace/llama_bin -maxdepth 3 -type f -name '*.so*' -exec dirname {} \; | sort -u | paste -sd: -)"
export LD_LIBRARY_PATH="${LLAMA_DIR}:${EXTRA_LIBS}:${LD_LIBRARY_PATH:-}"

# 2. Install uv and sync vision-scrub (with GPU-enabled torch/transformers)
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:${PATH}"
fi

cd /workspace/vision-scrub
uv sync --extra ml --no-dev
uv run --no-sync python -c "import torch; print('PyTorch:', torch.__version__, '| CUDA available:', torch.cuda.is_available())"

# 3. Start llama-server in background (serves Q6_K + vision mmproj on :8000)
HF_REPO_QUANT="${HF_REPO_QUANT:-Jommarn/UNSEEN_Gemma_4_26B_NSFW-GGUF:Q6_K}"
echo "Starting llama-server (${HF_REPO_QUANT}) on port 8000 -> /workspace/llama.log"
nohup "${LLAMA_SERVER}" \
  -hf "${HF_REPO_QUANT}" \
  --host 0.0.0.0 \
  --port 8000 \
  -ngl 99 \
  -c "${LLAMA_CTX:-8192}" \
  --alias "${VLLM_MODEL}" \
  > /workspace/llama.log 2>&1 &

# 4. Launch Vision Scrub Studio UI on :7860 (foreground)
echo "Launching Vision Scrub Studio on http://0.0.0.0:7860 ..."
exec uv run --no-sync vscrub app \
  --host 0.0.0.0 \
  --port 7860 \
  --cache-dir /workspace/vision_cache \
  --output-dir /workspace/vision_outputs \
  --classifiers-dir /workspace/vision_classifiers
