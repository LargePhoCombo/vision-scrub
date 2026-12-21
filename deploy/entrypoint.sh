#!/usr/bin/env bash
set -euo pipefail

echo "=== Vision Scrub — RunPod Startup ==="

# Start SSH server when PUBLIC_KEY is provided (standard RunPod SSH support)
if [[ -n "${PUBLIC_KEY:-}" ]]; then
  mkdir -p /root/.ssh
  chmod 700 /root/.ssh
  echo "${PUBLIC_KEY}" >> /root/.ssh/authorized_keys
  chmod 600 /root/.ssh/authorized_keys
  service ssh start || true
fi

# Persistent workspace directories on RunPod Network Volume
mkdir -p /workspace/vision_cache /workspace/vision_outputs /workspace/vision_classifiers /workspace/hf_cache /workspace/videos
export HF_HOME=/workspace/hf_cache
export VLLM_BASE_URL="${VLLM_BASE_URL:-http://127.0.0.1:8000/v1}"
export VLLM_MODEL="${VLLM_MODEL:-mlabonne/gemma-3-27b-it-abliterated}"
export VLLM_API_KEY="${VLLM_API_KEY:-EMPTY}"

START_VLLM="${START_VLLM:-true}"
if [[ "${START_VLLM}" == "true" ]]; then
  echo "Starting vLLM in background: model=${VLLM_MODEL} port=8000"
  echo "Logs: /workspace/vllm.log"
  # shellcheck disable=SC2086
  vllm serve "${VLLM_MODEL}" \
    --host 0.0.0.0 \
    --port 8000 \
    --max-model-len "${VLLM_MAX_MODEL_LEN:-8192}" \
    --gpu-memory-utilization "${VLLM_GPU_MEM:-0.80}" \
    ${VLLM_EXTRA_ARGS:-} \
    > /workspace/vllm.log 2>&1 &
else
  echo "START_VLLM=${START_VLLM}; skipping local vLLM startup."
fi

echo "Launching Vision Scrub Studio on http://0.0.0.0:7860 ..."
exec uv run --no-sync vscrub app \
  --host 0.0.0.0 \
  --port 7860 \
  --cache-dir /workspace/vision_cache \
  --output-dir /workspace/vision_outputs \
  --classifiers-dir /workspace/vision_classifiers
