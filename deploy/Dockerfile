# Blackwell-ready (CUDA 12.8+ / vLLM prebuilt) image for RTX 5090 & RTX PRO 6000 RunPod pods.
# System Python runs vLLM; Vision Scrub runs isolated inside /app/.venv via uv.
FROM vllm/vllm-openai:latest

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/workspace/hf_cache \
    PATH="/root/.local/bin:${PATH}"

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libgl1 \
    libglib2.0-0 \
    curl \
    git \
    openssh-server \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /var/run/sshd

RUN curl -LsSf https://astral.sh/uv/install.sh | sh

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
COPY configs ./configs
COPY deploy ./deploy

RUN chmod +x /app/deploy/*.sh && uv sync --extra ml --no-dev

EXPOSE 7860 8000 22

ENTRYPOINT ["/app/deploy/entrypoint.sh"]
CMD []
