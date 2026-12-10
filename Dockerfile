# Reproducible Cloud GPU Container (RunPod / Lambda / Prime Intellect 8x H100 / B200)
FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-devel

WORKDIR /workspace/PreTrain

RUN apt-get update && apt-get install -y --no-install-recommends \
    git tmux curl ca-certificates && \
    rm -rf /var/lib/apt/lists/*

COPY pyproject.toml requirements.txt ./
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt wandb && \
    pip install --no-cache-dir flash-attn --no-build-isolation || true

COPY . .
RUN pip install --no-cache-dir -e . --no-deps

CMD ["bash"]
