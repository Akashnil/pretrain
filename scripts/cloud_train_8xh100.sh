#!/usr/bin/env bash
# Production 8-GPU Cloud Launcher (`torchrun` DDP) with Optional Auto-Shutdown Guard
# Usage: bash scripts/cloud_train_8xh100.sh configs/stage3_810m_8xh100.yaml
set -euo pipefail

CONFIG_PATH="${1:-configs/stage3_810m_8xh100.yaml}"
NUM_GPUS="${NUM_GPUS:-8}"

echo "Launching ${NUM_GPUS}-GPU distributed pre-training with config: ${CONFIG_PATH}"
torchrun --standalone --nproc_per_node="${NUM_GPUS}" train.py --config "${CONFIG_PATH}" --resume auto

MODEL_OUT="$(python -c "import yaml; print(yaml.safe_load(open('${CONFIG_PATH}'))['output_dir'] + '/final_model')")"
python eval.py --model "${MODEL_OUT}" --compare-gpt2 --compare-gpt2-medium

# Uncomment below on RunPod if you want automatic pod billing stop on completion:
# if command -v runpodctl &>/dev/null && [ -n "${RUNPOD_POD_ID:-}" ]; then
#     runpodctl stop pod "${RUNPOD_POD_ID}"
# fi
