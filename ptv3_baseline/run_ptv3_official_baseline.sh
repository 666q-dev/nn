#!/usr/bin/env bash
# Run official Pointcept PTv3 S3DIS Area 5 baseline before any GGA experiment.

set -euo pipefail

POINTCEPT_ROOT="${POINTCEPT_ROOT:-/root/Pointcept}"
EXP_NAME="${EXP_NAME:-semseg-pt-v3m1-0-rpe-area5-baseline}"
GPUS="${GPUS:-1}"

cd "${POINTCEPT_ROOT}"

export PYTHONPATH="${POINTCEPT_ROOT}:${PYTHONPATH:-}"

CONFIG_PATH="$(find configs -path "*s3dis*" -name "semseg-pt-v3m1-1-rpe.py" | head -n 1)"
if [ -z "${CONFIG_PATH}" ]; then
  CONFIG_PATH="$(find configs -path "*s3dis*" -name "semseg-pt-v3m1-0-rpe.py" | head -n 1)"
fi
if [ -z "${CONFIG_PATH}" ]; then
  CONFIG_PATH="$(find configs -path "*s3dis*" -name "semseg-pt-v3m1-0-base.py" | head -n 1)"
fi
if [ -z "${CONFIG_PATH}" ]; then
  echo "ERROR: official S3DIS PTv3 config not found"
  echo "Check Pointcept version or list configs with: find configs -path '*s3dis*' -type f"
  exit 2
fi

echo "Using config: ${CONFIG_PATH}"
echo "Experiment: ${EXP_NAME}"

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" python3 tools/train.py --config-file "${CONFIG_PATH}" --num-gpus "${GPUS}"
