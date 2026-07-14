#!/usr/bin/env bash
# Install official Pointcept/PTv3 baseline assets on the 4090 server.
# This intentionally does not copy or register GGA files.

set -euo pipefail

POINTCEPT_ROOT="${POINTCEPT_ROOT:-/root/Pointcept}"
DATA_SRC="${DATA_SRC:-/root/rivermind-data/processed}"
PATCH_SRC="${PATCH_SRC:-/root/ptv3_baseline}"
EXPECTED_ROOMS="${EXPECTED_ROOMS:-272}"

echo "== Official PTv3 baseline setup =="
echo "POINTCEPT_ROOT=${POINTCEPT_ROOT}"
echo "DATA_SRC=${DATA_SRC}"

cd /root
if [ ! -d "${POINTCEPT_ROOT}" ]; then
  git clone https://github.com/Pointcept/Pointcept.git "${POINTCEPT_ROOT}"
fi

cd "${POINTCEPT_ROOT}"
python3 -m pip install -U pip "setuptools<82" wheel ninja
export PYTHONPATH="${POINTCEPT_ROOT}:${PYTHONPATH:-}"

# Dependencies used by Pointcept/PTv3. Keep best-effort fallbacks because
# gpuhome images can differ.
python3 -m pip install spconv-cu128 || python3 -m pip install spconv-cu118
python3 - <<'PY' || python3 -m pip install torch-scatter
import torch_scatter
print("torch_scatter OK")
PY

if [ -d "libs/pointops" ]; then
  (cd libs/pointops && python3 setup.py install)
fi

# FlashAttention is part of the official PTv3 fast path. If it fails, the
# baseline can still run more slowly depending on the config, but record it.
python3 -m pip install flash-attn --no-build-isolation || echo "WARNING: flash-attn install failed"

mkdir -p "${PATCH_SRC}"
if [ -f "${PATCH_SRC}/convert_s3dis_pointcept.py" ]; then
  python3 "${PATCH_SRC}/convert_s3dis_pointcept.py" \
    --src "${DATA_SRC}" \
    --dst "${POINTCEPT_ROOT}/data/s3dis" \
    --expected-rooms "${EXPECTED_ROOMS}"
else
  echo "ERROR: missing ${PATCH_SRC}/convert_s3dis_pointcept.py"
  exit 2
fi

echo "== Verifying official S3DIS PTv3 config =="
find configs -path "*s3dis*" -name "semseg-pt-v3m1-0-rpe.py" -print
find configs -path "*s3dis*" -name "semseg-pt-v3m1-1-rpe.py" -print

echo "Baseline setup complete."
echo "Run:"
echo "  bash ${PATCH_SRC}/run_ptv3_official_baseline.sh"
