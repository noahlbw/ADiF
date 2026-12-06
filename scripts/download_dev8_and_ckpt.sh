#!/usr/bin/env bash
# ==============================================================================
# High-Speed 16-Connection Resumable aria2c Downloader for BEHAVIOR Dev-8
# Skips already-completed model-best.pt (13GB) and accelerates dataset parts via hf-mirror!
# ==============================================================================
set -euo pipefail
source /root/siton-data-95873922dc054c44bdb7101cec2c70bb/3D/adif/code/ADiF/scripts/env_h200_paths.sh

HF_BASE="${HF_ENDPOINT:-https://hf-mirror.com}"
CKPT_DIR="${ADIF_PERSIST_ROOT}/checkpoints/PointWorld_models/large-droid+behavior"
PKG_DIR="${ADIF_PERSIST_ROOT}/datasets/behavior_packages"
RAW_DIR="${ADIF_PERSIST_ROOT}/datasets/behavior_raw"
ENV_BIN="${ADIF_PERSIST_ROOT}/envs/pointworld-env/bin"
export PATH="${ENV_BIN}:${PATH}"

mkdir -p "${CKPT_DIR}" "${PKG_DIR}" "${RAW_DIR}"

dl_aria() {
  local url="$1"
  local out="$2"
  local dir
  local base
  dir="$(dirname "${out}")"
  base="$(basename "${out}")"
  mkdir -p "${dir}"
  echo "[$(date '+%H:%M:%S')] aria2c (16x) ${base} <- ${url}"
  aria2c -x 16 -s 16 -k 4M -c --disable-ipv6=true --allow-overwrite=true \
    --max-tries=10 --retry-wait=5 --connect-timeout=20 --summary-interval=15 \
    -d "${dir}" -o "${base}" "${url}"
  echo "[$(date '+%H:%M:%S')] DONE ${base} ($(du -h "${out}" | awk '{print $1}'))"
}

# 1. Verify model-best.pt exists & complete (13038715866 bytes)
CKPT_FILE="${CKPT_DIR}/model-best.pt"
if [ ! -f "${CKPT_FILE}" ] || [ "$(stat -c%s "${CKPT_FILE}")" -lt 13000000000 ]; then
  dl_aria "${HF_BASE}/nvidia/PointWorld_models/resolve/main/large-droid+behavior/model-best.pt" "${CKPT_FILE}"
else
  echo "[OK] model-best.pt already complete ($(stat -c%s "${CKPT_FILE}") bytes)"
fi

# 2. Priority: Finish task-0000 (1.66GB) and immediately extract so E0/E1 can start!
dl_aria \
  "${HF_BASE}/datasets/nvidia/PointWorld-BEHAVIOR/resolve/main/behavior/flows/task-0000/package.tar.zst.part-0000" \
  "${PKG_DIR}/behavior/flows/task-0000/package.tar.zst.part-0000"

echo "=== Extracting task-0000 immediately ==="
bash "${PKG_DIR}/recover_dataset_from_parts.sh" \
  --packages "${PKG_DIR}" \
  --out "${RAW_DIR}" \
  --include-prefix "behavior/flows/task-0000" \
  --no-empty-dirs || true

# 3. Continue downloading task-0001..task-0007 (small tasks first so Dev-8 grows quickly!)
TASKS_ORDERED=(
  "task-0006/package.tar.zst.part-0000"
  "task-0006/package.tar.zst.part-0001"
  "task-0001/package.tar.zst.part-0000"
  "task-0001/package.tar.zst.part-0001"
  "task-0005/package.tar.zst.part-0000"
  "task-0005/package.tar.zst.part-0001"
  "task-0005/package.tar.zst.part-0002"
  "task-0002/package.tar.zst.part-0000"
  "task-0002/package.tar.zst.part-0001"
  "task-0002/package.tar.zst.part-0002"
  "task-0002/package.tar.zst.part-0003"
  "task-0007/package.tar.zst.part-0000"
  "task-0007/package.tar.zst.part-0001"
  "task-0007/package.tar.zst.part-0002"
  "task-0007/package.tar.zst.part-0003"
  "task-0003/package.tar.zst.part-0000"
  "task-0003/package.tar.zst.part-0001"
  "task-0003/package.tar.zst.part-0002"
  "task-0003/package.tar.zst.part-0003"
  "task-0003/package.tar.zst.part-0004"
  "task-0004/package.tar.zst.part-0000"
  "task-0004/package.tar.zst.part-0001"
  "task-0004/package.tar.zst.part-0002"
  "task-0004/package.tar.zst.part-0003"
  "task-0004/package.tar.zst.part-0004"
  "task-0004/package.tar.zst.part-0005"
)

for rel in "${TASKS_ORDERED[@]}"; do
  dl_aria "${HF_BASE}/datasets/nvidia/PointWorld-BEHAVIOR/resolve/main/behavior/flows/${rel}" "${PKG_DIR}/behavior/flows/${rel}"
done

echo "=== Extracting all Dev-8 tasks ==="
bash "${PKG_DIR}/recover_dataset_from_parts.sh" \
  --packages "${PKG_DIR}" \
  --out "${RAW_DIR}" \
  --no-empty-dirs

echo "=== ALL DEV-8 DOWNLOADS & EXTRACTION COMPLETE ==="
