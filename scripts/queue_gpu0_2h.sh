#!/usr/bin/env bash
# ==============================================================================
# Autonomous 2-Hour GPU 0 Experiment Queue + Background Dev-8 WDS Builder
# Runs:
#   [CPU Parallel] Wait for Dev-8 download (PID 793680) -> Integrity Check ->
#                  Official Manifest Split -> Build `behavior_dev8_wds`
#   [GPU 0 Queue]  Wait for current E1 t0 Showdown (PID 842217) ->
#                  Stage 2A: E2/E3 Full 6-Method Probabilistic Showdown (t0) ->
#                  Stage 2B: Dev-8 E0 Baseline + E1 Scaled Showdown (8 tasks)
# ==============================================================================
set -uo pipefail
source /root/siton-data-95873922dc054c44bdb7101cec2c70bb/3D/adif/code/ADiF/scripts/env_h200_paths.sh

PY="${ADIF_PERSIST_ROOT}/envs/pw_venv/bin/python"
PW_CKPT="${ADIF_PERSIST_ROOT}/checkpoints/PointWorld_models/large-droid+behavior/model-best.pt"
PW_DATA_REPO="${ADIF_PERSIST_ROOT}/code/PointWorld_data"
RAW_BEH="${ADIF_PERSIST_ROOT}/datasets/behavior_raw"
WDS_T0="${ADIF_WDS_ROOT}/behavior_t0_wds"
WDS_DEV8="${ADIF_WDS_ROOT}/behavior_dev8_wds"
LOG_E1="${ADIF_PERSIST_ROOT}/logs/gpu0_e0_e1"
LOG_E2="${ADIF_PERSIST_ROOT}/logs/gpu0_e2_e3"
LOG_DEV8="${ADIF_PERSIST_ROOT}/logs/gpu0_dev8_e0_e1"
mkdir -p "${LOG_E2}" "${LOG_DEV8}" "${ADIF_PERSIST_ROOT}/manifests"

E1_PID="${1:-842217}"
DL_PID="${2:-793680}"
DEV8_DONE_FLAG="${WDS_DEV8}/.dev8_ready"

# ------------------------------------------------------------------------------
# 1. Spawn CPU-only Dev-8 WDS conversion in background after download completes
# ------------------------------------------------------------------------------
build_dev8_wds() {
  echo "[CPU-Dev8 $(date +%H:%M:%S)] Waiting for download PID=${DL_PID}..."
  while kill -0 "${DL_PID}" 2>/dev/null; do
    sleep 20
  done
  echo "[CPU-Dev8 $(date +%H:%M:%S)] Download finished! Counting extracted HDF5 files..."
  find "${RAW_BEH}" -name "*.hdf5" | wc -l

  RAW_BEH_H5="$(dirname "$(find "${RAW_BEH}" -name 'task-0000' -type d | head -n 1)")"
  PAPER_MANIFEST="$(find "${PW_DATA_REPO}" "${POINTWORLD_ROOT}" -name '*behavior*manifest*.json' -o -name '*behavior*split*.json' 2>/dev/null | head -n 1)"
  echo "[CPU-Dev8 $(date +%H:%M:%S)] RAW_BEH_H5=${RAW_BEH_H5} | PAPER_MANIFEST=${PAPER_MANIFEST}"

  if [ ! -f "${DEV8_DONE_FLAG}" ] && [ -n "${RAW_BEH_H5}" ]; then
    echo "[CPU-Dev8 $(date +%H:%M:%S)] Running data_integrity_check.py (--fastmode)..."
    cd "${PW_DATA_REPO}"
    "${PY}" data_integrity_check.py \
      --input_dir "${RAW_BEH_H5}" \
      --num_mp_workers 16 \
      --fastmode \
      --output_file "${ADIF_PERSIST_ROOT}/manifests/dev8_integrity_check.json" || true

    echo "[CPU-Dev8 $(date +%H:%M:%S)] Running manifest_mapper.py (official paper split)..."
    cd "${ADIF_CODE_ROOT}"
    export PYTHONPATH="${ADIF_CODE_ROOT}:${POINTWORLD_ROOT}:${PYTHONPATH:-}"
    "${PY}" -m adif.data_tools.manifest_mapper \
      --h5_root "${RAW_BEH_H5}" \
      --paper_manifest "${PAPER_MANIFEST}" \
      --output_manifest "${ADIF_PERSIST_ROOT}/manifests/dev8_manifest.json" \
      --report_json "${ADIF_PERSIST_ROOT}/manifests/dev8_manifest_report.json" || true

    echo "[CPU-Dev8 $(date +%H:%M:%S)] Converting all Dev-8 tasks to WDS -> ${WDS_DEV8}..."
    cd "${PW_DATA_REPO}"
    "${PY}" convert_wds.py \
      --domain behavior \
      --input_dir "${RAW_BEH_H5}" \
      --output_dir "${WDS_DEV8}" \
      --integrity_check_file "${ADIF_PERSIST_ROOT}/manifests/dev8_integrity_check.json" \
      --manifest "${ADIF_PERSIST_ROOT}/manifests/dev8_manifest.json" && touch "${DEV8_DONE_FLAG}"
    echo "[CPU-Dev8 $(date +%H:%M:%S)] Dev-8 WDS build finished (flag=${DEV8_DONE_FLAG})."
  else
    echo "[CPU-Dev8 $(date +%H:%M:%S)] Dev-8 WDS already ready."
  fi
}

build_dev8_wds > "${LOG_DEV8}/build_dev8_wds.log" 2>&1 &
CPU_BUILD_PID=$!
echo "[Queue $(date +%H:%M:%S)] Launched CPU Dev-8 WDS builder PID=${CPU_BUILD_PID}"

# ------------------------------------------------------------------------------
# 2. Wait for currently running E1 t0 Showdown (PID 842217) on GPU 0
# ------------------------------------------------------------------------------
echo "[Queue $(date +%H:%M:%S)] Waiting for active GPU 0 E1 t0 Showdown PID=${E1_PID}..."
while kill -0 "${E1_PID}" 2>/dev/null; do
  sleep 20
done
echo "[Queue $(date +%H:%M:%S)] E1 t0 Showdown completed! Starting Stage 2A (E2/E3 Probabilistic Showdown)..."

cd "${POINTWORLD_ROOT}"
export PYTHONPATH="${ADIF_CODE_ROOT}:${POINTWORLD_ROOT}:${PYTHONPATH:-}"
export WANDB_MODE=disabled

DET_CKPT="${LOG_E1}/e1_adif_det_s42_adif_head_best.pt"
if [ ! -f "${DET_CKPT}" ]; then
  DET_CKPT="$(ls -t "${LOG_E1}"/e1_adif_det_s42_adif_head_*.pt 2>/dev/null | head -n 1 || true)"
fi
echo "[Queue] Using frozen E1 center checkpoint: ${DET_CKPT}"

# ------------------------------------------------------------------------------
# 3. Stage 2A: E2/E3 Equal-256D-Budget Probabilistic Showdown on behavior_t0_wds
# ------------------------------------------------------------------------------
run_e2_variant() {
  local stoch_var="$1"
  local name="e2_${stoch_var}_s42"
  echo "=================================================================="
  echo "[E2/E3 $(date +%H:%M:%S)] Training ${name} on GPU 0 (800 steps, bs=8, S=6)"
  echo "=================================================================="
  CUDA_VISIBLE_DEVICES=0 "${PY}" "${ADIF_CODE_ROOT}/train_adif.py" \
    --pointworld_root="${POINTWORLD_ROOT}" \
    --model_path="${PW_CKPT}" \
    --det_head_ckpt="${DET_CKPT}" \
    --domains=behavior \
    --data_dirs="${WDS_T0}" \
    --norm_stats_path="stats/droid_behavior" \
    --distributed=false \
    --batch_size=8 \
    --base_lr=3e-4 \
    --max_train_steps=800 \
    --eval_freq=400 \
    --num_eval_batches=30 \
    --seed=42 \
    --log_dir="${LOG_E2}" \
    --exp_name="${name}" \
    --adif_stage=e2_e3_stochastic \
    --det_variant=adif_det \
    --stoch_variant="${stoch_var}" \
    --num_train_samples=6 \
    --num_eval_samples=16 || { echo "[WARN] Training failed for ${name}, continuing queue..."; return 0; }

  local best_ckpt="${LOG_E2}/${name}_adif_head_best.pt"
  if [ ! -f "${best_ckpt}" ]; then
    best_ckpt="${LOG_E2}/${name}_adif_head_last.pt"
  fi
  echo "[E2/E3 Eval $(date +%H:%M:%S)] Evaluating ${name} (S=16 + Region-Shuffle Counterfactual)..."
  CUDA_VISIBLE_DEVICES=0 "${PY}" "${ADIF_CODE_ROOT}/eval_adif.py" \
    --pointworld_root="${POINTWORLD_ROOT}" \
    --model_path="${PW_CKPT}" \
    --adif_ckpt="${best_ckpt}" \
    --domains=behavior \
    --data_dirs="${WDS_T0}" \
    --norm_stats_path="stats/droid_behavior" \
    --batch_size=4 \
    --eval_num_batches=80 \
    --adif_stage=e2_e3_stochastic \
    --det_variant=adif_det \
    --stoch_variant="${stoch_var}" \
    --num_eval_samples=16 \
    --log_dir="${LOG_E2}" \
    --exp_name="eval_${name}" || echo "[WARN] Eval failed for ${name}, continuing queue..."
}

if [ -n "${DET_CKPT}" ] && [ -f "${DET_CKPT}" ]; then
  for sv in ce_asc global_latent low_rank directed_edge_indep node_stochastic heteroscedastic_point; do
    run_e2_variant "${sv}"
  done
else
  echo "[WARN] DET_CKPT not found, skipping Stage 2A."
fi

# ------------------------------------------------------------------------------
# 4. Stage 2B: Scaled E0 + E1 Showdown on Full 8-Task behavior_dev8_wds
# ------------------------------------------------------------------------------
echo "[Queue $(date +%H:%M:%S)] Waiting for Dev-8 WDS build PID=${CPU_BUILD_PID}..."
wait "${CPU_BUILD_PID}" || true

if [ -f "${DEV8_DONE_FLAG}" ]; then
  echo "=================================================================="
  echo "[Dev-8 E0 $(date +%H:%M:%S)] Running Frozen PointWorld-Large on Dev-8"
  echo "=================================================================="
  CUDA_VISIBLE_DEVICES=0 "${PY}" "${ADIF_CODE_ROOT}/diagnose_e0.py" \
    --pointworld_root="${POINTWORLD_ROOT}" \
    --model_path="${PW_CKPT}" \
    --domains=behavior \
    --data_dirs="${WDS_DEV8}" \
    --norm_stats_path="stats/droid_behavior" \
    --batch_size=8 \
    --eval_num_batches=200 \
    --log_dir="${LOG_DEV8}" \
    --exp_name="e0_dev8_official_large" || true

  for dv in adif_det residual_mlp se3_grouping; do
    name="dev8_e1_${dv}_s42"
    echo "=================================================================="
    echo "[Dev-8 E1 $(date +%H:%M:%S)] Training ${name} (2000 steps, bs=16)"
    echo "=================================================================="
    CUDA_VISIBLE_DEVICES=0 "${PY}" "${ADIF_CODE_ROOT}/train_adif.py" \
      --pointworld_root="${POINTWORLD_ROOT}" \
      --model_path="${PW_CKPT}" \
      --domains=behavior \
      --data_dirs="${WDS_DEV8}" \
      --norm_stats_path="stats/droid_behavior" \
      --distributed=false \
      --batch_size=16 \
      --base_lr=3e-4 \
      --max_train_steps=2000 \
      --eval_freq=500 \
      --num_eval_batches=60 \
      --seed=42 \
      --log_dir="${LOG_DEV8}" \
      --exp_name="${name}" \
      --adif_stage=e1_deterministic \
      --det_variant="${dv}" \
      --stoch_variant=none || continue

    CUDA_VISIBLE_DEVICES=0 "${PY}" "${ADIF_CODE_ROOT}/eval_adif.py" \
      --pointworld_root="${POINTWORLD_ROOT}" \
      --model_path="${PW_CKPT}" \
      --adif_ckpt="${LOG_DEV8}/${name}_adif_head_best.pt" \
      --domains=behavior \
      --data_dirs="${WDS_DEV8}" \
      --norm_stats_path="stats/droid_behavior" \
      --batch_size=8 \
      --eval_num_batches=200 \
      --adif_stage=e1_deterministic \
      --det_variant="${dv}" \
      --stoch_variant=none \
      --log_dir="${LOG_DEV8}" \
      --exp_name="eval_${name}" || true
  done
else
  echo "[WARN] Dev-8 WDS not ready; check ${LOG_DEV8}/build_dev8_wds.log"
fi

echo "=== [2-HOUR GPU 0 QUEUE COMPLETE $(date +%H:%M:%S)] ==="
