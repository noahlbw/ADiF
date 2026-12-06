#!/usr/bin/env bash
# ==============================================================================
# V2 ICCV GPU 0 Autonomous Queue (Clean Unit-Scale Charbonnier L2 + Factor-Gated Local Refine)
#   [CPU Parallel] Immediately build `behavior_dev8_wds` (all 8 tasks already downloaded!)
#   [GPU 0 Stage 1] V2 E1 Deterministic Showdown on `behavior_t0_wds` (~45 min)
#   [GPU 0 Stage 2] E2/E3 Full 6-Method 256D Probabilistic Showdown (~45 min)
#   [GPU 0 Stage 3] Dev-8 (8-task) E0 Baseline + E1 Scaled Showdown (~45+ min)
# ==============================================================================
set -uo pipefail
source /root/siton-data-95873922dc054c44bdb7101cec2c70bb/3D/adif/code/ADiF/scripts/env_h200_paths.sh

PY="${ADIF_PERSIST_ROOT}/envs/pw_venv/bin/python"
PW_CKPT="${ADIF_PERSIST_ROOT}/checkpoints/PointWorld_models/large-droid+behavior/model-best.pt"
PW_DATA_REPO="${ADIF_PERSIST_ROOT}/code/PointWorld_data"
RAW_BEH="${ADIF_PERSIST_ROOT}/datasets/behavior_raw"
WDS_T0="${ADIF_WDS_ROOT}/behavior_t0_wds"
WDS_DEV8="${ADIF_WDS_ROOT}/behavior_dev8_wds"
LOG_E1="${ADIF_PERSIST_ROOT}/logs/gpu0_v2_e1"
LOG_E2="${ADIF_PERSIST_ROOT}/logs/gpu0_v2_e2_e3"
LOG_DEV8="${ADIF_PERSIST_ROOT}/logs/gpu0_v2_dev8"
mkdir -p "${LOG_E1}" "${LOG_E2}" "${LOG_DEV8}" "${ADIF_PERSIST_ROOT}/manifests"
DEV8_DONE_FLAG="${WDS_DEV8}/.dev8_ready"

# ------------------------------------------------------------------------------
# 1. CPU-only Dev-8 WDS Builder (runs in parallel immediately!)
# ------------------------------------------------------------------------------
build_dev8_wds() {
  RAW_BEH_H5="$(dirname "$(find "${RAW_BEH}" -name 'task-0000' -type d | head -n 1)")"
  PAPER_MANIFEST="$(find "${PW_DATA_REPO}" "${POINTWORLD_ROOT}" -name '*behavior*manifest*.json' -o -name '*behavior*split*.json' 2>/dev/null | head -n 1)"
  echo "[CPU-Dev8 $(date +%H:%M:%S)] RAW_BEH_H5=${RAW_BEH_H5} | PAPER_MANIFEST=${PAPER_MANIFEST}"
  echo "[CPU-Dev8 $(date +%H:%M:%S)] Total HDF5 episodes: $(find "${RAW_BEH_H5}" -name '*.hdf5' | wc -l)"

  if [ ! -f "${DEV8_DONE_FLAG}" ] && [ -n "${RAW_BEH_H5}" ]; then
    echo "[CPU-Dev8 $(date +%H:%M:%S)] Running data_integrity_check.py (--fastmode)..."
    cd "${PW_DATA_REPO}"
    "${PY}" data_integrity_check.py \
      --input_dir "${RAW_BEH_H5}" \
      --num_mp_workers 16 \
      --fastmode \
      --output_file "${ADIF_PERSIST_ROOT}/manifests/dev8_integrity_check.json" || true

    echo "[CPU-Dev8 $(date +%H:%M:%S)] Running manifest_mapper.py..."
    cd "${ADIF_CODE_ROOT}"
    export PYTHONPATH="${ADIF_CODE_ROOT}:${POINTWORLD_ROOT}:${PYTHONPATH:-}"
    "${PY}" -m adif.data_tools.manifest_mapper \
      --h5_root "${RAW_BEH_H5}" \
      --paper_manifest "${PAPER_MANIFEST}" \
      --output_manifest "${ADIF_PERSIST_ROOT}/manifests/dev8_manifest.json" \
      --report_json "${ADIF_PERSIST_ROOT}/manifests/dev8_manifest_report.json" || true

    echo "[CPU-Dev8 $(date +%H:%M:%S)] Converting Dev-8 -> ${WDS_DEV8}..."
    cd "${PW_DATA_REPO}"
    "${PY}" convert_wds.py \
      --domain behavior \
      --input_dir "${RAW_BEH_H5}" \
      --output_dir "${WDS_DEV8}" \
      --integrity_check_file "${ADIF_PERSIST_ROOT}/manifests/dev8_integrity_check.json" \
      --manifest "${ADIF_PERSIST_ROOT}/manifests/dev8_manifest.json" && touch "${DEV8_DONE_FLAG}"
    echo "[CPU-Dev8 $(date +%H:%M:%S)] Done! flag=${DEV8_DONE_FLAG}"
  else
    echo "[CPU-Dev8 $(date +%H:%M:%S)] Dev-8 WDS already ready."
  fi
}

build_dev8_wds > "${LOG_DEV8}/build_dev8_wds.log" 2>&1 &
CPU_BUILD_PID=$!
echo "[V2 Queue $(date +%H:%M:%S)] Launched CPU Dev-8 WDS builder PID=${CPU_BUILD_PID}"

cd "${POINTWORLD_ROOT}"
export PYTHONPATH="${ADIF_CODE_ROOT}:${POINTWORLD_ROOT}:${PYTHONPATH:-}"
export WANDB_MODE=disabled

# ------------------------------------------------------------------------------
# 2. GPU 0 Stage 1: V2 E1 Deterministic Showdown on behavior_t0_wds
# ------------------------------------------------------------------------------
run_e1_v2() {
  local det_var="$1"
  local name="v2_e1_${det_var}_s42"
  echo "=================================================================="
  echo "[V2 E1 $(date +%H:%M:%S)] Training ${name} (1000 steps, bs=16, lr=1e-4)"
  echo "=================================================================="
  CUDA_VISIBLE_DEVICES=0 "${PY}" "${ADIF_CODE_ROOT}/train_adif.py" \
    --pointworld_root="${POINTWORLD_ROOT}" \
    --model_path="${PW_CKPT}" \
    --domains=behavior \
    --data_dirs="${WDS_T0}" \
    --norm_stats_path="stats/droid_behavior" \
    --distributed=false \
    --batch_size=16 \
    --base_lr=1e-4 \
    --max_train_steps=1000 \
    --eval_freq=250 \
    --num_eval_batches=50 \
    --seed=42 \
    --log_dir="${LOG_E1}" \
    --exp_name="${name}" \
    --adif_stage=e1_deterministic \
    --det_variant="${det_var}" \
    --stoch_variant=none || { echo "[WARN] E1 train failed for ${name}"; return 0; }

  local best_ckpt="${LOG_E1}/${name}_adif_head_best.pt"
  [ -f "${best_ckpt}" ] || best_ckpt="${LOG_E1}/${name}_adif_head_last.pt"
  echo "[V2 E1 Eval $(date +%H:%M:%S)] Evaluating ${name}..."
  CUDA_VISIBLE_DEVICES=0 "${PY}" "${ADIF_CODE_ROOT}/eval_adif.py" \
    --pointworld_root="${POINTWORLD_ROOT}" \
    --model_path="${PW_CKPT}" \
    --adif_ckpt="${best_ckpt}" \
    --domains=behavior \
    --data_dirs="${WDS_T0}" \
    --norm_stats_path="stats/droid_behavior" \
    --batch_size=8 \
    --eval_num_batches=100 \
    --adif_stage=e1_deterministic \
    --det_variant="${det_var}" \
    --stoch_variant=none \
    --log_dir="${LOG_E1}" \
    --exp_name="eval_${name}" || true
}

for dv in adif_det residual_mlp se3_grouping odf_static_graph; do
  run_e1_v2 "${dv}"
done

# ------------------------------------------------------------------------------
# 3. GPU 0 Stage 2: E2/E3 Full 6-Method 256D Probabilistic Showdown (t0)
# ------------------------------------------------------------------------------
DET_CKPT="${LOG_E1}/v2_e1_adif_det_s42_adif_head_best.pt"
[ -f "${DET_CKPT}" ] || DET_CKPT="${LOG_E1}/v2_e1_adif_det_s42_adif_head_last.pt"
echo "[V2 Queue $(date +%H:%M:%S)] Starting Stage 2 (E2/E3) with frozen center: ${DET_CKPT}"

run_e2_v2() {
  local stoch_var="$1"
  local name="v2_e2_${stoch_var}_s42"
  echo "=================================================================="
  echo "[V2 E2/E3 $(date +%H:%M:%S)] Training ${name} (800 steps, bs=8, S=6)"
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
    --num_eval_samples=16 || { echo "[WARN] E2 train failed for ${name}"; return 0; }

  local best_ckpt="${LOG_E2}/${name}_adif_head_best.pt"
  [ -f "${best_ckpt}" ] || best_ckpt="${LOG_E2}/${name}_adif_head_last.pt"
  echo "[V2 E2/E3 Eval $(date +%H:%M:%S)] Evaluating ${name} (S=16 + Region-Shuffle)..."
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
    --exp_name="eval_${name}" || true
}

if [ -f "${DET_CKPT}" ]; then
  for sv in ce_asc global_latent low_rank directed_edge_indep node_stochastic heteroscedastic_point; do
    run_e2_v2 "${sv}"
  done
fi

# ------------------------------------------------------------------------------
# 4. GPU 0 Stage 3: Dev-8 (8-task) E0 Baseline + E1 Scaled Showdown
# ------------------------------------------------------------------------------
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
    name="v2_dev8_e1_${dv}_s42"
    echo "=================================================================="
    echo "[Dev-8 E1 $(date +%H:%M:%S)] Training ${name} (2000 steps, bs=16, lr=1e-4)"
    echo "=================================================================="
    CUDA_VISIBLE_DEVICES=0 "${PY}" "${ADIF_CODE_ROOT}/train_adif.py" \
      --pointworld_root="${POINTWORLD_ROOT}" \
      --model_path="${PW_CKPT}" \
      --domains=behavior \
      --data_dirs="${WDS_DEV8}" \
      --norm_stats_path="stats/droid_behavior" \
      --distributed=false \
      --batch_size=16 \
      --base_lr=1e-4 \
      --max_train_steps=2000 \
      --eval_freq=500 \
      --num_eval_batches=60 \
      --seed=42 \
      --log_dir="${LOG_DEV8}" \
      --exp_name="${name}" \
      --adif_stage=e1_deterministic \
      --det_variant="${dv}" \
      --stoch_variant=none || continue

    local_best="${LOG_DEV8}/${name}_adif_head_best.pt"
    [ -f "${local_best}" ] || local_best="${LOG_DEV8}/${name}_adif_head_last.pt"
    CUDA_VISIBLE_DEVICES=0 "${PY}" "${ADIF_CODE_ROOT}/eval_adif.py" \
      --pointworld_root="${POINTWORLD_ROOT}" \
      --model_path="${PW_CKPT}" \
      --adif_ckpt="${local_best}" \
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
fi

echo "=== [V2 ICCV GPU 0 QUEUE COMPLETE $(date +%H:%M:%S)] ==="
