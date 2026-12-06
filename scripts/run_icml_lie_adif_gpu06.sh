#!/usr/bin/env bash
# ==============================================================================
# ICML Lie-ADiF Dual-H200 (GPU 0 + GPU 6) Showdown on 8-Task BEHAVIOR Dev-8
#   GPU 0 (144GB free): lie_adif_dev8_4k (bs=16, 4000st) -> lie_e2_ce_asc -> lie_odf_no_graph_4k
#   GPU 6 (44GB free):  lie_rival_se3_grouping (bs=8, 4000st) -> E2 rivals (low_rank, global_latent, hetero)
# ==============================================================================
set -uo pipefail
source /root/siton-data-95873922dc054c44bdb7101cec2c70bb/3D/adif/code/ADiF/scripts/env_h200_paths.sh

PY="${ADIF_PERSIST_ROOT}/envs/pw_venv/bin/python"
PW_CKPT="${ADIF_PERSIST_ROOT}/checkpoints/PointWorld_models/large-droid+behavior/model-best.pt"
WDS_DEV8="${ADIF_WDS_ROOT}/behavior_dev8_wds"
LOG_ICML="${ADIF_PERSIST_ROOT}/logs/icml_lie_adif_dev8"
mkdir -p "${LOG_ICML}"

cd "${POINTWORLD_ROOT}"
export PYTHONPATH="${ADIF_CODE_ROOT}:${POINTWORLD_ROOT}:${PYTHONPATH:-}"
export WANDB_MODE=disabled

run_det() {
  local gpu="$1"
  local det_var="$2"
  local bs="$3"
  local steps="$4"
  local lr="$5"
  local name="$6"
  echo "=================================================================="
  echo "[GPU${gpu} $(date +%H:%M:%S)] Train ${name} (det=${det_var}, bs=${bs}, steps=${steps}, lr=${lr})"
  echo "=================================================================="
  CUDA_VISIBLE_DEVICES="${gpu}" "${PY}" "${ADIF_CODE_ROOT}/train_adif.py" \
    --pointworld_root="${POINTWORLD_ROOT}" \
    --model_path="${PW_CKPT}" \
    --domains=behavior \
    --data_dirs="${WDS_DEV8}" \
    --norm_stats_path="stats/droid_behavior" \
    --distributed=false \
    --batch_size="${bs}" \
    --base_lr="${lr}" \
    --max_train_steps="${steps}" \
    --eval_freq=1000 \
    --num_eval_batches=50 \
    --seed=42 \
    --log_dir="${LOG_ICML}" \
    --exp_name="${name}" \
    --adif_stage=e1_deterministic \
    --det_variant="${det_var}" \
    --stoch_variant=none \
    --unfreeze_last_ptv3_dec=true || { echo "[WARN] Train failed for ${name}"; return 0; }

  local best_ckpt="${LOG_ICML}/${name}_adif_head_best.pt"
  [ -f "${best_ckpt}" ] || best_ckpt="${LOG_ICML}/${name}_adif_head_last.pt"
  echo "[GPU${gpu} Eval $(date +%H:%M:%S)] Evaluating ${name} (2000 Dev-8 test clips)..."
  CUDA_VISIBLE_DEVICES="${gpu}" "${PY}" "${ADIF_CODE_ROOT}/eval_adif.py" \
    --pointworld_root="${POINTWORLD_ROOT}" \
    --model_path="${PW_CKPT}" \
    --adif_ckpt="${best_ckpt}" \
    --domains=behavior \
    --data_dirs="${WDS_DEV8}" \
    --norm_stats_path="stats/droid_behavior" \
    --batch_size=8 \
    --eval_num_batches=250 \
    --adif_stage=e1_deterministic \
    --det_variant="${det_var}" \
    --stoch_variant=none \
    --unfreeze_last_ptv3_dec=true \
    --log_dir="${LOG_ICML}" \
    --exp_name="eval_${name}" || true
}

run_stoch() {
  local gpu="$1"
  local sv="$2"
  local det_ckpt="$3"
  local name="lie_e2_${sv}_s42"
  echo "=================================================================="
  echo "[GPU${gpu} E2/E3 $(date +%H:%M:%S)] Train ${name} (1200 steps, lambda_vs=5.0)"
  echo "=================================================================="
  CUDA_VISIBLE_DEVICES="${gpu}" "${PY}" "${ADIF_CODE_ROOT}/train_adif.py" \
    --pointworld_root="${POINTWORLD_ROOT}" \
    --model_path="${PW_CKPT}" \
    --det_head_ckpt="${det_ckpt}" \
    --domains=behavior \
    --data_dirs="${WDS_DEV8}" \
    --norm_stats_path="stats/droid_behavior" \
    --distributed=false \
    --batch_size=8 \
    --base_lr=3e-4 \
    --max_train_steps=1200 \
    --eval_freq=600 \
    --num_eval_batches=30 \
    --seed=42 \
    --log_dir="${LOG_ICML}" \
    --exp_name="${name}" \
    --adif_stage=e2_e3_stochastic \
    --det_variant=adif_det \
    --stoch_variant="${sv}" \
    --unfreeze_last_ptv3_dec=true \
    --lambda_vs=5.0 \
    --num_train_samples=6 \
    --num_eval_samples=16 || { echo "[WARN] E2 train failed for ${name}"; return 0; }

  local best_e2="${LOG_ICML}/${name}_adif_head_best.pt"
  [ -f "${best_e2}" ] || best_e2="${LOG_ICML}/${name}_adif_head_last.pt"
  CUDA_VISIBLE_DEVICES="${gpu}" "${PY}" "${ADIF_CODE_ROOT}/eval_adif.py" \
    --pointworld_root="${POINTWORLD_ROOT}" \
    --model_path="${PW_CKPT}" \
    --adif_ckpt="${best_e2}" \
    --domains=behavior \
    --data_dirs="${WDS_DEV8}" \
    --norm_stats_path="stats/droid_behavior" \
    --batch_size=4 \
    --eval_num_batches=150 \
    --adif_stage=e2_e3_stochastic \
    --det_variant=adif_det \
    --stoch_variant="${sv}" \
    --unfreeze_last_ptv3_dec=true \
    --num_eval_samples=16 \
    --log_dir="${LOG_ICML}" \
    --exp_name="eval_${name}" || true
}

MODE="${1:-gpu0}"
CENTER_READY_FLAG="${LOG_ICML}/.lie_adif_center_ready"

if [ "${MODE}" = "gpu0" ]; then
  run_det 0 "adif_det" 16 4000 "8e-5" "lie_adif_dev8_4k"
  touch "${CENTER_READY_FLAG}"
  DET_CKPT="${LOG_ICML}/lie_adif_dev8_4k_adif_head_best.pt"
  [ -f "${DET_CKPT}" ] || DET_CKPT="${LOG_ICML}/lie_adif_dev8_4k_adif_head_last.pt"
  if [ -f "${DET_CKPT}" ]; then
    run_stoch 0 "ce_asc" "${DET_CKPT}"
  fi
  run_det 0 "odf_no_graph" 16 4000 "8e-5" "lie_odf_no_graph_dev8_4k"
  echo "=== [ICML LIE-ADIF GPU 0 COMPLETE $(date +%H:%M:%S)] ==="
else
  # GPU 6 Track (uses bs=8 -> ~22GB VRAM, safe alongside active GPU 6 usage)
  run_det 6 "se3_grouping" 8 4000 "6e-5" "lie_rival_se3_grouping_dev8_4k"
  echo "[GPU6 $(date +%H:%M:%S)] Waiting for GPU 0 lie_adif_dev8_4k center..."
  while [ ! -f "${CENTER_READY_FLAG}" ]; do
    sleep 20
  done
  DET_CKPT="${LOG_ICML}/lie_adif_dev8_4k_adif_head_best.pt"
  [ -f "${DET_CKPT}" ] || DET_CKPT="${LOG_ICML}/lie_adif_dev8_4k_adif_head_last.pt"
  if [ -f "${DET_CKPT}" ]; then
    for sv in low_rank global_latent heteroscedastic_point; do
      run_stoch 6 "${sv}" "${DET_CKPT}"
    done
  fi
  echo "=== [ICML LIE-ADIF GPU 6 COMPLETE $(date +%H:%M:%S)] ==="
fi
