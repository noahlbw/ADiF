#!/usr/bin/env bash
# ==============================================================================
# ICML 2027 Lie-ADiF 4xH200 Parallel Suite (GPU 0, 1, 4, 5 — 576GB Total VRAM)
#   GPU 0: Full Lie-ADiF (8k, s42) -> Tangent Lie-CE-ASC (1.5k)
#   GPU 1: Full Lie-ADiF (8k, s43) -> Directed Edge Indep (1.5k)
#   GPU 4: SE(3) Grouping (8k, s42) -> Conditional Low-Rank (1.5k)
#   GPU 5: Last-Block Only (8k, s42) -> Global Latent (1.5k) -> Heteroscedastic Point (1.5k)
# ==============================================================================
set -uo pipefail
source /root/siton-data-95873922dc054c44bdb7101cec2c70bb/3D/adif/code/ADiF/scripts/env_h200_paths.sh

PY="${ADIF_PERSIST_ROOT}/envs/pw_venv/bin/python"
PW_CKPT="${ADIF_PERSIST_ROOT}/checkpoints/PointWorld_models/large-droid+behavior/model-best.pt"
WDS_DEV8="${ADIF_WDS_ROOT}/behavior_dev8_wds"
LOG_DIR="${ADIF_PERSIST_ROOT}/logs/icml_4xh200_suite"
mkdir -p "${LOG_DIR}"
CENTER_FLAG="${LOG_DIR}/.center_8k_ready"

cd "${POINTWORLD_ROOT}"
export PYTHONPATH="${ADIF_CODE_ROOT}:${POINTWORLD_ROOT}:${PYTHONPATH:-}"
export WANDB_MODE=disabled

run_det() {
  local gpu="$1"
  local det_var="$2"
  local steps="$3"
  local seed="$4"
  local name="$5"
  echo "=================================================================="
  echo "[GPU${gpu} $(date +%H:%M:%S)] Train ${name} (det=${det_var}, bs=16, steps=${steps}, lr=8e-5, seed=${seed})"
  echo "=================================================================="
  CUDA_VISIBLE_DEVICES="${gpu}" "${PY}" "${ADIF_CODE_ROOT}/train_adif.py" \
    --pointworld_root="${POINTWORLD_ROOT}" \
    --model_path="${PW_CKPT}" \
    --domains=behavior \
    --data_dirs="${WDS_DEV8}" \
    --norm_stats_path="stats/droid_behavior" \
    --distributed=false \
    --num_workers=4 \
    --batch_size=16 \
    --base_lr=8e-5 \
    --max_train_steps="${steps}" \
    --eval_freq=2000 \
    --num_eval_batches=50 \
    --seed="${seed}" \
    --log_dir="${LOG_DIR}" \
    --exp_name="${name}" \
    --adif_stage=e1_deterministic \
    --det_variant="${det_var}" \
    --stoch_variant=none \
    --unfreeze_last_ptv3_dec=true || { echo "[WARN] Train failed for ${name}"; return 0; }

  local best_ckpt="${LOG_DIR}/${name}_adif_head_best.pt"
  [ -f "${best_ckpt}" ] || best_ckpt="${LOG_DIR}/${name}_adif_head_last.pt"
  echo "[GPU${gpu} Eval $(date +%H:%M:%S)] Evaluating ${name} (2000 Dev-8 test clips)..."
  CUDA_VISIBLE_DEVICES="${gpu}" "${PY}" "${ADIF_CODE_ROOT}/eval_adif.py" \
    --pointworld_root="${POINTWORLD_ROOT}" \
    --model_path="${PW_CKPT}" \
    --adif_ckpt="${best_ckpt}" \
    --domains=behavior \
    --data_dirs="${WDS_DEV8}" \
    --norm_stats_path="stats/droid_behavior" \
    --num_workers=4 \
    --batch_size=8 \
    --eval_num_batches=250 \
    --adif_stage=e1_deterministic \
    --det_variant="${det_var}" \
    --stoch_variant=none \
    --unfreeze_last_ptv3_dec=true \
    --log_dir="${LOG_DIR}" \
    --exp_name="eval_${name}" || true
}

run_stoch() {
  local gpu="$1"
  local sv="$2"
  local det_ckpt="$3"
  local name="icml_e2_${sv}_s42"
  echo "=================================================================="
  echo "[GPU${gpu} E2/E3 $(date +%H:%M:%S)] Train ${name} (1500 steps, lambda_vs=5.0)"
  echo "=================================================================="
  CUDA_VISIBLE_DEVICES="${gpu}" "${PY}" "${ADIF_CODE_ROOT}/train_adif.py" \
    --pointworld_root="${POINTWORLD_ROOT}" \
    --model_path="${PW_CKPT}" \
    --det_head_ckpt="${det_ckpt}" \
    --domains=behavior \
    --data_dirs="${WDS_DEV8}" \
    --norm_stats_path="stats/droid_behavior" \
    --distributed=false \
    --num_workers=4 \
    --batch_size=8 \
    --base_lr=3e-4 \
    --max_train_steps=1500 \
    --eval_freq=750 \
    --num_eval_batches=30 \
    --seed=42 \
    --log_dir="${LOG_DIR}" \
    --exp_name="${name}" \
    --adif_stage=e2_e3_stochastic \
    --det_variant=adif_det \
    --stoch_variant="${sv}" \
    --unfreeze_last_ptv3_dec=true \
    --lambda_vs=5.0 \
    --num_train_samples=6 \
    --num_eval_samples=16 || { echo "[WARN] E2 train failed for ${name}"; return 0; }

  local best_e2="${LOG_DIR}/${name}_adif_head_best.pt"
  [ -f "${best_e2}" ] || best_e2="${LOG_DIR}/${name}_adif_head_last.pt"
  CUDA_VISIBLE_DEVICES="${gpu}" "${PY}" "${ADIF_CODE_ROOT}/eval_adif.py" \
    --pointworld_root="${POINTWORLD_ROOT}" \
    --model_path="${PW_CKPT}" \
    --adif_ckpt="${best_e2}" \
    --domains=behavior \
    --data_dirs="${WDS_DEV8}" \
    --norm_stats_path="stats/droid_behavior" \
    --num_workers=4 \
    --batch_size=4 \
    --eval_num_batches=150 \
    --adif_stage=e2_e3_stochastic \
    --det_variant=adif_det \
    --stoch_variant="${sv}" \
    --unfreeze_last_ptv3_dec=true \
    --num_eval_samples=16 \
    --log_dir="${LOG_DIR}" \
    --exp_name="eval_${name}" || true
}

wait_for_center() {
  local gpu="$1"
  echo "[GPU${gpu} $(date +%H:%M:%S)] Waiting for GPU 0 8k Lie-ADiF center..."
  while [ ! -f "${CENTER_FLAG}" ]; do
    sleep 20
  done
}

ROLE="${1:-gpu0}"
DET_CKPT="${LOG_DIR}/icml_lie_adif_8k_s42_adif_head_best.pt"

case "${ROLE}" in
  gpu0)
    run_det 0 "adif_det" 8000 42 "icml_lie_adif_8k_s42"
    touch "${CENTER_FLAG}"
    [ -f "${DET_CKPT}" ] || DET_CKPT="${LOG_DIR}/icml_lie_adif_8k_s42_adif_head_last.pt"
    [ -f "${DET_CKPT}" ] && run_stoch 0 "ce_asc" "${DET_CKPT}"
    ;;
  gpu1)
    run_det 1 "adif_det" 8000 43 "icml_lie_adif_8k_s43"
    wait_for_center 1
    [ -f "${DET_CKPT}" ] || DET_CKPT="${LOG_DIR}/icml_lie_adif_8k_s42_adif_head_last.pt"
    [ -f "${DET_CKPT}" ] && run_stoch 1 "directed_edge_indep" "${DET_CKPT}"
    ;;
  gpu4)
    run_det 4 "se3_grouping" 8000 42 "icml_rival_se3_grouping_8k_s42"
    wait_for_center 4
    [ -f "${DET_CKPT}" ] || DET_CKPT="${LOG_DIR}/icml_lie_adif_8k_s42_adif_head_last.pt"
    [ -f "${DET_CKPT}" ] && run_stoch 4 "low_rank" "${DET_CKPT}"
    ;;
  gpu5)
    run_det 5 "none" 8000 42 "icml_ablation_lastblock_only_8k_s42"
    wait_for_center 5
    [ -f "${DET_CKPT}" ] || DET_CKPT="${LOG_DIR}/icml_lie_adif_8k_s42_adif_head_last.pt"
    if [ -f "${DET_CKPT}" ]; then
      run_stoch 5 "global_latent" "${DET_CKPT}"
      run_stoch 5 "heteroscedastic_point" "${DET_CKPT}"
    fi
    ;;
esac

echo "=== [ICML 4xH200 ROLE=${ROLE} COMPLETE $(date +%H:%M:%S)] ==="
