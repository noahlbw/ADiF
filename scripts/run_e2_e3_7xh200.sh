#!/usr/bin/env bash
# ==============================================================================
# E2 & E3 Equal-256D-Budget Probabilistic Showdown on 7x NVIDIA H200 NVL
# Strictly freezes the SAME E1 center `DET_CKPT` across ALL 7 GPUs so deterministic
# Moving/Static L2 is 100% identical and ONLY joint covariance structure differs!
# ==============================================================================
set -euo pipefail
source "$(dirname "$0")/env_h200_paths.sh"

PW_CKPT="${ADIF_PERSIST_ROOT}/checkpoints/PointWorld_models/large-droid+behavior/model-best.pt"
DET_CKPT="${DET_CKPT:?Must pass DET_CKPT=/path/to/e1_adif_det/adif_head_best.pt}"
WDS_DIR="${ADIF_WDS_ROOT}/behavior_dev8_wds"
NORM_DIR="${POINTWORLD_ROOT}/stats/droid_behavior"
LOG_ROOT="${ADIF_PERSIST_ROOT}/logs/e2_e3_stochastic"
STEPS="${MAX_STEPS:-10000}"

mkdir -p "${LOG_ROOT}"
cd "${ADIF_CODE_ROOT}"

launch_stoch_gpu() {
  local gpu_id="$1"
  local variant="$2"
  local seed="$3"
  local name="e3_${variant}_s${seed}"
  CUDA_VISIBLE_DEVICES="${gpu_id}" python train_adif.py \
    --pointworld_root="${POINTWORLD_ROOT}" \
    --model_path="${PW_CKPT}" \
    --det_head_ckpt="${DET_CKPT}" \
    --domains=behavior \
    --data_dirs="${WDS_DIR}" \
    --norm_stats_path="${NORM_DIR}" \
    --distributed=false \
    --batch_size=24 \
    --num_train_samples=16 \
    --num_eval_samples=32 \
    --base_lr=1e-4 \
    --max_train_steps="${STEPS}" \
    --seed="${seed}" \
    --log_dir="${LOG_ROOT}" \
    --exp_name="${name}" \
    --adif_stage=e2_e3_stochastic \
    --det_variant=adif_det \
    --stoch_variant="${variant}" > "${LOG_ROOT}/${name}.out" 2>&1 &
}

# 1 GPU per Equal-256D-Budget Baseline + 2 Seeds of Ours (CE-ASC) simultaneously!
launch_stoch_gpu 0 "heteroscedastic_point" 42
launch_stoch_gpu 1 "global_latent"         42
launch_stoch_gpu 2 "low_rank"              42
launch_stoch_gpu 3 "node_stochastic"       42
launch_stoch_gpu 4 "directed_edge_indep"   42
launch_stoch_gpu 5 "ce_asc"                42
launch_stoch_gpu 6 "ce_asc"                43

wait
echo "[E2/E3 Complete] All 7 stochastic experiments finished under ${LOG_ROOT}"
