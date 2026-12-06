#!/usr/bin/env bash
# ==============================================================================
# E1 Deterministic Ablation Matrix on 7x NVIDIA H200 NVL (144GB VRAM each)
# Runs ADiF-Det (4-GPU DDP) + 3 Parameter-Matched G1 Baselines concurrently on GPUs 4,5,6!
# ==============================================================================
set -euo pipefail
source "$(dirname "$0")/env_h200_paths.sh"

PW_CKPT="${ADIF_PERSIST_ROOT}/checkpoints/PointWorld_models/large-droid+behavior/model-best.pt"
WDS_DIR="${ADIF_WDS_ROOT}/behavior_dev8_wds"
NORM_DIR="${POINTWORLD_ROOT}/stats/droid_behavior"
LOG_ROOT="${ADIF_PERSIST_ROOT}/logs/e1_deterministic"
STEPS="${MAX_STEPS:-12000}"
SEED="${SEED:-42}"

mkdir -p "${LOG_ROOT}"
cd "${ADIF_CODE_ROOT}"

# GPUs 0,1,2,3: Ours (ADiF-Det = Action-Aware ODF + Trajectory-Swept Action-Gated Graph)
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc_per_node=4 --master_port=29510 train_adif.py \
  --pointworld_root="${POINTWORLD_ROOT}" \
  --model_path="${PW_CKPT}" \
  --domains=behavior \
  --data_dirs="${WDS_DIR}" \
  --norm_stats_path="${NORM_DIR}" \
  --distributed=true \
  --batch_size=16 \
  --base_lr=1e-4 \
  --max_train_steps="${STEPS}" \
  --seed="${SEED}" \
  --log_dir="${LOG_ROOT}" \
  --exp_name="e1_adif_det_s${SEED}" \
  --adif_stage=e1_deterministic \
  --det_variant=adif_det \
  --stoch_variant=none > "${LOG_ROOT}/adif_det_s${SEED}.out" 2>&1 &

# GPU 4: G1 Baseline 1 - Pointwise Residual MLP (~1.82M params)
CUDA_VISIBLE_DEVICES=4 python train_adif.py \
  --pointworld_root="${POINTWORLD_ROOT}" \
  --model_path="${PW_CKPT}" \
  --domains=behavior \
  --data_dirs="${WDS_DIR}" \
  --norm_stats_path="${NORM_DIR}" \
  --distributed=false \
  --batch_size=32 \
  --base_lr=1e-4 \
  --max_train_steps="${STEPS}" \
  --seed="${SEED}" \
  --log_dir="${LOG_ROOT}" \
  --exp_name="e1_residual_mlp_s${SEED}" \
  --adif_stage=e1_deterministic \
  --det_variant=residual_mlp \
  --stoch_variant=none > "${LOG_ROOT}/residual_mlp_s${SEED}.out" 2>&1 &

# GPU 5: G1 Baseline 2 - SE(3) Rigid Grouping Head (~1.80M params)
CUDA_VISIBLE_DEVICES=5 python train_adif.py \
  --pointworld_root="${POINTWORLD_ROOT}" \
  --model_path="${PW_CKPT}" \
  --domains=behavior \
  --data_dirs="${WDS_DIR}" \
  --norm_stats_path="${NORM_DIR}" \
  --distributed=false \
  --batch_size=32 \
  --base_lr=1e-4 \
  --max_train_steps="${STEPS}" \
  --seed="${SEED}" \
  --log_dir="${LOG_ROOT}" \
  --exp_name="e1_se3_grouping_s${SEED}" \
  --adif_stage=e1_deterministic \
  --det_variant=se3_grouping \
  --stoch_variant=none > "${LOG_ROOT}/se3_grouping_s${SEED}.out" 2>&1 &

# GPU 6: Key Ablation - ODF + Static t=0 Geometry Graph (no swept horizon / no robot gate)
CUDA_VISIBLE_DEVICES=6 python train_adif.py \
  --pointworld_root="${POINTWORLD_ROOT}" \
  --model_path="${PW_CKPT}" \
  --domains=behavior \
  --data_dirs="${WDS_DIR}" \
  --norm_stats_path="${NORM_DIR}" \
  --distributed=false \
  --batch_size=32 \
  --base_lr=1e-4 \
  --max_train_steps="${STEPS}" \
  --seed="${SEED}" \
  --log_dir="${LOG_ROOT}" \
  --exp_name="e1_odf_static_graph_s${SEED}" \
  --adif_stage=e1_deterministic \
  --det_variant=odf_static_graph \
  --stoch_variant=none > "${LOG_ROOT}/odf_static_graph_s${SEED}.out" 2>&1 &

wait
echo "[E1 Complete] All deterministic runs finished under ${LOG_ROOT}"
