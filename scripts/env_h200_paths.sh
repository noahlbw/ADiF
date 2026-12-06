#!/usr/bin/env bash
# ==============================================================================
# Safe Storage & Cache Environment Setup for 7x NVIDIA H200 NVL (10.8.5.10:24713)
# IMPORTANT: `/` (32G) and `/root/sitonai-tmp` (30G) are 100% FULL on this host!
# Always `source scripts/env_h200_paths.sh` before running pip, conda, hf, or torch!
# ==============================================================================

export ADIF_PERSIST_ROOT="/root/siton-data-95873922dc054c44bdb7101cec2c70bb/3D/adif"
export ADIF_WDS_ROOT="${ADIF_PERSIST_ROOT}/wds"
export ADIF_SHM_TMP="/dev/shm/adif_tmp"

mkdir -p "${ADIF_PERSIST_ROOT}"/{code,checkpoints,datasets,manifests,logs,hf_cache,torch_cache,pip_cache,tmp,wandb}
mkdir -p "${ADIF_PERSIST_ROOT}/torch_cache"/{triton_cache,inductor_cache}
mkdir -p "${ADIF_WDS_ROOT}"/{behavior_dev8_wds,behavior_full_wds,droid_eval_wds}

export TMPDIR="${ADIF_PERSIST_ROOT}/tmp"
export TEMP="${ADIF_PERSIST_ROOT}/tmp"
export TMP="${ADIF_PERSIST_ROOT}/tmp"
export HF_HOME="${ADIF_PERSIST_ROOT}/hf_cache"
export HUGGINGFACE_HUB_CACHE="${ADIF_PERSIST_ROOT}/hf_cache/hub"
export TORCH_HOME="${ADIF_PERSIST_ROOT}/torch_cache"
export PIP_CACHE_DIR="${ADIF_PERSIST_ROOT}/pip_cache"
export WANDB_DIR="${ADIF_PERSIST_ROOT}/wandb"
export WANDB_CACHE_DIR="${ADIF_PERSIST_ROOT}/wandb/cache"
export TRITON_CACHE_DIR="${ADIF_PERSIST_ROOT}/torch_cache/triton_cache"
export TORCHINDUCTOR_CACHE_DIR="${ADIF_PERSIST_ROOT}/torch_cache/inductor_cache"

export POINTWORLD_ROOT="${ADIF_PERSIST_ROOT}/code/PointWorld"
export ADIF_CODE_ROOT="${ADIF_PERSIST_ROOT}/code/ADiF"
export LOCAL_DATASET_DIR="${ADIF_WDS_ROOT}"

echo "[ADiF H200 Env] Ready. Persist=${ADIF_PERSIST_ROOT} | WDS=${ADIF_WDS_ROOT} | RAMTmp=${ADIF_SHM_TMP}"
