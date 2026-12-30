#!/bin/bash
#MSUB -N task4_e5
#MSUB -W group_list=hpc2-coe-users
#MSUB -l walltime=00:30:00
#MSUB -j oe
# E5 cross-GPU bundle restore, one GPU node per job (no fleet, no containers).
# Saves a bundle on this node's GPU (label E5_LABEL), then restores EVERY bundle
# in results/e5/bundles/ (the ones copied in from other GPUs included) here.
# Python: the isolated conda env "e5" (torch 2.5.1+cu121, same as the local
# RTX 4080 machine; CUDA 13 builds no longer run on Pascal P100s).
#
#   msub -l nodes=n021.cluster.pssclabs.com:ppn=4:gpus=1 -v E5_LABEL=p100 \
#        cluster/task4/gpu_portability/run_e5.sh
set -uo pipefail
E5="$HOME/cluster/task4/results/e5"
PY="$HOME/miniconda3/envs/e5/bin/python"
export PYTHONNOUSERSITE=1
export TASK2_WORKER_DIR="$HOME/cluster/task2/worker"
LABEL="${E5_LABEL:?set E5_LABEL (p100 / rtx3090)}"
mkdir -p "$E5/bundles" "$E5/restore"
echo ">>> E5 on $(hostname -s) label=$LABEL CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
"$PY" "$HOME/cluster/task4/gpu_portability/bundle_xgpu.py" save --label "$LABEL" --out "$E5/bundles" || exit 1
"$PY" "$HOME/cluster/task4/gpu_portability/bundle_xgpu.py" restore --label "$LABEL" \
    --bundles "$E5/bundles" --out "$E5/restore" || exit 1
echo ">>> E5 done on $(hostname -s)"
