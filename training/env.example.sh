#!/usr/bin/env bash
# Source from the root of RoboDemo after downloading server-side assets.
export ROBODEMO_ASSETS="${ROBODEMO_ASSETS:-/data/robodemo}"
export ROBODEMO_DATA_ROOT="$ROBODEMO_ASSETS/datasets/IG-10K-Dataset"
export ROBODEMO_QWEN="$ROBODEMO_ASSETS/models/Qwen3-VL-4B-Instruct"
export ROBODEMO_BACKBONE="$ROBODEMO_ASSETS/models/policy-backbone"
export ROBODEMO_VJEPA2_SOURCE="$PWD/vendor/vjepa2"
export ROBODEMO_VJEPA2_WEIGHTS="$ROBODEMO_ASSETS/models/vjepa2/vjepa2-ac-vitg.pt"
export ROBODEMO_RETRIEVAL_QWEN="$ROBODEMO_ASSETS/models/Qwen3-VL-Embedding-2B"
export ROBODEMO_RETRIEVAL_DINO="$ROBODEMO_ASSETS/models/dinov3-vith16plus-pretrain-lvd1689m"
export TOKENIZERS_PARALLELISM=false
export NO_ALBUMENTATIONS_UPDATE=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
