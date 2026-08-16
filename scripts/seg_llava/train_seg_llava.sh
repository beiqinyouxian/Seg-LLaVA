#!/usr/bin/env bash
set -euo pipefail

: "${PRETRAIN_DATA:?Set PRETRAIN_DATA to blip_laion_cc_sbu_558k.json}"
: "${PRETRAIN_IMAGES:?Set PRETRAIN_IMAGES to the pretraining image root}"
: "${PRETRAIN_SEG_INDEX:?Set PRETRAIN_SEG_INDEX to the pretraining segmentation JSON}"
: "${PRETRAIN_SEG_IMAGES:?Set PRETRAIN_SEG_IMAGES to the pretraining mask image root}"
: "${FINETUNE_DATA:?Set FINETUNE_DATA to llava_v1_5_mix665k.json}"
: "${FINETUNE_IMAGES:?Set FINETUNE_IMAGES to the fine-tuning image root}"
: "${FINETUNE_SEG_INDEX:?Set FINETUNE_SEG_INDEX to the fine-tuning segmentation JSON}"
: "${FINETUNE_SEG_IMAGES:?Set FINETUNE_SEG_IMAGES to the fine-tuning mask image root}"

OUTPUT_ROOT="${OUTPUT_ROOT:-./checkpoints/seg-llava}"
GPUS="${GPUS:-0,1}"
export OUTPUT_ROOT GPUS

bash scripts/seg_llava/pretrain_seg_llava.sh
bash scripts/seg_llava/finetune_seg_llava.sh
