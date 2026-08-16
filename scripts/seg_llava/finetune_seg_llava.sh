#!/usr/bin/env bash
set -euo pipefail

OUTPUT_ROOT="${OUTPUT_ROOT:-./checkpoints/seg-llava}"
GPUS="${GPUS:-0,1}"

deepspeed --include "localhost:${GPUS}" --master_port "${MASTER_PORT:-29501}" segllava/train/train.py \
  --deepspeed ./scripts/zero2.json \
  --data_path "$FINETUNE_DATA" \
  --image_folder "$FINETUNE_IMAGES" \
  --seg_metadata_path "$FINETUNE_SEG_INDEX" \
  --seg_mask_folder "$FINETUNE_SEG_IMAGES" \
  --append_seg_labels True \
  --is_multimodal True \
  --conv_version phi \
  --model_name_or_path microsoft/phi-2 \
  --vision_tower segpair:openai/clip-vit-large-patch14-336 \
  --connector_type seg_connector \
  --mm_vision_select_layer -2 \
  --mm_vision_select_feature patch \
  --image_aspect_ratio square \
  --attn_implementation flash_attention_2 \
  --bf16 True \
  --tf32 True \
  --training_recipe lora \
  --lora_r 64 \
  --lora_alpha 16 \
  --lora_dropout 0.05 \
  --tune_type_llm lora \
  --tune_type_vision_tower frozen \
  --tune_type_connector full \
  --group_by_modality_length True \
  --pretrained_model_path "$OUTPUT_ROOT/pretrain" \
  --output_dir "$OUTPUT_ROOT/finetune" \
  --num_train_epochs "${FINETUNE_EPOCHS:-1}" \
  --per_device_train_batch_size "${FINETUNE_BATCH_PER_GPU:-4}" \
  --gradient_accumulation_steps 2 \
  --evaluation_strategy no \
  --save_strategy steps \
  --save_steps 5000 \
  --save_total_limit 1 \
  --learning_rate "${FINETUNE_LR:-2e-5}" \
  --mm_projector_lr "${CONNECTOR_LR:-2e-5}" \
  --weight_decay 0 \
  --warmup_ratio 0.03 \
  --lr_scheduler_type cosine \
  --logging_steps 1 \
  --model_max_length 2048 \
  --gradient_checkpointing True \
  --dataloader_num_workers "${DATALOADER_WORKERS:-8}" \
  --lazy_preprocess True \
  --report_to tensorboard
