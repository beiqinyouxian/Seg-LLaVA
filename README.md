# Seg-LLaVA

Seg-LLaVA is a compact vision-language model based on the architecture described in *Seg-LLaVA: A small-scale large vision-language model with external visual prompts*.

The implementation uses:

- `microsoft/phi-2` as the language model;
- `openai/clip-vit-large-patch14-336` as the shared frozen visual encoder;
- level-2 Semantic-SAM masks as external visual prompts;
- a two-branch `Linear -> GELU -> Linear` connector;
- patch-wise interleaving of image and mask features;
- connector alignment followed by LoRA supervised fine-tuning.

## Project layout

```text
segllava/                    Python package
  model/vision_tower/        shared image/mask CLIP encoder
  model/connector/           MoF-MLP connector
  data/                      paired image-mask dataset pipeline
  train/                     training entry points
  eval/                      evaluation and inference entry points
scripts/seg_llava/           two-stage training scripts
tools/                       Semantic-SAM preprocessing
tests/                       component tests
```

## Installation

```bash
conda create -n seg-llava python=3.10 -y
conda activate seg-llava
pip install -e .
pip install flash-attn==2.5.7 --no-build-isolation
```

Semantic-SAM should be installed in a separate environment because its Detectron2/CUDA requirements can conflict with the training environment.

## Precompute segmentation prompts

```bash
python tools/precompute_semantic_sam.py \
  --annotations /data/llava/blip_laion_cc_sbu_558k.json \
  --image-root /data/llava/llava_pretrain/images \
  --output-root /data/seg_llava/pretrain_masks \
  --metadata-out /data/seg_llava/pretrain_seg.json \
  --checkpoint /models/swinT_only_sam_many2many.pth \
  --model-type T --level 2
```

## Train

Set the dataset and prompt paths, then launch the two stages:

```bash
export PRETRAIN_DATA=/data/llava/blip_laion_cc_sbu_558k.json
export PRETRAIN_IMAGES=/data/llava/llava_pretrain/images
export PRETRAIN_SEG_INDEX=/data/seg_llava/pretrain_seg.json
export PRETRAIN_SEG_IMAGES=/data/seg_llava/pretrain_masks
export FINETUNE_DATA=/data/llava/llava_v1_5_mix665k.json
export FINETUNE_IMAGES=/data/llava
export FINETUNE_SEG_INDEX=/data/seg_llava/finetune_seg.json
export FINETUNE_SEG_IMAGES=/data/seg_llava/finetune_masks
export GPUS=0,1
export OUTPUT_ROOT=./checkpoints/seg-llava
bash scripts/seg_llava/train_seg_llava.sh
```

## Inference

```bash
python -m segllava.eval.run_seg_llava \
  --model-path ./checkpoints/seg-llava/finetune \
  --image-file example.jpg \
  --mask-file example.seg.png \
  --object-labels "person, bicycle" \
  --conv-mode phi \
  --query "Describe the image in detail."
```

## License

Apache License 2.0. Model weights and datasets remain subject to their respective licenses.
