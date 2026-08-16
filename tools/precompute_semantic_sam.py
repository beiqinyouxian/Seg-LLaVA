#!/usr/bin/env python3
"""Precompute Seg-LLaVA visual prompts with the official Semantic-SAM API.

Semantic-SAM is deliberately kept outside the training environment because its
Detectron2/CUDA dependency set conflicts with modern Transformers installations.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image


PALETTE = np.asarray([
    (239, 83, 80), (66, 165, 245), (102, 187, 106), (255, 202, 40),
    (171, 71, 188), (38, 198, 218), (255, 112, 67), (124, 179, 66),
], dtype=np.uint8)


def labels_from_masks(masks):
    labels = []
    for mask in masks:
        label = next((mask.get(k) for k in ("class_name", "category_name", "label", "class") if mask.get(k)), None)
        if isinstance(label, (list, tuple)):
            label = label[0] if label else None
        if label is not None:
            labels.append(str(label))
    return list(dict.fromkeys(labels))


def render_prompt(image, masks, max_masks):
    canvas = np.full((image.height, image.width, 3), 127, dtype=np.uint8)
    ranked = sorted(masks, key=lambda item: float(item.get("area", 0)), reverse=True)[:max_masks]
    # Large regions first, so smaller objects remain visible.
    for idx, item in enumerate(ranked):
        segmentation = np.asarray(item["segmentation"], dtype=bool)
        if segmentation.shape != canvas.shape[:2]:
            raise ValueError(f"Mask shape {segmentation.shape} does not match image {canvas.shape[:2]}")
        canvas[segmentation] = PALETTE[idx % len(PALETTE)]
    return Image.fromarray(canvas), ranked


def build_generator(args):
    if args.backend == "dummy":
        class DummyGenerator:
            def generate(self, input_image):
                height, width = np.asarray(input_image).shape[:2]
                return [{"segmentation": np.ones((height, width), dtype=bool), "area": height * width}]
        return DummyGenerator(), lambda path: (Image.open(path).convert("RGB"), Image.open(path).convert("RGB"))

    try:
        import torch
        from semantic_sam import prepare_image, build_semantic_sam, SemanticSamAutomaticMaskGenerator
    except ImportError as exc:
        raise SystemExit(
            "Semantic-SAM is not importable. Install UX-Decoder/Semantic-SAM in a separate "
            "environment, or use --backend dummy for a plumbing test."
        ) from exc
    model = build_semantic_sam(model_type=args.model_type, ckpt=args.checkpoint)
    if torch.cuda.is_available():
        model = model.cuda()
    generator = SemanticSamAutomaticMaskGenerator(model, level=[args.level])
    return generator, lambda path: prepare_image(image_pth=str(path))


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotations", required=True, help="LLaVA-format JSON annotation file")
    parser.add_argument("--image-root", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--metadata-out", required=True)
    parser.add_argument("--checkpoint")
    parser.add_argument("--model-type", choices=("T", "L"), default="T")
    parser.add_argument("--level", type=int, choices=range(1, 7), default=2)
    parser.add_argument("--max-masks", type=int, default=64)
    parser.add_argument("--backend", choices=("semantic-sam", "dummy"), default="semantic-sam")
    parser.add_argument("--limit", type=int)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.backend == "semantic-sam" and not args.checkpoint:
        raise SystemExit("--checkpoint is required with --backend semantic-sam")
    annotations = json.loads(Path(args.annotations).read_text(encoding="utf-8"))
    image_names = list(dict.fromkeys(item["image"] for item in annotations if "image" in item))
    if args.limit is not None:
        image_names = image_names[:args.limit]
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    generator, prepare = build_generator(args)
    index = {}
    for number, image_name in enumerate(image_names, 1):
        source = Path(args.image_root) / image_name
        original, model_input = prepare(source)
        if not isinstance(original, Image.Image):
            original = Image.fromarray(np.asarray(original)).convert("RGB")
        masks = generator.generate(model_input)
        prompt, ranked = render_prompt(original, masks, args.max_masks)
        digest = hashlib.sha1(image_name.encode("utf-8")).hexdigest()[:12]
        relative_mask = f"{digest}.seg.png"
        prompt.save(output_root / relative_mask)
        index[image_name] = {"mask": relative_mask, "labels": labels_from_masks(ranked)}
        if number % 100 == 0 or number == len(image_names):
            print(f"processed {number}/{len(image_names)}")
    Path(args.metadata_out).write_text(json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
