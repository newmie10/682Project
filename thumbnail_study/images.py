"""Extract frozen CLIP embeddings from archived thumbnails and video titles."""

from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import torch
from PIL import Image, ImageOps
from transformers import CLIPModel, CLIPProcessor

CLIP_MODEL = "openai/clip-vit-base-patch32"


def read_thumbnail(archive, member):
    with archive.open(member) as source, Image.open(source) as image:
        if image.format != "JPEG":
            raise ValueError(f"Expected JPEG, found {image.format}")
        return ImageOps.exif_transpose(image).convert("RGB")


def clip_batch(model, processor, images, titles, device):
    squares = [
        ImageOps.pad(
            image, (224, 224), method=Image.Resampling.BILINEAR, color=(123, 117, 104)
        )
        for image in images
    ]
    inputs = processor(
        images=squares,
        text=titles,
        padding=True,
        truncation=True,
        max_length=77,
        return_tensors="pt",
    ).to(device)
    if device.type == "cuda":
        inputs["pixel_values"] = inputs["pixel_values"].half()
    with torch.inference_mode():
        output = model(**inputs)
    return (
        output.image_embeds.float().cpu().numpy(),
        output.text_embeds.float().cpu().numpy(),
    )


def embeddings(rows, archive_path, cache, device):
    ids = [r["video_id"] for r in rows]
    if cache.exists():
        with np.load(cache, allow_pickle=False) as saved:
            stored = saved["video_ids"].tolist()
            lookup = {video: i for i, video in enumerate(stored)}
            if len(lookup) != len(stored) or not set(ids).issubset(lookup):
                raise ValueError(f"Incompatible feature cache at {cache}")
            order = [lookup[v] for v in ids]
            return saved["title"][order], saved["image"][order]
    processor = CLIPProcessor.from_pretrained(CLIP_MODEL)
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    model = CLIPModel.from_pretrained(CLIP_MODEL, dtype=dtype).eval().to(device)
    texts, pictures = [], []
    with ZipFile(archive_path) as archive:
        for begin in range(0, len(rows), 32):
            batch = rows[begin : begin + 32]
            images = [read_thumbnail(archive, r["archive_member"]) for r in batch]
            image, title = clip_batch(
                model, processor, images, [r["title"] for r in batch], device
            )
            pictures.append(image)
            texts.append(title)
            if begin % 1024 == 0:
                print(
                    f"Embedded {begin + len(batch):,}/{len(rows):,} videos", flush=True
                )
    title, image = np.concatenate(texts), np.concatenate(pictures)
    cache.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=cache.parent) as temp:
        stage = Path(temp) / "clip.npz"
        np.savez(stage, video_ids=ids, title=title, image=image)
        stage.replace(cache)
    return title, image
