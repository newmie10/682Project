"""Encode detected text masks and matched control regions with frozen CLIP."""

from zipfile import ZipFile

import cv2
import numpy as np
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

from .images import clip_batch, read_thumbnail

FILL = (123, 117, 104)
SIZE = 320


def detector(path):
    model = cv2.dnn_TextDetectionModel_DB(str(path))
    model.setInputSize((SIZE, SIZE))
    model.setInputMean((123.675, 116.28, 103.53))
    model.setInputScale(tuple(1 / (255 * value) for value in (0.229, 0.224, 0.225)))
    model.setBinaryThreshold(0.3)
    model.setPolygonThreshold(0.5)
    model.setUnclipRatio(2)
    model.setMaxCandidates(200)
    return model


def mask_images(image, model):
    pixels = np.asarray(image.resize((SIZE, SIZE), Image.Resampling.BILINEAR))
    polygons, _ = model.detect(np.ascontiguousarray(pixels[:, :, ::-1]))
    small = np.zeros((SIZE, SIZE), dtype=np.uint8)
    for polygon in polygons:
        cv2.fillPoly(small, [np.asarray(polygon, dtype=np.int32)], 1)
    if not small.any():
        return None, 0, None
    width, height = image.size
    text = cv2.resize(small, (width, height), interpolation=cv2.INTER_NEAREST).astype(
        bool
    )
    area = int(text.sum())
    if not area:
        return None, 0, None
    offsets = [
        (height * y // 4, width * x // 4) for y in range(4) for x in range(4) if x or y
    ]
    controls = (np.roll(text, (y, x), axis=(0, 1)) for y, x in offsets)
    control = min(controls, key=lambda candidate: np.count_nonzero(candidate & text))
    overlap = np.count_nonzero(control & text) / area
    coverage = area / text.size
    if overlap > 0.05:
        return None, coverage, overlap
    pixels = np.asarray(image)
    pictures = []
    for mask in (text, control):
        variant = pixels.copy()
        variant[mask] = FILL
        pictures.append(Image.fromarray(variant))
    return pictures, coverage, overlap


def encode(args, rows, device):
    if args.cache.is_file():
        with np.load(args.cache, allow_pickle=False) as cache:
            if cache["video_id"].tolist() != [r["video_id"] for r in rows]:
                raise ValueError("Mask cache and cohort differ")
            return tuple(
                cache[k] for k in ("indices", "vectors", "coverage", "overlap")
            )
    model = detector(args.detector)
    processor = CLIPProcessor.from_pretrained(args.clip_model)
    encoder = CLIPModel.from_pretrained(args.clip_model).eval().to(device)
    eligible, vectors, coverage, overlap = [], [], [], []
    with ZipFile(args.archive) as archive:
        for start in range(0, len(rows), 32):
            pictures = []
            for i, row in enumerate(rows[start : start + 32], start):
                variants, fraction, shared = mask_images(
                    read_thumbnail(archive, row["archive_member"]), model
                )
                coverage.append(fraction)
                overlap.append(float("nan") if shared is None else shared)
                if variants is not None:
                    eligible.append(i)
                    pictures.extend(variants)
            if pictures:
                features, _ = clip_batch(
                    encoder, processor, pictures, [""] * len(pictures), device
                )
                vectors.extend(features.reshape(-1, 2, features.shape[-1]))
            if start % 256 == 0:
                print(
                    f"Processed {min(start + 32, len(rows)):,}/{len(rows):,} thumbnails",
                    flush=True,
                )
    result = (
        np.array(eligible, dtype=np.intp),
        np.array(vectors),
        np.array(coverage),
        np.array(overlap),
    )
    temporary = args.cache.with_suffix(".partial.npz")
    np.savez(
        temporary,
        video_id=[r["video_id"] for r in rows],
        indices=result[0],
        vectors=result[1],
        coverage=result[2],
        overlap=result[3],
    )
    temporary.replace(args.cache)
    return result
