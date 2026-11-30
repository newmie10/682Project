"""Encode the full manifest in independently restartable CLIP chunks."""

import argparse
import csv
import json
import time
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import torch
from transformers import CLIPModel, CLIPProcessor

from .full_manifest import DEFAULT_ARCHIVE, DEFAULT_OUTPUT, file_sha
from .images import CLIP_MODEL, clip_batch, read_thumbnail

CHUNK_SIZE = 1024
EMBEDDING_SIZE = 512
PREVIOUS_CACHES = (
    Path("artifacts/thumbnail_scale/features/clip.npz"),
    Path("artifacts/locked_clip_embeddings.npz"),
)


def load_manifest(root):
    path = root / "manifest.csv"
    audit = json.loads((root / "audit.json").read_text())
    if file_sha(path) != audit["manifest_sha256"]:
        raise ValueError("Full manifest changed after the splits were frozen")
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream)), audit


def previous_embeddings():
    records = {}
    for path in PREVIOUS_CACHES:
        if not path.is_file():
            continue
        with np.load(path, allow_pickle=False) as cache:
            images, titles, ids = cache["image"], cache["title"], cache["video_ids"]
        if images.shape != (len(ids), EMBEDDING_SIZE) or images.shape != titles.shape:
            raise ValueError(f"Unexpected dimensions in prior CLIP cache {path}")
        records.update({key: (i, images, titles) for i, key in enumerate(ids)})
    return records


def select_device(name):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise SystemExit(
            "CUDA is unavailable in this shell. Use the laptop terminal or pass --device cpu."
        )
    return torch.device(name)


def batch_features(rows, encoder, processor, archive, device, batch_size):
    for start in range(0, len(rows), batch_size):
        batch = rows[start : start + batch_size]
        decoded = [read_thumbnail(archive, row["archive_member"]) for row in batch]
        yield clip_batch(
            encoder, processor, decoded, [r["title"] for r in batch], device
        )


def encode(args):
    import fcntl

    rows, audit = load_manifest(args.output)
    if args.archive.stat().st_size != audit["archive_bytes"]:
        raise ValueError("Thumbnail archive differs from the manifest source")
    device = select_device(args.device)
    torch.set_num_threads(args.threads)
    old = previous_embeddings()
    cache = args.output / "embeddings"
    cache.mkdir(exist_ok=True)
    # Keep each per-video embedding addressable, even for different videos with the same image.
    reused = sum(r["video_id"] in old for r in rows)
    print(
        f"{len(rows):,} videos on {device}; {reused:,} reusable CLIP embeddings",
        flush=True,
    )
    model = processor = None
    encoded, completed, new_chunks = 0, 0, 0
    start_time = time.monotonic()
    with ExitStack() as resources:
        archive = resources.enter_context(ZipFile(args.archive))
        lock = resources.enter_context((cache / ".lock").open("a"))
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise SystemExit("An encoder is already writing this cache.") from error
        for begin in range(0, len(rows), CHUNK_SIZE):
            chunk = rows[begin : begin + CHUNK_SIZE]
            stage = cache / f"{begin:07d}.npz"
            if stage.is_file():
                completed += len(chunk)
                continue
            if args.max_chunks is not None and new_chunks == args.max_chunks:
                break
            images = np.empty((len(chunk), EMBEDDING_SIZE), dtype=np.float32)
            titles = np.empty_like(images)
            missing, indices = [], []
            for i, row in enumerate(chunk):
                saved = old.get(row["video_id"])
                if saved is None:
                    missing.append(row)
                    indices.append(i)
                else:
                    j, image, title = saved
                    images[i], titles[i] = image[j], title[j]
            if missing:
                if model is None:
                    processor = CLIPProcessor.from_pretrained(args.clip_model)
                    fast_half = (
                        device.type == "cuda"
                        and torch.cuda.get_device_capability(device)[0] >= 7
                    )
                    dtype = torch.float16 if fast_half else torch.float32
                    model = (
                        CLIPModel.from_pretrained(args.clip_model, torch_dtype=dtype)
                        .eval()
                        .to(device)
                    )
                batches = batch_features(
                    missing, model, processor, archive, device, args.batch_size
                )
                for offset, (img, txt) in enumerate(batches):
                    idx = indices[
                        offset * args.batch_size : offset * args.batch_size + len(img)
                    ]
                    images[idx], titles[idx] = img, txt
                encoded += len(missing)
            if not np.isfinite(images).all() or not np.isfinite(titles).all():
                raise ValueError(f"Nonfinite feature values in chunk {stage.name}")
            with TemporaryDirectory(dir=cache) as tmp:
                temp = Path(tmp) / stage.name
                np.savez(
                    temp,
                    video_ids=[r["video_id"] for r in chunk],
                    image=images,
                    title=titles,
                    manifest_sha256=audit["manifest_sha256"],
                    device=str(device),
                )
                temp.replace(stage)
            new_chunks += 1
            completed += len(chunk)
            rate = encoded / (time.monotonic() - start_time)
            print(
                f"Cached {completed:,}/{len(rows):,} ({encoded:,} newly encoded, {rate:.1f} new videos/s)",
                flush=True,
            )
    return completed


def load_embeddings(rows, root, manifest_sha256):
    images = np.empty((len(rows), EMBEDDING_SIZE), dtype=np.float32)
    titles = np.empty_like(images)
    for begin in range(0, len(rows), CHUNK_SIZE):
        end = min(begin + CHUNK_SIZE, len(rows))
        path = root / "embeddings" / f"{begin:07d}.npz"
        with np.load(path, allow_pickle=False) as chunk:
            keys = [row["video_id"] for row in rows[begin:end]]
            if (
                chunk["video_ids"].tolist() != keys
                or chunk["manifest_sha256"].item() != manifest_sha256
            ):
                raise ValueError(f"Chunk does not match the frozen manifest: {path}")
            images[begin:end], titles[begin:end] = chunk["image"], chunk["title"]
    return titles, images


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", default=DEFAULT_ARCHIVE, type=Path)
    parser.add_argument("--output", default=DEFAULT_OUTPUT, type=Path)
    parser.add_argument("--clip-model", default=CLIP_MODEL)
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--threads", default=6, type=int)
    parser.add_argument("--batch-size", default=64, type=int)
    parser.add_argument("--max-chunks", type=int)
    args = parser.parse_args()
    if (
        args.threads < 1
        or args.batch_size < 1
        or (args.max_chunks is not None and args.max_chunks < 1)
    ):
        parser.error("Thread, batch and chunk counts must be positive.")
    encode(args)
