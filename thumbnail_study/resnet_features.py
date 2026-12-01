"""Extract frozen ResNet-50 (ImageNet V2) thumbnail features for the full manifest.

The CNN counterpart to the CLIP embeddings: global-average-pooled 2048-d features
from 224x224 inputs. Thumbnails are padded to a square the same way as in
resolution_experiment.py. Chunks match the CLIP cache, so runs are resumable.

    python -m thumbnail_study.resnet_features --device cuda
"""

import argparse
import time
import zipfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

from .full_embeddings import CHUNK_SIZE, load_manifest, select_device
from .full_manifest import DEFAULT_ARCHIVE, DEFAULT_OUTPUT
from .full_run import save_file
from .images import read_thumbnail

FEATURES = 2048
FOLDER = "resnet50"
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


class Thumbnails(torch.utils.data.Dataset):
    def __init__(self, archive, members):
        self.archive_path = archive
        self.members = members
        self.archive = None

    def __len__(self):
        return len(self.members)

    def __getitem__(self, i):
        if self.archive is None:
            self.archive = zipfile.ZipFile(self.archive_path)
        image = ImageOps.pad(
            read_thumbnail(self.archive, self.members[i]),
            (224, 224),
            method=Image.Resampling.LANCZOS,
            color=(124, 116, 104),
        )
        return torch.from_numpy(np.asarray(image).copy())


def encoder(device):
    from torchvision.models import ResNet50_Weights, resnet50

    model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
    model.fc = torch.nn.Identity()
    return model.eval().to(device)


@torch.inference_mode()
def encode(args):
    rows, audit = load_manifest(args.corpus)
    if args.archive.stat().st_size != audit["archive_bytes"]:
        raise ValueError("Thumbnail archive differs from the manifest source")
    device = select_device(args.device)
    cache = args.corpus / FOLDER
    cache.mkdir(exist_ok=True)
    mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=device).view(1, 3, 1, 1)
    model = None
    done, started = 0, time.monotonic()
    for offset in range(0, len(rows), CHUNK_SIZE):
        path = cache / f"{offset:07d}.npz"
        if path.is_file():
            continue
        if model is None:
            model = encoder(device)
        chunk = rows[offset : offset + CHUNK_SIZE]
        loader = torch.utils.data.DataLoader(
            Thumbnails(args.archive, [r["archive_member"] for r in chunk]),
            batch_size=args.batch_size,
            num_workers=args.workers,
        )
        parts = []
        for pixels in loader:
            x = (pixels.to(device).permute(0, 3, 1, 2).float() / 255 - mean) / std
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                parts.append(model(x).float().cpu().numpy())
        features = np.concatenate(parts)
        if features.shape != (len(chunk), FEATURES) or not np.isfinite(features).all():
            raise ValueError(f"Invalid ResNet features in chunk {path.name}")
        save_file(
            path,
            lambda p, chunk=chunk, features=features: np.savez(
                p,
                video_ids=[r["video_id"] for r in chunk],
                features=features.astype(np.float16),
                manifest_sha256=audit["manifest_sha256"],
            ),
        )
        done += len(chunk)
        print(
            f"Saved ResNet-50 features through {offset + len(chunk):,}/{len(rows):,} "
            f"({done / (time.monotonic() - started):.0f} new thumbnails/s)",
            flush=True,
        )


def check_resnet(root, rows):
    expected = -(-len(rows) // CHUNK_SIZE)
    found = len(list((root / FOLDER).glob("*.npz")))
    if found < expected:
        raise SystemExit(
            f"Only {found}/{expected} ResNet chunks exist. Run "
            "`python -m thumbnail_study.resnet_features --device cuda` first."
        )


def load_resnet(rows, root, manifest_sha256):
    matrix = np.empty((len(rows), FEATURES), dtype=np.float32)
    for offset in range(0, len(rows), CHUNK_SIZE):
        chunk = rows[offset : offset + CHUNK_SIZE]
        path = root / FOLDER / f"{offset:07d}.npz"
        with np.load(path, allow_pickle=False) as saved:
            if (
                saved["video_ids"].tolist() != [r["video_id"] for r in chunk]
                or saved["manifest_sha256"].item() != manifest_sha256
            ):
                raise ValueError(f"ResNet chunk does not match the manifest: {path}")
            matrix[offset : offset + len(chunk)] = saved["features"]
    return matrix


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--batch-size", default=128, type=int)
    parser.add_argument("--workers", default=6, type=int)
    encode(parser.parse_args())
