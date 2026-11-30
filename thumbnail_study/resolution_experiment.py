"""Measure the value of thumbnail detail with a frozen ResNet-50."""

import argparse
import csv
import fcntl
import json
import time
from pathlib import Path
from zipfile import ZipFile

import joblib
import numpy as np
import torch
from PIL import Image, ImageOps
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, normalize
from threadpoolctl import threadpool_limits

from .evaluation import group_indices, score, thumbnail_gain
from .full_embeddings import CHUNK_SIZE, load_embeddings, load_manifest, select_device
from .full_manifest import DEFAULT_OUTPUT, file_sha
from .full_run import SEEDS, save_csv, save_file, save_json, transform_text_features
from .images import read_thumbnail
from .model import FEATURE_DIM, SEED, load_head, predict_log, train_head

RESOLUTIONS = (32, 64, 224)
BASELINE = "title_metadata"
ARMS = tuple(f"resnet_{size}" for size in RESOLUTIONS)
FEATURES = 2048
BATCH_SIZE = 32
TRAIN_BATCH = 512
EPOCHS = 25


def export_encoder(source, output):
    # Export locally so the cluster needs only PyTorch, with no torchvision wheel.
    from torchvision.models import resnet50

    backbone = resnet50(weights=None)
    backbone.load_state_dict(torch.load(source, weights_only=True, map_location="cpu"))
    encoder = torch.nn.Sequential(*list(backbone.children())[:-1], torch.nn.Flatten(1))
    with torch.inference_mode():
        module = torch.jit.script(encoder.eval())
    output.parent.mkdir(exist_ok=True, parents=True)
    save_file(output, module.save)


def pixels(images, size):
    resample = Image.Resampling.LANCZOS
    # Match the 224x224 framing at all resolutions. Simulate information loss,
    # then restore the network's input geometry without stretching the thumbnail.
    if size != 224:
        images = [
            image.resize((size, size), resample).resize((224, 224), resample)
            for image in images
        ]
    return np.stack([np.asarray(image) for image in images])


@torch.inference_mode()
def embed(encoder, archive, rows, device):
    result = np.empty((len(RESOLUTIONS), len(rows), FEATURES), dtype=np.float32)
    mean = torch.tensor((0.485, 0.456, 0.406), device=device).view(1, 3, 1, 1)
    std = torch.tensor((0.229, 0.224, 0.225), device=device).view(1, 3, 1, 1)
    for begin in range(0, len(rows), BATCH_SIZE):
        batch = rows[begin : begin + BATCH_SIZE]
        images = [
            ImageOps.pad(
                read_thumbnail(archive, row["archive_member"]),
                (224, 224),
                method=Image.Resampling.LANCZOS,
                color=(124, 116, 104),
            )
            for row in batch
        ]
        for i, size in enumerate(RESOLUTIONS):
            x = torch.from_numpy(pixels(images, size)).to(device)
            x = (x.permute(0, 3, 1, 2).float() / 255 - mean) / std
            result[i, begin : begin + len(batch)] = encoder(x).cpu().numpy()
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite ResNet features")
    return result


def encode(args, rows, audit, device):
    if args.archive.stat().st_size != audit["archive_bytes"]:
        raise ValueError("Thumbnail archive differs from the manifest source")
    cache = args.output / "embeddings"
    cache.mkdir(exist_ok=True)
    encoder = None
    start = time.monotonic()
    processed = 0
    with ZipFile(args.archive) as archive:
        for offset in range(0, len(rows), CHUNK_SIZE):
            path = cache / f"{offset:07d}.npz"
            if path.is_file():
                continue
            chunk = rows[offset : offset + CHUNK_SIZE]
            if encoder is None:
                encoder = torch.jit.load(str(args.encoder), map_location=device).eval()
                embed(encoder, archive, chunk[:2], device)
                print("ResNet smoke test passed at all three resolutions", flush=True)
            features = embed(encoder, archive, chunk, device)
            save_file(
                path,
                lambda p, chunk=chunk, features=features: np.savez(
                    p, video_ids=[row["video_id"] for row in chunk], features=features
                ),
            )
            processed += len(chunk)
            rate = processed / (time.monotonic() - start)
            print(
                f"Saved ResNet features for {offset + len(chunk):,}/{len(rows):,} thumbnails "
                f"at all resolutions ({rate:.1f} new thumbnails/s)",
                flush=True,
            )


def load_features(root, rows, arm):
    matrix = np.empty((len(rows), FEATURES), dtype=np.float32)
    for offset in range(0, len(rows), CHUNK_SIZE):
        chunk = rows[offset : offset + CHUNK_SIZE]
        path = root / "embeddings" / f"{offset:07d}.npz"
        with np.load(path, allow_pickle=False) as saved:
            vectors = saved["features"][arm]
            if (
                saved["video_ids"].tolist() != [row["video_id"] for row in chunk]
                or vectors.shape != (len(chunk), FEATURES)
                or not np.isfinite(vectors).all()
            ):
                raise ValueError(f"Invalid ResNet feature cache: {path}")
            matrix[offset : offset + len(chunk)] = vectors
    return matrix


def baseline_forecasts(benchmark, held):
    keys = {row["video_id"] for row in held}
    predictions = {}
    with (benchmark / "predictions.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            if row["day"] != "30":
                continue
            key = (int(row["seed"]), row["video_id"])
            value = float(row["clip_title_baseline"])
            if key in predictions or not np.isfinite(value) or value < 0:
                raise ValueError("Invalid day-30 benchmark baseline forecasts")
            predictions[key] = value
    if predictions.keys() != {(seed, video) for seed in SEEDS for video in keys}:
        raise ValueError("Benchmark baseline and resolution test split differ")
    return {
        seed: np.array([predictions[seed, row["video_id"]] for row in held])
        for seed in SEEDS
    }


def score_forecasts(held, observed, forecasts):
    comparisons = (
        *((BASELINE, arm) for arm in ARMS),
        *((arm, ARMS[-1]) for arm in ARMS[:-1]),
    )
    groups = {"overall": np.arange(len(held))}
    for (category,), group in group_indices(held, "category").items():
        if len(group) >= 100 and len({held[i]["handle"] for i in group}) >= 30:
            groups[category] = group
    report = {}
    for name, group in groups.items():
        actual = observed[group]
        subset = [held[i] for i in group]
        values = {arm: pred[group] for arm, pred in forecasts.items()}
        report[name] = {
            "videos": len(group),
            "creators": len({row["handle"] for row in subset}),
            "metrics": {arm: score(actual, p) for arm, p in values.items()},
            "paired_gains": {
                f"{challenger}_over_{reference}": thumbnail_gain(
                    subset, actual, values, reference, challenger
                )
                for reference, challenger in comparisons
            },
        }
    return report


def fit(args, rows, included, audit, device):
    train, val, test = (
        np.flatnonzero([row["split"] == label for row in rows])
        for label in ("train", "validation", "test")
    )
    held = [rows[i] for i in test]
    actual = np.asarray([int(row["views_30"]) for row in rows])
    target = np.log1p(actual)
    benchmark = args.corpus / "benchmark"
    forecasts = {
        seed: {BASELINE: pred}
        for seed, pred in baseline_forecasts(benchmark, held).items()
    }
    print("Loading the benchmark title and metadata features", flush=True)
    full_rows, _ = load_manifest(args.corpus)
    title, original_images = load_embeddings(
        full_rows, args.corpus, audit["manifest_sha256"]
    )
    del full_rows, original_images
    prep = joblib.load(benchmark / "preprocessing.joblib")
    _, text = transform_text_features(prep, rows, title[included])
    del prep, title

    for arm_index, arm in enumerate(ARMS):
        print(f"Preparing {arm} features", flush=True)
        image = load_features(args.output, rows, arm_index)
        projection = args.output / f"{arm}-pca.joblib"
        if projection.is_file():
            transform = joblib.load(projection)
        else:
            transform = make_pipeline(
                PCA(
                    n_components=FEATURE_DIM, svd_solver="randomized", random_state=SEED
                ),
                StandardScaler(),
            ).fit(normalize(image[train]))
            save_file(
                projection, lambda p, transform=transform: joblib.dump(transform, p)
            )
        features = np.column_stack(
            (text, transform.transform(normalize(image)))
        ).astype(np.float32)
        del image
        for seed in SEEDS:
            path = args.output / f"{arm}-{seed}.pt"
            if path.is_file():
                state = torch.load(path, weights_only=True, map_location="cpu")
                print(f"Reusing {path.name}", flush=True)
            else:
                print(
                    f"Training {arm}, seed {seed} on {len(train):,} videos", flush=True
                )
                _, state = train_head(
                    features[train],
                    features[val],
                    target[train],
                    target[val],
                    device,
                    seed=seed,
                    batch_size=TRAIN_BATCH,
                    max_epochs=EPOCHS,
                )
                save_file(path, lambda p, state=state: torch.save(state, p))
                print(f"Saved {path.name}, epoch {state['best_epoch']}", flush=True)
            forecasts[seed][arm] = np.expm1(
                predict_log(load_head(state, device), features[test], device)
            )
    save_csv(
        args.output / "predictions.csv",
        ("seed", "video_id", "category", "views_30", BASELINE, *ARMS),
        (
            (
                seed,
                row["video_id"],
                row["category"],
                actual[index],
                *(forecasts[seed][arm][i] for arm in (BASELINE, *ARMS)),
            )
            for seed in SEEDS
            for i, (row, index) in enumerate(zip(held, test, strict=True))
        ),
    )
    return {
        seed: score_forecasts(held, actual[test], predictions)
        for seed, predictions in forecasts.items()
    }


def run(args):
    device = select_device(args.device)
    torch.set_num_threads(args.threads)
    rows, audit = load_manifest(args.corpus)
    included = np.flatnonzero([row["split"] != "prior_holdout" for row in rows])
    rows = [rows[i] for i in included]
    benchmark = args.corpus / "benchmark"
    baseline_files = {
        "predictions.csv": file_sha(benchmark / "predictions.csv"),
        "preprocessing.joblib": file_sha(benchmark / "preprocessing.joblib"),
    }
    lock = json.loads((benchmark / "forecast_lock.json").read_text())
    if any(lock.get(name) != digest for name, digest in baseline_files.items()):
        raise ValueError(
            "The title and metadata baseline differs from the frozen benchmark"
        )
    config = {
        "manifest_sha256": audit["manifest_sha256"],
        "split_counts": {
            k: audit["split_counts"][k] for k in ("train", "validation", "test")
        },
        "encoder_sha256": file_sha(args.encoder),
        "resolution_pixels": list(RESOLUTIONS),
        "baseline": baseline_files,
        "device": device.type,
        "seeds": list(SEEDS),
        "day": 30,
        "train_batch": TRAIN_BATCH,
        "epochs": EPOCHS,
    }
    path = args.output / "run.json"
    if path.exists():
        if config != json.loads(path.read_text()):
            raise ValueError("Run configuration differs from the existing checkpoints")
    else:
        save_json(path, config)
    if (args.output / "metrics.json").is_file():
        print("The resolution experiment already finished", flush=True)
        return
    print(f"ResNet-50 on {device}; {len(rows):,} thumbnails", flush=True)
    encode(args, rows, audit, device)
    print("Feature extraction complete", flush=True)
    results = fit(args, rows, included, audit, device)
    save_json(args.output / "metrics.json", {**config, "results": results})
    print("Scored the resolution experiment", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--output", type=Path, default=Path("artifacts/resolution_experiment")
    )
    parser.add_argument("--archive", type=Path, default=Path("img_yt.zip"))
    parser.add_argument("--encoder", type=Path, required=True)
    parser.add_argument("--export-weights", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    if args.export_weights:
        torch.set_num_threads(2)
        export_encoder(args.export_weights, args.encoder)
        return
    args.output.mkdir(exist_ok=True, parents=True)
    with (args.output / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise SystemExit("The resolution experiment is already running.") from error
        with threadpool_limits(limits=args.threads):
            run(args)


if __name__ == "__main__":
    main()
