"""Train and score both matched CLIP models on the frozen full-corpus split."""

import argparse
import csv
import fcntl
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, normalize
from threadpoolctl import threadpool_limits

from .data import DAYS
from .evaluation import compare, donor_indices, paired_error_gain, score
from .full_embeddings import load_embeddings, load_manifest, select_device
from .full_manifest import DEFAULT_OUTPUT, file_sha
from .model import (
    FEATURE_DIM,
    SEED,
    fit_title_transform,
    load_head,
    predict_log,
    train_head,
)

ARMS = ("metadata", "clip_title_baseline", "clip_image")
SEEDS = (SEED, SEED + 1)


def basic_features(rows):
    titles = [r["title"] for r in rows]
    categories = [[r["category"]] for r in rows]
    subscribers = [[float(r["user_subscribers"])] for r in rows]
    lengths = np.log1p([[len(title.split())] for title in titles])
    return titles, categories, subscribers, lengths


def fit_preprocessing(rows, train, title, image):
    def compress(matrix):
        return make_pipeline(
            PCA(n_components=FEATURE_DIM, svd_solver="randomized", random_state=SEED),
            StandardScaler(),
        ).fit(normalize(matrix[train]))

    training_rows = [rows[i] for i in train]
    _, categories, subscribers, lengths = basic_features(training_rows)
    return {
        "lexical_title": fit_title_transform(training_rows),
        "category": OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(
            categories
        ),
        "subscriber": StandardScaler().fit(subscribers),
        "length": StandardScaler().fit(lengths),
        "clip_title": compress(title),
        "clip_image": compress(image),
    }


def transform_text_features(preprocessing, rows, title):
    titles, categories, subscribers, lengths = basic_features(rows)
    metadata = np.column_stack(
        (
            preprocessing["subscriber"].transform(subscribers),
            preprocessing["category"].transform(categories),
        )
    ).astype(np.float32)
    text = np.column_stack(
        (
            metadata,
            preprocessing["lexical_title"].transform(titles),
            preprocessing["length"].transform(lengths),
            preprocessing["clip_title"].transform(normalize(title)),
        )
    ).astype(np.float32)
    return metadata, text


def transform_features(preprocessing, rows, title, image):
    metadata, text = transform_text_features(preprocessing, rows, title)
    image = preprocessing["clip_image"].transform(normalize(image))
    return dict(
        zip(
            ARMS,
            (metadata, text, np.column_stack((text, image)).astype(np.float32)),
            strict=True,
        )
    )


def save_file(path, write):
    with TemporaryDirectory(dir=path.parent) as directory:
        stage = Path(directory) / path.name
        write(stage)
        stage.replace(path)


def save_json(path, data):
    save_file(path, lambda p: p.write_text(json.dumps(data, indent=2) + "\n"))


def prepare_features(root, rows, indices, title, image):
    root.mkdir(exist_ok=True, parents=True)
    path = root / "preprocessing.joblib"
    if path.exists():
        preprocessing = joblib.load(path)
    else:
        print(f"Fitting preprocessing on {len(indices):,} videos", flush=True)
        preprocessing = fit_preprocessing(rows, indices, title, image)
        save_file(path, lambda p: joblib.dump(preprocessing, p))
    return transform_features(preprocessing, rows, title, image)


def fit_models(
    root,
    features,
    targets,
    train,
    valid,
    seeds,
    arms,
    device,
    batch,
    max_epochs,
):
    for seed in seeds:
        for arm in arms:
            x = features[arm]
            train_x = x[train]
            val_x = x[valid]
            for i, day in enumerate(DAYS):
                path = root / f"{arm}-{seed}-day{day}.pt"
                if path.exists():
                    continue
                print(
                    f"Training {arm}, seed {seed}, day {day}, {len(train):,} videos on {device}",
                    flush=True,
                )
                _, saved = train_head(
                    train_x,
                    val_x,
                    targets[train, i],
                    targets[valid, i],
                    device,
                    seed=seed,
                    batch_size=batch,
                    max_epochs=max_epochs,
                )
                save_file(path, lambda p, state=saved: torch.save(state, p))
                print(f"Saved {path.name}, epoch {saved['best_epoch']}", flush=True)


def save_csv(path, header, rows):
    def write(destination):
        with destination.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(header)
            writer.writerows(rows)

    save_file(path, write)


def forecast(root, subset, features, test, device):
    predictions, swaps = [], []
    source, donor = donor_indices(subset, np.arange(len(subset)))
    width = features[ARMS[1]].shape[1]
    swapped_features = np.column_stack(
        (features[ARMS[1]][test[source]], features[ARMS[2]][test[donor], width:])
    )
    for seed in SEEDS:
        for day in DAYS:
            forecasts = []
            for arm in ARMS:
                state = torch.load(
                    root / f"{arm}-{seed}-day{day}.pt",
                    map_location="cpu",
                    weights_only=True,
                )
                head = load_head(state, device)
                forecasts.append(
                    np.expm1(predict_log(head, features[arm][test], device))
                )
            swap_values = np.expm1(predict_log(head, swapped_features, device))
            predictions.extend(
                (seed, day, row["video_id"], *(values[i] for values in forecasts))
                for i, row in enumerate(subset)
            )
            swaps.extend(
                (seed, day, subset[i]["video_id"], subset[j]["video_id"], value)
                for i, j, value in zip(source, donor, swap_values, strict=True)
            )
    save_csv(root / "predictions.csv", ("seed", "day", "video_id", *ARMS), predictions)
    save_csv(
        root / "swaps.csv", ("seed", "day", "video_id", "donor", "forecast"), swaps
    )
    files = [
        root / name
        for name in ("predictions.csv", "swaps.csv", "run.json", "preprocessing.joblib")
    ]
    files.extend(sorted(root.glob("*.pt")))
    save_json(
        root / "forecast_lock.json", {path.name: file_sha(path) for path in files}
    )


def evaluate(root, subset):
    hashes = json.loads((root / "forecast_lock.json").read_text())
    if any(file_sha(root / name) != digest for name, digest in hashes.items()):
        raise ValueError("Saved files differ from the forecast lock")
    result_index = np.arange(len(subset))
    source, donor = donor_indices(subset, result_index)
    unique, inverse, counts = np.unique(source, return_inverse=True, return_counts=True)
    ids = [r["video_id"] for r in subset]
    with (root / "predictions.csv").open(newline="") as stream:
        predictions = {
            (int(r["seed"]), int(r["day"]), r["video_id"]): r
            for r in csv.DictReader(stream)
        }
    with (root / "swaps.csv").open(newline="") as stream:
        swaps = {
            (int(r["seed"]), int(r["day"]), r["video_id"], r["donor"]): float(
                r["forecast"]
            )
            for r in csv.DictReader(stream)
        }
    if len(predictions) != len(SEEDS) * len(DAYS) * len(ids) or len(swaps) != len(
        SEEDS
    ) * len(DAYS) * len(source):
        raise ValueError("Incomplete test forecast coverage")
    results = {}
    for seed in SEEDS:
        results[seed] = {}
        for day in DAYS:
            observed = np.asarray([int(r[f"views_{day}"]) for r in subset])
            forecasts = {
                arm: np.asarray(
                    [float(predictions[seed, day, key][arm]) for key in ids]
                )
                for arm in ARMS
            }
            swap_values = np.asarray(
                [
                    swaps[seed, day, ids[i], ids[j]]
                    for i, j in zip(source, donor, strict=True)
                ]
            )
            if any(
                not np.isfinite(p).all() or (p < 0).any()
                for p in (*forecasts.values(), swap_values)
            ):
                raise ValueError("Invalid view forecast")
            result = {
                "models": {
                    arm: score(observed, p, day) for arm, p in forecasts.items()
                },
                "title_gain": compare(
                    subset, result_index, observed, forecasts, *ARMS[:2], day
                ),
                "thumbnail_gain": compare(
                    subset, result_index, observed, forecasts, *ARMS[1:], day
                ),
                "swap_videos": len(unique),
                "swap_pairs": len(source),
            }
            if len(source):
                swapped_error = np.abs(
                    np.log1p(observed[source]) - np.log1p(swap_values)
                )
                original_error = np.abs(
                    np.log1p(observed[unique]) - np.log1p(forecasts[ARMS[2]][unique])
                )
                gain = (
                    np.bincount(inverse, weights=swapped_error) / counts
                    - original_error
                )
                result["original_over_swap"] = paired_error_gain(
                    [subset[i] for i in unique], gain
                )
            results[seed][day] = result
    save_json(root / "metrics.json", results)
    print("Scored the fresh test cohort", flush=True)


def run(args):
    rows, audit = load_manifest(args.output)
    root = args.output / "benchmark"
    root.mkdir(exist_ok=True)
    with (root / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise SystemExit("The full training job is already running.") from error
        run_locked(args, root, rows, audit)


def run_locked(args, root, rows, audit):
    device = select_device(args.device)
    torch.set_num_threads(args.threads)
    splits = {
        label: np.array([i for i, r in enumerate(rows) if r["split"] == label])
        for label in ("train", "validation", "test")
    }
    config = {
        "manifest_sha256": audit["manifest_sha256"],
        "device": str(device),
        "batch_size": args.batch_size,
        "max_epochs": args.epochs,
        "seeds": list(SEEDS),
        "arms": list(ARMS),
        "split_counts": audit["split_counts"],
        "primary_horizon": 30,
    }
    path = root / "run.json"
    if path.exists() and json.loads(path.read_text()) != config:
        raise ValueError("Resume with the same device and training settings.")
    save_json(path, config)

    if (root / "metrics.json").is_file():
        print(f"Completed benchmark already exists in {root}", flush=True)
        return
    subset = [rows[i] for i in splits["test"]]
    if not (root / "forecast_lock.json").is_file():
        targets = np.zeros((len(rows), len(DAYS)))
        for label in ("train", "validation"):
            indices = splits[label]
            targets[indices] = np.log1p(
                [[int(rows[i][f"views_{d}"]) for d in DAYS] for i in indices]
            )
        title, image = load_embeddings(rows, args.output, audit["manifest_sha256"])
        x = prepare_features(root, rows, splits["train"], title, image)
        fit_models(
            root,
            x,
            targets,
            splits["train"],
            splits["validation"],
            SEEDS,
            ARMS,
            device,
            args.batch_size,
            args.epochs,
        )
        forecast(root, subset, x, splits["test"], device)
    evaluate(root, subset)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=DEFAULT_OUTPUT, type=Path)
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--threads", default=6, type=int)
    parser.add_argument("--batch-size", default=512, type=int)
    parser.add_argument("--epochs", default=25, type=int)
    args = parser.parse_args()
    if min(args.threads, args.batch_size, args.epochs) <= 0:
        parser.error("Thread, batch and epoch counts must be positive.")
    with threadpool_limits(limits=args.threads):
        run(args)
