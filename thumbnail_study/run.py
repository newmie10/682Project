"""Train and evaluate the matched title and thumbnail models on the fixed SMTPD splits."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from .data import COHORTS, DAYS, load_data
from .evaluation import compare, donor_indices, score
from .model import SEED, feature_matrices, load_head, predict_log, train_head

SEEDS = (682, 683)


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        writer.writerows(rows)


def main(args):
    rows, splits, outcomes = load_data(args.metadata)
    print(
        "Verified 20,000 train, 750 validation and 2,120 development videos", flush=True
    )
    if args.check_data:
        from zipfile import ZipFile

        with ZipFile(args.archive) as archive:
            missing = {row["archive_member"] for row in rows}.difference(
                archive.namelist()
            )
            if missing:
                raise ValueError(f"{len(missing)} thumbnail files missing")
        print("Verified every split row has an archived thumbnail")
        return
    if args.output.exists():
        raise FileExistsError(f"Choose a fresh output directory: {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    if device_name == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable. Run with --device cpu or omit --device.")
    device = torch.device(device_name)
    print(f"Running on {device}", flush=True)
    from .images import embeddings

    title, image = embeddings(rows, args.archive, args.cache, device)
    features = feature_matrices(rows, splits[0], title, image)
    train_y, val_y = (np.log1p(outcomes[idx]) for idx in splits[:2])
    dev = np.concatenate(splits[2:])
    labels = outcomes[dev]
    report, records, swaps = {}, [], []
    donor_sets = [donor_indices(rows, idx) for idx in splits[2:]]
    for seed in SEEDS:
        report[seed] = {}
        for col, day in enumerate(DAYS):
            forecasts, epochs = {}, {}
            for name in features:
                x = features[name]
                print(f"Seed {seed}, day {day}, {name} on {device}", flush=True)
                _, saved = train_head(
                    x[splits[0]],
                    x[splits[1]],
                    train_y[:, col],
                    val_y[:, col],
                    device,
                    seed=seed,
                )
                head = load_head(saved, device)
                forecasts[name] = np.expm1(predict_log(head, x[dev], device))
                epochs[name] = saved["best_epoch"]
                if name == "clip_image":
                    clip_head = head
            report[seed][day] = {"epochs": epochs}
            actual = labels[:, col]
            for cohort, idx, (src, donor) in zip(
                COHORTS, splits[2:], donor_sets, strict=True
            ):
                local = idx - dev[0]
                group = [rows[i] for i in idx]
                predictions = {k: y[local] for k, y in forecasts.items()}
                truth = actual[local]
                metrics = {k: score(truth, y, day) for k, y in predictions.items()}
                paired = {
                    "clip_image_over_clip_title_baseline": compare(
                        group,
                        np.arange(len(idx)),
                        truth,
                        predictions,
                        "clip_title_baseline",
                        "clip_image",
                        day,
                    )
                }
                # CLIP image columns follow all matched text/metadata columns. Only those image columns change.
                text_dim = features["clip_title_baseline"].shape[1]
                swap_x = np.column_stack(
                    (
                        features["clip_title_baseline"][src],
                        features["clip_image"][donor, text_dim:],
                    )
                )
                swap_y = np.expm1(predict_log(clip_head, swap_x, device))
                unique, inverse, counts = np.unique(
                    src, return_inverse=True, return_counts=True
                )
                real_error = np.abs(
                    np.log1p(forecasts["clip_image"][unique - dev[0]])
                    - np.log1p(actual[unique - dev[0]])
                )
                errors = np.abs(np.log1p(swap_y) - np.log1p(actual[src - dev[0]]))
                delta = np.bincount(inverse, weights=errors) / counts - real_error
                handles, codes = np.unique(
                    [rows[i]["handle"] for i in unique], return_inverse=True
                )
                totals = np.bincount(codes, weights=delta)
                weights = np.bincount(codes)
                draws = np.random.default_rng(SEED).integers(
                    len(handles), size=(10000, len(handles))
                )
                interval = np.quantile(
                    totals[draws].sum(1) / weights[draws].sum(1), [0.025, 0.975]
                )
                report[seed][day][cohort] = {
                    "models": metrics,
                    "comparisons": paired,
                    "swap": {
                        "videos": len(unique),
                        "creators": len(handles),
                        "pairs": len(src),
                        "real_over_swapped_log_error_gain": float(delta.mean()),
                        "creator_bootstrap_95": interval.tolist(),
                    },
                }
                swaps.extend(
                    (seed, day, cohort, rows[i]["video_id"], rows[j]["video_id"], y)
                    for i, j, y in zip(src, donor, swap_y, strict=True)
                )
                records.extend(
                    (
                        seed,
                        day,
                        cohort,
                        rows[i]["video_id"],
                        actual[i - dev[0]],
                        *(y[i - dev[0]] for y in forecasts.values()),
                    )
                    for i in idx
                )
    with TemporaryDirectory(dir=args.output.parent) as directory:
        stage = Path(directory) / "results"
        stage.mkdir()
        write_csv(
            stage / "predictions.csv",
            ("seed", "day", "cohort", "video_id", "views", *features),
            records,
        )
        write_csv(
            stage / "swaps.csv",
            ("seed", "day", "cohort", "video_id", "donor", "prediction"),
            swaps,
        )
        (stage / "metrics.json").write_text(
            json.dumps(
                {
                    "device": str(device),
                    "train_size": 20000,
                    "seeds": SEEDS,
                    "split_manifest_sha256": hashlib.sha256(
                        Path(__file__).with_name("splits.csv.gz").read_bytes()
                    ).hexdigest(),
                    "results": report,
                },
                indent=2,
            )
            + "\n"
        )
        stage.rename(args.output)
    print(f"Saved {args.output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--metadata", type=Path, default=Path.home() / "Downloads/basic_view_pn.csv"
    )
    parser.add_argument(
        "--archive", type=Path, default=Path.home() / "Downloads/img_yt.zip"
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="Use CUDA if available, otherwise CPU (default: auto).",
    )
    parser.add_argument("--cache", type=Path, default=Path("artifacts/clip.npz"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/20k-results"))
    parser.add_argument(
        "--check-data",
        action="store_true",
        help="Validate metadata, splits and image coverage, then exit.",
    )
    args = parser.parse_args()
    torch.set_num_threads(4)
    with threadpool_limits(limits=4):
        main(args)
