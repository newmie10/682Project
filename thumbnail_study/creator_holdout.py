"""Does the thumbnail still help for creators the model never saw in training?

The published benchmark lets one creator appear in train and test, and its swap
control shows that any image from the same creator predicts about as well as the
video's own. Both are consistent with the CLIP image acting as a creator ID.

This experiment reuses the frozen manifest and CLIP embeddings, re-splits the
videos so train, validation and test share no creator, and fits four arms:

  title                  category, subscribers, title features (the published baseline)
  title_image            + thumbnail embedding
  title_creator          + creator history: median log views of the creator's
                           *other* videos in the same split, and how many there are
  title_creator_image    + both

Questions answered, per day and seed, on unseen-creator test videos:
  1. image_gain_unseen_creators   title -> title_image
  2. image_gain_given_history     title_creator -> title_creator_image
Each comes with a creator-bootstrap 95% interval and within-creator ranking
accuracy (does the thumbnail help order one creator's own videos?). Read ranking
only for question 1: a leave-one-out median is higher when the held-out video is
low, so history arms rank a creator's own videos below chance by construction.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from .data import DAYS
from .evaluation import compare, score
from .full_embeddings import load_embeddings, load_manifest, select_device
from .full_manifest import DEFAULT_OUTPUT
from .full_run import fit_preprocessing, transform_features
from .model import SEED, load_head, predict_log, train_head

SEEDS = (SEED, SEED + 1)
ARMS = ("title", "title_image", "title_creator", "title_creator_image")


def creator_split(rows, test_fraction, validation_fraction):
    """Assign whole creators to train, validation or test."""
    handles = np.array(sorted({r["handle"] for r in rows}))
    np.random.default_rng(SEED).shuffle(handles)
    n_test = round(len(handles) * test_fraction)
    n_valid = round(len(handles) * validation_fraction)
    label = {h: "test" for h in handles[:n_test]}
    label.update({h: "validation" for h in handles[n_test : n_test + n_valid]})
    assignment = np.array([label.get(r["handle"], "train") for r in rows])
    return {name: np.flatnonzero(assignment == name) for name in ("train", "validation", "test")}


def history_features(rows, log_views, splits):
    """Leave-one-out median log views of the same creator's other videos.

    Splits are creator-disjoint, so a history never reaches across splits.
    Columns: median (standardized), log count of other videos (standardized),
    and a flag for creators with no other upload, whose median is the split median.
    """
    median = np.zeros(len(rows))
    others = np.zeros(len(rows))
    for split in splits.values():
        fallback = np.median(log_views[split])
        by_creator = {}
        for i in split:
            by_creator.setdefault(rows[i]["handle"], []).append(i)
        for members in by_creator.values():
            members = np.asarray(members)
            values = log_views[members]
            others[members] = len(members) - 1
            for k, i in enumerate(members):
                median[i] = np.median(np.delete(values, k)) if len(members) > 1 else fallback
    train = splits["train"]
    stats = np.column_stack((median, np.log1p(others)))
    stats = (stats - stats[train].mean(axis=0)) / stats[train].std(axis=0)
    return np.column_stack((stats, others == 0)).astype(np.float32)


def arm_features(base, history):
    text, image_arm = base["clip_title_baseline"], base["clip_image"]
    image = image_arm[:, text.shape[1] :]
    return {
        "title": text,
        "title_image": image_arm,
        "title_creator": np.column_stack((text, history)),
        "title_creator_image": np.column_stack((text, history, image)),
    }


def run(args):
    all_rows, audit = load_manifest(args.output)
    positions = [i for i, r in enumerate(all_rows) if r["split"] in ("train", "validation", "test")]
    rows = [all_rows[i] for i in positions]
    root = args.output / "creator_holdout"
    root.mkdir(parents=True, exist_ok=True)
    device = select_device(args.device)
    torch.set_num_threads(args.threads)

    splits = creator_split(rows, args.test_fraction, args.validation_fraction)
    test = splits["test"]
    test_rows = [rows[i] for i in test]
    print(
        "Creator-disjoint split: "
        + ", ".join(
            f"{k} {len(v):,} videos / {len({rows[i]['handle'] for i in v}):,} creators"
            for k, v in splits.items()
        ),
        flush=True,
    )

    title, image = load_embeddings(all_rows, args.output, audit["manifest_sha256"])
    title, image = title[positions], image[positions]
    base = transform_features(
        fit_preprocessing(rows, splits["train"], title, image), rows, title, image
    )

    results = {"split": {k: int(len(v)) for k, v in splits.items()}}
    for day in args.days:
        views = np.array([int(r[f"views_{day}"]) for r in rows])
        log_views = np.log1p(views)
        observed = views[test]
        features = arm_features(base, history_features(rows, log_views, splits))
        for seed in SEEDS:
            forecasts = {}
            for arm in ARMS:
                print(f"Training {arm}, seed {seed}, day {day}", flush=True)
                x = features[arm]
                _, saved = train_head(
                    x[splits["train"]],
                    x[splits["validation"]],
                    log_views[splits["train"]],
                    log_views[splits["validation"]],
                    device,
                    seed=seed,
                    batch_size=args.batch_size,
                    max_epochs=args.epochs,
                )
                head = load_head(saved, device)
                forecasts[arm] = np.expm1(predict_log(head, x[test], device))
            index = np.arange(len(test))
            results.setdefault(str(day), {})[str(seed)] = {
                "models": {a: score(observed, p, day) for a, p in forecasts.items()},
                "image_gain_unseen_creators": compare(
                    test_rows, index, observed, forecasts, "title", "title_image", day
                ),
                "image_gain_given_history": compare(
                    test_rows,
                    index,
                    observed,
                    forecasts,
                    "title_creator",
                    "title_creator_image",
                    day,
                ),
                "history_gain": compare(
                    test_rows, index, observed, forecasts, "title", "title_creator", day
                ),
            }
            (root / "metrics.json").write_text(json.dumps(results, indent=2) + "\n")

    print("\nReduction in mean |log1p error| on unseen-creator test videos (95% CI)")
    for day, by_seed in results.items():
        if day == "split":
            continue
        for seed, r in by_seed.items():
            for key in ("image_gain_unseen_creators", "image_gain_given_history", "history_gain"):
                g = r[key]
                lo, hi = g["fixed_predictions_uploader_bootstrap_95_percent"]
                rank = g["ranking"]
                ranked = (
                    f"  ranking {rank['reference_accuracy']:.3f} -> {rank['challenger_accuracy']:.3f}"
                    if rank
                    else ""
                )
                print(
                    f"day {day:>2} seed {seed} {key:<28} {g['mean_log_error_reduction']:+.4f} "
                    f"[{lo:+.4f}, {hi:+.4f}]{ranked}"
                )
    print(f"\nSaved {root / 'metrics.json'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=DEFAULT_OUTPUT, type=Path)
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--threads", default=6, type=int)
    parser.add_argument("--batch-size", default=512, type=int)
    parser.add_argument("--epochs", default=25, type=int)
    parser.add_argument("--days", default=list(DAYS), type=int, nargs="+")
    parser.add_argument("--test-fraction", default=0.08, type=float)
    parser.add_argument("--validation-fraction", default=0.04, type=float)
    args = parser.parse_args()
    with threadpool_limits(limits=args.threads):
        run(args)
