"""Score within-creator ranking of the saved day-30 forecasts without retraining.

Reads the published expanded-swap forecasts (title vs. title + original thumbnail)
and asks the proposal's question: within one creator, does the thumbnail model put
the creator's videos in the right order? Every creator gets equal weight.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from .evaluation import group_indices, ranking
from .full_manifest import DEFAULT_OUTPUT, file_sha
from .model import SEED

COHORTS = ("repeated", "fresh")
ARMS = ("title", "original")
DRAWS = 10_000
DAY = 30


def load_rows(root):
    audit = json.loads((root / "audit.json").read_text())
    path = root / "manifest.csv"
    if file_sha(path) != audit["manifest_sha256"]:
        raise ValueError("Manifest does not match its audit; rebuild it with --frozen-results")
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream)), audit


def load_forecasts(path):
    forecasts = {}
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            cohort = forecasts.setdefault(int(row["seed"]), {}).setdefault(row["cohort"], {})
            cohort[row["video_id"]] = {arm: float(row[arm]) for arm in ARMS}
    return forecasts


def creator_scores(rows, actual, predictions):
    """Per-creator pairwise accuracy and Spearman, paired across arms."""
    pairwise = ranking(rows, actual, predictions, DAY)
    scores = {
        "pairwise_accuracy": {
            arm: np.array([creator[arm] for creator in pairwise]) for arm in predictions
        },
        "spearman": {arm: [] for arm in predictions},
    }
    for indices in group_indices(rows, "handle").values():
        if len(indices) < 3 or np.ptp(actual[indices]) == 0:
            continue
        values = {
            arm: spearmanr(actual[indices], p[indices]).statistic
            for arm, p in predictions.items()
        }
        if any(np.isnan(v) for v in values.values()):
            continue
        for arm, value in values.items():
            scores["spearman"][arm].append(value)
    scores["spearman"] = {arm: np.array(v) for arm, v in scores["spearman"].items()}
    return scores


def summarize(values, reference="title", challenger="original"):
    count = len(values[reference])
    if count == 0:
        return {"creators": 0}
    draws = np.random.default_rng(SEED).integers(count, size=(DRAWS, count))

    def interval(v):
        return {
            "mean": float(v.mean()),
            "creator_bootstrap_95_percent": np.quantile(
                v[draws].mean(axis=1), [0.025, 0.975]
            ).tolist(),
        }

    return {
        "creators": count,
        **{arm: interval(v) for arm, v in values.items()},
        f"{challenger}_minus_{reference}": interval(values[challenger] - values[reference]),
    }


def channel_context(rows, actual):
    """How much of log-view variation sits between creators, and how good a
    leave-one-out creator median is as a forecast on its own."""
    y = np.log1p(actual)
    loo = np.full(len(y), np.nan)
    between = 0.0
    for indices in group_indices(rows, "handle").values():
        between += len(indices) * (y[indices].mean() - y.mean()) ** 2
        if len(indices) < 2:
            continue
        for k, i in enumerate(indices):
            loo[i] = np.median(np.delete(y[indices], k))
    covered = ~np.isnan(loo)
    return {
        "between_creator_variance_share": float(between / (len(y) * y.var())),
        "videos_with_other_creator_videos": int(covered.sum()),
        "leave_one_out_creator_median_log1p_mae": float(
            np.abs(y[covered] - loo[covered]).mean()
        )
        if covered.any()
        else None,
    }


def main(args):
    rows, audit = load_rows(args.corpus)
    plan = json.loads(args.split.read_text())
    if plan["manifest_sha256"] != audit["manifest_sha256"]:
        raise ValueError("The expanded split was frozen on a different manifest")
    forecasts = load_forecasts(args.predictions)
    report = {
        "day": DAY,
        "source_predictions": str(args.predictions),
        "split_sha256": file_sha(args.split),
        "weighting": "equal weight per creator; ties in forecasts count as half",
        "cohorts": {},
    }
    for cohort in COHORTS:
        held = [rows[i] for i in plan["splits"][cohort]]
        actual = np.array([int(r["views_30"]) for r in held])
        entry = {
            "videos": len(held),
            "creators": len({r["handle"] for r in held}),
            "channel_context": channel_context(held, actual),
            "seeds": {},
        }
        for seed, by_cohort in sorted(forecasts.items()):
            saved = by_cohort[cohort]
            missing = [r["video_id"] for r in held if r["video_id"] not in saved]
            if missing:
                raise ValueError(f"{len(missing)} {cohort} videos lack seed {seed} forecasts")
            predictions = {
                arm: np.array([saved[r["video_id"]][arm] for r in held]) for arm in ARMS
            }
            scores = creator_scores(held, actual, predictions)
            entry["seeds"][seed] = {
                "log1p_mae": {
                    arm: float(np.abs(np.log1p(actual) - np.log1p(p)).mean())
                    for arm, p in predictions.items()
                },
                **{metric: summarize(values) for metric, values in scores.items()},
            }
        report["cohorts"][cohort] = entry

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    for cohort, entry in report["cohorts"].items():
        context = entry["channel_context"]
        print(
            f"\n{cohort}: {entry['videos']:,} videos, {entry['creators']:,} creators; "
            f"between-creator variance share {context['between_creator_variance_share']:.2f}"
        )
        for seed, result in entry["seeds"].items():
            for metric in ("pairwise_accuracy", "spearman"):
                r = result[metric]
                if not r["creators"]:
                    continue
                gain = r["original_minus_title"]
                low, high = gain["creator_bootstrap_95_percent"]
                print(
                    f"  seed {seed} {metric:<17} title {r['title']['mean']:.3f}  "
                    f"thumbnail {r['original']['mean']:.3f}  "
                    f"change {gain['mean']:+.3f} [{low:+.3f}, {high:+.3f}]  "
                    f"({r['creators']} creators)"
                )
    print(f"\nSaved {args.output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--split", type=Path, default=Path("results/thumbnail-information/split.json")
    )
    parser.add_argument(
        "--predictions",
        type=Path,
        default=Path("results/thumbnail-information/predictions.csv"),
    )
    parser.add_argument(
        "--output", type=Path, default=Path("results/within-channel/ranking.json")
    )
    main(parser.parse_args())
