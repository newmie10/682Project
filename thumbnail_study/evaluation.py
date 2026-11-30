"""Per-video errors, creator-clustered uncertainty and within-creator ranking."""

from collections import defaultdict

import numpy as np

from .model import SEED


def score(actual, predicted, day=30):
    return {
        "videos": len(actual),
        "mean_absolute_log_view_error": float(
            np.abs(np.log1p(actual) - np.log1p(predicted)).mean()
        ),
        "within_2x_fraction": float(
            ((actual / 2 <= predicted) & (predicted <= actual * 2)).mean()
        ),
        f"smtpd_day{day}_popularity_mae": float(
            np.abs(np.log2(1 + actual / day) - np.log2(1 + predicted / day)).mean()
        ),
        "median_actual_views": float(np.median(actual)),
        "median_predicted_views": float(np.median(predicted)),
        "actual_above_100k": int((actual > 100_000).sum()),
        "predicted_above_100k": int((predicted > 100_000).sum()),
        "both_above_100k": int(((actual > 100_000) & (predicted > 100_000)).sum()),
    }


def thumbnail_gain(test, actual, predictions, reference, challenger):
    target = np.log1p(actual)
    reference_error = np.abs(target - np.log1p(predictions[reference]))
    challenger_error = np.abs(target - np.log1p(predictions[challenger]))
    return paired_error_gain(test, reference_error - challenger_error)


def paired_error_gain(test, gain, *, equal_creator_weight=False):
    """Compare per-video errors with a creator-clustered interval."""
    _, uploader = np.unique([row["handle"] for row in test], return_inverse=True)
    counts = np.bincount(uploader)
    gain_sums = np.bincount(uploader, weights=gain)
    draws = np.random.default_rng(SEED).integers(
        len(counts), size=(10_000, len(counts))
    )
    if equal_creator_weight:
        creator_means = gain_sums / counts
        estimate = creator_means.mean()
        bootstrap = creator_means[draws].mean(axis=1)
    else:
        estimate = gain.mean()
        bootstrap = gain_sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    return {
        "mean_log_error_reduction": float(estimate),
        "fixed_predictions_uploader_bootstrap_95_percent": np.quantile(
            bootstrap, [0.025, 0.975]
        ).tolist(),
        "videos_with_lower_error": int((gain > 0).sum()),
    }


def group_indices(rows, *columns):
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[tuple(row[column] for column in columns)].append(i)
    return {key: np.asarray(indices) for key, indices in groups.items()}


def ranking(rows, actual, predictions, day):
    result = []
    for (handle,), idx in group_indices(rows, "handle").items():
        a, b = np.triu_indices(len(idx), 1)
        left, right = idx[a], idx[b]
        truth = np.sign(actual[left] - actual[right])
        unequal = truth != 0
        if not unequal.any():
            continue
        left, right, truth = left[unequal], right[unequal], truth[unequal]
        values = {}
        for name, p in predictions.items():
            direction = np.sign(p[left] - p[right])
            values[name] = float(((direction == truth) + 0.5 * (direction == 0)).mean())
        result.append(
            {"day": day, "handle": handle, "comparable_pairs": len(truth), **values}
        )
    return result


def compare(rows, indices, actual, estimates, reference, model, day):
    p = {name: estimates[name][indices] for name in (reference, model)}
    target = actual[indices]
    group = [rows[i] for i in indices]
    if not group:
        return {"videos": 0}
    comparison = thumbnail_gain(group, target, p, reference, model)
    ranked = ranking(group, target, p, day)
    ranks = {}
    if ranked:
        differences = np.asarray([row[model] - row[reference] for row in ranked])
        draws = np.random.default_rng(SEED).integers(
            len(ranked), size=(5_000, len(ranked))
        )
        ranks = {
            "creators": len(ranked),
            "pairs": sum(row["comparable_pairs"] for row in ranked),
            "reference_accuracy": float(np.mean([row[reference] for row in ranked])),
            "challenger_accuracy": float(np.mean([row[model] for row in ranked])),
            "change_95_percent": np.quantile(
                differences[draws].mean(axis=1), [0.025, 0.975]
            ).tolist(),
        }
    return {
        "videos": len(group),
        "creators": len({row["handle"] for row in group}),
        **comparison,
        "ranking": ranks,
    }


def donor_indices(rows, split):
    groups = defaultdict(list)
    for i in split:
        groups[rows[i]["handle"], rows[i]["category"]].append(i)
    # Enumerate all distinct same-creator/category alternatives, equally weighted per video.
    pairs = [
        (i, j) for group in groups.values() for i in group for j in group if i != j
    ]
    return np.asarray(pairs, dtype=int).reshape(-1, 2).T
