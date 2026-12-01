"""Within-creator associations between thumbnail layout and day-30 views (RQ2, RQ3).

Model: creator fixed effects (every variable demeaned within creator), so each
coefficient compares a creator's uploads only with that creator's other uploads:
    log1p(views_30) ~ layout features + log duration   [within creator]
Coefficients are per one standard deviation of the feature across the cohort, in
log views (about the proportional change in views). Intervals and p-values come
from a creator bootstrap; Holm adjusts the p-values across the joint model's
layout features. All results are associations, not causal effects.

Reported:
  joint            all layout features together, plus duration
  marginal         each feature alone, plus duration
  positions        face / text position, among thumbnails that have a face / text
  between_creator  creator averages, controlling for the subscriber feature, for
                   contrast with the within-creator results
  by_category      the joint model in each large category, with a permutation
                   test of whether coefficients differ across categories (RQ3)

    python -m thumbnail_study.layout_analysis
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import norm

from .full_manifest import DEFAULT_OUTPUT
from .model import SEED

LAYOUT = [
    "face_present",
    "face_area",
    "face_count",
    "text_present",
    "text_area",
    "text_boxes",
    "brightness",
    "saturation",
    "colorfulness",
    "contrast",
    "edge_density",
    "color_count",
]
POSITIONS = {
    "face_present": ["face_x", "face_y", "face_offcenter"],
    "text_present": ["text_x", "text_y", "text_offcenter"],
}
DRAWS = 2_000
PERMUTATIONS = 2_000
MIN_CATEGORY_CREATORS = 100


def load(args):
    with (args.corpus / "manifest.csv").open(newline="") as stream:
        manifest = {r["video_id"]: r for r in csv.DictReader(stream)}
    with args.features.open(newline="") as stream:
        records = list(csv.DictReader(stream))
    table = []
    for r in records:
        m = manifest[r["video_id"]]
        row = {
            "handle": m["handle"],
            "category": m["category"],
            "y": np.log1p(int(m["views_30"])),
            "log_duration": np.log(float(m["duration_ms"])),
            "subscribers": float(m["user_subscribers"]),
        }
        for name in LAYOUT:
            row[name] = float(r[name])
            if not np.isfinite(row[name]):
                raise ValueError(
                    f"Non-finite {name} for {r['video_id']}; delete its chunk in "
                    "artifacts/layout_features/parts/ and rerun layout_features"
                )
        row["face_count"] = min(row["face_count"], 5)
        row["text_boxes"] = np.log1p(row["text_boxes"])
        for kind in ("face", "text"):
            x, y = r[f"{kind}_x"], r[f"{kind}_y"]
            row[f"{kind}_x"] = float(x) if x else np.nan
            row[f"{kind}_y"] = float(y) if y else np.nan
            row[f"{kind}_offcenter"] = (
                np.hypot(row[f"{kind}_x"] - 0.5, row[f"{kind}_y"] - 0.5) if x else np.nan
            )
        table.append(row)
    return table


def creator_stats(rows, columns):
    """Per-creator X'X and X'y of within-creator demeaned data, for fast refits."""
    creators = {}
    for i, row in enumerate(rows):
        creators.setdefault(row["handle"], []).append(i)
    x = np.array([[row[c] for c in columns] for row in rows], dtype=float)
    y = np.array([row["y"] for row in rows])
    scale = x.std(axis=0)
    scale[scale == 0] = 1
    x = x / scale
    handles, xtx, xty = [], [], []
    for handle, idx in creators.items():
        if len(idx) < 2:
            continue
        xc = x[idx] - x[idx].mean(axis=0)
        yc = y[idx] - y[idx].mean()
        handles.append(handle)
        xtx.append(xc.T @ xc)
        xty.append(xc.T @ yc)
    return handles, np.array(xtx), np.array(xty)


def solve(xtx, xty, weights=None):
    if weights is None:
        a, b = xtx.sum(axis=0), xty.sum(axis=0)
    else:
        a, b = np.tensordot(weights, xtx, 1), np.tensordot(weights, xty, 1)
    return np.linalg.solve(a + 1e-9 * np.eye(len(b)), b)


def fit(rows, columns, report_columns=None):
    handles, xtx, xty = creator_stats(rows, columns)
    estimate = solve(xtx, xty)
    rng = np.random.default_rng(SEED)
    boot = np.array(
        [
            solve(xtx, xty, np.bincount(rng.integers(len(handles), size=len(handles)), minlength=len(handles)))
            for _ in range(DRAWS)
        ]
    )
    se = boot.std(axis=0)
    p = 2 * norm.sf(np.abs(estimate / se))
    report = {}
    for k, name in enumerate(columns):
        if report_columns and name not in report_columns:
            continue
        report[name] = {
            "coef_log_views_per_sd": float(estimate[k]),
            "percent_views_per_sd": float(np.expm1(estimate[k]) * 100),
            "creator_bootstrap_95_percent": np.quantile(boot[:, k], [0.025, 0.975]).tolist(),
            "p": float(p[k]),
        }
    return report, {"videos": len(rows), "creators": len(handles)}


def holm(report, names):
    order = sorted(names, key=lambda n: report[n]["p"])
    running = 0.0
    for rank, name in enumerate(order):
        running = max(running, min(1.0, (len(order) - rank) * report[name]["p"]))
        report[name]["p_holm"] = running


def between_creator(rows, columns):
    creators = {}
    for row in rows:
        creators.setdefault(row["handle"], []).append(row)
    means = [
        {c: np.mean([r[c] for r in group]) for c in [*columns, "y", "subscribers"]}
        for group in creators.values()
    ]
    x = np.array([[m[c] for c in [*columns, "subscribers"]] for m in means])
    x = (x - x.mean(axis=0)) / np.where(x.std(axis=0) == 0, 1, x.std(axis=0))
    x = np.column_stack((np.ones(len(x)), x))
    y = np.array([m["y"] for m in means])
    estimate = np.linalg.lstsq(x, y, rcond=None)[0]
    rng = np.random.default_rng(SEED)
    boot = []
    for _ in range(DRAWS):
        pick = rng.integers(len(y), size=len(y))
        boot.append(np.linalg.lstsq(x[pick], y[pick], rcond=None)[0])
    boot = np.array(boot)
    return {
        name: {
            "coef_log_views_per_sd": float(estimate[k + 1]),
            "creator_bootstrap_95_percent": np.quantile(boot[:, k + 1], [0.025, 0.975]).tolist(),
        }
        for k, name in enumerate(columns)
    }


def by_category(rows, columns):
    handles, xtx, xty = creator_stats(rows, columns)
    category = {r["handle"]: r["category"] for r in rows}
    labels = np.array([category[h] for h in handles], dtype=object)
    names, sizes = np.unique(labels, return_counts=True)
    keep = set(names[sizes >= MIN_CATEGORY_CREATORS])
    labels = np.array([c if c in keep else "Other" for c in labels], dtype=object)
    groups = sorted(set(labels))

    def coefficients(assignment):
        return {g: solve(xtx[assignment == g], xty[assignment == g]) for g in groups}

    observed = coefficients(labels)
    pooled = solve(xtx, xty)
    counts = {g: int((labels == g).sum()) for g in groups}

    def spread(coefs):
        return sum(counts[g] * (coefs[g] - pooled) ** 2 for g in groups)

    reference = spread(observed)
    rng = np.random.default_rng(SEED)
    exceed = np.zeros(len(columns))
    for _ in range(PERMUTATIONS):
        exceed += spread(coefficients(rng.permutation(labels))) >= reference
    p = (1 + exceed) / (1 + PERMUTATIONS)

    result = {"categories": {}, "heterogeneity_permutation_p": {}}
    for g in groups:
        idx = labels == g
        sub_xtx, sub_xty = xtx[idx], xty[idx]
        draws = np.array(
            [
                solve(sub_xtx, sub_xty, np.bincount(rng.integers(idx.sum(), size=idx.sum()), minlength=idx.sum()))
                for _ in range(DRAWS // 4)
            ]
        )
        result["categories"][g] = {
            "creators": counts[g],
            **{
                name: {
                    "coef_log_views_per_sd": float(observed[g][k]),
                    "creator_bootstrap_95_percent": np.quantile(draws[:, k], [0.025, 0.975]).tolist(),
                }
                for k, name in enumerate(columns)
                if name in LAYOUT
            },
        }
    for k, name in enumerate(columns):
        if name in LAYOUT:
            result["heterogeneity_permutation_p"][name] = float(p[k])
    return result


def main(args):
    rows = load(args)
    controls = ["log_duration"]
    report = {"note": "creator fixed effects; per-SD coefficients in log views; associations only"}
    report["joint"], report["sample"] = fit(rows, [*LAYOUT, *controls])
    holm(report["joint"], LAYOUT)
    report["marginal"] = {}
    for name in LAYOUT:
        single, _ = fit(rows, [name, *controls], report_columns=[name])
        report["marginal"][name] = single[name]
    report["positions"] = {}
    for flag, columns in POSITIONS.items():
        subset = [r for r in rows if r[flag] == 1]
        result, sample = fit(subset, [*columns, *controls], report_columns=columns)
        report["positions"][flag] = {"sample": sample, **result}
    report["between_creator"] = between_creator(rows, [*LAYOUT, *controls])
    report["by_category"] = by_category(rows, [*LAYOUT, *controls])

    args.results.mkdir(parents=True, exist_ok=True)
    (args.results / "associations.json").write_text(json.dumps(report, indent=2) + "\n")
    with (args.results / "coefficients.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["model", "group", "feature", "coef", "ci_low", "ci_high"])
        for model in ("joint", "marginal"):
            for name, r in report[model].items():
                writer.writerow([model, "all", name, r["coef_log_views_per_sd"], *r["creator_bootstrap_95_percent"]])
        for flag, block in report["positions"].items():
            for name, r in block.items():
                if name != "sample":
                    writer.writerow(["positions", flag, name, r["coef_log_views_per_sd"], *r["creator_bootstrap_95_percent"]])
        for name, r in report["between_creator"].items():
            writer.writerow(["between_creator", "all", name, r["coef_log_views_per_sd"], *r["creator_bootstrap_95_percent"]])
        for group, block in report["by_category"]["categories"].items():
            for name, r in block.items():
                if name != "creators":
                    writer.writerow(["by_category", group, name, r["coef_log_views_per_sd"], *r["creator_bootstrap_95_percent"]])

    sample = report["sample"]
    print(f"Within-creator associations: {sample['videos']:,} videos, {sample['creators']:,} creators")
    print(f"{'feature':<15}{'joint %/SD':>11}{'95% CI (log)':>20}{'p_holm':>8}{'marginal':>10}{'between':>9}{'cat p':>7}")
    for name in [*LAYOUT, "log_duration"]:
        j = report["joint"][name]
        lo, hi = j["creator_bootstrap_95_percent"]
        marginal = report["marginal"].get(name, {}).get("coef_log_views_per_sd")
        between = report["between_creator"][name]["coef_log_views_per_sd"]
        het = report["by_category"]["heterogeneity_permutation_p"].get(name)
        print(
            f"{name:<15}{j['percent_views_per_sd']:>+10.1f}%  [{lo:+.3f}, {hi:+.3f}]"
            f"{j.get('p_holm', float('nan')):>8.3f}"
            f"{'' if marginal is None else f'{marginal:+.3f}':>10}{between:>+9.3f}"
            f"{'' if het is None else f'{het:.3f}':>7}"
        )
    for flag, block in report["positions"].items():
        n = block["sample"]
        print(f"Positions among thumbnails with {flag.split('_')[0]} ({n['videos']:,} videos):")
        for name, r in block.items():
            if name != "sample":
                lo, hi = r["creator_bootstrap_95_percent"]
                print(f"  {name:<15}{r['coef_log_views_per_sd']:+.3f} [{lo:+.3f}, {hi:+.3f}] p={r['p']:.3f}")
    print(f"\nSaved {args.results}/associations.json and coefficients.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--features", type=Path, default=Path("artifacts/layout_features/features.csv")
    )
    parser.add_argument("--results", type=Path, default=Path("results/layout"))
    main(parser.parse_args())
