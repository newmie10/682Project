"""Small follow-up checks behind the within-channel poster claims. No training.

Reads saved outputs only:
  artifacts/full_corpus/manifest.csv             titles, durations, views, creators
  artifacts/within_channel/predictions.csv       relative_run.py forecasts (CLIP, MLP)
  artifacts/layout_features/features.csv         layout_features.py output

Writes results/within-channel/supplementary.json with:
  title_scripts         writing script of titles (all videos, repeated cohort)
  duration_within_creator
                        Spearman(log duration, log1p views) inside each creator,
                        averaged with equal creator weight, overall and by category
  by_title_script       within-creator pairwise accuracy for creators whose titles
                        are mostly Latin script vs. mostly another script
  face_count_groups     creator fixed-effect association of 1 / 2 / 3-4 / 5+ faces
                        (vs. no face) with views, and the per-face slope without 5+
  smtpd_scale_benchmark the published benchmark forecasts (results/full-corpus) on
                        SMTPD's popularity scale, for the prior-work comparison

    python -m thumbnail_study.supplementary_checks
"""

import argparse
import csv
import json
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from . import layout_analysis
from .full_manifest import DEFAULT_OUTPUT
from .within_creator import creator_scores, summarize

ARMS = ("metadata", "title", "thumbnail", "title_relative", "thumbnail_relative")
SCRIPTS = (
    "CJK", "HIRAGANA", "KATAKANA", "HANGUL", "CYRILLIC", "ARABIC",
    "DEVANAGARI", "THAI", "HEBREW", "BENGALI", "TAMIL", "LATIN",
)  # fmt: skip
MIN_CATEGORY_CREATORS = 40


def title_script(title):
    counts = Counter()
    for character in title:
        if character.isalpha():
            name = unicodedata.name(character, "")
            counts[next((s for s in SCRIPTS if s in name), "OTHER")] += 1
    if not counts:
        return "NONE"
    script = counts.most_common(1)[0][0]
    return {"HIRAGANA": "KANA", "KATAKANA": "KANA"}.get(script, script)


def script_shares(titles):
    counts = Counter(title_script(t) for t in titles)
    return {
        "videos": len(titles),
        "shares": {k: round(v / len(titles), 4) for k, v in counts.most_common()},
        "ascii_only_title_share": round(sum(t.isascii() for t in titles) / len(titles), 4),
    }


def mostly_latin(title):
    counts = Counter(
        "latin" if "LATIN" in unicodedata.name(c, "") else "other"
        for c in title
        if c.isalpha()
    )
    return counts["latin"] > 0 and counts["latin"] >= counts["other"]


def bootstrap_mean(values, draws=5000, seed=0):
    rng = np.random.default_rng(seed)
    means = [rng.choice(values, len(values)).mean() for _ in range(draws)]
    return [float(q) for q in np.quantile(means, [0.025, 0.975])]


def duration_within_creator(rows, held):
    by_creator = {}
    for video in held:
        row = rows[video]
        by_creator.setdefault(row["handle"], []).append(
            (np.log(float(row["duration_ms"])), np.log1p(int(row["views_30"])), row["category"])
        )
    rhos = {}
    for videos in by_creator.values():
        duration = np.array([v[0] for v in videos])
        views = np.array([v[1] for v in videos])
        if np.ptp(duration) > 0 and np.ptp(views) > 0:
            rhos.setdefault(videos[0][2], []).append(spearmanr(duration, views).statistic)
    values = np.concatenate([np.array(v) for v in rhos.values()])
    return {
        "creators": len(values),
        "mean_spearman": float(values.mean()),
        "creator_bootstrap_95_percent": bootstrap_mean(values),
        "share_of_creators_positive": float((values > 0).mean()),
        "by_category": {
            category: {"creators": len(v), "mean_spearman": float(np.mean(v))}
            for category, v in sorted(rhos.items(), key=lambda item: -len(item[1]))
            if len(v) >= MIN_CATEGORY_CREATORS
        },
    }


def by_title_script(rows, predictions):
    latin = {}
    for video in {p["video_id"] for p in predictions}:
        row = rows[video]
        latin.setdefault(row["handle"], []).append(mostly_latin(row["title"]))
    latin = {handle: np.mean(v) >= 0.5 for handle, v in latin.items()}
    result = {}
    for seed in sorted({p["seed"] for p in predictions}):
        for name, keep in (("latin_script_creators", True), ("other_script_creators", False)):
            subset = [
                p for p in predictions
                if p["seed"] == seed and latin[rows[p["video_id"]]["handle"]] == keep
            ]  # fmt: skip
            held = [rows[p["video_id"]] for p in subset]
            views = np.array([int(r["views_30"]) for r in held])
            forecasts = {a: np.array([float(p[a]) for p in subset]) for a in ARMS}
            scores = creator_scores(held, views, forecasts)["pairwise_accuracy"]
            plain = summarize(
                {"title": scores["title"], "thumbnail": scores["thumbnail"]},
                "title",
                "thumbnail",
            )["thumbnail_minus_title"]
            relative = summarize(
                {k: scores[k] for k in ("title_relative", "thumbnail_relative")},
                "title_relative",
                "thumbnail_relative",
            )["thumbnail_relative_minus_title_relative"]
            result.setdefault(seed, {})[name] = {
                "creators": len(scores["title"]),
                "pairwise_accuracy": {a: float(scores[a].mean()) for a in ARMS},
                "thumbnail_minus_title": plain,
                "thumbnail_relative_minus_title_relative": relative,
            }
    return result


def face_count_groups(args):
    rows = layout_analysis.load(argparse.Namespace(corpus=args.corpus, features=args.features))
    for row in rows:
        n = row["face_count"]  # load() caps the count at 5
        row["faces_1"] = float(n == 1)
        row["faces_2"] = float(n == 2)
        row["faces_3_4"] = float(n in (3, 4))
        row["faces_5plus"] = float(n >= 5)
    groups = ["faces_1", "faces_2", "faces_3_4", "faces_5plus"]
    others = [c for c in layout_analysis.LAYOUT if not c.startswith("face")]

    def percent_effects(sample, columns, keep):
        # fit() standardizes each column; undo the per-SD scaling to get the effect
        # of one face (or of being in a group vs. no face) in percent views.
        report, size = layout_analysis.fit(sample, columns, report_columns=keep)
        out = {"videos": size["videos"], "creators": size["creators"]}
        for k in keep:
            sd = np.std([r[k] for r in sample])
            fitted = report[k]
            out[k] = {
                "percent_views": float(np.expm1(fitted["coef_log_views_per_sd"] / sd) * 100),
                "creator_bootstrap_95_percent": [
                    float(np.expm1(c / sd) * 100)
                    for c in fitted["creator_bootstrap_95_percent"]
                ],
                "p": float(fitted["p"]),
                "videos_in_group": int(sum(r[k] for r in sample)) if k in groups else None,
            }
        return out

    return {
        "note": "creator fixed effects; percent views vs. no detected face; associations only",
        "groups_with_duration": percent_effects(rows, [*groups, "log_duration"], groups),
        "groups_with_other_layout_and_duration": percent_effects(
            rows, [*groups, *others, "log_duration"], groups
        ),
        "per_face_excluding_5plus": percent_effects(
            [r for r in rows if r["face_count"] < 5],
            ["face_count", "log_duration"],
            ["face_count"],
        ),
    }


def smtpd_scale(rows, path):
    """Benchmark forecasts on SMTPD's own scale, p = log2(1 + views / day).

    MAE and SRC as SMTPD reports them (their "SRC" is computed as a Pearson
    correlation of p; Spearman is included too). Fresh 5,000-video test set.
    """
    with path.open(newline="") as stream:
        forecasts = list(csv.DictReader(stream))
    result = {}
    for seed in sorted({f["seed"] for f in forecasts}):
        for day in ("1", "7", "30"):
            subset = [f for f in forecasts if f["seed"] == seed and f["day"] == day]
            d = int(day)
            views = np.array([int(rows[f["video_id"]][f"views_{day}"]) for f in subset])
            actual = np.log2(1 + views / d)
            for arm in ("metadata", "clip_title_baseline", "clip_image"):
                predicted = np.log2(1 + np.array([float(f[arm]) for f in subset]) / d)
                result.setdefault(seed, {}).setdefault(f"day_{day}", {})[arm] = {
                    "videos": len(subset),
                    "mae": float(np.abs(actual - predicted).mean()),
                    "src_pearson": float(np.corrcoef(actual, predicted)[0, 1]),
                    "spearman": float(spearmanr(actual, predicted).statistic),
                }
    return result


def main(args):
    with (args.corpus / "manifest.csv").open(newline="") as stream:
        manifest = list(csv.DictReader(stream))
    rows = {r["video_id"]: r for r in manifest}
    with args.predictions.open(newline="") as stream:
        predictions = list(csv.DictReader(stream))
    repeated = json.loads(args.split.read_text())["splits"]["repeated"]
    held = sorted({p["video_id"] for p in predictions})

    result = {
        "source_predictions": str(args.predictions),
        "title_scripts": {
            "all_videos": script_shares([r["title"] for r in manifest]),
            "repeated_cohort": script_shares([manifest[i]["title"] for i in repeated]),
        },
        "duration_within_creator": duration_within_creator(rows, held),
        "by_title_script": by_title_script(rows, predictions),
        "face_count_groups": face_count_groups(args),
        "smtpd_scale_benchmark": smtpd_scale(rows, args.benchmark),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--predictions", type=Path, default=Path("artifacts/within_channel/predictions.csv")
    )
    parser.add_argument(
        "--features", type=Path, default=Path("artifacts/layout_features/features.csv")
    )
    parser.add_argument(
        "--split", type=Path, default=Path("results/thumbnail-information/split.json")
    )
    parser.add_argument(
        "--benchmark", type=Path, default=Path("results/full-corpus/predictions.csv")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("results/within-channel/supplementary.json")
    )
    main(parser.parse_args())
