"""Run the thumbnail information ablations on the full SMTPD corpus."""

import argparse
import csv
import json
from pathlib import Path

import joblib
import numpy as np
import torch
from threadpoolctl import threadpool_limits

from .evaluation import donor_indices, group_indices, paired_error_gain
from .full_embeddings import load_embeddings, load_manifest, select_device
from .full_manifest import DEFAULT_METADATA, file_sha, prior_ids
from .full_run import (
    fit_preprocessing,
    save_csv,
    save_file,
    save_json,
    transform_features,
)
from .model import load_head, predict_log, train_head

SHARDS = 16
SEEDS = (682, 683)
ARMS = ("title", "original", "text_masked", "control_masked")
SWAP_BATCH_SIZE = 8192


def freeze(args, rows, audit):
    path = args.output / "split.json"
    if path.exists():
        if json.loads(path.read_text())["manifest_sha256"] != audit["manifest_sha256"]:
            raise ValueError("Existing split was frozen on another manifest")
        return
    seen = prior_ids(args.metadata, args.artifacts)
    candidates = group_indices(rows, "handle", "category")
    groups = {}
    for (creator, _), indices in candidates.items():
        unique = {}
        for i in indices.tolist():
            row = rows[i]
            if row["split"] == "train" and row["video_id"] not in seen:
                unique.setdefault(row["image_sha256"], i)
        if len(unique) >= 5:
            groups.setdefault(creator, []).append(list(unique.values()))
    rng = np.random.default_rng(682)
    repeated = []
    extensions = []
    hashes = set()
    for creator in sorted(groups):
        for group in rng.permutation(len(groups[creator])):
            available = [
                i
                for i in groups[creator][group]
                if rows[i]["image_sha256"] not in hashes
            ]
            if len(available) >= 5:
                selected = rng.choice(available, 5, replace=False).tolist()
                repeated.extend(selected)
                hashes.update(rows[i]["image_sha256"] for i in selected)
                extensions.extend(available)
                break
    # Keep the original targets first, then add every distinct remaining image
    # in their creator/category groups without taking duplicates across groups.
    for i in extensions:
        digest = rows[i]["image_sha256"]
        if digest not in hashes:
            repeated.append(i)
            hashes.add(digest)
    if len(repeated) <= 2810:
        raise ValueError(
            "Expanded repeated-upload cohort did not exceed the prior cohort"
        )
    splits = {
        "repeated": sorted(repeated),
        "fresh": [i for i, r in enumerate(rows) if r["split"] == "test"],
    }
    for label in ("train", "validation"):
        splits[label] = [
            i
            for i, r in enumerate(rows)
            if r["split"] == label and r["image_sha256"] not in hashes
        ]
    plan = {
        "manifest_sha256": audit["manifest_sha256"],
        "shards": SHARDS,
        "splits": splits,
    }
    save_json(path, plan)
    print("Frozen cohorts:", {k: len(v) for k, v in splits.items()}, flush=True)


def encode_shards(args, rows, shards):
    import cv2

    from .text_mask_features import encode

    cv2.setNumThreads(2)
    device = select_device(args.device)
    selected = range(len(shards)) if args.shard is None else (args.shard,)
    for shard in selected:
        args.cache = args.output / f"mask-{shard:02d}.npz"
        action = "Checking cache for" if args.cache.is_file() else "Encoding"
        print(f"{action} mask shard {shard + 1}/{len(shards)}", flush=True)
        encode(args, [rows[i] for i in shards[shard]], device)


def load_masks(args, rows, image, shards):
    masks = {"text_masked": image.copy(), "control_masked": image.copy()}
    eligible = np.zeros(len(rows), dtype=bool)
    for shard, indices in enumerate(shards):
        path = args.output / f"mask-{shard:02d}.npz"
        with np.load(path, allow_pickle=False) as data:
            expected = [rows[i]["video_id"] for i in indices]
            if data["video_id"].tolist() != expected:
                raise ValueError(f"Mask cache and frozen split differ: {path}")
            select = indices[data["indices"]]
            if select.size:
                vectors = data["vectors"]
                if (
                    vectors.shape != (len(select), 2, image.shape[1])
                    or not np.isfinite(vectors).all()
                ):
                    raise ValueError(f"Invalid mask features: {path}")
                for col, arm in enumerate(masks):
                    masks[arm][select] = vectors[:, col]
            eligible[select] = True
    return masks, eligible


def matched_swaps(rows, title, image, train, test):
    thresholds = np.quantile(
        [float(rows[i]["user_subscribers"]) for i in train], [0.25, 0.50, 0.75]
    )
    cohort = [
        dict(
            rows[i],
            bracket=int(
                np.searchsorted(thresholds, float(rows[i]["user_subscribers"]))
            ),
        )
        for i in test
    ]
    src, within = donor_indices(cohort, np.arange(len(test)))
    text_unit = title[test] / np.linalg.norm(title[test], axis=1, keepdims=True)
    image_unit = image[test] / np.linalg.norm(image[test], axis=1, keepdims=True)
    within_similarity = np.empty(len(src))
    for start in range(0, len(src), SWAP_BATCH_SIZE):
        batch = slice(start, start + SWAP_BATCH_SIZE)
        within_similarity[batch] = np.sum(
            text_unit[src[batch]] * image_unit[within[batch]], axis=1
        )
    groups = group_indices(cohort, "category", "bracket")
    handles = np.array([row["handle"] for row in cohort])
    available = np.full(len(src), -1)
    gaps = np.full(len(src), np.nan)
    order = np.argsort(src, kind="stable")
    offsets = np.r_[0, np.cumsum(np.bincount(src, minlength=len(cohort)))]
    for group in groups.values():
        for target in group:
            positions = order[offsets[target] : offsets[target + 1]]
            if not len(positions):
                continue
            candidates = group[handles[group] != handles[target]]
            if len(candidates) < len(positions):
                continue
            scores = image_unit[candidates] @ text_unit[target]
            for pos in positions:
                closest = np.argmin(np.abs(scores - within_similarity[pos]))
                available[pos] = candidates[closest]
                gaps[pos] = abs(scores[closest] - within_similarity[pos])
                candidates = np.delete(candidates, closest)
                scores = np.delete(scores, closest)
    return src, within, available, gaps


def score_swaps(head, matrix, width, cohort, observed, pairs, device):
    source, within, cross, gaps = pairs

    def donor_error(targets, donors):
        losses = np.empty(len(targets))
        for start in range(0, len(targets), SWAP_BATCH_SIZE):
            batch = slice(start, start + SWAP_BATCH_SIZE)
            src, dst = targets[batch], donors[batch]
            alt = np.column_stack((matrix[src, :width], matrix[dst, width:]))
            losses[batch] = np.abs(observed[src] - predict_log(head, alt, device))
        return losses

    def summarize(targets, differences):
        unique, inverse, counts = np.unique(
            targets, return_inverse=True, return_counts=True
        )
        return {
            "videos": len(unique),
            "donor_pairs": len(targets),
            **paired_error_gain(
                [cohort[i] for i in unique],
                np.bincount(inverse, weights=differences) / counts,
                equal_creator_weight=True,
            ),
        }

    original = np.abs(observed - predict_log(head, matrix, device))
    same = donor_error(source, within)
    result = {
        "weighting": "equal weight per creator, target within creator, and donor within target",
        "original_over_same_creator": summarize(source, same - original[source]),
    }
    matched = cross >= 0
    if matched.any():
        targets, matched_gaps = source[matched], gaps[matched]
        differences = donor_error(targets, cross[matched]) - same[matched]
        result["same_over_other_creator"] = {
            "mean_absolute_similarity_gap": float(matched_gaps.mean()),
            **summarize(targets, differences),
        }
        tight = matched_gaps <= 0.005
        if tight.any():
            result["similarity_gap_at_most_0_005"] = summarize(
                targets[tight], differences[tight]
            )
    return result


def news_contrast(held, eligible, errors):
    rows = [held[i] for i in eligible]
    news = np.array([row["category"] == "News & Politics" for row in rows])
    if min(int(news.sum()), int((~news).sum())) < 30:
        return None
    _, creators = np.unique([r["handle"] for r in rows], return_inverse=True)
    size = int(creators.max()) + 1
    diff = errors[eligible]
    counts = np.column_stack(
        [np.bincount(creators[group], minlength=size) for group in (news, ~news)]
    )
    sums = np.column_stack(
        [
            np.bincount(creators[group], weights=diff[group], minlength=size)
            for group in (news, ~news)
        ]
    )
    rng = np.random.default_rng(682)
    draws = []
    for _ in range(20):
        weights = rng.multinomial(size, np.full(size, 1 / size), size=500)
        estimates = (weights @ sums) / (weights @ counts)
        draws.extend(estimates[:, 0] - estimates[:, 1])
    return {
        "news_videos": int(news.sum()),
        "other_videos": int((~news).sum()),
        "difference_news_minus_other": float(diff[news].mean() - diff[~news].mean()),
        "creator_bootstrap_95_percent": np.quantile(draws, [0.025, 0.975]).tolist(),
    }


def replay_frozen(root, rows, title, image, masks, eligible, test, actual, device):
    """Repeat the original occlusion intervention on the untouched benchmark split."""
    benchmark = root / "benchmark"
    prep = joblib.load(benchmark / "preprocessing.joblib")
    held = [rows[i] for i in test]
    variants = {"original": image, **masks}
    features = {
        arm: transform_features(prep, held, title[test], values[test])["clip_image"]
        for arm, values in variants.items()
    }
    reference = {}
    with (benchmark / "predictions.csv").open() as stream:
        for row in csv.DictReader(stream):
            if row["day"] == "30":
                reference[int(row["seed"]), row["video_id"]] = float(row["clip_image"])
    subset = np.flatnonzero(eligible[test])
    groups = {"all_eligible": subset}
    groups.update(
        {
            key[0]: group[eligible[test][group]]
            for key, group in group_indices(held, "category").items()
        }
    )
    result = {}
    for seed in SEEDS:
        checkpoint = torch.load(
            benchmark / f"clip_image-{seed}-day30.pt",
            map_location="cpu",
            weights_only=True,
        )
        head = load_head(checkpoint, device)
        forecasts = {arm: predict_log(head, x, device) for arm, x in features.items()}
        replay = np.log1p([reference[seed, row["video_id"]] for row in held])
        np.testing.assert_allclose(forecasts["original"], replay, rtol=0, atol=0.0001)
        error = {arm: np.abs(actual[test] - pred) for arm, pred in forecasts.items()}
        extra = error["text_masked"] - error["control_masked"]
        result[seed] = {
            name: {
                "videos": len(group),
                "mean_error": {
                    arm: float(values[group].mean()) for arm, values in error.items()
                },
                "extra_error_when_masking_text": paired_error_gain(
                    [held[i] for i in group], extra[group]
                ),
            }
            for name, group in groups.items()
            if len(group) >= 30
        }
        result[seed]["news_vs_other"] = news_contrast(held, subset, extra)
    return result


def fit(args, root, rows, splits, audit, shards):
    device = select_device(args.device)
    print("Loading full-corpus embeddings and masked variants", flush=True)
    title, image = load_embeddings(rows, root, audit["manifest_sha256"])
    masks, eligible = load_masks(args, rows, image, shards)
    train, val = (np.array(splits[key]) for key in ("train", "validation"))
    actual = np.log1p([int(r["views_30"]) for r in rows])
    frozen = replay_frozen(
        root,
        rows,
        title,
        image,
        masks,
        eligible,
        np.array(splits["fresh"]),
        actual,
        device,
    )
    print(f"Fitting preprocessing on {len(train):,} training videos", flush=True)
    prep = fit_preprocessing(rows, train, title, image)
    base = transform_features(prep, rows, title, image)
    text, original = (base[key] for key in ("clip_title_baseline", "clip_image"))
    features = {"title": text, "original": original}
    for arm, values in masks.items():
        vectors = prep["clip_image"].transform(
            values / np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1e-12)
        )
        features[arm] = np.column_stack((text, vectors)).astype(np.float32)
    del masks
    repeat = np.array(splits["repeated"])
    print(f"Matching thumbnail swaps for {len(repeat):,} repeated uploads", flush=True)
    swaps = matched_swaps(rows, title, image, train, repeat)
    report = {
        "split_counts": {key: len(v) for key, v in splits.items()},
        "split_sha256": file_sha(args.output / "split.json"),
        "day": 30,
        "frozen_model_on_fresh_cohort": frozen,
        "results": {},
    }
    prediction_rows = []
    for seed in SEEDS:
        states = {}
        for arm in ARMS:
            checkpoint = args.output / f"{arm}-{seed}.pt"
            if checkpoint.exists():
                print(f"Reusing {checkpoint.name}", flush=True)
                state = torch.load(checkpoint, map_location="cpu", weights_only=True)
            else:
                print(f"Training {arm}, seed {seed}, {len(train):,} videos", flush=True)
                _, state = train_head(
                    features[arm][train],
                    features[arm][val],
                    actual[train],
                    actual[val],
                    device,
                    seed=seed,
                    batch_size=512,
                    max_epochs=25,
                )
                save_file(checkpoint, lambda p, state=state: torch.save(state, p))
            states[arm] = load_head(state, device)
        report["results"][seed] = {}
        for label in ("fresh", "repeated"):
            idx = np.array(splits[label])
            held = [rows[i] for i in idx]
            forecasts = {
                arm: predict_log(states[arm], features[arm][idx], device)
                for arm in ARMS
            }
            error = {arm: np.abs(actual[idx] - forecasts[arm]) for arm in ARMS}
            contrasts = {
                "original_over_title": error["title"] - error["original"],
                "extra_error_when_masking_text": error["text_masked"]
                - error["control_masked"],
            }
            groups = {
                "all": np.arange(len(idx)),
                "mask_eligible": np.flatnonzero(eligible[idx]),
            }
            for category in sorted({r["category"] for r in held}):
                group = np.array(
                    [
                        j
                        for j, r in enumerate(held)
                        if r["category"] == category and eligible[idx[j]]
                    ]
                )
                if len(group) >= 30:
                    groups[category] = group
            report["results"][seed][label] = {
                name: {
                    "videos": len(group),
                    "mean_error": {
                        arm: float(error[arm][group].mean()) for arm in ARMS
                    },
                    **{
                        key: paired_error_gain(
                            [held[i] for i in group], contrast[group]
                        )
                        for key, contrast in contrasts.items()
                    },
                }
                for name, group in groups.items()
                if len(group)
            }
            report["results"][seed][label]["news_vs_other"] = news_contrast(
                held,
                groups["mask_eligible"],
                contrasts["extra_error_when_masking_text"],
            )
            prediction_rows.extend(
                (
                    seed,
                    label,
                    r["video_id"],
                    bool(eligible[idx[j]]),
                    *(np.expm1(forecasts[arm][j]) for arm in ARMS),
                )
                for j, r in enumerate(held)
            )
            if label == "repeated":
                report["results"][seed][label]["swap_control"] = score_swaps(
                    states["original"],
                    original[idx],
                    text.shape[1],
                    held,
                    actual[idx],
                    swaps,
                    device,
                )
    save_csv(
        args.output / "predictions.csv",
        ("seed", "cohort", "video_id", "mask_eligible", *ARMS),
        prediction_rows,
    )
    save_json(args.output / "metrics.json", report)
    print("Scored the fresh and repeated-upload cohorts", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", "encode", "fit"))
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument(
        "--output", type=Path, default=Path("artifacts/scale_information_expanded")
    )
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
    parser.add_argument("--archive", type=Path, default=Path("img_yt.zip"))
    parser.add_argument(
        "--detector",
        type=Path,
        default=Path(
            "artifacts/thumbnail_detectors/text_detection_en_ppocrv3_2023may.onnx"
        ),
    )
    parser.add_argument("--clip-model", default="clip-model")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--shard", type=int, choices=range(SHARDS))
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    root = args.artifacts / "full_corpus"
    rows, audit = load_manifest(root)
    if args.stage == "plan":
        freeze(args, rows, audit)
    else:
        plan = json.loads((args.output / "split.json").read_text())
        if (
            plan["manifest_sha256"] != audit["manifest_sha256"]
            or plan["shards"] != SHARDS
        ):
            raise ValueError(
                "Frozen split or shard count does not match the full corpus"
            )
        splits = plan["splits"]
        shards = np.array_split(
            sorted(i for group in splits.values() for i in group), SHARDS
        )
        torch.set_num_threads(6)
        with threadpool_limits(limits=6):
            if args.stage == "encode":
                if args.archive.stat().st_size != audit["archive_bytes"]:
                    raise ValueError(
                        "Thumbnail archive differs from the manifest source"
                    )
                encode_shards(args, rows, shards)
            else:
                fit(args, root, rows, splits, audit, shards)
