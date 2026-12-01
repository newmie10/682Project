"""Channel-relative thumbnail study (proposal RQ1) on the cached CLIP embeddings.

Target: y = log1p(views_30) - median log1p(views_30) of the same creator's other
videos. SMTPD has no upload dates, so the proposal's "nearby uploads" baseline
becomes "the creator's other uploads".

Design
- Evaluation: the expanded repeated-upload cohort (17,985 videos, 1,778 creators),
  the same videos scored in results/within-channel/ranking.json.
- Creator cross-fitting: repeated-cohort creators are split into FOLDS groups.
  Each fold's heads train on the extra creator pool plus the other folds' creators
  and score only the held-out fold, so every forecast comes from a model that
  never saw that creator.
- Extra creator pool: training/validation videos from creators with at least
  MIN_VIDEOS videos who are not in the repeated cohort. A creator-disjoint slice
  of it is the validation set for checkpoint selection.
- Unsupervised preprocessing (TF-IDF, PCA, scalers) is fit once on the expanded
  training split, which excludes the repeated cohort and never uses view counts.
- Arms (same heads as the benchmark), all predicting y:
    metadata            log duration, subscriber feature, category
    title               + lexical title features and CLIP title embedding
    thumbnail           + CLIP image embedding
    title_relative      duration and title features minus the creator's
                        leave-one-out mean ("how this upload differs")
    thumbnail_relative  + image embedding minus the creator's leave-one-out mean
- Metrics: error on y, within-creator pairwise accuracy and Spearman, the
  proposal's under/typical/over classes, and the same-creator and matched
  other-creator thumbnail swaps. Intervals bootstrap creators.

The channel baseline is never given to a model as an input or added to its
predictions. A leave-one-out median moves against the video's own outcome, so
either would leak the answer into within-creator rankings.
"""

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .evaluation import paired_error_gain, ranking
from .full_embeddings import CHUNK_SIZE, load_embeddings, load_manifest, select_device
from .full_manifest import DEFAULT_OUTPUT, file_sha
from .full_run import fit_preprocessing, save_csv, save_file, save_json, transform_features
from .model import SEED, load_head, predict_log, train_head
from .resnet_features import check_resnet, load_resnet
from .scale_information import SWAP_BATCH_SIZE, matched_swaps
from .within_creator import creator_scores, summarize

SEEDS = (682, 683)
FOLDS = 5
MIN_VIDEOS = 5
VALIDATION_SHARE = 0.1
# train_head and predict_log clamp forecasts at zero, which suits log view counts.
# Relative targets can be negative, so shift them up. L1 loss ignores the shift.
OFFSET = 20.0
ARMS = ("metadata", "title", "thumbnail", "title_relative", "thumbnail_relative")
COMPARISONS = (
    ("metadata", "title"),
    ("title", "thumbnail"),
    ("title_relative", "thumbnail_relative"),
)
SWAP_ARMS = {"thumbnail": "title", "thumbnail_relative": "title_relative"}
RIDGE_ALPHAS = np.logspace(-1, 5, 13)
MIN_CATEGORY_CREATORS = 40
PERMUTATIONS = 5_000
DRAWS_PER_CATEGORY = 5_000


def forecast(head, x, device):
    """Relative forecast from either an MLP head (offset scale) or a ridge model."""
    if isinstance(head, RidgeCV):
        return head.predict(x)
    return predict_log(head, x, device) - OFFSET


def category_breakdown(rows, views, predicted):
    """Within-creator pairwise accuracy by category, with a permutation test of
    whether the thumbnail's change differs across categories. Categories with
    fewer than MIN_CATEGORY_CREATORS creators are pooled as "Other"."""
    category = {}
    for row in rows:
        category.setdefault(row["handle"], row["category"])
    pairwise = ranking(rows, views, predicted, 30)
    labels = np.array([category[p["handle"]] for p in pairwise], dtype=object)
    names, sizes = np.unique(labels, return_counts=True)
    small = set(names[sizes < MIN_CATEGORY_CREATORS])
    labels = np.array(["Other" if c in small else c for c in labels], dtype=object)
    groups = {c: np.flatnonzero(labels == c) for c in sorted(set(labels))}
    rng = np.random.default_rng(SEED)
    report = {"categories": {}, "heterogeneity_permutation_p": {}}
    for name, group in groups.items():
        entry = {"creators": len(group)}
        for arm in predicted:
            entry[arm] = float(np.mean([pairwise[i][arm] for i in group]))
        report["categories"][name] = entry
    for reference, challenger in COMPARISONS:
        change = np.array([p[challenger] - p[reference] for p in pairwise])
        key = f"{challenger}_minus_{reference}"
        for name, group in groups.items():
            draws = rng.integers(len(group), size=(DRAWS_PER_CATEGORY, len(group)))
            report["categories"][name][key] = {
                "mean": float(change[group].mean()),
                "creator_bootstrap_95_percent": np.quantile(
                    change[group][draws].mean(axis=1), [0.025, 0.975]
                ).tolist(),
            }

        def spread(assignment):
            overall = change.mean()
            return sum(
                (assignment == name).sum() * (change[assignment == name].mean() - overall) ** 2
                for name in groups
            )

        observed = spread(labels)
        exceed = sum(spread(rng.permutation(labels)) >= observed for _ in range(PERMUTATIONS))
        report["heterogeneity_permutation_p"][key] = (1 + exceed) / (1 + PERMUTATIONS)
    return report



def creator_hash(handle, salt):
    return hashlib.sha256(f"{salt}:{handle}".encode()).digest()


def creator_pools(rows, plan):
    repeated = np.asarray(plan["splits"]["repeated"])
    held_out = {rows[i]["handle"] for i in repeated}
    by_creator = {}
    for key in ("train", "validation"):
        for i in plan["splits"][key]:
            if rows[i]["handle"] not in held_out:
                by_creator.setdefault(rows[i]["handle"], []).append(i)
    eligible = [h for h, videos in by_creator.items() if len(videos) >= MIN_VIDEOS]
    eligible.sort(key=lambda h: creator_hash(h, "within-channel-682"))
    validation = set(eligible[: round(len(eligible) * VALIDATION_SHARE)])
    return {
        "train": np.array(
            sorted(i for h in eligible if h not in validation for i in by_creator[h])
        ),
        "validation": np.array(sorted(i for h in validation for i in by_creator[h])),
        "repeated": repeated,
    }


def assign_folds(rows):
    creators = sorted(
        {row["handle"] for row in rows}, key=lambda h: creator_hash(h, "fold-682")
    )
    fold = {h: k % FOLDS for k, h in enumerate(creators)}
    return np.array([fold[row["handle"]] for row in rows])


def creator_groups(rows):
    groups = {}
    for position, row in enumerate(rows):
        groups.setdefault(row["handle"], []).append(position)
    return [np.asarray(g) for g in groups.values()]


def leave_one_out_median(y, groups):
    result = np.empty_like(y)
    for group in groups:
        values = y[group]
        for k, position in enumerate(group):
            result[position] = np.median(np.delete(values, k))
    return result


def leave_one_out_deviation(x, groups):
    result = np.empty_like(x)
    for group in groups:
        block = x[group]
        result[group] = block - (block.sum(axis=0) - block) / (len(group) - 1)
    return result


def build_features(rows, plan, index, train_positions, title, image):
    """Feature matrices for the pooled rows, in `index` order."""
    prep = fit_preprocessing(rows, np.asarray(plan["splits"]["train"]), title, image)
    held = [rows[i] for i in index]
    base = transform_features(prep, held, title[index], image[index])
    log_duration = np.log([[float(rows[i]["duration_ms"])] for i in index])
    duration = (
        StandardScaler().fit(log_duration[train_positions]).transform(log_duration)
    )
    meta_width = base["metadata"].shape[1]
    text_width = base["clip_title_baseline"].shape[1]
    # Duration, title block and image block vary within a creator. Subscriber and
    # category are constant within a creator, so their deviations are dropped.
    varying = np.column_stack((duration, base["clip_image"][:, meta_width:]))
    deviation = leave_one_out_deviation(varying, creator_groups(held))
    title_width = 1 + text_width - meta_width
    features = {
        "metadata": np.column_stack((duration, base["metadata"])),
        "title": np.column_stack((duration, base["clip_title_baseline"])),
        "thumbnail": np.column_stack((duration, base["clip_image"])),
        "title_relative": deviation[:, :title_width],
        "thumbnail_relative": deviation,
    }
    return {k: v.astype(np.float32) for k, v in features.items()}


def check_embeddings(root, rows):
    expected = -(-len(rows) // CHUNK_SIZE)
    found = len(list((root / "embeddings").glob("*.npz")))
    if found < expected:
        raise SystemExit(
            f"Only {found}/{expected} CLIP embedding chunks exist. Finish "
            "`python -m thumbnail_study.full_embeddings --device cuda` first."
        )


def swap_losses(heads, fold, matrix, width, observed, targets, donors, device):
    """Error when each target keeps its title but shows the donor's thumbnail,
    scored by the head that never saw the target's creator."""
    losses = np.empty(len(targets))
    for k, head in heads.items():
        chosen = np.flatnonzero(fold[targets] == k)
        for start in range(0, len(chosen), SWAP_BATCH_SIZE):
            batch = chosen[start : start + SWAP_BATCH_SIZE]
            src, dst = targets[batch], donors[batch]
            alt = np.column_stack((matrix[src, :width], matrix[dst, width:]))
            losses[batch] = np.abs(observed[src] - forecast(head, alt, device))
    return losses


def swap_summary(cohort, targets, differences):
    unique, inverse, counts = np.unique(targets, return_inverse=True, return_counts=True)
    return {
        "videos": len(unique),
        "donor_pairs": len(targets),
        **paired_error_gain(
            [cohort[i] for i in unique],
            np.bincount(inverse, weights=differences) / counts,
            equal_creator_weight=True,
        ),
    }


def run(args):
    rows, audit = load_manifest(args.corpus)
    plan = json.loads(args.split.read_text())
    if plan["manifest_sha256"] != audit["manifest_sha256"]:
        raise ValueError("The expanded split was frozen on a different manifest")
    check_embeddings(args.corpus, rows)
    if args.image == "resnet":
        check_resnet(args.corpus, rows)
    args.output.mkdir(parents=True, exist_ok=True)
    device = select_device(args.device)
    seeds = SEEDS if args.head == "mlp" else SEEDS[:1]  # ridge is deterministic
    print(f"Image features: {args.image}; heads: {args.head}", flush=True)

    pools = creator_pools(rows, plan)
    index = np.concatenate([pools[k] for k in ("train", "validation", "repeated")])
    sizes = [len(pools[k]) for k in ("train", "validation", "repeated")]
    tr = np.arange(sizes[0])
    va = np.arange(sizes[0], sizes[0] + sizes[1])
    te = np.arange(sizes[0] + sizes[1], len(index))
    held = [rows[i] for i in index]
    test_rows = [held[i] for i in te]
    fold = assign_folds(test_rows)
    counts = {
        name: {"videos": len(p), "creators": len({held[i]["handle"] for i in p})}
        for name, p in (("extra_train", tr), ("validation", va), ("repeated", te))
    }
    print(f"Creator pools: {counts}, {FOLDS} creator folds", flush=True)
    save_json(
        args.output / "pools.json",
        {
            "manifest_sha256": audit["manifest_sha256"],
            "split_sha256": file_sha(args.split),
            "repeated_fold": fold.tolist(),
            **{k: v.tolist() for k, v in pools.items()},
        },
    )

    views = np.array([int(r["views_30"]) for r in held])
    baseline = leave_one_out_median(np.log1p(views), creator_groups(held))
    relative = np.log1p(views) - baseline

    print("Loading CLIP embeddings and fitting preprocessing", flush=True)
    title, image = load_embeddings(rows, args.corpus, audit["manifest_sha256"])
    # Swap donors are always matched with CLIP title-image similarity; only the
    # image features the heads see depend on --image.
    model_image = (
        image
        if args.image == "clip"
        else load_resnet(rows, args.corpus, audit["manifest_sha256"])
    )
    features = build_features(rows, plan, index, tr, title, model_image)
    del model_image

    heads = {}
    for seed in seeds:
        for arm in ARMS:
            for k in range(FOLDS):
                if args.head == "ridge":
                    path = args.output / f"{arm}-ridge-fold{k}.joblib"
                    if path.exists():
                        heads[seed, arm, k] = joblib.load(path)
                        continue
                    train = np.concatenate((tr, te[fold != k]))
                    print(f"Fitting ridge {arm}, fold {k + 1}/{FOLDS}", flush=True)
                    model = RidgeCV(alphas=RIDGE_ALPHAS).fit(
                        features[arm][train], relative[train]
                    )
                    save_file(path, lambda p, model=model: joblib.dump(model, p))
                    heads[seed, arm, k] = model
                    continue
                path = args.output / f"{arm}-{seed}-fold{k}.pt"
                if path.exists():
                    state = torch.load(path, map_location="cpu", weights_only=True)
                else:
                    train = np.concatenate((tr, te[fold != k]))
                    print(
                        f"Training {arm}, seed {seed}, fold {k + 1}/{FOLDS}, "
                        f"{len(train):,} videos",
                        flush=True,
                    )
                    _, state = train_head(
                        features[arm][train],
                        features[arm][va],
                        relative[train] + OFFSET,
                        relative[va] + OFFSET,
                        device,
                        seed=seed,
                        batch_size=args.batch_size,
                        max_epochs=args.epochs,
                    )
                    save_file(path, lambda p, state=state: torch.save(state, p))
                heads[seed, arm, k] = load_head(state, device)

    thresholds = np.quantile(relative[tr], [1 / 3, 2 / 3])
    observed = relative[te]
    actual_class = np.digitize(observed, thresholds)
    print("Matching thumbnail swaps for the repeated cohort", flush=True)
    source, within, cross, _ = matched_swaps(
        rows, title, image, np.asarray(plan["splits"]["train"]), pools["repeated"]
    )
    matched = cross >= 0

    report = {
        "day": 30,
        "target": "log1p(views_30) minus leave-one-out median of the creator's other videos",
        "pools": counts,
        "folds": FOLDS,
        "min_videos_per_extra_creator": MIN_VIDEOS,
        "class_thresholds_from_extra_train": thresholds.tolist(),
        "repeated_class_counts": np.bincount(actual_class, minlength=3).tolist(),
        "channel_median_only_mae": float(np.abs(observed).mean()),
        "swap_note": "relative arms swap the donor's deviation vector, an approximation",
        "image_features": args.image,
        "heads": args.head,
        "seeds": {},
    }
    prediction_rows = []
    for seed in seeds:
        predicted = {arm: np.empty(len(te)) for arm in ARMS}
        for arm in ARMS:
            for k in range(FOLDS):
                chosen = np.flatnonzero(fold == k)
                predicted[arm][chosen] = forecast(
                    heads[seed, arm, k], features[arm][te[chosen]], device
                )
        error = {arm: np.abs(observed - p) for arm, p in predicted.items()}
        scores = creator_scores(test_rows, views[te], predicted)
        result = {
            "relative_mae": {arm: float(e.mean()) for arm, e in error.items()},
            "class_accuracy": {
                arm: float((np.digitize(p, thresholds) == actual_class).mean())
                for arm, p in predicted.items()
            },
            "comparisons": {},
            "swaps": {},
            "by_category": category_breakdown(test_rows, views[te], predicted),
        }
        if args.head == "ridge":
            result["ridge_alphas"] = {
                arm: [float(heads[seed, arm, k].alpha_) for k in range(FOLDS)]
                for arm in ARMS
            }
        for reference, challenger in COMPARISONS:
            result["comparisons"][f"{challenger}_over_{reference}"] = {
                "relative_error_reduction": paired_error_gain(
                    test_rows,
                    error[reference] - error[challenger],
                    equal_creator_weight=True,
                ),
                **{
                    metric: summarize(
                        {arm: values[arm] for arm in (reference, challenger)},
                        reference,
                        challenger,
                    )
                    for metric, values in scores.items()
                },
            }
        for arm, title_arm in SWAP_ARMS.items():
            fold_heads = {k: heads[seed, arm, k] for k in range(FOLDS)}
            width = features[title_arm].shape[1]
            matrix = features[arm][te]
            same = swap_losses(
                fold_heads, fold, matrix, width, observed, source, within, device
            )
            other = swap_losses(
                fold_heads,
                fold,
                matrix,
                width,
                observed,
                source[matched],
                cross[matched],
                device,
            )
            result["swaps"][arm] = {
                "original_over_same_creator": swap_summary(
                    test_rows, source, same - error[arm][source]
                ),
                "same_over_other_creator": swap_summary(
                    test_rows, source[matched], other - same[matched]
                ),
            }
        report["seeds"][seed] = result
        prediction_rows.extend(
            (seed, row["video_id"], int(fold[j]), observed[j], baseline[te][j])
            + tuple(predicted[arm][j] for arm in ARMS)
            for j, row in enumerate(test_rows)
        )

    save_csv(
        args.output / "predictions.csv",
        ("seed", "video_id", "fold", "actual_relative", "channel_baseline", *ARMS),
        prediction_rows,
    )
    args.results.parent.mkdir(parents=True, exist_ok=True)
    save_json(args.results, report)

    print(f"\nChannel median alone: relative MAE {report['channel_median_only_mae']:.3f}")
    for seed, result in report["seeds"].items():
        print(f"\nSeed {seed}")
        print(
            "  relative MAE  "
            + "  ".join(f"{a} {v:.3f}" for a, v in result["relative_mae"].items())
        )
        for (reference, challenger) in COMPARISONS:
            c = result["comparisons"][f"{challenger}_over_{reference}"]
            gain = c["relative_error_reduction"]
            low, high = gain["fixed_predictions_uploader_bootstrap_95_percent"]
            print(
                f"  {challenger} over {reference}: error reduction "
                f"{gain['mean_log_error_reduction']:+.4f} [{low:+.4f}, {high:+.4f}]"
            )
            for metric in ("pairwise_accuracy", "spearman"):
                s = c[metric]
                d = s[f"{challenger}_minus_{reference}"]
                lo, hi = d["creator_bootstrap_95_percent"]
                print(
                    f"    {metric:<17} {s[reference]['mean']:.3f} -> "
                    f"{s[challenger]['mean']:.3f}  change {d['mean']:+.3f} "
                    f"[{lo:+.3f}, {hi:+.3f}]"
                )
        for arm, s in result["swaps"].items():
            for name, label in (
                ("original_over_same_creator", "original over same-creator swap"),
                ("same_over_other_creator", "same-creator over other-creator swap"),
            ):
                r = s[name]
                low, high = r["fixed_predictions_uploader_bootstrap_95_percent"]
                print(
                    f"  {arm} {label}: {r['mean_log_error_reduction']:+.4f} "
                    f"[{low:+.4f}, {high:+.4f}]"
                )
        breakdown = result["by_category"]
        key = "thumbnail_minus_title"
        print(
            f"  By category, pairwise accuracy (thumbnail vs title; heterogeneity "
            f"p={breakdown['heterogeneity_permutation_p'][key]:.3f}, relative arms "
            f"p={breakdown['heterogeneity_permutation_p']['thumbnail_relative_minus_title_relative']:.3f})"
        )
        for name, c in breakdown["categories"].items():
            lo, hi = c[key]["creator_bootstrap_95_percent"]
            print(
                f"    {name:<22} {c['creators']:>4} creators  metadata {c['metadata']:.3f}  "
                f"title {c['title']:.3f}  thumbnail {c['thumbnail']:.3f}  "
                f"change {c[key]['mean']:+.3f} [{lo:+.3f}, {hi:+.3f}]"
            )
    print(f"\nSaved {args.results} and {args.output}/predictions.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--split", type=Path, default=Path("results/thumbnail-information/split.json")
    )
    parser.add_argument(
        "--image",
        default="clip",
        choices=("clip", "resnet"),
        help="Thumbnail features for the heads: CLIP ViT-B/32 or ResNet-50",
    )
    parser.add_argument(
        "--head",
        default="mlp",
        choices=("mlp", "ridge"),
        help="Small MLP (as in the benchmark) or cross-validated ridge regression",
    )
    parser.add_argument("--output", type=Path, help="Default depends on --image/--head")
    parser.add_argument("--results", type=Path, help="Default depends on --image/--head")
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--threads", default=6, type=int)
    parser.add_argument("--batch-size", default=512, type=int)
    parser.add_argument("--epochs", default=25, type=int)
    args = parser.parse_args()
    # The original CLIP + MLP run keeps its paths; other variants get a suffix.
    suffix = "" if (args.image, args.head) == ("clip", "mlp") else f"_{args.image}_{args.head}"
    args.output = args.output or Path(f"artifacts/within_channel{suffix}")
    args.results = args.results or Path(f"results/within-channel/relative{suffix}.json")
    torch.set_num_threads(args.threads)
    with threadpool_limits(limits=args.threads):
        run(args)
