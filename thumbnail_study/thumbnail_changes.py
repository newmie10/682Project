"""Compare archived SMTPD thumbnails with what YouTube serves today.

For a sample of repeated-cohort videos (at most --per-creator per creator), download:
  hqdefault.jpg       the thumbnail YouTube currently displays
  hq1/hq2/hq3.jpg     YouTube's three auto-generated video frames
and compare them with the archived image using a 64-bit perceptual hash.

Per video this gives:
  status         unchanged / changed / unavailable (archive vs. today's hqdefault)
  archive_auto   archived image matches an auto-generated frame (no custom upload)
  current_auto   today's thumbnail matches an auto-generated frame

Only images are downloaded. View counts always come from SMTPD's day-30 record.
"Changed" is a lower bound: a thumbnail replaced and later restored looks unchanged.

Outputs
  artifacts/thumbnail_changes/images/     downloaded JPEGs (gitignored, resumable)
  artifacts/thumbnail_changes/videos.csv  per-video distances and labels
  artifacts/thumbnail_changes/contact_*.png  side-by-side pairs to check by eye
  results/thumbnail-changes/summary.json  rates and channel-relative comparisons
"""

import argparse
import csv
import json
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps
from scipy.fft import dctn

from .evaluation import ranking
from .full_manifest import DEFAULT_ARCHIVE, DEFAULT_OUTPUT
from .model import SEED

URL = "https://i.ytimg.com/vi/{video}/{name}.jpg"
NAMES = ("hqdefault", "hq1", "hq2", "hq3")
AUTO = NAMES[1:]
USER_AGENT = "Mozilla/5.0 (compatible; thumbnail-research-script)"
DRAWS = 10_000


def phash(image):
    """64-bit DCT perceptual hash: robust to recompression, sensitive to content."""
    gray = ImageOps.exif_transpose(image).convert("L").resize(
        (32, 32), Image.Resampling.LANCZOS
    )
    low = dctn(np.asarray(gray, dtype=np.float64), norm="ortho")[:8, :8].ravel()
    return low[1:] > np.median(low[1:])


def distance(a, b):
    if a is None or b is None:
        return None
    return int(np.count_nonzero(a != b))


def fetch(video, name, folder, delay):
    """Return the cached or downloaded image path, or None if YouTube has none."""
    path = folder / f"{video}_{name}.jpg"
    missing = folder / f"{video}_{name}.missing"
    if path.is_file():
        return path
    if missing.is_file():
        return None
    request = urllib.request.Request(
        URL.format(video=video, name=name), headers={"User-Agent": USER_AGENT}
    )
    time.sleep(delay)
    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            data = response.read()
    except urllib.error.HTTPError as error:
        if error.code == 404:
            missing.touch()
            return None
        raise
    temporary = path.with_suffix(".part")
    temporary.write_bytes(data)
    with Image.open(temporary) as image:
        placeholder = image.size == (120, 90)
    if placeholder:
        temporary.unlink()
        missing.touch()
        return None
    temporary.replace(path)
    return path


def load_hash(path):
    if path is None:
        return None
    with Image.open(path) as image:
        return phash(image)


def sample(rows, indices, per_creator):
    by_creator = {}
    for i in indices:
        by_creator.setdefault(rows[i]["handle"], []).append(i)
    rng = np.random.default_rng(SEED)
    chosen = []
    for handle in sorted(by_creator):
        videos = by_creator[handle]
        take = min(per_creator, len(videos))
        chosen.extend(rng.choice(videos, take, replace=False).tolist())
    return sorted(chosen)


def bootstrap_difference(records, value, group):
    """Mean of `value` where group is True minus where False, creator bootstrap."""
    creators = sorted({r["handle"] for r in records})
    position = {h: k for k, h in enumerate(creators)}
    creator = np.array([position[r["handle"]] for r in records])
    y = np.array([r[value] for r in records], dtype=float)
    g = np.array([r[group] for r in records], dtype=bool)
    if g.sum() < 20 or (~g).sum() < 20:
        return None
    sums = np.zeros((len(creators), 2))
    counts = np.zeros((len(creators), 2))
    np.add.at(sums, (creator, g.astype(int)), y)
    np.add.at(counts, (creator, g.astype(int)), 1)
    draws = np.random.default_rng(SEED).integers(
        len(creators), size=(DRAWS, len(creators))
    )
    s, c = sums[draws].sum(axis=1), counts[draws].sum(axis=1)
    boot = s[:, 1] / c[:, 1] - s[:, 0] / c[:, 0]
    return {
        "videos_true": int(g.sum()),
        "videos_false": int((~g).sum()),
        "mean_true": float(y[g].mean()),
        "mean_false": float(y[~g].mean()),
        "difference_true_minus_false": float(y[g].mean() - y[~g].mean()),
        "creator_bootstrap_95_percent": np.nanquantile(boot, [0.025, 0.975]).tolist(),
    }


def contact_sheet(pairs, path, title):
    """Archive (left) next to today's thumbnail (right), labeled with the distance."""
    if not pairs:
        return
    width, height, label = 240, 180, 18
    sheet = Image.new("RGB", (2 * width + 10, len(pairs) * (height + label) + 30), "white")
    draw = ImageDraw.Draw(sheet)
    draw.text((5, 5), title, fill="black")
    for k, (left, right, text) in enumerate(pairs):
        top = 30 + k * (height + label)
        draw.text((5, top), text, fill="black")
        for column, image in enumerate((left, right)):
            if image is not None:
                sheet.paste(image.resize((width, height)), (column * (width + 10), top + label))
    sheet.save(path)


def main(args):
    with (args.corpus / "manifest.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    plan = json.loads(args.split.read_text())
    chosen = sample(rows, plan["splits"]["repeated"], args.per_creator)
    if args.limit:
        chosen = chosen[: args.limit]
    folder = args.output / "images"
    folder.mkdir(parents=True, exist_ok=True)

    relative = {}
    if args.relative.is_file():
        with args.relative.open(newline="") as stream:
            for row in csv.DictReader(stream):
                if row["seed"] == str(SEED):
                    relative[row["video_id"]] = row

    print(f"Checking {len(chosen):,} videos ({len(NAMES)} images each)", flush=True)
    records = []
    started = time.monotonic()
    with zipfile.ZipFile(args.archive) as archive:
        for n, i in enumerate(chosen, 1):
            row = rows[i]
            video = row["video_id"]
            with archive.open(row["archive_member"]) as stream, Image.open(stream) as image:
                archived = phash(image)
            current = {name: load_hash(fetch(video, name, folder, args.delay)) for name in NAMES}
            to_current = distance(archived, current["hqdefault"])
            auto_archive = [distance(archived, current[name]) for name in AUTO]
            auto_current = [distance(current["hqdefault"], current[name]) for name in AUTO]
            auto_archive = [d for d in auto_archive if d is not None]
            auto_current = [d for d in auto_current if d is not None]
            frames = [current[name] for name in AUTO if current[name] is not None]
            # In a static video (slides, a still image with narration), every frame
            # looks like the thumbnail, so "matches a frame" says nothing about
            # whether the creator uploaded a custom thumbnail.
            spread = max(
                (distance(a, b) for k, a in enumerate(frames) for b in frames[k + 1 :]),
                default=None,
            )
            record = {
                "video_id": video,
                "handle": row["handle"],
                "category": row["category"],
                "archive_to_current": to_current,
                "archive_to_nearest_auto": min(auto_archive) if auto_archive else None,
                "current_to_nearest_auto": min(auto_current) if auto_current else None,
                "auto_frame_spread": spread,
                "static_video": None if spread is None else spread <= args.threshold,
            }
            record["status"] = (
                "unavailable"
                if to_current is None
                else "changed"
                if to_current > args.threshold
                else "unchanged"
            )
            for key, source in (
                ("archive_auto", "archive_to_nearest_auto"),
                ("current_auto", "current_to_nearest_auto"),
            ):
                record[key] = (
                    None
                    if record[source] is None or record["static_video"] is not False
                    else record[source] <= args.threshold
                )
            if video in relative:
                record["actual_relative"] = float(relative[video]["actual_relative"])
                for arm in ("title", "thumbnail"):
                    record[f"predicted_{arm}"] = float(relative[video][arm])
            records.append(record)
            if n % 100 == 0 or n == len(chosen):
                rate = n / (time.monotonic() - started)
                print(f"Checked {n:,}/{len(chosen):,} videos ({rate:.1f}/s)", flush=True)

    fields = sorted({key for record in records for key in record})
    with (args.output / "videos.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)

    available = [r for r in records if r["status"] != "unavailable"]
    summary = {
        "videos_checked": len(records),
        "creators": len({r["handle"] for r in records}),
        "hash_threshold_bits_of_64": args.threshold,
        "status_counts": {
            s: sum(r["status"] == s for r in records)
            for s in ("unchanged", "changed", "unavailable")
        },
        "changed_share_of_available": float(
            np.mean([r["status"] == "changed" for r in available])
        )
        if available
        else None,
        "archive_auto_frame_share": float(
            np.mean([r["archive_auto"] for r in records if r["archive_auto"] is not None])
        )
        if any(r["archive_auto"] is not None for r in records)
        else None,
        "current_auto_frame_share": float(
            np.mean([r["current_auto"] for r in available if r["current_auto"] is not None])
        )
        if any(r["current_auto"] is not None for r in available)
        else None,
        "static_video_share": float(
            np.mean([bool(r["static_video"]) for r in available])
        )
        if available
        else None,
        "archive_to_current_distance_histogram": np.bincount(
            [r["archive_to_current"] for r in available], minlength=65
        ).tolist()
        if available
        else [],
        "by_category": {},
    }
    for category in sorted({r["category"] for r in available}):
        group = [r for r in available if r["category"] == category]
        if len(group) >= 30:
            summary["by_category"][category] = {
                "videos": len(group),
                "changed_share": float(np.mean([r["status"] == "changed" for r in group])),
                "static_video_share": float(np.mean([bool(r["static_video"]) for r in group])),
                "archive_auto_frame_share_of_labeled": float(
                    np.mean([r["archive_auto"] for r in group if r["archive_auto"] is not None])
                )
                if any(r["archive_auto"] is not None for r in group)
                else None,
            }

    scored = [r for r in available if "actual_relative" in r]
    if scored:
        for r in scored:
            r["is_changed"] = r["status"] == "changed"
        labeled = [r for r in scored if r["archive_auto"] is not None]
        for r in labeled:
            r["is_auto"] = r["archive_auto"]
        summary["channel_relative_views"] = {
            "changed_minus_unchanged": bootstrap_difference(
                scored, "actual_relative", "is_changed"
            ),
            "auto_frame_minus_custom_excluding_static": bootstrap_difference(
                labeled, "actual_relative", "is_auto"
            ),
        }
        unchanged = [r for r in scored if r["status"] == "unchanged"]
        actual = np.expm1(np.array([r["actual_relative"] for r in unchanged]))
        predictions = {
            arm: np.array([r[f"predicted_{arm}"] for r in unchanged])
            for arm in ("title", "thumbnail")
        }
        pairs = ranking(unchanged, actual, predictions, 30)
        if pairs:
            summary["unchanged_only_within_creator_pairwise"] = {
                "creators": len(pairs),
                **{
                    arm: float(np.mean([p[arm] for p in pairs]))
                    for arm in ("title", "thumbnail")
                },
                "note": "Step 2 CLIP forecasts, seed 682; small sample, descriptive only",
            }

    args.results.mkdir(parents=True, exist_ok=True)
    (args.results / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    members = {r["video_id"]: r["archive_member"] for r in rows}
    with zipfile.ZipFile(args.archive) as archive:

        def pair(record):
            member = members[record["video_id"]]
            with archive.open(member) as stream, Image.open(stream) as image:
                left = image.convert("RGB")
            right_path = folder / f"{record['video_id']}_hqdefault.jpg"
            right = Image.open(right_path).convert("RGB") if right_path.is_file() else None
            text = (
                f"{record['video_id']}  archive-vs-today {record['archive_to_current']}  "
                f"auto {record['archive_to_nearest_auto']}"
            )
            return left, right, text

        rng = np.random.default_rng(SEED)
        border = [
            r for r in available if abs(r["archive_to_current"] - args.threshold) <= 4
        ]
        for name, group in (
            ("changed", [r for r in available if r["status"] == "changed"]),
            ("unchanged", [r for r in available if r["status"] == "unchanged"]),
            ("near_threshold", border),
            ("archive_auto", [r for r in available if r["archive_auto"]]),
            ("static_video", [r for r in available if r["static_video"]]),
        ):
            picked = [group[k] for k in rng.permutation(len(group))[:12]]
            contact_sheet(
                [pair(r) for r in picked],
                args.output / f"contact_{name}.png",
                f"{name}: archive (left) vs today (right), threshold {args.threshold}",
            )

    print(json.dumps({k: v for k, v in summary.items() if k != "archive_to_current_distance_histogram"}, indent=2))
    print(f"\nSaved {args.results / 'summary.json'} and contact sheets in {args.output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument(
        "--split", type=Path, default=Path("results/thumbnail-information/split.json")
    )
    parser.add_argument(
        "--relative", type=Path, default=Path("artifacts/within_channel/predictions.csv")
    )
    parser.add_argument("--output", type=Path, default=Path("artifacts/thumbnail_changes"))
    parser.add_argument("--results", type=Path, default=Path("results/thumbnail-changes"))
    parser.add_argument("--per-creator", type=int, default=2)
    parser.add_argument("--threshold", type=int, default=10)
    parser.add_argument("--delay", type=float, default=0.1)
    parser.add_argument("--limit", type=int, help="Check only the first N sampled videos")
    main(parser.parse_args())
