"""Index all usable long-form SMTPD videos and freeze duplicate-safe splits."""

import argparse
import csv
import gzip
import hashlib
import json
import math
import re
import struct
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile

from PIL import Image, ImageOps

from .data import CATEGORIES, DAYS, SOURCE_HASH, decode_views, uploader_handle

def _project_or_downloads(name):
    # Prefer a copy in the project folder (the working directory); otherwise ~/Downloads.
    local = Path(name)
    return local if local.is_file() else Path.home() / "Downloads" / name


DEFAULT_METADATA = _project_or_downloads("basic_view_pn.csv")
DEFAULT_ARCHIVE = _project_or_downloads("img_yt.zip")
DEFAULT_OUTPUT = Path("artifacts/full_corpus")
VIDEO_ID = re.compile(r"[A-Za-z0-9_-]{11}")
FORMAT_MARKER = re.compile(
    r"^\s*\[?(?:livestream|live stream|stream vod|compilation)\s*(?:[:|\]]|$)",
    re.IGNORECASE,
)
FIELDS = [
    "video_id",
    "handle",
    "category",
    "title",
    "user_subscribers",
    "duration_ms",
    "archive_member",
    "image_sha256",
    "split",
    *(f"views_{day}" for day in DAYS),
]


def file_sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def ids_from_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return {row["video_id"] for row in csv.DictReader(stream)}


def prior_ids(metadata, root):
    with gzip.open(Path(__file__).with_name("splits.csv.gz"), "rt", newline="") as file:
        pilot_indices = {int(row["source_row"]) for row in csv.DictReader(file)}
    with metadata.open(encoding="utf-8-sig", newline="") as stream:
        seen = {
            row["video_id"]
            for i, row in enumerate(csv.DictReader(stream))
            if i in pilot_indices
        }
    manifests = [
        path
        for pattern in ("*/train.csv", "*/validation*.csv", "*/test*.csv")
        for path in root.glob(pattern)
    ]
    predictions = [
        path
        for path in root.rglob("*predict*.csv")
        if DEFAULT_OUTPUT.name not in path.relative_to(root).parts
    ]
    for path in sorted(set(manifests + predictions)):
        with path.open(encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file)
            if "video_id" in (reader.fieldnames or []):
                seen.update(row["video_id"] for row in reader)
    for path in (root / "tinker_pilot/fold_1").glob("*.jsonl"):
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if "video_id" in row:
                seen.add(row["video_id"])
    for name in ("cohort.csv", "blinded_sample.csv"):
        if (root / name).is_file():
            seen.update(ids_from_csv(root / name))
    return seen


def parse_row(row, counts):
    key = row["video_id"]
    if not VIDEO_ID.fullmatch(key):
        return None, "malformed_video_id"
    if counts[key] > 1:
        return None, "ambiguous_metadata_duplicate"
    title = row["title"].strip()
    if title in {"", "0"}:
        return None, "missing_title"
    if FORMAT_MARKER.search(title):
        return None, "explicit_stream_or_compilation"
    try:
        duration_ms = round(
            4_632_243.540029061 * float(row["video_duration"]) + 1_853_375.3930388237
        )
    except (ValueError, OverflowError):
        return None, "invalid_duration"
    if duration_ms <= 180_000:
        return None, "duration_at_most_three_minutes"
    handle = uploader_handle(row["user_url"])
    if not handle:
        return None, "missing_youtube_handle"
    try:
        subscriber = float(row["user_subscribers"])
        if not math.isfinite(subscriber):
            raise ValueError("Non-finite subscribers")
    except (ValueError, OverflowError):
        return None, "invalid_subscriber_feature"
    try:
        counts = [decode_views(row[f"Day {day}"], day) for day in DAYS]
        if counts != sorted(counts):
            raise ValueError("Counts must be cumulative")
    except (ValueError, OverflowError):
        return None, "invalid_view_targets"
    category = row["category"].strip()
    return {
        "video_id": key,
        "handle": handle,
        "category": CATEGORIES.get(category, category) or "Unknown",
        "title": title,
        "user_subscribers": subscriber,
        "duration_ms": duration_ms,
        **{f"views_{day}": count for day, count in zip(DAYS, counts, strict=True)},
    }, None


def inspect_image(archive, members):
    if len(members) != 1:
        return None, "absent_thumbnail" if not members else "ambiguous_thumbnail"
    member = members[0]
    try:
        with archive.open(member) as stream, Image.open(stream) as original:
            if original.format != "JPEG":
                return None, "thumbnail_is_not_jpeg"
            image = ImageOps.exif_transpose(original).convert("RGB")
        if image.width < image.height:
            return None, "portrait_thumbnail"
        if all(low == high for low, high in image.getextrema()):
            return None, "solid_color_placeholder"
        raw = hashlib.sha256(struct.pack(">II", *image.size))
        raw.update(image.tobytes())
        return (member.filename, raw.hexdigest()), None
    except (
        OSError,
        ValueError,
        BadZipFile,
        RuntimeError,
        Image.DecompressionBombError,
    ):
        return None, "unreadable_thumbnail"


def assign_splits(rows, seen, reserved, validation_target, test_target):
    groups = defaultdict(list)
    for row in rows:
        groups[row["image_sha256"]].append(row)
    counts = Counter()
    order = sorted(
        groups, key=lambda key: hashlib.sha256(f"full-smtp-682:{key}".encode()).digest()
    )
    for digest in order:
        group = groups[digest]
        ids = {row["video_id"] for row in group}
        if ids & reserved:
            split = "prior_holdout"
        elif not ids & seen and counts["test"] < test_target:
            split = "test"
        elif not ids & seen and counts["validation"] < validation_target:
            split = "validation"
        else:
            split = "train"
        for row in group:
            row["split"] = split
        counts[split] += len(group)
    if (
        not counts["train"]
        or counts["test"] < test_target
        or counts["validation"] < validation_target
    ):
        raise ValueError(
            f"Insufficient fresh image groups for a full benchmark: {counts}"
        )
    return counts


def restore_splits(rows, path):
    with gzip.open(path, "rt", newline="") as stream:
        published = {row["video_id"]: row["split"] for row in csv.DictReader(stream)}
    if published.keys() != {row["video_id"] for row in rows}:
        raise ValueError("Eligible videos differ from the published full-corpus split")
    for row in rows:
        row["split"] = published[row["video_id"]]
    return Counter(published.values())


def build(args):
    if (args.output / "manifest.csv").exists():
        raise FileExistsError("Full-corpus manifest already exists")
    source_sha = file_sha(args.metadata)
    if source_sha != SOURCE_HASH:
        raise ValueError("The metadata differs from the expected SMTPD release")
    frozen = None
    if args.frozen_results:
        frozen = json.loads((args.frozen_results / "audit.json").read_text())
        if args.archive.stat().st_size != frozen["archive_bytes"]:
            raise ValueError("The thumbnail archive differs from the published release")
    else:
        seen = prior_ids(args.metadata, args.prior_root)
        reserved = ids_from_csv(
            args.prior_root / "thumbnail_placement_holdout/test.csv"
        )
    with args.metadata.open(encoding="utf-8-sig", newline="") as stream:
        counts = Counter(row["video_id"] for row in csv.DictReader(stream))
    candidates, exclusions = [], []
    with args.metadata.open(encoding="utf-8-sig", newline="") as stream:
        for i, raw in enumerate(csv.DictReader(stream)):
            row, reason = parse_row(raw, counts)
            if reason:
                exclusions.append((i, raw["video_id"], reason))
            else:
                candidates.append((i, row))
    print(
        f"Scanning images for {len(candidates):,} of {counts.total():,} metadata rows",
        flush=True,
    )
    rows = []
    with (
        ZipFile(args.archive) as archive,
        ThreadPoolExecutor(max_workers=args.workers) as pool,
    ):
        index = defaultdict(list)
        for member in archive.infolist():
            name = PurePosixPath(member.filename)
            if not member.is_dir() and name.suffix.lower() in {".jpg", ".jpeg"}:
                index[name.stem].append(member)
        for start in range(0, len(candidates), 2048):
            batch = candidates[start : start + 2048]
            results = pool.map(
                lambda item: inspect_image(archive, index.get(item[1]["video_id"], ())),
                batch,
            )
            for (i, row), (image, reason) in zip(batch, results, strict=True):
                if reason:
                    exclusions.append((i, row["video_id"], reason))
                else:
                    row["archive_member"], row["image_sha256"] = image
                    rows.append(row)
            if start % 10240 == 0 or start + len(batch) == len(candidates):
                print(
                    f"Checked {start + len(batch):,}/{len(candidates):,} candidate images",
                    flush=True,
                )
    if frozen:
        splits = restore_splits(rows, args.frozen_results / "splits.csv.gz")
    else:
        splits = assign_splits(
            rows, seen, reserved, args.validation_size, args.test_size
        )
    assert len({row["video_id"] for row in rows}) == len(rows)
    assert len(rows) + len(exclusions) == counts.total()
    audit = {
        "input_rows": counts.total(),
        "usable_rows": len(rows),
        "metadata_sha256": source_sha,
        "archive_bytes": args.archive.stat().st_size,
        "split_counts": dict(splits),
        "exclusions": dict(Counter(reason for _, _, reason in exclusions)),
        "categories": {
            name: dict(Counter(r["category"] for r in rows if r["split"] == name))
            for name in splits
        },
        "prior_video_ids": frozen["prior_video_ids"] if frozen else len(seen),
        "exact_image_groups": len({r["image_sha256"] for r in rows}),
        "eligibility": "longer than 3 minutes, recognized uploader, valid inputs and all three cumulative targets, readable non-portrait non-placeholder JPEG, exclude explicit stream and compilation labels",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as temp:
        stage = Path(temp) / "corpus"
        stage.mkdir()
        with (stage / "manifest.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        with (stage / "excluded.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["source_row", "video_id", "reason"])
            writer.writerows(sorted(exclusions))
        audit["manifest_sha256"] = file_sha(stage / "manifest.csv")
        if frozen and audit["manifest_sha256"] != frozen["manifest_sha256"]:
            raise ValueError("Reconstructed manifest does not match the published hash")
        (stage / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
        stage.rename(args.output)
    print(
        f"Saved full manifest: {len(rows):,} videos, {len(audit['categories']['train'])} training categories, splits {dict(splits)}",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", default=DEFAULT_METADATA, type=Path)
    parser.add_argument("--archive", default=DEFAULT_ARCHIVE, type=Path)
    parser.add_argument("--output", default=DEFAULT_OUTPUT, type=Path)
    parser.add_argument("--prior-root", default=Path("artifacts"), type=Path)
    parser.add_argument(
        "--frozen-results",
        type=Path,
        help="Directory containing the published audit.json and splits.csv.gz",
    )
    parser.add_argument("--workers", default=8, type=int)
    parser.add_argument("--validation-size", default=2500, type=int)
    parser.add_argument("--test-size", default=5000, type=int)
    build(parser.parse_args())
