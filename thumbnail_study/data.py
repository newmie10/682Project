"""Recover the exact development splits from the original SMTPD metadata."""

import csv
import gzip
import hashlib
import math
from pathlib import Path
from urllib.parse import unquote, urlsplit

import numpy as np

CATEGORIES = {
    "Gaming": "Gaming",
    "Entertainment": "Entertainment",
    "News  Politics": "News & Politics",
}


def uploader_handle(value):
    try:
        url = urlsplit(value.strip())
        hostname = url.hostname
    except ValueError:
        return None
    path = unquote(url.path).strip("/").casefold()
    if (
        hostname in {"youtube.com", "www.youtube.com"}
        and path.startswith("@")
        and len(path) > 1
    ):
        return path
    return None


def decode_views(popularity, day):
    count = day * math.expm1(math.log(2) * float(popularity))
    if not math.isfinite(count) or count < 0 or abs(count - round(count)) > 0.001:
        raise ValueError(
            f"Day {day} popularity does not decode to a nonnegative view count"
        )
    return round(count)


DAYS = (1, 7, 30)
COHORTS = ("random_video", "repeated_uploads")
SOURCE_HASH = "1c7647f513d69c5926319bc690004b5efabd6f058938c741a81c979cd84a1ed5"


def load_data(metadata):
    with metadata.open("rb") as raw:
        if hashlib.file_digest(raw, "sha256").hexdigest() != SOURCE_HASH:
            raise ValueError(
                "Expected the original basic_view_pn.csv used for the published splits"
            )
    with gzip.open(Path(__file__).with_name("splits.csv.gz"), "rt", newline="") as f:
        manifest = list(csv.DictReader(f))
    order = {int(r["source_row"]): i for i, r in enumerate(manifest)}
    rows = [None] * len(manifest)
    outcomes = np.empty((len(rows), len(DAYS)), dtype=np.int64)
    with metadata.open(encoding="utf-8-sig", newline="") as raw:
        for index, source in enumerate(csv.DictReader(raw)):
            if index not in order:
                continue
            i = order[index]
            video = source["video_id"]
            rows[i] = {
                "video_id": video,
                "title": source["title"],
                "category": CATEGORIES[source["category"]],
                "handle": uploader_handle(source["user_url"]),
                "user_subscribers": float(source["user_subscribers"]),
                "archive_member": f"img_yt/{video}.jpg",
            }
            outcomes[i] = [decode_views(source[f"Day {d}"], d) for d in DAYS]
    names = np.array([r["split"] for r in manifest])
    splits = [np.flatnonzero(names == key) for key in ("train", "validation", *COHORTS)]
    if (
        [len(s) for s in splits] != [20000, 750, 1000, 1120]
        or any(r is None for r in rows)
        or len({r["video_id"] for r in rows}) != len(rows)
        or (np.diff(outcomes, axis=1) < 0).any()
    ):
        raise ValueError(
            "Manifest coverage or cumulative outcomes disagree with the study"
        )
    return rows, splits, outcomes
