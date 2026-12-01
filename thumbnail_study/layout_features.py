"""Interpretable thumbnail layout features for proposal RQ2.

Per thumbnail, measured on the picture area after cropping letterbox bars:
  faces   face_count, face_present, face_area (largest face, share of picture),
          face_total_area, face_x / face_y (largest face center, 0-1)
  text    text_present, text_area (share covered by detected text), text_boxes,
          text_x / text_y (area-weighted text centroid, 0-1)
  color   brightness, saturation, colorfulness (Hasler-Susstrunk), contrast
  clutter edge_density (Canny), color_count (quantized colors covering >= 0.5%)
Positions are blank when no face or text is found.

Detectors (OpenCV Zoo, in artifacts/thumbnail_detectors/):
  face_detection_yunet_2023mar.onnx          YuNet faces
  text_detection_en_ppocrv3_2023may.onnx     PP-OCRv3 DB text regions (the same
                                             file as Zoo's "cn" model, so it is
                                             not English-specific)

    python -m thumbnail_study.layout_features                 # repeated cohort
    python -m thumbnail_study.layout_features --preview 16    # draw detections only
"""

import argparse
import csv
import json
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from .full_manifest import DEFAULT_ARCHIVE, DEFAULT_OUTPUT
from .images import read_thumbnail

DETECTORS = Path("artifacts/thumbnail_detectors")
FACE_MODEL = DETECTORS / "face_detection_yunet_2023mar.onnx"
TEXT_MODEL = DETECTORS / "text_detection_en_ppocrv3_2023may.onnx"
TEXT_SIZE = 320
FACE_SCORE = 0.7
CHUNK = 1024
FIELDS = [
    "video_id",
    "letterboxed",
    "face_count",
    "face_present",
    "face_area",
    "face_total_area",
    "face_x",
    "face_y",
    "text_present",
    "text_area",
    "text_boxes",
    "text_x",
    "text_y",
    "brightness",
    "saturation",
    "colorfulness",
    "contrast",
    "edge_density",
    "color_count",
]

_worker = {}


def picture_area(rgb):
    """Crop near-black letterbox bars (hqdefault pads 16:9 frames to 4:3)."""
    gray = rgb.mean(axis=2)
    dark = (gray.mean(axis=1) < 16) & (gray.std(axis=1) < 8)
    top = int(np.argmin(dark)) if not dark.all() else 0
    bottom = len(dark) - int(np.argmin(dark[::-1])) if not dark.all() else len(dark)
    if top < 0.04 * len(dark) and len(dark) - bottom < 0.04 * len(dark):
        return rgb, False
    return rgb[top:bottom], True


def text_detector():
    model = cv2.dnn_TextDetectionModel_DB(str(TEXT_MODEL))
    model.setInputSize((TEXT_SIZE, TEXT_SIZE))
    model.setInputMean((123.675, 116.28, 103.53))
    model.setInputScale(tuple(1 / (255 * value) for value in (0.229, 0.224, 0.225)))
    model.setBinaryThreshold(0.3)
    model.setPolygonThreshold(0.5)
    model.setUnclipRatio(2)
    model.setMaxCandidates(200)
    return model


def start_worker(archive):
    _worker["archive"] = zipfile.ZipFile(archive)
    _worker["face"] = cv2.FaceDetectorYN.create(
        str(FACE_MODEL), "", (320, 320), FACE_SCORE, 0.3, 5000
    )
    _worker["text"] = text_detector()
    cv2.setNumThreads(1)


def detect(rgb):
    """Faces as (x, y, w, h, score) in picture pixels; text polygons scaled 0-1."""
    height, width = rgb.shape[:2]
    bgr = np.ascontiguousarray(rgb[:, :, ::-1])
    face = _worker["face"]
    face.setInputSize((width, height))
    _, found = face.detect(bgr)
    # YuNet occasionally returns a degenerate box (non-finite or non-positive size);
    # drop it rather than let a NaN reach the features.
    faces = (
        []
        if found is None
        else [
            (*row[:4], row[-1])
            for row in found
            if np.isfinite(row[:4]).all() and row[2] > 0 and row[3] > 0
        ]
    )
    small = cv2.resize(bgr, (TEXT_SIZE, TEXT_SIZE), interpolation=cv2.INTER_AREA)
    polygons, _ = _worker["text"].detect(small)
    polygons = [np.asarray(p, dtype=np.float64) / TEXT_SIZE for p in polygons]
    return faces, polygons


def measure(rgb, letterboxed, faces, polygons):
    height, width = rgb.shape[:2]
    area = float(height * width)
    result = {"letterboxed": int(letterboxed), "face_count": len(faces)}
    result["face_present"] = int(bool(faces))
    if faces:
        sizes = [max(w, 0) * max(h, 0) / area for x, y, w, h, _ in faces]
        x, y, w, h, _ = faces[int(np.argmax(sizes))]
        result |= {
            "face_area": min(max(sizes), 1.0),
            "face_total_area": min(sum(sizes), 1.0),
            "face_x": float(np.clip((x + w / 2) / width, 0, 1)),
            "face_y": float(np.clip((y + h / 2) / height, 0, 1)),
        }
    else:
        result |= {"face_area": 0.0, "face_total_area": 0.0, "face_x": "", "face_y": ""}

    mask = np.zeros((TEXT_SIZE, TEXT_SIZE), dtype=np.uint8)
    for polygon in polygons:
        cv2.fillPoly(mask, [np.round(polygon * TEXT_SIZE).astype(np.int32)], 1)
    covered = mask.astype(bool)
    result["text_present"] = int(covered.any())
    result["text_area"] = float(covered.mean())
    result["text_boxes"] = len(polygons)
    if covered.any():
        ys, xs = np.nonzero(covered)
        result["text_x"] = float((xs.mean() + 0.5) / TEXT_SIZE)
        result["text_y"] = float((ys.mean() + 0.5) / TEXT_SIZE)
    else:
        result["text_x"] = result["text_y"] = ""

    pixels = rgb.astype(np.float64)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    rg = pixels[..., 0] - pixels[..., 1]
    yb = 0.5 * (pixels[..., 0] + pixels[..., 1]) - pixels[..., 2]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    fixed = cv2.resize(gray, (320, 180), interpolation=cv2.INTER_AREA)
    tiny = cv2.resize(rgb, (160, 90), interpolation=cv2.INTER_AREA) // 16
    codes = (tiny[..., 0].astype(int) * 256 + tiny[..., 1] * 16 + tiny[..., 2]).ravel()
    result |= {
        "brightness": float(hsv[..., 2].mean() / 255),
        "saturation": float(hsv[..., 1].mean() / 255),
        "colorfulness": float(
            (np.hypot(rg.std(), yb.std()) + 0.3 * np.hypot(rg.mean(), yb.mean())) / 255
        ),
        "contrast": float(gray.std() / 255),
        "edge_density": float((cv2.Canny(fixed, 100, 200) > 0).mean()),
        "color_count": int((np.bincount(codes) >= 0.005 * codes.size).sum()),
    }
    return result


def features_for(item):
    video, member = item
    rgb, letterboxed = picture_area(np.asarray(read_thumbnail(_worker["archive"], member)))
    rgb = np.ascontiguousarray(rgb)
    faces, polygons = detect(rgb)
    return {"video_id": video, **measure(rgb, letterboxed, faces, polygons)}


def preview(rows, args):
    """Draw face boxes (green) and text regions (red) to check the detectors."""
    start_worker(args.archive)
    tiles = []
    for row in rows[: args.preview]:
        rgb, letterboxed = picture_area(
            np.asarray(read_thumbnail(_worker["archive"], row["archive_member"]))
        )
        rgb = np.ascontiguousarray(rgb)
        faces, polygons = detect(rgb)
        values = measure(rgb, letterboxed, faces, polygons)
        image = Image.fromarray(rgb)
        draw = ImageDraw.Draw(image)
        for x, y, w, h, score in faces:
            draw.rectangle((x, y, x + w, y + h), outline=(0, 255, 0), width=3)
        for polygon in polygons:
            points = [(px * rgb.shape[1], py * rgb.shape[0]) for px, py in polygon]
            draw.polygon(points, outline=(255, 0, 0), width=2)
        tile = Image.new("RGB", (320, 220), "white")
        tile.paste(image.resize((320, 180)), (0, 0))
        ImageDraw.Draw(tile).text(
            (4, 184),
            f"faces {values['face_count']} area {values['face_area']:.2f}  "
            f"text {values['text_area']:.2f}\nbright {values['brightness']:.2f} "
            f"color {values['colorfulness']:.2f} edges {values['edge_density']:.2f}",
            fill="black",
        )
        tiles.append(tile)
    columns = 4
    sheet = Image.new("RGB", (columns * 325, -(-len(tiles) // columns) * 225), "white")
    for k, tile in enumerate(tiles):
        sheet.paste(tile, ((k % columns) * 325, (k // columns) * 225))
    path = args.output / "preview.png"
    sheet.save(path)
    print(f"Saved {path}")


def main(args):
    for model in (FACE_MODEL, TEXT_MODEL):
        if not model.is_file():
            raise SystemExit(f"Missing detector model {model}")
    with (args.corpus / "manifest.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if args.cohort == "repeated":
        indices = json.loads(args.split.read_text())["splits"]["repeated"]
    else:
        pools = json.loads(args.pools.read_text())
        indices = [i for key in ("train", "validation", "repeated") for i in pools[key]]
    selected = [rows[i] for i in sorted(indices)]
    args.output.mkdir(parents=True, exist_ok=True)
    if args.preview:
        rng = np.random.default_rng(682)
        preview([selected[i] for i in rng.permutation(len(selected))], args)
        return

    parts = args.output / "parts"
    parts.mkdir(exist_ok=True)
    started, done = time.monotonic(), 0
    with ProcessPoolExecutor(
        args.workers, initializer=start_worker, initargs=(args.archive,)
    ) as pool:
        for offset in range(0, len(selected), CHUNK):
            path = parts / f"{offset:07d}.csv"
            if path.is_file():
                continue
            chunk = selected[offset : offset + CHUNK]
            results = list(
                pool.map(
                    features_for,
                    [(r["video_id"], r["archive_member"]) for r in chunk],
                    chunksize=16,
                )
            )
            temporary = path.with_suffix(".part")
            with temporary.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=FIELDS)
                writer.writeheader()
                writer.writerows(results)
            temporary.replace(path)
            done += len(chunk)
            print(
                f"Layout features through {offset + len(chunk):,}/{len(selected):,} "
                f"({done / (time.monotonic() - started):.1f} thumbnails/s)",
                flush=True,
            )

    combined = args.output / "features.csv"
    with combined.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        for path in sorted(parts.glob("*.csv")):
            with path.open(newline="") as part:
                writer.writerows(csv.DictReader(part))
    print(f"Saved {combined}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument(
        "--split", type=Path, default=Path("results/thumbnail-information/split.json")
    )
    parser.add_argument(
        "--pools", type=Path, default=Path("artifacts/within_channel/pools.json")
    )
    parser.add_argument("--cohort", default="repeated", choices=("repeated", "pools"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/layout_features"))
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--preview", type=int, default=0)
    main(parser.parse_args())
