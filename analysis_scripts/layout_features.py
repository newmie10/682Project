"""Measure layout features on the 5,000 test thumbnails: faces, text, color, clutter.

Run from the repo root, after full_manifest.py has written artifacts/full_corpus/manifest.csv:

    python analysis/layout_features.py --limit 50     # quick trial run first
    python analysis/layout_features.py                # all 5,000 test thumbnails

Reads thumbnails straight from img_yt.zip (no unzipping) and writes
results/analysis/layout_features.csv, one row per video.
"""

import argparse
import io
import urllib.request
import zipfile
from pathlib import Path

import cv2
import easyocr
import numpy as np
import pandas as pd
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "artifacts/full_corpus/manifest.csv"
OUTPUT = ROOT / "results/analysis/layout_features.csv"
# artifacts/ is gitignored, so the model file never gets committed
FACE_MODEL = ROOT / "artifacts/models/face_detection_yunet_2023mar.onnx"
FACE_MODEL_URL = (
    "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/"
    "models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
)
W, H = 480, 270  # every thumbnail is resized to this, so features are comparable


def face_detector():
    if not FACE_MODEL.exists():
        FACE_MODEL.parent.mkdir(parents=True, exist_ok=True)
        print("Downloading the YuNet face model (230 KB)...")
        urllib.request.urlretrieve(FACE_MODEL_URL, FACE_MODEL)
    return cv2.FaceDetectorYN.create(str(FACE_MODEL), "", (W, H), score_threshold=0.7)


def load_thumbnail(archive, member):
    image = Image.open(io.BytesIO(archive.read(member))).convert("RGB")
    return np.array(image.resize((W, H)))


def measure(img, detector, reader):
    """One thumbnail (RGB array, H x W x 3) -> dict of layout features."""
    # Faces: YuNet returns one row per face: x, y, w, h, landmarks..., score
    _, faces = detector.detect(cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    faces = [] if faces is None else faces
    face_areas = [f[2] * f[3] for f in faces]
    largest = max(face_areas, default=0.0)

    # Text: EasyOCR's detector only (we need where the text is, not what it says).
    # Paint every box onto a mask so overlapping boxes are not counted twice.
    boxes, polygons = reader.detect(img)
    mask = np.zeros((H, W), np.uint8)
    for x0, x1, y0, y1 in boxes[0]:
        mask[max(int(y0), 0):max(int(y1), 0), max(int(x0), 0):max(int(x1), 0)] = 1
    for polygon in polygons[0]:
        cv2.fillPoly(mask, [np.int32(polygon)], 1)

    # Color
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    R, G, B = (img[..., i].astype(float) for i in range(3))
    rg, yb = R - G, 0.5 * (R + G) - B
    colorfulness = np.hypot(rg.std(), yb.std()) + 0.3 * np.hypot(rg.mean(), yb.mean())

    # Clutter: share of pixels on a Canny edge
    edges = cv2.Canny(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), 100, 200)

    return {
        "has_face": int(len(faces) > 0),
        "n_faces": min(len(faces), 3),
        "face_share": min(largest / (W * H), 1.0),
        "text_share": mask.mean(),
        "brightness": hsv[..., 2].mean() / 255,
        "saturation": hsv[..., 1].mean() / 255,
        "colorfulness": colorfulness,
        "edge_density": (edges > 0).mean(),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, default=Path.home() / "Downloads/img_yt.zip")
    parser.add_argument("--limit", type=int, help="only measure the first N test thumbnails")
    args = parser.parse_args()

    manifest = pd.read_csv(MANIFEST)
    test = manifest.loc[manifest["split"] == "test", ["video_id", "archive_member"]]
    if args.limit:
        test = test.head(args.limit)

    gpu = torch.cuda.is_available()
    print(f"Measuring {len(test):,} thumbnails (OCR on {'GPU' if gpu else 'CPU'})")
    detector = face_detector()
    reader = easyocr.Reader(["en"], gpu=gpu, verbose=False)

    rows = []
    with zipfile.ZipFile(args.archive.expanduser()) as archive:
        for i, (video_id, member) in enumerate(test.itertuples(index=False), 1):
            img = load_thumbnail(archive, member)
            rows.append({"video_id": video_id, **measure(img, detector, reader)})
            if i % 250 == 0 or i == len(test):
                print(f"  {i:,}/{len(test):,}", flush=True)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    features = pd.DataFrame(rows)
    features.to_csv(OUTPUT, index=False)
    print(f"\nWrote {OUTPUT}")
    print(features.describe().T[["mean", "min", "max"]].round(3))


if __name__ == "__main__":
    main()