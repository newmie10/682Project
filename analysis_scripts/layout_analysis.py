"""Relate thumbnail layout features to day-30 views (RQ2). Exploratory.

Run from the repo root after analysis/layout_features.py:

    python analysis/layout_analysis.py

Two regressions, each with category as a control and creator-clustered intervals:
  1. residual: log(1 + actual views) - log(1 + title-model forecast).
     Positive = the video did better than its title and channel predicted.
  2. gain: how much adding the thumbnail lowered that video's forecast error.
Both are averaged over the two seeds per video.

Writes to results/analysis/:
  layout_coefficients.csv, layout_coefficients.png, layout_examples.png
"""

import zipfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "artifacts/full_corpus/manifest.csv"
PREDICTIONS = ROOT / "results/full-corpus/predictions.csv"
FEATURES = ROOT / "results/analysis/layout_features.csv"
OUT = ROOT / "results/analysis"
ARCHIVE = Path.home() / "Downloads/img_yt.zip"

# has_face stays 0/1; the rest are standardized so each coefficient is "per 1 SD"
BINARY = ["has_face"]
CONTINUOUS = ["face_share", "text_share", "brightness", "saturation", "colorfulness", "edge_density"]
LABELS = {
    "has_face": "Has a face (yes vs no)",
    "face_share": "Largest face size",
    "text_share": "Area covered by text",
    "brightness": "Brightness",
    "saturation": "Saturation",
    "colorfulness": "Colorfulness",
    "edge_density": "Clutter (edge density)",
}


def per_video_outcomes():
    test = pd.read_csv(MANIFEST)
    test = test[test["split"] == "test"]
    preds = pd.read_csv(PREDICTIONS)
    preds = preds[preds["day"] == 30]
    df = test.merge(preds, on="video_id", validate="one_to_many")

    actual = np.log1p(df["views_30"])
    title_error = (actual - np.log1p(df["clip_title_baseline"])).abs()
    image_error = (actual - np.log1p(df["clip_image"])).abs()
    df["residual"] = actual - np.log1p(df["clip_title_baseline"])
    df["gain"] = title_error - image_error

    # same check as the category script: must match the published day-30 gains
    published = {682: 0.04177732, 683: 0.05622764}
    for seed, part in df.groupby("seed"):
        assert np.isclose(part["gain"].mean(), published[seed], atol=1e-6), f"seed {seed} gain mismatch"

    return df.groupby("video_id", as_index=False).agg(
        residual=("residual", "mean"),
        gain=("gain", "mean"),
        handle=("handle", "first"),
        category=("category", "first"),
        archive_member=("archive_member", "first"),
        views=("views_30", "first"),
        forecast=("clip_title_baseline", "mean"),
    )


def fit(df, outcome):
    formula = f"{outcome} ~ {' + '.join(BINARY + CONTINUOUS)} + C(category)"
    groups = pd.factorize(df["handle"])[0]
    model = smf.ols(formula, data=df).fit(cov_type="cluster", cov_kwds={"groups": groups})
    ci = model.conf_int()
    names = BINARY + CONTINUOUS
    return pd.DataFrame({
        "outcome": outcome,
        "feature": names,
        "coef": model.params[names].values,
        "low": ci.loc[names, 0].values,
        "high": ci.loc[names, 1].values,
        "p_value": model.pvalues[names].values,
    })


def plot_coefficients(coefs, n_videos, path):
    titles = {
        "residual": "Views relative to the title-model forecast",
        "gain": "Forecast gain from adding the thumbnail",
    }
    names = BINARY + CONTINUOUS
    y = np.arange(len(names))[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    for ax, (outcome, title) in zip(axes, titles.items()):
        part = coefs[coefs["outcome"] == outcome].set_index("feature").loc[names]
        clear = (part["low"] > 0) | (part["high"] < 0)
        colors = np.where(clear, "#1f6feb", "#9a9a9a")
        ax.axvline(0, color="#555555", linewidth=1)
        for yi, (_, r), c in zip(y, part.iterrows(), colors):
            ax.errorbar(r["coef"], yi, xerr=[[r["coef"] - r["low"]], [r["high"] - r["coef"]]],
                        fmt="o", color=c, capsize=3)
        ax.set_title(title, fontsize=11, loc="left")
        ax.set_xlabel("Coefficient, log units (has_face: yes vs no; others: per 1 SD)")
        ax.grid(axis="x", color="#e5e5e5")
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([LABELS[n] for n in names])
    fig.text(0.01, 0.01, "OLS with category controls, 95% intervals clustered by creator, "
             f"{n_videos:,} test videos, averaged over 2 seeds. Blue = interval excludes 0. Exploratory, association only.",
             fontsize=8.5, color="#555555")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_examples(df, path):
    ranked = df.sort_values("residual")
    picks = [("Best outperformers", ranked.tail(3).iloc[::-1]), ("Worst underperformers", ranked.head(3))]
    fig, axes = plt.subplots(2, 3, figsize=(12, 5.4))
    with zipfile.ZipFile(ARCHIVE) as archive:
        for row_axes, (label, rows) in zip(axes, picks):
            for ax, r in zip(row_axes, rows.itertuples()):
                ax.imshow(Image.open(archive.open(r.archive_member)).convert("RGB"))
                ax.set_title(f"{r.category.replace('  ', ' & ')}\n"
                             f"{r.views:,} views, forecast {r.forecast:,.0f}", fontsize=9)
                ax.axis("off")
            row_axes[0].text(-0.08, 0.5, label, transform=row_axes[0].transAxes, rotation=90,
                             va="center", ha="right", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    df = per_video_outcomes().merge(pd.read_csv(FEATURES), on="video_id")
    print(f"{len(df):,} videos with features, {df['handle'].nunique():,} creators\n")
    for name in CONTINUOUS:
        df[name] = (df[name] - df[name].mean()) / df[name].std()

    coefs = pd.concat([fit(df, "residual"), fit(df, "gain")], ignore_index=True)
    OUT.mkdir(parents=True, exist_ok=True)
    coefs.to_csv(OUT / "layout_coefficients.csv", index=False)
    print(coefs.round(4).to_string(index=False))
    print("\nResidual coefficients are in log units: 0.05 means about 5% more views than forecast.")

    plot_coefficients(coefs, len(df), OUT / "layout_coefficients.png")
    plot_examples(df, OUT / "layout_examples.png")
    print(f"Wrote {OUT / 'layout_coefficients.png'} and {OUT / 'layout_examples.png'}")


if __name__ == "__main__":
    main()