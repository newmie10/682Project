
import argparse
import sys
import csv
import gzip
import hashlib
from collections import Counter
from pathlib import Path
import pandas as pd

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from thumbnail_study.evaluation import thumbnail_gain

OTHER_CATEGORIES = {
    "Comedy",
    "Pets  Animals",
    "Autos  Vehicles",
    "Travel  Events",
    "Science  Technology",
    "Film  Animation",
    "Nonprofits  Activism",
}



# find out how much the thumbnail affects gain per category
# get mean increase for each category
# find confidence intervals for each category
# get gain for each video
# get one dataframe that has predicted views and actual views for 30 days
# 



def category_summary(df):
    """Per seed and category group: video count, mean absolute log error for each model, mean gain."""
    stats = {
        "videos": ("video_id", "count"),
        "title_error": ("title_error", "mean"),
        "thumbnail_error": ("thumbnail_error", "mean"),
        "gain": ("gain", "mean"),
    }
    by_group = df.groupby(["seed", "category_group"], as_index=False).agg(**stats)
    totals = df.groupby("seed", as_index=False).agg(**stats).assign(category_group="All")

    # largest categories first, Other next to last, All last
    by_group["order"] = np.where(by_group["category_group"] == "Other", 1, 0)
    by_group = by_group.sort_values(["seed", "order", "videos"], ascending=[True, True, False])
    summary = pd.concat([by_group.drop(columns="order"), totals])
    summary = summary.sort_values("seed", kind="stable").reset_index(drop=True)

    intervals = [gain_interval(df, r.seed, r.category_group) for r in summary.itertuples()]
    summary["gain_low"], summary["gain_high"] = zip(*intervals)
    return summary[["seed", "category_group", *stats, "gain_low", "gain_high"]]


def gain_interval(df, seed, group):
    """95% uploader-clustered bootstrap interval for the gain, from evaluation.thumbnail_gain."""
    rows = df[df["seed"] == seed]
    if group != "All":
        rows = rows[rows["category_group"] == group]
    predictions = {name: rows[name].to_numpy() for name in ("clip_title_baseline", "clip_image")}
    result = thumbnail_gain(
        rows[["handle"]].to_dict("records"),
        rows["views_30"].to_numpy(),
        predictions,
        "clip_title_baseline",
        "clip_image",
    )
    assert np.isclose(result["mean_log_error_reduction"], rows["gain"].mean())
    return result["fixed_predictions_uploader_bootstrap_95_percent"]


def format_gain(gain):
    gain = round(gain, 3)
    return "0.000" if gain == 0 else f"{gain:+.3f}"


def format_interval(low, high):
    return f"[{format_gain(low)}, {format_gain(high)}]"


def plot_category_tables(summary, path):
    seeds = sorted(summary["seed"].unique())
    columns = ["Category", "Videos", "Title error", "Thumbnail error", "Gain (95% CI)"]
    n_rows = summary.groupby("seed").size().max() + 1
    fig, axes = plt.subplots(1, len(seeds), figsize=(8.5 * len(seeds), 0.3 * n_rows + 0.9))
    axes = np.atleast_1d(axes)

    for ax, seed in zip(axes, seeds):
        rows = summary[summary["seed"] == seed]
        cells = [
            [r.category_group, f"{r.videos:,}", f"{r.title_error:.3f}", f"{r.thumbnail_error:.3f}", f"{format_gain(r.gain)} {format_interval(r.gain_low, r.gain_high)}"]
            for r in rows.itertuples()
        ]
        ax.axis("off")
        ax.set_title(f"Seed {seed}", fontsize=12, fontweight="bold", loc="left")
        table = ax.table(cellText=cells, colLabels=columns, loc="upper center", cellLoc="right", colLoc="right",
                         colWidths=[0.22, 0.10, 0.14, 0.18, 0.36])
        table.auto_set_font_size(False)
        table.set_fontsize(9.5)
        table.scale(1, 1.35)
        for (row, col), cell in table.get_celld().items():
            cell.set_edgecolor("#d0d0d0")
            cell.visible_edges = "horizontal"
            if col == 0:
                cell.set_text_props(ha="left")
                cell._loc = "left"
            if row == 0:
                cell.set_text_props(fontweight="bold")
            elif row == len(cells):
                cell.set_text_props(fontweight="bold")
                cell.set_facecolor("#f2f2f2")
            if row > 0 and col == 4:
                low, high = rows.iloc[row - 1][["gain_low", "gain_high"]]
                if low > 0:
                    cell.get_text().set_color("#1a7f37")
                elif high < 0:
                    cell.get_text().set_color("#c62828")
                else:
                    cell.get_text().set_color("#777777")

    fig.text(
        0.01, 0.01,
        "Error = mean |log1p(views_30) − log1p(prediction)|.  Gain = title error − thumbnail error (positive: thumbnail helps), "
        "shown as the mean followed by its 95% uploader-clustered bootstrap interval; grey intervals include 0.",
        fontsize=8.5, color="#555555",
    )
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():

    manifest_path = Path(__file__).resolve().parents[1] / "artifacts" / "full_corpus" / "manifest.csv"
    df = pd.read_csv(manifest_path)
    df = df[df["split"] == "test"].reset_index(drop=True)

    predictions_path = Path(__file__).resolve().parents[1] / "results" / "full-corpus" / "predictions.csv"
    preds = pd.read_csv(predictions_path)
    preds = preds[preds["day"] == 30]
    df = df.merge(preds, on="video_id", how="inner", validate="one_to_many")
    
    actual = np.log1p(df["views_30"])
    baseline_error = (actual - np.log1p(df["clip_title_baseline"])).abs()
    image_error = (actual - np.log1p(df["clip_image"])).abs()
    df["title_error"] = baseline_error
    df["thumbnail_error"] = image_error
    df["gain"] = baseline_error - image_error

    #sanity check
    for seed, seed_df in df.groupby("seed"):
        print(f"Seed {seed} mean gain: {seed_df['gain'].mean():.4f}")

    # manifest stores "&" as a double space, e.g. "Pets  Animals"
    df["category_group"] = df["category"].where(~df["category"].isin(OTHER_CATEGORIES), "Other")
    df["category_group"] = df["category_group"].str.replace("  ", " & ")

    summary = category_summary(df)
    out_dir = PROJECT_ROOT / "results" / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out_dir / "category_split.csv", index=False)
    plot_category_tables(summary, out_dir / "category_split.png")
    print(f"Wrote {out_dir / 'category_split.png'}")

    
    


    return;

if __name__ == "__main__":
    main()