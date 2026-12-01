# Original project plan: thumbnail layout vs. YouTube video performance

This is the plan written from the graded proposal. The study as run uses SMTPD instead of scraping; see README.md and HANDOFF.md for the current state.

COMPSCI 682 project — Tyler Callahan, Turag Ikbal, Rohit Joshi, Sam Newman.

## Question

Is a YouTube video's thumbnail layout **associated** with the video doing better than its own channel's baseline? We study association only, not causation.

1. How much does the thumbnail predict within-channel outperformance **beyond** title and metadata?
2. Which layout properties matter: face presence/size/position, text area/position, color, brightness, clutter?
3. Do these associations hold across niches, or does each niche behave differently?

## Definitions

- **Video:** long-form, horizontal, public. Shorts, livestreams, premieres-as-streams, and compilations are excluded.
- **Channel baseline:** median views of the channel's *nearby* uploads (for example the ±10 uploads around the video, excluding the video itself).
- **Target:** `y = log(views / baseline)`. Also bucketed into `under / typical / over` using terciles of `y`.
- **Pairwise task:** given two thumbnails from the same channel, predict which video outperformed the other.

## Data

- **Source:** YouTube Data API v3 for metadata. The `i.ytimg.com` CDN for thumbnails (`maxresdefault.jpg`, with `hqdefault.jpg` as the fallback).
- **Quota:** CDN downloads **do not** use API quota. `playlistItems.list` and `videos.list` each cost 1 unit per 50 items, so the 10k units/day limit covers far more than the "100 thumbnails/day" estimated in the proposal. The real limit is polite CDN rate limiting.
- **Scope:** about 100 mid-size channels across 3 niches, giving 10–20k videos (about 4–6 GB of images).
- **Fields per video:** id, channel, title, upload date, duration, views, likes, comments, and subscriber count at scrape time.
- **Snapshot date:** record it. Views are a snapshot, not a lifetime total.
- **Check public datasets first.** Examples: the Kaggle "YouTube trending" sets and the datasets from the cited papers. They could supplement or replace part of the scrape.

### Known confounders and how we handle them

| Caveat | Mitigation |
|---|---|
| Algorithm drift over time | Use a rolling local baseline. Include upload year as a covariate. Use a time-based split. |
| Thumbnail A/B tests and later swaps | The CDN serves only the *current* thumbnail. Exclude videos younger than about 30 days. Report this as a limitation. Optionally re-scrape a subset to measure how often thumbnails change. |
| Video age (views keep accumulating) | Use the age-matched baseline from neighboring uploads. Add log(age) as a covariate. |
| Channel size and audience | Use within-channel normalization. Pairwise comparisons only within the same channel. |
| Outliers (viral hits) | Use a log ratio, a median baseline, and Spearman rank metrics. |

## Models

| # | Model | Inputs |
|---|---|---|
| B1 | Metadata-only (GBM or linear) | duration, upload time/day, age, title length, caps, punctuation, and similar |
| B2 | Title-only | sentence embedding of the title, plus a linear or MLP head |
| F | Handcrafted layout features | face count/size/position (face detector), text area/position (OCR), brightness, saturation, colorfulness, edge density as a clutter measure; fed to a GBM or linear model |
| C1 | CNN/CLIP linear probe | frozen ResNet-50 / CLIP image embedding with a small head |
| C2 | Fine-tuned CNN | full or partial fine-tune of the C1 backbone |
| P | Pairwise (Siamese) | two thumbnails from the same channel, predict which won |
| A | Ablations | title only, thumbnail only, both, plus metadata |

Following the grader's feedback, at least one baseline (B1/B2) is a reimplementation or close approximation of a prior-work metadata model (Jang et al. [3]). We will report the published numbers next to our own.

## Evaluation

- **Splits:** split by **channel**, so test channels are never seen in training. Also run a time-based split as a robustness check.
- **Metrics:** within-channel Spearman ρ, pairwise accuracy (50% = chance), R² and MAE on `y`, and macro-F1 for the 3 classes.
- **Significance:** bootstrap confidence intervals over channels, and a shuffled-label control. The shuffle test checks whether the model can predict a channel's own ranking.
- **Qualitative:** Grad-CAM heatmaps, clusters of similar thumbnails per niche, and counterfactual edits (remove the face or text, then re-score).

## Compute

Three laptops with RTX 5070 GPUs and extra 1 TB drives. The CSCF 1080Ti cluster is possible if allowed for this course; confirm with the instructor.

## Repo layout (planned)

```
data/        raw/ (thumbnails, json)  processed/ (parquet)   — gitignored
scrape/      API + CDN collectors, channel list
features/    handcrafted feature extraction (faces, OCR, color)
models/      baselines, CNN/CLIP, pairwise
eval/        metrics, splits, bootstrap, Grad-CAM
notebooks/   EDA and figures
report/      LaTeX final report
```

## References

1. Koh & Cui — thumbnail features of marketing videos. https://www.sciencedirect.com/science/article/pii/S0167923622000914
2. Cui et al. — thumbnail and title sentiment vs. views. https://www.sciencedirect.com/science/article/pii/S0148296324003539
3. Jang et al. — view prediction from thumbnails and channel data. https://ieeexplore.ieee.org/document/10173777

The grader asked for a broader literature review with standard citation formatting. See TODO.md.
