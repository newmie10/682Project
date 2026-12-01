# Within-channel follow-ups: notes for the poster

COMPSCI 682 (Neural Networks), Fall 2026: Tyler Callahan, Turag Ikbal, Rohit Joshi, Sam Newman.

This file covers the work added after the full-corpus benchmark ([HANDOFF.md](HANDOFF.md)). It answers the three research questions from the proposal ([PLAN.md](PLAN.md)) and the TA's feedback. All numbers come from files in `results/`, which are linked in each section. Nothing in the benchmark, HANDOFF, or teammates' folders was changed.

## The story in one paragraph

The benchmark showed that adding a frozen CLIP thumbnail embedding lowers day-30 view-forecast error by 3–4%. The expanded swap test showed that most of that gain comes from the *creator*: a different thumbnail from the same creator works almost as well as the real one, and a matched thumbnail from another creator works much worse. The proposal, however, asked a within-channel question: **does a video's thumbnail predict whether it beats its own channel's usual views?** Asked that way, the answer is **no**:

- Generic image embeddings (CLIP or ResNet-50, MLP or ridge) add nothing within a channel.
- One interpretable layout property, **the number of people shown**, is weakly associated with outperformance.
- Most layout patterns that look predictive across channels disappear within channels.
- Video **duration** carries more within-channel signal than any thumbnail feature.

**Practical takeaway for creators:** in this data, thumbnail models mostly learn *which channel* a video belongs to, not which of a channel's videos will do better. "Thumbnails with faces get more views" is largely a between-channel pattern.

## Claims the poster can make

| Claim | Strength | Evidence |
|---|---|---|
| About 90% of the variance in log views is between creators. | Solid | `within-channel/ranking.json` |
| A creator's own median views (leave-one-out) predicts better than any model. MAE is 0.735 vs. about 1.45–1.50 for the benchmark models. | Solid | `within-channel/ranking.json` |
| Thumbnail embeddings do not help rank a creator's own videos. This holds in 4 setups, 2 seeds, and both script groups. | Solid null | `within-channel/relative*.json`, `supplementary.json` |
| The "same creator beats other creator" swap gap (0.10) goes away on the channel-relative target (about 0.000). | Solid | `within-channel/relative.json` |
| Within a channel, longer videos get more views (mean within-creator Spearman +0.15). | Solid | `supplementary.json` |
| Thumbnails with more detected faces go with more views within a channel: +4.9% per extra face, Holm-adjusted p = 0.02. | Suggestive, exploratory | `layout/associations.json` |
| Across-channel layout associations (edge density, text, face size) mostly vanish within channels. | Solid | `layout/associations.json` |
| No niche shows a different thumbnail effect. | Null (power is limited per niche) | `relative*.json`, `layout/associations.json` |
| Only about 1–1.5% of surviving thumbnails changed after SMTPD archived them. | Solid, as a lower bound | `thumbnail-changes/summary.json` |
| About 1 in 5 thumbnails is a YouTube auto-picked frame, not a custom upload. | Solid | `thumbnail-changes/summary.json` |

**Do not claim:**
- causation
- that thumbnails "don't matter" to viewers (we measure views, not click-through rate or impressions)
- that faces cause views

## Setup

**Data.** SMTPD (Xu et al., CVPR 2025): about 282K YouTube videos with daily views for days 1–30. The project's audited manifest keeps 143,111 videos (see HANDOFF.md). Titles are multilingual: 38% Latin script, 22% CJK, 14% Japanese kana, 12% Hangul, 10% Cyrillic, 5% Devanagari. About 21% of titles are ASCII-only (`supplementary.json` → `title_scripts`).

**Cohorts.**
- **Evaluation:** the *repeated cohort* is 17,985 videos from 1,778 creators, the same frozen split as the expanded swap test (`results/thumbnail-information/split.json`).
- **Training for the relative models:**
  - an extra pool of 15,437 videos from 1,377 other creators, each with at least 5 videos
  - plus 1,777 validation videos from 153 creators (`results/within-channel/pools.json`)

**Target (the proposal's "channel baseline").** The target is `log1p(views_30)` minus the median `log1p(views_30)` of the same creator's *other* videos (leave-one-out). Positive means the video beat its channel's typical views. Tertiles give under / typical / over classes.
- SMTPD has no upload dates, so the proposal's "±10 nearby uploads" baseline is not possible. We use all of the creator's other videos instead.
- The baseline is **never** a model input. A leave-one-out median moves opposite to the video's own outcome, so feeding it in would leak the answer.

**Models (all heads on frozen features).**

| Arm | Inputs |
|---|---|
| metadata | log duration, subscriber feature, category |
| title | + CLIP title text embedding and lexical title features |
| thumbnail | + thumbnail embedding (CLIP ViT-B/32, or ResNet-50 ImageNet) |
| title_relative / thumbnail_relative | the title or thumbnail embedding minus the creator's leave-one-out mean embedding ("how is this video different from the channel's usual?") |

- **Training:** 5-fold cross-fitting by creator, so no creator's own videos are in its training fold. Each fold trains on about 30K videos.
- **Heads:** a small MLP (L1 loss, 2 seeds: 682, 683) or RidgeCV (1 seed).

**Metrics.**
- **Within-creator pairwise accuracy:** across all pairs of one creator's videos, how often the model orders them correctly. 50% is chance, ties count as half, and every creator gets equal weight.
- Within-creator Spearman.
- MAE on the relative target.
- **Intervals:** 95% intervals from 10,000-draw creator bootstraps.
- **Niche differences:** a permutation test across creators.

## RQ1. Does the thumbnail predict within-channel outperformance beyond title and metadata?

**Step 1: rescore the benchmark models within creators.** These are the existing expanded-swap forecasts on the repeated cohort (`results/within-channel/ranking.json`).

| | Seed 682 | Seed 683 |
|---|---:|---:|
| Pairwise accuracy, metadata + title | 51.5% | 52.1% |
| Pairwise accuracy, + thumbnail | 51.8% | 52.2% |
| Thumbnail − title (95% CI) | +0.4 pts [−0.5, +1.2] | +0.0 pts [−0.9, +0.9] |
| Creator median alone, MAE | 0.735 | 0.735 |
| Benchmark model MAE (title / + thumbnail) | 1.502 / 1.450 | 1.505 / 1.456 |

The fresh 5,000-video test cohort has only 257 creators with two or more videos, so its within-creator numbers are too noisy to use (−4.1 and +2.0 pts).

**Step 2: train directly on the channel-relative target** (CLIP + MLP, `results/within-channel/relative.json`).

| Pairwise accuracy | Seed 682 | Seed 683 |
|---|---:|---:|
| metadata | **55.2%** | **55.3%** |
| title | 53.1% | 53.3% |
| thumbnail | 52.7% | 52.0% |
| title_relative | 54.5% | 54.9% |
| thumbnail_relative | 54.4% | 54.6% |
| Thumbnail − title | −0.5 [−1.3, +0.4] | −1.3 [−2.2, −0.5] |
| thumbnail_relative − title_relative | −0.1 [−0.8, +0.6] | −0.3 [−1.0, +0.3] |

- Relative-target MAE is 0.728–0.740 for every arm, against 0.735 for "predict the channel median."
- Three-class accuracy is 34–39% (chance is 33%).

**Robustness: 4 feature and head setups.** Thumbnail minus title, pairwise points (`relative.json`, `relative_resnet_mlp.json`, `relative_clip_ridge.json`, `relative_resnet_ridge.json`):

| Setup | thumbnail − title | thumbnail_relative − title_relative |
|---|---:|---:|
| CLIP ViT-B/32 + MLP (2 seeds) | −0.5, −1.3 | −0.1, −0.3 |
| ResNet-50 + MLP (2 seeds) | −1.1, −0.5 | −0.2, −0.2 |
| CLIP + ridge | −0.4 | −0.3 |
| ResNet-50 + ridge | −0.0 | −0.4 |

- **ResNet-50 + ridge** gives the only positive error change: +0.0015 log error. It still does not improve ranking.
- **Why adding title or image features *lowers* accuracy below metadata.** RidgeCV picks a much heavier penalty when the 500+ embedding dimensions are added (alpha 3,162–10,000 vs. 316–1,000 for metadata alone; `ridge_alphas` in the ridge JSONs). That penalty also shrinks the useful duration coefficient. So report this as "titles and thumbnails **add nothing**", not "they hurt".

**Swap test on the relative target** (`relative.json` → `swaps`, mean log-error reduction):

| | Seed 682 | Seed 683 |
|---|---:|---:|
| thumbnail: same-creator swap over other-creator swap | +0.000 [−0.001, +0.001] | −0.000 [−0.001, +0.001] |
| thumbnail: original over same-creator swap | +0.001 [−0.000, +0.002] | +0.001 [−0.000, +0.002] |
| thumbnail_relative: original over same-creator swap | +0.004 [+0.002, +0.006] | +0.004 [+0.002, +0.006] |

- On the absolute-views target, the other-creator penalty was 0.100 (HANDOFF.md). Once the channel baseline is removed, it is zero. This is the clearest evidence that the benchmark's thumbnail gain is creator identity.
- The video's own thumbnail does beat a same-creator swap by a tiny but reliable 0.004. That gain is too small to change any ranking.

**Language check** (`supplementary.json` → `by_title_script`). Creators split by whether their titles are mostly Latin script (735 creators) or another script (1,040 creators). Thumbnail minus title is −0.3 to −1.5 pts in all four seed × group cells. The null is not caused by non-English data.

**Duration** (`supplementary.json` → `duration_within_creator`).
- **Overall:** within a creator, longer videos get more views. Mean Spearman is +0.154 [0.132, 0.175], and the correlation is positive for 63% of 1,767 creators.
- **By category:**
  - strongest in News & Politics (+0.27)
  - about +0.20 in Sports, Science & Technology, and Film & Animation
  - +0.13 to +0.15 in People & Blogs, Education, and Howto & Style
  - weakest in Music (+0.05) and Nonprofits & Activism (+0.04)

## RQ2. Which layout properties matter?

**Features** (`thumbnail_study/layout_features.py`, per-video values in `results/layout/features.csv`).
- **Detectors:** OpenCV Zoo YuNet faces (score ≥ 0.7) and PP-OCRv3 DB text regions.
- **Preprocessing:** letterbox bars are cropped first.
- **Measured per thumbnail:**
  - faces: count, presence, largest-face area, center position
  - text: presence, area, box count, centroid
  - color: brightness, saturation, colorfulness (Hasler–Süsstrunk), contrast
  - clutter: Canny edge density and the number of distinct quantized colors

64% of repeated-cohort thumbnails have a detected face, and 86% have detected text.

**Model** (`thumbnail_study/layout_analysis.py`). The regression is `log1p(views_30)` on all 12 layout features plus log duration, with **creator fixed effects**, so every comparison is between videos of the same creator.
- Intervals come from a 2,000-draw creator bootstrap.
- p-values are Holm-adjusted across the 12 features.
- Data: 17,985 videos from 1,778 creators.

| Within-creator (joint model) | % views | 95% CI | p | Holm p |
|---|---:|---:|---:|---:|
| **Per extra detected face** | **+4.9%** | [+1.8, +8.0] | 0.002 | **0.02** |
| Per +10 pts of image covered by text | +3.4% | [0.0, +7.2] | 0.06 | 0.51 |
| Per +0.1 brightness (0–1 scale) | −2.8% | [−5.2, −0.3] | 0.03 | 0.32 |
| Per +5 distinct colors | +1.3% | [0.0, +2.6] | 0.05 | 0.49 |
| Face present (yes/no), face size, text present, saturation, colorfulness, contrast, edge density | — | all include 0 | ≥ 0.098 | ≥ 0.78 |
| Log duration (per SD, for scale) | +43% | [+32, +56] | <0.001 | — |

**Face count in groups** vs. no detected face (`supplementary.json` → `face_count_groups`, controlling for the other layout features and duration):

| Faces | Videos | % views | 95% CI | p |
|---|---:|---:|---:|---:|
| 1 | 5,992 | −2.7% | [−9.0, +4.1] | 0.42 |
| 2 | 2,799 | +7.5% | [−0.1, +16.4] | 0.07 |
| 3–4 | 1,766 | **+16.1%** | [+4.0, +29.6] | 0.008 |
| 5+ | 849 | +10.1% | [−2.9, +24.1] | 0.12 |

Without the 5+ "crowd" thumbnails, the slope is +5.5% per face [+2.2, +9.2] (p = 0.001).

**How to read this.** A single face does nothing; several people do. This probably reflects content (collaborations, group videos, guests) as much as design. Present it as a hypothesis for a controlled test, not a design rule.

**Between channels vs. within channels.** The same features fit on creator *averages* (with a subscriber control; per-SD log-view coefficients, `associations.json` → `between_creator`) give:

| Feature | Between creators | Within creators |
|---|---:|---:|
| Edge density (clutter) | **+0.53** [+0.41, +0.66] | +0.02 (n.s.) |
| Largest face area | **+0.24** [+0.13, +0.34] | +0.00 (n.s.) |
| Text area | **−0.31** [−0.45, −0.16] | +0.07 (sign flips; n.s. after Holm) |
| Text box count | **−0.30** [−0.46, −0.14] | +0.01 (n.s.) |
| Text present | **+0.20** [+0.05, +0.34] | −0.02 (n.s.) |

Large channels have recognizable visual styles. Those styles predict channel size, not which of the channel's videos will win.

**Positions.**
- Face position (x, y, off-center), among the 11,406 videos with a face: no significant association. Face y is closest, with p = 0.07.
- Text position, among the 15,448 videos with text: no significant association. Text x is closest, with p = 0.09.

## RQ3. Do the associations hold across niches?

- **Thumbnail embeddings:** the gain of thumbnail over title does not differ by category in any setup. Permutation p-values range from 0.07 to 0.98, and the few category-level flags do not repeat across seeds (`by_category` in each `relative*.json`).
- **Layout features:** no feature's within-creator association differs by category. All permutation p ≥ 0.10 (`associations.json` → `by_category`). Categories with fewer than 100 creators are pooled into "Other".
- **Niches do differ in other ways:**
  - **Duration effect:** about 5× larger in News & Politics than in Music (see RQ1).
  - **Auto-picked thumbnails:**
    - 33% in Music
    - 29% in People & Blogs (category breakdown in `thumbnail-changes/summary.json`)
    - 16% in Education
    - 7% in Howto & Style
    - 4% in News & Politics

## TA feedback

**1. Thumbnail A/B tests and later changes** (`thumbnail_study/thumbnail_changes.py`, `results/thumbnail-changes/`).
- **Method:**
  - Sampled up to 2 videos per creator from the repeated cohort: 3,556 videos.
  - Downloaded each video's current `hqdefault.jpg` and its three YouTube auto-frame candidates (`hq1`–`hq3`).
  - Compared them to the archived SMTPD thumbnail with a 64-bit perceptual hash. "Changed" means more than 10 of 64 bits differ.

| | Result |
|---|---|
| No longer available (deleted or private) | 961 (27%) |
| Unchanged | 2,570 |
| **Changed since the archive** | **25 (0.96% of available)** |
| Distance histogram | 2,557 at exactly 0, 13 at 2–10, 25 at 12–36 |

- **Visual check** (`contact_changed.png`, `contact_near_threshold.png`):
  - The 25 "changed" pairs are real redesigns. Examples: "PRICES IN FREEFALL!" → "$11,000"; "4K TRAILER" → "FROZEN 3"; an auto frame replaced by a custom design.
  - A few distance-6 cases are real small edits (added arrows or flags, changed text).
  - The true change rate is therefore about **1.0–1.5%** (at most 38 of 2,595).
- **Effect on the result:** within-creator pairwise accuracy on unchanged videos only (1,236 creators, seed 682) is title 53.6% and thumbnail 52.9%. The null holds.
- **Changed vs. unchanged videos:** the changed videos did not do differently relative to their channel. The difference is +0.17 [−0.22, +0.62], from n = 25.
- **Limits:** this cannot see changes made *before* SMTPD saved the image, or A/B tests that ended on the original thumbnail.

**Auto-picked frames vs. custom thumbnails.** Small creators often cannot upload custom thumbnails, and YouTube picks a frame for anyone who doesn't.
- **How common:** 18.5% of thumbnails that could be labeled are auto-picked frames.
- **Static videos** (slides or one still image, where every frame looks alike) cannot be labeled. They make up 14% of videos, and 28% in Music.
- **Effect:** within a channel, auto frames do not do significantly worse than custom thumbnails: −0.05 log views [−0.14, +0.04], from 414 auto vs. 1,823 custom.

**2. Comparison with prior work.** SMTPD reports day-30 MAE and SRC on its popularity scale `p = log2(1 + views/day)`. We put the benchmark forecasts on the same scale (`supplementary.json` → `smtpd_scale_benchmark`; fresh 5,000-video test set).

| Day 30, no early-popularity input | MAE ↓ | SRC ↑ |
|---|---:|---:|
| Ding et al. (as reported in SMTPD) | 1.592 | 0.843 |
| Lai et al. (as reported in SMTPD) | 1.495 | 0.864 |
| Xu et al. (as reported in SMTPD) | 1.743 | 0.820 |
| SMTPD without early popularity (Table 4 / Table 5) | 1.563 / 1.530 | 0.848 / 0.850 |
| **Ours: category + subscribers** | 1.674–1.683 | 0.803–0.805 |
| **Ours: + title** | 1.535–1.543 | 0.835–0.837 |
| **Ours: + title + thumbnail** | **1.468–1.482** | **0.848–0.850** |
| *SMTPD with day-1 early popularity (not comparable)* | *0.732* | *0.959* |

- Ours is a range over two seeds.
- SRC uses SMTPD's formula, which is a Pearson correlation on `p`. Spearman is also in the JSON and is within 0.005.
- **Caveats:**
  - The splits differ: SMTPD appears to use 5-fold CV over all 282K videos; we use one fixed fresh test set.
  - SMTPD's paper has no image-only ablation, so the thumbnail's share of their gain is unknown.
- **What the table shows:** our frozen-feature pipeline is competitive with published models that also lack early popularity. With early popularity, SMTPD's error halves, which shows how much "who is this channel / how did it start" dominates.
- **Citation:** Xu, Z. et al. *SMTPD: A New Benchmark for Temporal Prediction of Social Media Popularity.* CVPR 2025. Check the authors and table numbers against the paper before printing.

**3. Public dataset.** We use SMTPD, as the TA allowed, instead of scraping. Our own CDN check (above) is the only new collection.

## How this relates to teammates' analyses

These ask nearby questions with different designs. They do not conflict, and nothing of theirs was modified.

- **Tyler's layout analysis** (`analysis_scripts/layout_*.py`, `results/analysis/layout_coefficients.csv`):
  - Uses the 5,000 fresh test videos.
  - The outcome is *actual minus the title model's forecast*.
  - Finds `has_face` +0.145 and edge density +0.168/SD (p < 1e-8).
  - That cohort has about one video per creator (4,607 creators), so between- and within-channel differences are mixed together.
  - Our creator fixed-effects version shows the edge-density link is **between channels** (+0.53 between, +0.02 within). A single face shows no within-channel association.
  - Both can go on the poster as "across channels" vs. "within a channel". The contrast is the point.
  - Note the shared file names: our scripts are `thumbnail_study/layout_features.py` and `thumbnail_study/layout_analysis.py`, which are separate from `analysis_scripts/`.
- **Tyler's category split** (`results/analysis/category_split.csv`):
  - Shows the benchmark thumbnail gain is positive in most categories on the absolute target.
  - Our RQ3 shows no category differences on the channel-relative target. This is consistent with the gain being channel-level.
- **Sam's creator holdout** (`thumbnail_study/creator_holdout.py`):
  - Tests the same "the image is a creator ID" explanation from another angle: does the thumbnail help for **unseen** creators, and does it add anything once creator history is an input?
  - No results file is in the repo yet. When it runs, it complements the relative-target and swap results here.
  - Its docstring makes the same point we did: leave-one-out history features push ranking below chance. That is why our models never take the baseline as an input.

## Limitations

- **Association only.** No thumbnail was randomized, and the face-count result could be content, not design.
- **Views, not click-through rate.** SMTPD has no impressions or CTR, so a thumbnail that raises CTR but lowers impressions would be invisible.
- **Missing time data.**
  - There are no upload dates, so there is no time-local baseline, no algorithm-drift control, and no time-based split.
  - Subscriber counts have unclear timing.
- **Thumbnail timing.** The archived image may not be what viewers saw in days 1–30. The CDN check bounds later changes (about 1–1.5%) but not earlier ones.
- **Detector errors.** YuNet misses small, profile, or stylized faces. Text detection marks regions only; it does not read the text.
- **Frozen features only.** We did not fine-tune a backbone or train a pairwise Siamese model (proposal models C2 and P), so a fine-tuned model could still find within-channel signal.
- **Multilingual data.** The data is about 40% Latin-script titles. The null holds in both script groups.
- **Two seeds, one split.** Ridge runs use one seed.

## Still open (deferred, not blocking the poster)

- **Literature review:** 10+ sources in BibTeX (TA request). See TODO.md section 1.
- **Optional pairwise fine-tune:** a fine-tuned or pairwise model, for example a Qwen-VL pairwise judge on Tinker, to address the "frozen features only" limitation.
- **Not done (proposal extras):** Grad-CAM, thumbnail clustering, counterfactual face/text edits.

## Files added

| Path | What it is |
|---|---|
| `thumbnail_study/within_creator.py` | Step 1: within-creator ranking of the existing forecasts |
| `thumbnail_study/relative_run.py` | Step 2: relative-target models, cross-fitting, swaps, niches (`--image clip\|resnet`, `--head mlp\|ridge`) |
| `thumbnail_study/resnet_features.py` | Frozen ResNet-50 features for the full manifest |
| `thumbnail_study/layout_features.py` | Face, text, color, and clutter features (needs the two OpenCV Zoo models) |
| `thumbnail_study/layout_analysis.py` | Creator fixed-effects layout regression |
| `thumbnail_study/thumbnail_changes.py` | CDN re-download and perceptual-hash change check |
| `thumbnail_study/supplementary_checks.py` | Duration, title-script, face-group, and SMTPD-scale checks (no training) |
| `results/within-channel/ranking.json` | Step 1 results |
| `results/within-channel/relative.json` | CLIP + MLP (main) |
| `results/within-channel/relative_resnet_mlp.json`, `relative_clip_ridge.json`, `relative_resnet_ridge.json` | Robustness runs |
| `results/within-channel/predictions_*.csv.gz` | Per-video relative forecasts for each setup: `seed, video_id, fold, actual_relative, channel_baseline`, one column per arm |
| `results/within-channel/pools.json` | Training-pool, validation, and fold assignments |
| `results/within-channel/supplementary.json` | Output of `supplementary_checks.py` |
| `results/layout/associations.json`, `coefficients.csv` | RQ2 results |
| `results/layout/features.csv` | Per-video layout features for the repeated cohort |
| `results/thumbnail-changes/summary.json` | Change-check summary |
| `results/thumbnail-changes/videos.csv` | Per-video status, hash distances, auto/static flags |
| `results/thumbnail-changes/contact_changed.png`, `contact_near_threshold.png` | Archived vs. current thumbnails, for picking poster examples |

Two small edits to existing files: `full_manifest.py` and the README now also look for `basic_view_pn.csv` and `img_yt.zip` in the project folder, not only `~/Downloads`.

## Reproduce

Run after the README's manifest and CLIP embedding steps. Everything below ran on one laptop RTX 5070 with no COOK. Install `opencv-python-headless==4.13.0.92` for the layout features. They also need `face_detection_yunet_2023mar.onnx` and `text_detection_en_ppocrv3_2023may.onnx` from OpenCV Zoo in `artifacts/thumbnail_detectors/`. The text model's SHA-256 is in the README.

```sh
python -m thumbnail_study.within_creator                         # Step 1
python -m thumbnail_study.relative_run --device cuda             # Step 2, CLIP + MLP
python -m thumbnail_study.resnet_features --device cuda          # ResNet-50 features
python -m thumbnail_study.relative_run --device cuda --image resnet
python -m thumbnail_study.relative_run --head ridge
python -m thumbnail_study.relative_run --head ridge --image resnet
python -m thumbnail_study.layout_features                        # RQ2 features
python -m thumbnail_study.layout_analysis                        # RQ2 regression
python -m thumbnail_study.thumbnail_changes                      # downloads ~14K images from i.ytimg.com
python -m thumbnail_study.supplementary_checks
```

The scripts write intermediate files to `artifacts/` (gitignored). The copies in `results/` above are the ones to use for the poster. The CDN check reflects YouTube on 2026-11-30, so a rerun will differ slightly.
