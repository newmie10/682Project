# CS 682 thumbnail study handoff

The study asks how much the archived thumbnail adds to absolute view forecasting given the title and channel-size information. The full-corpus benchmark establishes the overall forecast gain. The follow-ups test how much of that information recurs across a creator's uploads and how much survives downsampling.

## What ran

- **Data.** SMTPD starts with 282,481 metadata rows. The audit retained 143,111 videos across 15 categories after filtering for duration above three minutes, usable metadata and outcomes, a recognized uploader, and a readable non-portrait JPEG. The title-based stream and compilation filter is approximate. The full split has 132,769 training, 2,500 validation, 5,000 fresh test, and 2,842 reserved rows. The reserved split contains the earlier holdout and exact-image duplicates kept out of the benchmark. The fresh test excludes previously used video IDs. Exact decoded-image duplicates stay in one split. A creator can appear in more than one split. [Audit](results/full-corpus/audit.json)
- **Inputs and models.** The metadata arm uses category and the released subscriber feature. The title arm adds title length, lexical title features, and frozen CLIP ViT-B/32 text embeddings. The image arm adds frozen CLIP image embeddings. Small regression heads predict cumulative views separately at days 1, 7, and 30. Both seeds use the same split and select checkpoints on validation. Earlier observed view counts are absent from the feature set. [Run configuration](results/full-corpus/run.json)
- **Outcomes and metrics.** Decode each released day-`d` popularity score `p` as `round(d * expm1(log(2) * p))`. Train and report mean absolute error on `log1p(views)`, with lower error better. Prediction files contain counts on the original scale. Also report the percentage within a factor of two and equal-creator-weighted ranking accuracy among comparable within-creator pairs. Paired 95% intervals bootstrap creators with forecasts fixed. Two seeds check model stability on one split.
- **Swap control.** For each eligible test video, keep the title, category, and subscriber feature fixed, and replace the image embedding with each alternative from the same creator and category. Average the alternatives' errors for each target before averaging over the 642 targets. There are 1,370 directed target–donor pairs per seed and horizon.

## Results for the poster

All errors in the table are mean absolute `log1p` view errors on the same 5,000 test videos.

| Day 30 | Seed 682 | Seed 683 |
| --- | ---: | ---: |
| Category + subscriber feature | 1.385 | 1.379 |
| Metadata + title | 1.275 | 1.279 |
| Metadata + title + thumbnail | 1.233 | 1.223 |
| Image gain, with paired 95% CI | 0.042 [0.025, 0.059] | 0.056 [0.038, 0.074] |
| Original over same-creator swap gain, with paired 95% CI | −0.0003 [−0.0226, 0.0214] | 0.0200 [−0.0033, 0.0434] |

- **View forecasting.** Thumbnails improved day-30 error by 3.3% and 4.4% relative to metadata plus title. Within-2× accuracy moved from 35.44% to 36.14% and from 35.64% to 36.86%. The error gain was positive in both seeds at days 1 and 7 as well, with both paired intervals above zero at each horizon.
- **Image specificity and ranking.** On the 5,000-video benchmark, the original-over-swap intervals include zero for both seeds at every horizon. At day 30, the within-creator ranking intervals also include zero, and the point estimates move in different directions. The expanded swap results below address image specificity on a larger repeated-upload cohort.
- **Scope.** The data capture views rather than impressions or click-through rate. The thumbnail archive and subscriber snapshots have uncertain timing relative to upload. Associations for specific layouts, arrows, text, or faces remain open. A thumbnail example can illustrate what the swap holds fixed.
- **Prior runs.** The 20K CLIP development comparison and smaller Qwen/Tinker experiments informed the full benchmark. An earlier 2,810-video repeated-upload holdout favored larger creators and showed a positive swap gain with the 20K model.
- **Published comparison.** Xu et al. report error on a different popularity scale, with some settings receiving observed first-day popularity. Our detailed metrics also report error on the SMTPD scale. Any comparison should state the differences in splits and available inputs. [SMTPD paper](https://openaccess.thecvf.com/content/CVPR2025/html/Xu_SMTPD_A_New_Benchmark_for_Temporal_Prediction_of_Social_Media_CVPR_2025_paper.html)

## Day-30 follow-ups

**Expanded thumbnail swaps.** The follow-up retrains on 114,072 videos, validates on 2,500, and tests on 17,985 repeated uploads from 1,778 creators and on the 5,000-video benchmark test cohort. It holds the target video's title and metadata fixed. Same-creator donors come from the same category. Different-creator donors are matched on category, subscriber bracket, and title–image similarity. Each creator contributes equal weight. Both results below use mean absolute `log1p` view error and paired creator bootstrap intervals.

| Reduction in day-30 error | Seed 682 (95% CI) | Seed 683 (95% CI) |
| --- | ---: | ---: |
| Original image over a same-creator swap | 0.003 [−0.001, 0.008] | 0.008 [0.003, 0.012] |
| Same-creator swap over a matched different-creator swap | 0.100 [0.085, 0.116] | 0.098 [0.083, 0.113] |

The result persists with a tighter match on title–image similarity. It is consistent with visual information that recurs across a creator's uploads, including style, format, or narrower topics. The experiment does not isolate which property explains the difference. [Metrics](results/thumbnail-information/metrics.json) · [Forecasts](results/thumbnail-information/predictions.csv) · [Frozen split](results/thumbnail-information/split.json)

**Text masking.** On 3,200 eligible fresh test videos, masking detected text regions raised error in the frozen model by 0.023 and 0.016 more than masking an equal-sized control region. The second seed's lower confidence bound was close to zero. Models retrained on masked thumbnails did not show a consistent difference between text and control masks. [Metrics](results/thumbnail-information/metrics.json)

**CNN resolution.** A frozen ResNet-50 embeds thumbnails at 32×32, 64×64, and 224×224 effective resolution. The two smaller images are downsampled and resized back to the encoder's 224×224 input shape. The regression heads use the original benchmark split with 132,769 training and 5,000 test videos and share its title-and-metadata baseline. At 64×64 the error reduction was 0.023 [0.007, 0.038] and 0.031 [0.015, 0.047]. At 224×224 it was 0.032 [0.016, 0.047] and 0.030 [0.014, 0.046]. The direct 224×224 vs. 64×64 intervals include zero for both seeds. The 32×32 point estimates were positive in both seeds, with one interval including zero. Useful visual information survives substantial downsampling in this setup. [Metrics](results/thumbnail-resolution/metrics.json) · [Forecasts](results/thumbnail-resolution/predictions.csv)

## Work from the saved outputs

Start with [summary.csv](results/full-corpus/summary.csv) for the benchmark plot and [metrics.json](results/full-corpus/metrics.json) for exact values. Use the expanded swap comparison and the resolution series to explain what the models learn from thumbnails. Keep the two test cohorts visible in the figure captions.

The published forecasts contain one row per `seed,day,video_id`, with a column for each arm. Swap forecasts add a `donor` column. Join observations, titles, categories, and creator handles from the original SMTPD release using `video_id`. See [full_manifest.py](thumbnail_study/full_manifest.py) for decoding and preprocessing and [evaluation.py](thumbnail_study/evaluation.py) for the metrics. The compressed split file contains IDs and assignments. The forecast lock provides hashes for the archived run, including hashes for checkpoint files retained with the original run.

Keep the saved benchmark as a fixed reference if exploring subgroups, examples, or new models. Report subgroup or design-feature analyses on these now-scored videos as exploratory. Use fresh outcomes for a confirmatory follow-up.
