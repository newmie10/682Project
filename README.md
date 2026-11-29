# Can a thumbnail improve a YouTube view forecast?

We predict a video's cumulative views after 1, 7 and 30 days. Both models see the title, recorded subscriber count and category. One also sees the archived thumbnail. To test whether the specific picture matters, we swap in another thumbnail from the same creator and category while keeping the title fixed.

**20,000-video experiment.** Adding the thumbnail lowered mean absolute log-view error at all three horizons, on both development cohorts, with both training seeds. At day 30 on the 1,000 random videos, error fell from 1.232 to 1.186 and from 1.242 to 1.189. On repeated uploads, the original picture's advantage over a swap was less consistent across seeds. [Scores and confidence intervals](results.csv)

## Reproduce the experiment

Download `basic_view_pn.csv` and `img_yt.zip` to `~/Downloads` and leave the archive zipped. [SMTPD dataset](https://drive.google.com/drive/folders/1PmUrmfCAyH-jzUP-BSk0KeEpx19nOaBM?usp=sharing) · [Dataset paper](https://openaccess.thecvf.com/content/CVPR2025/html/Xu_SMTPD_A_New_Benchmark_for_Temporal_Prediction_of_Social_Media_CVPR_2025_paper.html)

From a Python 3.14 environment with CUDA-enabled PyTorch, run:

```sh
python -m pip install -r requirements.txt
python -m thumbnail_study.run --device cuda
```

The code and fixed splits are in `thumbnail_study/`. The runner caches CLIP embeddings and writes predictions, swaps and metrics to `artifacts/20k-results/`. The published run reused some CPU-extracted embeddings, so a fresh GPU run can differ slightly.
