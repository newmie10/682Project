# Can a thumbnail improve a YouTube view forecast?

Our CS 682 study predicts cumulative YouTube views after 1, 7, and 30 days. We compare category and recorded subscriber features alone, with the title, and with both title and thumbnail. The final benchmark trained on 132,769 videos and scored 5,000 fresh videos.

At day 30, adding thumbnails lowered mean absolute `log1p` view error by **3.3% and 4.4%** across two seeds. The same-creator thumbnail swap and within-creator ranking tests were inconclusive on the fresh cohort.

- [Project handoff](HANDOFF.md) explains the models, results, and what the poster can claim.
- [Full benchmark summary](results/full-corpus/summary.csv) has six rows for plotting. [Detailed metrics](results/full-corpus/metrics.json) include uncertainty, ranking, and swap coverage.
- [Video forecasts](results/full-corpus/predictions.csv) and [swap forecasts](results/full-corpus/swaps.csv) provide the outputs for follow-up analysis. The [20K development scores](results.csv) document a separate pilot.

## Reproduce the benchmark

Get `basic_view_pn.csv` and `img_yt.zip` from SMTPD. Keep the archive zipped and put both files in `~/Downloads`. The run requires Python 3.14 with the listed dependencies. Use a CUDA machine for the full run. [SMTPD release](https://github.com/zhuwei321/SMTPD) · [Dataset files](https://drive.google.com/drive/folders/1PmUrmfCAyH-jzUP-BSk0KeEpx19nOaBM?usp=sharing)

```sh
python -m pip install -r requirements.txt
python -m thumbnail_study.full_manifest --frozen-results results/full-corpus
python -m thumbnail_study.full_embeddings --device cuda
python -m thumbnail_study.full_run --device cuda
```

The manifest step reconstructs the exact benchmark split from the original release and checks its SHA-256. Training and evaluation write to `artifacts/full_corpus/benchmark/`. The published run reused some previously computed embeddings and ran on UMass COOK. Fresh extraction and different hardware or library versions may yield slightly different forecasts. To use COOK, first run the manifest step and cache CLIP locally with `python -m thumbnail_study.full_embeddings --device cpu --max-chunks 1`. From the campus network or VPN, run `bash thumbnail_study/full_cook.sh YOUR_NETID`. The launcher uploads the files, submits the GPU job, and downloads the results.

For a smaller run, use `python -m thumbnail_study.run`. It reproduces the 20K development comparison and writes to `artifacts/20k-results/`. Both embedding runners accept `--device cpu` for CPU environments.
