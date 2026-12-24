# Can a thumbnail improve a YouTube view forecast?

**[Read the paper](paper.pdf)** · Tyler Callahan, Turag Ikbal, Rohit Joshi, Sam Newman

Our CS 682 study predicts cumulative YouTube views after 1, 7, and 30 days. We compare category and recorded subscriber features alone, with the title, and with both title and thumbnail. The final benchmark trained on 132,769 videos and scored 5,000 fresh videos.

At day 30, adding thumbnails lowered mean absolute `log1p` view error by **3.3% and 4.4%** across two seeds. On the expanded repeated-upload cohort, swapping in an image from the same creator preserved forecast accuracy better than a matched swap from another creator. In a separate ResNet-50 experiment, thumbs downsampled to 64×64 still improved forecasts on the benchmark test set.

- [Project handoff](HANDOFF.md) explains the models, results, and what the poster can claim.
- [Full benchmark summary](results/full-corpus/summary.csv) has six rows for plotting. [Detailed metrics](results/full-corpus/metrics.json) include uncertainty, ranking, and swap coverage.
- [Video forecasts](results/full-corpus/predictions.csv) and [swap forecasts](results/full-corpus/swaps.csv) provide the outputs for follow-up analysis. The [20K development scores](results.csv) document a separate pilot.
- [Expanded swap and text-masking metrics](results/thumbnail-information/metrics.json) include results on the fresh and repeated-upload cohorts. [ResNet resolution metrics](results/thumbnail-resolution/metrics.json) compare 32×32, 64×64, and 224×224 inputs.

## Reproduce the benchmark

Get `basic_view_pn.csv` and `img_yt.zip` from SMTPD. Keep the archive zipped and put both files in `~/Downloads` or the project folder. The run requires Python 3.14 with the listed dependencies. Use a CUDA machine for the full run. [SMTPD release](https://github.com/zhuwei321/SMTPD) · [Dataset files](https://drive.google.com/drive/folders/1PmUrmfCAyH-jzUP-BSk0KeEpx19nOaBM?usp=sharing)

```sh
python -m pip install -r requirements.txt
python -m thumbnail_study.full_manifest --frozen-results results/full-corpus
python -m thumbnail_study.full_embeddings --device cuda
python -m thumbnail_study.full_run --device cuda
```

The manifest step reconstructs the exact benchmark split from the original release and checks its SHA-256. Training and evaluation write to `artifacts/full_corpus/benchmark/`. The published run reused some previously computed embeddings and ran on UMass COOK. Fresh extraction and different hardware or library versions may yield slightly different forecasts. To use COOK, first run the manifest step and cache CLIP locally with `python -m thumbnail_study.full_embeddings --device cpu --max-chunks 1`. From the campus network or VPN, run `bash thumbnail_study/full_cook.sh YOUR_NETID`. The launcher uploads the files, submits the GPU job, and downloads the results.

For a smaller run, use `python -m thumbnail_study.run`. It reproduces the 20K development comparison and writes to `artifacts/20k-results/`. Both embedding runners accept `--device cpu` for CPU environments.

## Run the day-30 follow-ups on COOK

Run the full benchmark first so its archive, embeddings, and baseline predictions are available on COOK. Use the same `CS682_COOK_DIR` for all three runs if you changed it from the default.

- **Expanded swaps and text masking.** Install `opencv-python-headless==4.13.0.92` in the local `.venv`. Place OpenCV Zoo's `text_detection_en_ppocrv3_2023may.onnx` in `artifacts/thumbnail_detectors/`. The model used for the run has SHA-256 `03f550c6b406fda8bf54bd8327815f6c7e2edd98cea02348c93d879254366587`. Run `bash thumbnail_study/scale_information_cook.sh YOUR_NETID`. The launcher uses the saved [expanded split](results/thumbnail-information/split.json) if no local copy exists. Run with `--collect` to retrieve a completed job's results.
- **ResNet resolution.** Cache the Torchvision ResNet-50 `IMAGENET1K_V2` weights locally using the project environment. Run `bash thumbnail_study/resolution_cook.sh YOUR_NETID`, then use `--status` or `--collect` when needed. The launcher returns once the job is submitted. If it reaches COOK's two-hour limit, run the submit command again to resume from saved features and model checkpoints.
