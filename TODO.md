# TODO

Owners are TBD. Assign one person per phase so the phases can run in parallel.

## 0. Setup
- [ ] Repo skeleton (folders from README) and `.gitignore` covering `data/`
- [ ] Python env (`pyproject` or `requirements.txt`): torch, torchvision, open_clip, pandas, pyarrow, scikit-learn, lightgbm, google-api-python-client, a face detector (retinaface/mediapipe), easyocr/paddleocr, grad-cam
- [ ] YouTube API key(s) stored in `.env`, not committed
- [ ] Ask the instructor whether the CSCF 1080Ti cluster may be used for this class

## 1. Literature review (grader flagged this)
- [ ] Find 10+ related works: view and popularity prediction, thumbnail/clickbait detection, visual attention, CTR prediction
- [ ] Look for prior work that uses thumbnails directly. If none, pick a metadata model as the main baseline.
- [ ] Record the metrics each work reports, for the comparison table
- [ ] Note how prior work handles algorithm drift, thumbnail A/B tests, and video age
- [ ] Switch to a standard citation format (BibTeX)

## 2. Data collection
- [ ] Search for existing public datasets before scraping
- [ ] Choose 3 niches and about 100 mid-size channels (consistent long-form formats); save as `scrape/channels.csv`
- [ ] Collector: uploads playlist → `playlistItems.list` → `videos.list` (batches of 50), saved as raw JSON
- [ ] Filters: duration > 60s and not a Short, no live or stream content, no compilations, age ≥ 30 days
- [ ] Thumbnail downloader (maxres falling back to hq), rate-limited and resumable, with checksums
- [ ] Record the snapshot date and subscriber count at scrape time
- [ ] Pilot run: 20 channels in 1 niche
- [ ] Optional: re-scrape a subset 2 weeks later to measure how often thumbnails change

## 3. Dataset processing
- [ ] Compute the rolling nearby-uploads median baseline and `y = log(views/baseline)`
- [ ] Assign tercile labels and build the within-channel pairs list
- [ ] Channel-level train/val/test split, plus a time-based split
- [ ] EDA: distribution of `y` per niche, channel sizes, correlation with age

## 4. Baselines
- [ ] B1: metadata-only GBM
- [ ] B2: title-only (sentence embedding plus a head)
- [ ] Reproduce or approximate the Jang et al. setup and put their reported numbers next to ours

## 5. Thumbnail models
- [ ] Handcrafted features: faces (count, size, position), OCR text area and position, color, brightness, clutter
- [ ] Interpretable model on the handcrafted features (coefficients or SHAP)
- [ ] CLIP/ResNet frozen embeddings with a linear probe
- [ ] Fine-tune the backbone
- [ ] Pairwise Siamese model
- [ ] Ablations: thumbnail, title, both, plus metadata

## 6. Evaluation and analysis
- [ ] Metrics: Spearman ρ, pairwise accuracy, R², MAE, macro-F1
- [ ] Bootstrap confidence intervals over channels; shuffled-label control
- [ ] Per-niche breakdown (RQ3)
- [ ] Grad-CAM figures
- [ ] Clustering of similar thumbnails
- [ ] Counterfactual edits (mask the face or text) and their effect on the prediction

## 7. Milestone report
- [ ] Full dataset collected
- [ ] Baselines plus the title+thumbnail results
- [ ] Draft literature review section

## 8. Final report
- [ ] All models, ablations, and the shuffle test
- [ ] Limitations section: association vs. causation, A/B testing, algorithm drift, snapshot bias, ToS and data ethics
- [ ] Figures, tables, and references in BibTeX
- [ ] Code cleanup and a reproduction instructions section in the README
