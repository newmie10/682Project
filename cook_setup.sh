#!/usr/bin/env bash
# CS 682: does the thumbnail still help for creators the model never saw?
#
# The published benchmark lets a creator appear in both train and test, so its
# thumbnail gain may just be CLIP recognizing the creator. This job re-splits
# SMTPD so train/validation/test share no creator and compares four models:
# title, +thumbnail, +creator history, +both. See the docstring of
# thumbnail_study/creator_holdout.py for details.
#
# Run on the COOK login node (campus network or VPN):
#   ssh NETID@umass.edu@cook.cs.umass.edu
#   bash cook_setup.sh            # set up, download, submit the GPU job
#   bash cook_setup.sh            # rerun after a 2-hour TIMEOUT: resumes saved work
#
# Optional environment:
#   CS682_DIR    working directory          (default ~/cs682-smtpd)
#   SMTPD_DIR    folder already holding basic_view_pn.csv and img_yt.zip
#                (default: downloaded from the SMTPD Google Drive into $CS682_DIR/data)
set -euo pipefail

REPO=https://github.com/newmie10/682Project.git
DRIVE_FOLDER=https://drive.google.com/drive/folders/1PmUrmfCAyH-jzUP-BSk0KeEpx19nOaBM
MODULE=llm-r580/2026.09
CLIP=openai/clip-vit-base-patch32

work=${CS682_DIR:-$HOME/cs682-smtpd}
fail() { printf 'cook_setup: %s\n' "$*" >&2; exit 1; }
command -v sbatch >/dev/null || fail 'Run this on the COOK login node (sbatch not found).'

# 1. Code
if [[ -d $work/.git ]]; then
    git -C "$work" pull --ff-only
else
    git clone "$REPO" "$work"
fi
cd "$work"

# 2. Python: the module supplies PyTorch with CUDA; the venv adds the rest.
module purge
module load "$MODULE"
if [[ ! -x .cook-venv/bin/python ]]; then
    python -m venv --system-site-packages .cook-venv
fi
.cook-venv/bin/python -m pip install --quiet --upgrade \
    joblib pillow scikit-learn threadpoolctl transformers gdown
.cook-venv/bin/python -c 'import torch; assert torch.version.cuda, "module PyTorch is CPU-only"'

# 3. SMTPD data (about 9.3 GiB of thumbnails)
data=${SMTPD_DIR:-$work/data}
mkdir -p "$data"
if [[ ! -s $data/basic_view_pn.csv || ! -s $data/img_yt.zip ]]; then
    printf 'Downloading SMTPD from Google Drive into %s…\n' "$data"
    .cook-venv/bin/gdown --folder --remaining-ok -O "$data/drive" "$DRIVE_FOLDER" \
        || fail "Drive download failed (quota or folder size). Download basic_view_pn.csv and img_yt.zip from $DRIVE_FOLDER manually, copy them to $data, and rerun."
    for name in basic_view_pn.csv img_yt.zip; do
        found=$(find "$data/drive" -name "$name" -print -quit)
        [[ -n $found ]] || fail "$name was not in the Drive download; place it in $data manually."
        mv "$found" "$data/$name"
    done
fi

# 4. Cache CLIP; compute nodes run with HF_HUB_OFFLINE=1.
export HF_HOME=$work/.hf-cache
.cook-venv/bin/python -c "
from transformers import CLIPModel, CLIPProcessor
CLIPModel.from_pretrained('$CLIP'); CLIPProcessor.from_pretrained('$CLIP')"

# 5. Submit the GPU job unless one is queued or the results already exist.
result=artifacts/full_corpus/creator_holdout/metrics.json
if [[ -s $result && -e creator-holdout.done ]]; then
    printf 'Done already: %s/%s\n' "$work" "$result"
    exit 0
fi
if [[ -n $(squeue --me --name=cs682-holdout --noheader --format=%A) ]]; then
    fail 'A cs682-holdout job is already queued or running (squeue --me).'
fi

cat > cook_job.sbatch <<EOF
#!/bin/bash -l
#SBATCH --job-name=cs682-holdout
#SBATCH --partition=gtx
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=creator-holdout-%j.log
set -eo pipefail
module purge
module load $MODULE
export HF_HOME=$HF_HOME HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
py=.cook-venv/bin/python
nvidia-smi --query-gpu=name,memory.total --format=csv
if [[ ! -s artifacts/full_corpus/manifest.csv ]]; then
    \$py -m thumbnail_study.full_manifest --frozen-results results/full-corpus \\
        --metadata "$data/basic_view_pn.csv" --archive "$data/img_yt.zip" --workers 8
fi
\$py -m thumbnail_study.full_embeddings --device cuda --threads 8 --batch-size 32 \\
    --archive "$data/img_yt.zip" --clip-model $CLIP
\$py -m thumbnail_study.creator_holdout --device cuda --threads 8
touch creator-holdout.done
EOF

job=$(sbatch --parsable cook_job.sbatch)
job=${job%%;*}
cat <<EOF
Submitted COOK job $job.
  Progress:  tail -f $work/creator-holdout-$job.log
  Queue:     squeue --me
  Timed out? Rerun: bash cook_setup.sh  (manifest and embedding chunks are kept)
  Answer:    the table at the end of the log; full numbers in $work/$result
  Copy home: rsync -a NETID@umass.edu@cook.cs.umass.edu:$work/$result .
EOF
