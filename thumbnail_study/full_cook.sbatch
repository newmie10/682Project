#!/bin/bash -l
#SBATCH --job-name=cs682-smtpd
#SBATCH --partition=gtx
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=full-corpus-%j.log

set -eo pipefail
module purge
module load llm-r580/2026.09
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1

if ! python -c 'import joblib, PIL, sklearn, threadpoolctl'; then
    python -m venv --system-site-packages .cook-venv
    .cook-venv/bin/python -m pip install joblib pillow scikit-learn threadpoolctl
fi
python_bin=python
if [[ -x .cook-venv/bin/python ]]; then
    python_bin=.cook-venv/bin/python
fi
"$python_bin" -m thumbnail_study.full_embeddings \
    --device cuda --threads 8 --batch-size 32 --archive img_yt.zip --clip-model clip-model
"$python_bin" -m thumbnail_study.full_run --device cuda --threads 8
