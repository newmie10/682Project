#!/bin/bash -l
#SBATCH --job-name=cs682-resolution
#SBATCH --partition=gtx
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=resolution-%j.log

set -eo pipefail
module purge
module load llm-r580/2026.09
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
python_bin=python
if [[ -x .cook-venv/bin/python ]]; then
    python_bin=.cook-venv/bin/python
fi

printf 'COOK node %s\n' "${SLURMD_NODENAME:-$(hostname)}"
"$python_bin" - <<'PY'
import torch

torch.cuda.init()
torch.ones(1, device="cuda").add_(1).item()
print(f"PyTorch {torch.__version__}; CUDA preflight passed on {torch.cuda.get_device_name(0)}")
PY
"$python_bin" -m thumbnail_study.resolution_experiment \
    --device cuda --threads 8 --encoder resnet50-features.pt
