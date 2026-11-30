#!/bin/bash -l
#SBATCH --job-name=cs682-info
#SBATCH --partition=gtx
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=scale-information-%j.log

set -eo pipefail
module purge
module load llm-r580/2026.09
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
python_bin=python
if [[ -x .cook-venv/bin/python ]]; then
    python_bin=.cook-venv/bin/python
fi
if ! "$python_bin" -c 'import cv2' 2>/dev/null; then
    export PYTHONPATH="$PWD/.cook-vision${PYTHONPATH:+:$PYTHONPATH}"
fi
printf 'COOK node %s | CUDA_VISIBLE_DEVICES=%s\n' "${SLURMD_NODENAME:-$(hostname)}" "${CUDA_VISIBLE_DEVICES:-unset}"
"$python_bin" - <<'PY'
import cv2
import torch

print(f"OpenCV {cv2.__version__}; PyTorch {torch.__version__}; CUDA build {torch.version.cuda}")
if torch.version.cuda is None:
    raise SystemExit("The selected Python environment has a CPU-only PyTorch build.")
try:
    torch.cuda.init()
    torch.ones(1, device="cuda").add_(1).item()
except RuntimeError as error:
    print(f"CUDA preflight failed: {error}")
    raise SystemExit(42) from None
print(f"CUDA preflight passed on {torch.cuda.get_device_name(0)}")
PY

out=artifacts/scale_information_expanded
exec 9>"$out/run.lock"
flock -n 9 || { echo "Another process is already running this experiment."; exit 1; }
"$python_bin" -m thumbnail_study.scale_information encode --device cuda
"$python_bin" -m thumbnail_study.scale_information fit --device cuda
