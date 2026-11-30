#!/usr/bin/env bash
set -euo pipefail

fail() { printf 'COOK resolution: %s\n' "$*" >&2; exit 1; }

cd -- "$(dirname -- "$0")/.."
netid=${1:?Usage: bash thumbnail_study/resolution_cook.sh NETID [--collect|--status]}
mode=${2:---run}
remote=${CS682_COOK_DIR:-cs682-smtpd}
if [[ ! $netid =~ ^[[:alnum:]_-]+$ || ! $remote =~ ^[[:alnum:]_./-]+$ || $remote == -* ]]; then
    fail 'Invalid NetID or COOK directory.'
fi
case "$mode" in
    --run|--collect|--status) ;;
    *) fail 'Use --collect or --status, or omit the flag to submit.' ;;
esac

host=cook.cs.umass.edu
login="$netid@umass.edu"
workdir=$remote/resolution-experiment
out=artifacts/resolution_experiment
encoder=$out/resnet50-features.pt
session=$(mktemp -d /tmp/cs682-resnet.XXXXXXXX)
trap 'ssh -S "$session/ssh" -l "$login" -O exit "$host" >/dev/null 2>&1 || true; rmdir "$session" 2>/dev/null || true' EXIT
on_cook() { ssh -S "$session/ssh" -l "$login" "$host" "$@"; }
copy() { rsync -e "ssh -S $session/ssh -l $login" "$@"; }

printf 'Connecting to COOK as %s…\n' "$login"
ssh -S "$session/ssh" -o ControlMaster=auto -o ControlPersist=120s \
    -o ConnectTimeout=15 -l "$login" "$host" 'command -v rsync >/dev/null && command -v sbatch >/dev/null' \
    || fail 'Could not connect to COOK.'

if [[ $mode == --run ]]; then
    if on_cook "test -s '$workdir/$out/metrics.json'"; then
        mode=--collect
    else
        active=$(on_cook "squeue --me --name=cs682-resolution -h -o '%A %T'")
        if [[ -n $active ]]; then
            printf 'Resolution job already submitted: %s\n' "$active"
            exit 0
        fi
        on_cook "cd '$remote' && test -s img_yt.zip && test -s artifacts/full_corpus/benchmark/forecast_lock.json &&
            test -s artifacts/full_corpus/benchmark/preprocessing.joblib &&
            test -s artifacts/full_corpus/benchmark/predictions.csv &&
            test -s artifacts/full_corpus/embeddings/0142336.npz" \
            || fail 'The completed full-corpus benchmark inputs are missing on COOK.'
        if ! on_cook "test -s '$workdir/resnet50-features.pt'"; then
            if [[ ! -s $encoder ]]; then
                weights="${TORCH_HOME:-${XDG_CACHE_HOME:-$HOME/.cache}/torch}/hub/checkpoints/resnet50-11ad3fa6.pth"
                [[ -s $weights ]] || fail "Missing cached ResNet-50 ImageNet V2 weights at $weights"
                .venv/bin/python -m thumbnail_study.resolution_experiment \
                    --export-weights "$weights" --encoder "$encoder"
            fi
        fi
        on_cook "mkdir -p '$workdir/$out' && cd '$workdir' &&
            ln -sfnT ../img_yt.zip img_yt.zip &&
            ln -sfnT ../.cook-venv .cook-venv &&
            ln -sfnT ../../artifacts/full_corpus artifacts/full_corpus"
        copy -a --exclude='__pycache__/' thumbnail_study/ "$host:$workdir/thumbnail_study/"
        if ! on_cook "test -s '$workdir/resnet50-features.pt'"; then
            copy -a --partial-dir=.rsync-partial "$encoder" "$host:$workdir/resnet50-features.pt"
        fi
        on_cook "cd '$workdir' && flock '$out/submit.lock' bash -s" <<'REMOTE'
set -euo pipefail
out=artifacts/resolution_experiment
if [[ -s $out/metrics.json ]]; then
    echo 'Resolution results are already available. Use --collect.'
    exit 0
fi
job=$(squeue --me --name=cs682-resolution -h -o '%A')
if [[ -z $job ]]; then
    job=$(sbatch --parsable thumbnail_study/resolution_cook.sbatch)
    job=${job##*$'\n'}
    job=${job%%;*}
fi
[[ $job =~ ^[0-9]+$ ]]
printf '%s\n' "$job" > "$out/job.id"
printf 'COOK job %s queued. You can disconnect now.\n' "$job"
REMOTE
        exit
    fi
fi

job=$(on_cook "cat '$workdir/$out/job.id' 2>/dev/null || true")
[[ $job =~ ^[0-9]+$ ]] || fail 'No resolution job has been submitted.'
if [[ $mode == --status ]] || ! on_cook "test -s '$workdir/$out/metrics.json' && test -s '$workdir/$out/predictions.csv'"; then
    on_cook "sacct -X -j '$job' --format=JobID,State,Elapsed,ExitCode &&
        if test -f '$workdir/resolution-$job.log'; then tail -n 12 '$workdir/resolution-$job.log'; fi"
    [[ $mode == --status ]] && exit 0
    fail 'Results are unavailable. On TIMEOUT, rerun the submit command to resume.'
fi

mkdir -p "$out"
copy -a "$host:$workdir/$out/metrics.json" "$host:$workdir/$out/predictions.csv" "$out/"
copy -a "$host:$workdir/resolution-$job.log" "$out/"
printf 'Resolution results saved in %s/\n' "$out"
