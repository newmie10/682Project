#!/usr/bin/env bash
set -euo pipefail

fail() { printf 'COOK launcher: %s\n' "$*" >&2; exit 1; }

cd -- "$(dirname -- "$0")/.."
netid=${1:?Usage: bash thumbnail_study/full_cook.sh NETID [--collect]}
mode=${2:---run}
remote_dir=${CS682_COOK_DIR:-cs682-smtpd}
if [[ ! $netid =~ ^[[:alnum:]_-]+$ || ! $remote_dir =~ ^[[:alnum:]_./-]+$ || $remote_dir == -* || ( $mode != --run && $mode != --collect ) ]]; then
    printf 'Use your UMass NetID and a shell-safe COOK directory path.\n' >&2
    exit 2
fi
host=cook.cs.umass.edu
login="$netid@umass.edu"

corpus=artifacts/full_corpus
if [[ $mode == --run ]]; then
    command -v rsync >/dev/null || fail 'rsync is required on your laptop.'
    archive=~/Downloads/img_yt.zip
    [[ -r $archive ]] || fail "Cannot read $archive"
    model_cache=${HF_HUB_CACHE:-${HF_HOME:-${XDG_CACHE_HOME:-$HOME/.cache}/huggingface}/hub}/models--openai--clip-vit-base-patch32
    [[ -s $model_cache/refs/main ]] || fail "Cannot find the cached CLIP revision at $model_cache/refs/main"
    revision=$(<"$model_cache/refs/main")
    snapshot=$model_cache/snapshots/$revision
    weights=$snapshot/model.safetensors
    if [[ ! -r $weights && $revision == 3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268 ]]; then
        # The safetensors conversion contains the same tensors as main's PyTorch checkpoint.
        weights=$model_cache/snapshots/c237dc49a33fc61debc9276459120b7eac67e7ef/model.safetensors
    fi
    [[ -r $weights ]] || fail "Cannot read the cached CLIP weights at $weights"
fi

session=$(mktemp -d /tmp/cs682-cook.XXXXXXXX)
trap 'ssh -S "$session/ssh" -l "$login" -O exit "$host" >/dev/null 2>&1 || true; rmdir "$session" 2>/dev/null || true' EXIT
on_cook() { ssh -S "$session/ssh" -l "$login" "$host" "$@"; }
copy() { rsync -e "ssh -S $session/ssh -l $login" "$@"; }
printf 'Connecting to COOK as %s…\n' "$login"
ssh -S "$session/ssh" -o ControlMaster=auto -o ControlPersist=120s \
    -o ConnectTimeout=15 -l "$login" "$host" 'command -v rsync >/dev/null && command -v sbatch >/dev/null' \
    || fail 'Could not open a COOK session with rsync and Slurm available.'
printf 'Connected to COOK.\n'

if [[ $mode == --run ]]; then
    printf 'Checking for an existing evaluation or queued job…\n'
    active_job=$(on_cook "squeue --me --name=cs682-smtpd --noheader --format='%A'") \
        || fail 'Could not check the COOK queue.'
    if on_cook "test -s '$remote_dir/$corpus/benchmark/metrics.json'"; then
        mode=--collect
    elif [[ -n $active_job ]]; then
        fail "COOK already has an active job ($active_job). Use --collect after it finishes."
    else
        printf 'Uploading the code, model, and cached embeddings…\n'
        on_cook "mkdir -p '$remote_dir/$corpus/embeddings' '$remote_dir/artifacts/thumbnail_scale/features' '$remote_dir/clip-model'"
        copy -a --exclude='__pycache__/' thumbnail_study/ "$host:$remote_dir/thumbnail_study/"
        copy -aL --exclude='pytorch_model.bin' --exclude='model.safetensors' \
            "$snapshot/" "$host:$remote_dir/clip-model/"
        copy -aL "$weights" "$host:$remote_dir/clip-model/"
        copy -a "$corpus/manifest.csv" "$corpus/audit.json" "$host:$remote_dir/$corpus/"
        shopt -s nullglob
        chunks=("$corpus"/embeddings/*.npz)
        if ((${#chunks[@]})); then
            copy -a "${chunks[@]}" "$host:$remote_dir/$corpus/embeddings/"
        fi
        if [[ -r artifacts/thumbnail_scale/features/clip.npz ]]; then
            copy -a artifacts/thumbnail_scale/features/clip.npz "$host:$remote_dir/artifacts/thumbnail_scale/features/"
        fi
        if [[ -r artifacts/locked_clip_embeddings.npz ]]; then
            copy -a artifacts/locked_clip_embeddings.npz "$host:$remote_dir/artifacts/"
        fi
        printf 'Uploading the thumbnail archive (9.3 GiB)…\n'
        copy -ah --partial --info=progress2 "$archive" "$host:$remote_dir/"
    fi
fi

if [[ $mode == --run ]]; then
    printf 'Submitting the GPU job…\n'
    for attempt in 1 2 3; do
        job=$(on_cook "cd '$remote_dir' && sbatch --parsable thumbnail_study/full_cook.sbatch") \
            || fail 'Slurm rejected the submission.'
        job=${job##*$'\n'}
        job=${job%%;*}
        [[ $job =~ ^[0-9]+$ ]] || fail "Could not read a job number from Slurm's response: $job"
        printf 'COOK job %s submitted.\n' "$job"
        last_update=
        while state=$(on_cook "squeue --noheader --jobs='$job' --format='%T %R' 2>/dev/null || :") && [[ -n $state ]]; do
            latest=$(on_cook "tail -n 1 '$remote_dir/full-corpus-$job.log' 2>/dev/null || :")
            update="$state ${latest:+| $latest}"
            if [[ $update != "$last_update" ]]; then
                printf '%s\n' "$update"
                last_update=$update
            fi
            sleep 30
        done
        copy -a "$host:$remote_dir/full-corpus-$job.log" "$corpus/"
        if on_cook "test -s '$remote_dir/$corpus/benchmark/metrics.json'"; then
            break
        fi
        state=$(on_cook "sacct --noheader --parsable2 --jobs='$job' --format=State | head -n 1")
        if [[ $state != TIMEOUT || $attempt == 3 ]]; then
            tail -n 25 "$corpus/full-corpus-$job.log" >&2
            exit 1
        fi
        printf 'COOK reached its time limit. Resuming from saved work.\n'
    done
fi

on_cook "test -s '$remote_dir/$corpus/benchmark/metrics.json'" \
    || fail 'The evaluation metrics are not on COOK yet.'
printf 'Downloading the evaluation…\n'
copy -a "$host:$remote_dir/$corpus/benchmark/" "$corpus/benchmark/"
test -s "$corpus/benchmark/metrics.json" || fail 'The download did not include metrics.json.'
printf 'Evaluation saved in %s/benchmark/\n' "$corpus"
