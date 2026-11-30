#!/usr/bin/env bash
set -euo pipefail

fail() { printf 'COOK launcher: %s\n' "$*" >&2; exit 1; }

cd -- "$(dirname -- "$0")/.."
netid=${1:?Usage: bash thumbnail_study/scale_information_cook.sh NETID [--collect]}
mode=${2:---run}
remote=${CS682_COOK_DIR:-cs682-smtpd}
if [[ ! $netid =~ ^[[:alnum:]_-]+$ || ! $remote =~ ^[[:alnum:]_./-]+$ || $remote == -* || ( $mode != --run && $mode != --collect ) ]]; then
    fail 'Invalid NetID, COOK directory, or mode.'
fi

workdir=$remote/scale-information-expanded
out=artifacts/scale_information_expanded
host=cook.cs.umass.edu
login="$netid@umass.edu"
session=$(mktemp -d /tmp/cs682-scale.XXXXXXXX)
trap 'ssh -S "$session/ssh" -l "$login" -O exit "$host" >/dev/null 2>&1 || true; rmdir "$session" 2>/dev/null || true' EXIT
on_cook() { ssh -S "$session/ssh" -l "$login" "$host" "$@"; }
copy() { rsync -e "ssh -S $session/ssh -l $login" "$@"; }
has_results() { on_cook "test -s '$workdir/$out/metrics.json' && test -s '$workdir/$out/predictions.csv'"; }
job_status() { on_cook "sacct -X -n -P -j '$1' --format=State%40,ExitCode,NodeList%128"; }

mkdir -p "$out"
printf 'Connecting to COOK as %s…\n' "$login"
ssh -S "$session/ssh" -o ControlMaster=auto -o ControlPersist=120s \
    -o ConnectTimeout=15 -l "$login" "$host" 'command -v rsync >/dev/null && command -v sbatch >/dev/null' \
    || fail 'Could not open a COOK session with rsync and Slurm available.'

if ! has_results && [[ $mode == --run ]]; then
    old_jobs=$(on_cook "squeue --me --name=cs682-info-expanded-mask,cs682-info-expanded-fit,scale_information.sbatch -h -o '%i %T'") \
        || fail 'Could not check for older jobs.'
    [[ -z $old_jobs ]] || fail "The previous launcher still has active jobs: $old_jobs"

    job=$(on_cook "squeue --me --name=cs682-info -h -o '%A'") || fail 'Could not check the COOK queue.'
    if [[ -z $job ]]; then
        if [[ ! -e $out/split.json && -s results/thumbnail-information/split.json ]]; then
            cp results/thumbnail-information/split.json "$out/split.json"
        fi
        .venv/bin/python -m thumbnail_study.scale_information plan
        vision=$(.venv/bin/python -c 'import cv2; from pathlib import Path; print(Path(cv2.__file__).parent.parent)')
        on_cook "cd '$remote' && test -s img_yt.zip && test -s clip-model/model.safetensors &&
            test -s artifacts/full_corpus/benchmark/run.json && test -s artifacts/full_corpus/embeddings/0142336.npz" \
            || fail "The completed benchmark inputs are missing from $remote on COOK."

        printf 'Uploading code and the frozen split. Reusing the benchmark archive and embeddings on COOK.\n'
        on_cook "mkdir -p '$workdir/$out' '$workdir/.cook-vision' '$workdir/artifacts/thumbnail_detectors' &&
            cd '$workdir' &&
            ln -sfnT ../img_yt.zip img_yt.zip &&
            ln -sfnT ../clip-model clip-model &&
            ln -sfnT ../.cook-venv .cook-venv &&
            ln -sfnT ../../artifacts/full_corpus artifacts/full_corpus"
        copy -a --exclude='__pycache__/' thumbnail_study/ "$host:$workdir/thumbnail_study/"
        copy -a "$out/split.json" "$host:$workdir/$out/"
        copy -a artifacts/thumbnail_detectors/text_detection_en_ppocrv3_2023may.onnx "$host:$workdir/artifacts/thumbnail_detectors/"
        copy -a --exclude='__pycache__/' "$vision/cv2" "$vision/opencv_python_headless.libs" "$host:$workdir/.cook-vision/"
    fi

    exclude=''
    for attempt in 1 2 3; do
        if [[ -z $job ]]; then
            job=$(on_cook "cd '$workdir' && flock '$out/submit.lock' bash -s -- '$exclude'" <<'REMOTE'
set -euo pipefail
out=artifacts/scale_information_expanded
job=$(squeue --me --name=cs682-info -h -o '%A')
if [[ -z $job ]]; then
    options=()
    if [[ -n $1 ]]; then
        options+=(--exclude="$1")
    fi
    job=$(sbatch --parsable "${options[@]}" thumbnail_study/scale_information.sbatch)
    job=${job##*$'\n'}
    job=${job%%;*}
fi
[[ $job =~ ^[0-9]+$ ]]
printf '%s\n' "$job" > "$out/job.id"
printf '%s\n' "$job"
REMOTE
            ) || fail 'Could not submit the GPU job.'
        fi
        [[ $job =~ ^[0-9]+$ ]] || fail "Invalid Slurm job ID: $job"
        printf 'Following COOK job %s…\n' "$job"
        last_update=
        while true; do
            queue=$(on_cook "squeue -h -j '$job' -o '%T %R'") || fail "Could not query job $job."
            [[ -n $queue ]] || break
            latest=$(on_cook "tail -n 1 '$workdir/scale-information-$job.log' 2>/dev/null || true")
            update="$queue${latest:+ | $latest}"
            if [[ $update != "$last_update" ]]; then
                printf '%s\n' "$update"
                last_update=$update
            fi
            sleep 20
        done

        if on_cook "test -f '$workdir/scale-information-$job.log'"; then
            copy -a "$host:$workdir/scale-information-$job.log" "$out/"
        fi
        if has_results; then
            break
        fi
        status=$(job_status "$job") || fail "Could not read accounting for job $job."
        if [[ -z $status ]]; then
            sleep 3
            status=$(job_status "$job") || fail "Could not read accounting for job $job."
        fi
        IFS='|' read -r state code node <<< "$status"
        if [[ $attempt != 3 && $state == TIMEOUT ]]; then
            printf 'Job %s reached the time limit. Resuming from saved shards and checkpoints.\n' "$job"
        elif [[ $attempt != 3 && $code == 42:0 && $node != None && $node =~ ^[[:alnum:]_.-]+$ ]]; then
            exclude=${exclude:+$exclude,}$node
            printf 'CUDA preflight failed on %s. Retrying on a different node.\n' "$node"
        else
            if [[ -f $out/scale-information-$job.log ]]; then
                tail -n 25 "$out/scale-information-$job.log" >&2
            fi
            fail "Job $job ended as ${state:-unknown} (${code:-no exit code}) without results."
        fi
        job=
    done
fi

if ! has_results; then
    job=$(on_cook "cat '$workdir/$out/job.id' 2>/dev/null || true")
    [[ $job =~ ^[0-9]+$ ]] || fail 'No job from the single-job launcher has been submitted.'
    status=$(job_status "$job") || fail "Could not read accounting for job $job."
    fail "No results from job $job. Slurm status: ${status:-unavailable}"
fi
printf 'Downloading evaluation…\n'
copy -a "$host:$workdir/$out/metrics.json" "$host:$workdir/$out/predictions.csv" "$out/"
[[ -s $out/metrics.json && -s $out/predictions.csv ]] || fail 'The evaluation download is incomplete.'
printf 'Evaluation saved in %s/\n' "$out"
