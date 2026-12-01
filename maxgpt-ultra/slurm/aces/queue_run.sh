#!/bin/bash
# Queue links of one training run on TAMU ACES, in several job sizes at once. From maxgpt-ultra/:
#
#     MAXGPT_PAUSE_AT_STEP=19072 bash slurm/aces/queue_run.sh -A <account> 1 2 4
#     bash slurm/aces/queue_run.sh --no-pause -A <account> 1 2 4          # a run that goes to its end
#     MAXGPT_PAUSE_AT_STEP=19072 bash slurm/aces/queue_run.sh -n -A <account> 1 2 4    # only print
#
# Where the run stops has to be said, one way or the other: a run costs units for as long as it is
# allowed to go on. A link queued here also queues its own successors (it is handed this command
# as MAXGPT_REQUEUE); --once queues links that do not.
#
# Why several sizes: ACES has about 20 H100s for everyone. Its job records for November 2026 show a
# one-GPU job starting after about 5 hours, a two-GPU job after about 12, and a long four-GPU job
# after about two days. The run folder's lock (slurm/pretrain_chain.sbatch) lets only one job train
# at a time and hands the run to a bigger job when one starts, so the run uses whatever comes first.
#
# Each size gets its own job name (maxgpt-ultra-g1, -g2, -g4), and `--dependency=singleton` in the
# header keeps two jobs of the same size from running together. Run this again for more links.
#
# Cores: a job's place in the queue falls with the CPU-hours its account has used (GPUs do not
# count), so each GPU gets only the cores it needs. MAXGPT_CORES_PER_GPU, MAXGPT_MEM_G_PER_GPU and
# MAXGPT_TIME override the defaults below.
#
# The links call this script themselves when MAXGPT_REQUEUE names it (slurm/pretrain_chain.sbatch):
#   MAXGPT_BEGIN=now+6hours   the new link may not start before then (a later look at a run in bigger hands)
#   MAXGPT_IF_NONE=1          skip a size that already has a link waiting in the queue
#   --wake                    let every waiting link of this run start as soon as it can (no sizes needed)
set -uo pipefail
ACCOUNT=""; DRY=""; WAKE=""; NOPAUSE=""; ONCE=""
while [ $# -gt 0 ]; do
    case "$1" in
        -A) ACCOUNT="${2:-}"; shift 2;;
        -n|--dry-run) DRY=1; shift;;
        --wake) WAKE=1; shift;;
        --no-pause) NOPAUSE=1; shift;;
        --once) ONCE=1; shift;;
        *) break;;
    esac
done
ME="${USER:-$(id -un)}"
if [ -n "$WAKE" ]; then
    for id in $(squeue -h -u "$ME" -t PENDING -o "%i %j" 2>/dev/null | awk '$2 ~ /^maxgpt-ultra-g[0-9]+$/ {print $1}'); do
        if [ -n "$DRY" ]; then echo "would run: scontrol update JobId=$id StartTime=now"; continue; fi
        scontrol update JobId="$id" StartTime=now && echo "link $id may start as soon as it can"
    done
    [ $# -eq 0 ] && exit 0
fi
if [ -z "$ACCOUNT" ] || [ $# -eq 0 ]; then
    echo "usage: [MAXGPT_PAUSE_AT_STEP=<step>] bash slurm/aces/queue_run.sh [-n] [--no-pause] [--once] [--wake] -A <account> <GPUs per job> ...   (each 1, 2, 4 or 8)"
    exit 2
fi
cd "$(dirname "$0")/../.." || exit 1
CORES="${MAXGPT_CORES_PER_GPU:-2}"
MEM="${MAXGPT_MEM_G_PER_GPU:-32}"
for g in "$@"; do
    case "$g" in 1|2|4|8) ;; *) echo "the GPU count must be 1, 2, 4 or 8 (a step is 64 micro-batches, shared equally): $g"; exit 2;; esac
done
if [ -z "$NOPAUSE" ] && [ -z "${MAXGPT_PAUSE_AT_STEP:-}" ]; then
    echo "say where the run stops: put MAXGPT_PAUSE_AT_STEP=<step> in front (19072 is 20B tokens), or pass --no-pause to let it run to its end"
    exit 2
fi
# What a link queued here uses to queue its successors: this script again, with the same choices.
AGAIN="bash slurm/aces/queue_run.sh${NOPAUSE:+ --no-pause} -A $ACCOUNT"
[ -n "$ONCE" ] && AGAIN=""
for g in "$@"; do
    t="${MAXGPT_TIME:-}"
    if [ -z "$t" ]; then                         # a four-GPU job only starts in a gap, and gaps are short
        if [ "$g" -ge 4 ]; then t="1-00:00:00"; else t="2-00:00:00"; fi
    fi
    if [ -n "${MAXGPT_IF_NONE:-}" ]; then
        have="$(squeue -h -u "$ME" -n "maxgpt-ultra-g$g" -t PENDING -o %i 2>/dev/null | head -n 1)"
        if [ -n "$have" ]; then
            echo "a $g-GPU link is already waiting (job $have): not queueing another"
            continue
        fi
    fi
    cmd=(sbatch --parsable -A "$ACCOUNT" -J "maxgpt-ultra-g$g" --gres="gpu:h100:$g"
         --cpus-per-task="$((g * CORES))" --mem="$((32 + g * MEM))G" -t "$t")
    [ -n "${MAXGPT_BEGIN:-}" ] && cmd+=(--begin="$MAXGPT_BEGIN")
    cmd+=(slurm/aces/pretrain.sbatch)
    if [ -n "$DRY" ]; then
        stop="${MAXGPT_PAUSE_AT_STEP:-}"; [ -n "$NOPAUSE" ] && stop=none
        echo "would run: MAXGPT_GPUS=$g MAXGPT_PAUSE_AT_STEP=$stop ${cmd[*]}"
        continue
    fi
    # Called from inside a job, the new job must not inherit that job's own facts (its id, its GPUs,
    # its temporary folder): every SLURM_ and SBATCH_ variable and the per-job ones are dropped.
    drop=(-u MAXGPT_BEGIN -u MAXGPT_IF_NONE -u CUDA_VISIBLE_DEVICES -u GPU_DEVICE_ORDINAL -u ROCR_VISIBLE_DEVICES -u TMPDIR)
    for v in $(compgen -e); do case "$v" in SLURM_*|SBATCH_*) drop+=(-u "$v");; esac; done
    [ -n "$NOPAUSE" ] && drop+=(-u MAXGPT_PAUSE_AT_STEP)
    id="$(env "${drop[@]}" MAXGPT_GPUS="$g" MAXGPT_REQUEUE="$AGAIN" "${cmd[@]}")" || { echo "sbatch failed for the $g-GPU link"; exit 1; }
    echo "queued a $g-GPU link: job ${id%%;*} (maxgpt-ultra-g$g, limit $t, $((g * CORES)) cores${MAXGPT_BEGIN:+, not before $MAXGPT_BEGIN})"
done
