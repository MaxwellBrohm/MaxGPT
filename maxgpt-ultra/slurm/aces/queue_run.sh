#!/bin/bash
# Queue links of one training run on TAMU ACES, in several job sizes at once. From maxgpt-ultra/:
#
#     MAXGPT_PAUSE_AT_STEP=19072 bash slurm/aces/queue_run.sh -A <account> 1 2 4
#     bash slurm/aces/queue_run.sh -n -A <account> 1 2 4        # only print what would be submitted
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
set -uo pipefail
ACCOUNT=""; DRY=""
while [ $# -gt 0 ]; do
    case "$1" in
        -A) ACCOUNT="${2:-}"; shift 2;;
        -n|--dry-run) DRY=1; shift;;
        *) break;;
    esac
done
if [ -z "$ACCOUNT" ] || [ $# -eq 0 ]; then
    echo "usage: bash slurm/aces/queue_run.sh [-n] -A <account> <GPUs per job> [<GPUs per job> ...]   (each 1, 2, 4 or 8)"
    exit 2
fi
cd "$(dirname "$0")/../.." || exit 1
CORES="${MAXGPT_CORES_PER_GPU:-2}"
MEM="${MAXGPT_MEM_G_PER_GPU:-32}"
for g in "$@"; do
    case "$g" in 1|2|4|8) ;; *) echo "the GPU count must be 1, 2, 4 or 8 (a step is 64 micro-batches, shared equally): $g"; exit 2;; esac
done
for g in "$@"; do
    t="${MAXGPT_TIME:-}"
    if [ -z "$t" ]; then                         # a four-GPU job only starts in a gap, and gaps are short
        if [ "$g" -ge 4 ]; then t="1-00:00:00"; else t="2-00:00:00"; fi
    fi
    cmd=(sbatch --parsable -A "$ACCOUNT" -J "maxgpt-ultra-g$g" --gres="gpu:h100:$g"
         --cpus-per-task="$((g * CORES))" --mem="$((32 + g * MEM))G" -t "$t" slurm/aces/pretrain.sbatch)
    if [ -n "$DRY" ]; then
        echo "would run: MAXGPT_GPUS=$g ${cmd[*]}"
        continue
    fi
    id="$(MAXGPT_GPUS="$g" "${cmd[@]}")" || { echo "sbatch failed for the $g-GPU link"; exit 1; }
    echo "queued a $g-GPU link: job ${id%%;*} (maxgpt-ultra-g$g, limit $t, $((g * CORES)) cores)"
done
