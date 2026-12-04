#!/bin/bash
#SBATCH --job-name=maxgpt-data
#SBATCH --partition=ai
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=64
#SBATCH --time=24:00:00
#SBATCH --dependency=singleton
#SBATCH --output=logs/%x-%j.out
#
# Build every dataset the run needs, in order, on CPU cores (the GPU is requested only because the
# NAIRR H100 partitions are GPU allocations; ask the site whether a zero-GPU job is allowed).
# `--dependency=singleton`: two of these never run at once, however many are queued. They write the
# same downloads, tokenizer and shards, so a second copy starting beside the first would corrupt them.
#     sbatch -A <allocation> slurm/data_build.sbatch            # everything
#     STAGE=proxy sbatch -A <allocation> -t 08:00:00 slurm/data_build.sbatch   # stop after the small proxy shards
# The proxy stage still downloads every source first (about 500 GB: the code and Wikipedia sets are
# read whole, and the full build needs the rest anyway); its own tokenizing is about half an hour.
# Every step skips itself when its output exists and resumes when interrupted, so resubmitting is safe.
# Needs outbound internet for the downloads; if compute nodes have none, run the fetch_sources.py
# lines on a login node first (they only download) and resubmit this.
#
# Settings (environment, or slurm/env.sh):
#   MAXGPT_MIX        the mix of the long run (data/prepare.py MIXES; default pretrain)
#   MAXGPT_ARM_MIXES  extra proxy shard sets for the A/B's data arms, as "arm=mix" pairs, for example
#                     "plainmix=pretrain oldmix=pretrain-2026-09" -> data/shards_proxy_<arm>_train / _val
# Validation is the FIRST shard of the long build (--val-first), so training may start on the shards
# finished so far while this job is still writing the rest:
#   python scripts/holdout_shard.py --shards data/shards --train data/shards_train --val data/shards_val_ultra --val-first --from-progress

set -uo pipefail
ROOT="${MAXGPT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "$ROOT" || exit 1
[ -f slurm/env.sh ] && source slurm/env.sh
DATA="${MAXGPT_DATA:-data}"
SRC="${MAXGPT_SOURCES_ROOT:-$DATA/sources}"
CONFIG="${MAXGPT_CONFIG:-configs/ultra_h100.yaml}"
MIX="${MAXGPT_MIX:-pretrain}"
ARM_MIXES="${MAXGPT_ARM_MIXES:-}"
STAGE="${STAGE:-all}"
export MAXGPT_SOURCES_ROOT="$SRC" TOKENIZERS_PARALLELISM=true RAYON_NUM_THREADS="${SLURM_CPUS_PER_TASK:-64}"
mkdir -p "$DATA" "$SRC" logs runs/data
say() { echo "[data] $(date '+%F %T') $*"; }
run() { say "$*"; "$@" || { say "FAILED: $*"; exit 1; }; }
[ -n "${HF_TOKEN:-}" ] || say "WARNING: HF_TOKEN is not set; anonymous downloads are rate-limited per IP, and gated sets will fail"
say "long-run mix: $MIX; data arms: ${ARM_MIXES:-none}; stage: $STAGE"

# 1) Sources for the long run's mix (about 500 GB), then a 2-minute check that each one opens.
run python scripts/fetch_sources.py --mix "$MIX" --root "$SRC" --tokens 1.0e11
run timeout 3600 python scripts/probe_sources.py --mix "$MIX" --sources-root "$SRC"

# 2) Proxy shards for the A/B: the first 3.3B tokens of the same stream (also trains the tokenizer
#    on this mix if tokenizer/maxgpt-ultra.tokenizer.json does not exist yet), then one more set per
#    data arm, tokenized with the same tokenizer.
if [ ! -f "$DATA/shards_proxy_val/meta.json" ]; then
    run python scripts/prepare_data.py --config "$CONFIG" --mix "$MIX" --shards-out "$DATA/shards_proxy" \
        --max-tokens 3.3e9 --skip-posttrain
    run python scripts/holdout_shard.py --shards "$DATA/shards_proxy" --train "$DATA/shards_proxy_train" --val "$DATA/shards_proxy_val"
fi
for pair in $ARM_MIXES; do
    arm="${pair%%=*}"; armmix="${pair##*=}"
    if [ ! -f "$DATA/shards_proxy_${arm}_val/meta.json" ]; then
        run python scripts/fetch_sources.py --mix "$armmix" --root "$SRC" --tokens 3.3e9
        run timeout 3600 python scripts/probe_sources.py --mix "$armmix" --sources-root "$SRC"
        run python scripts/prepare_data.py --config "$CONFIG" --mix "$armmix" --shards-out "$DATA/shards_proxy_${arm}" \
            --max-tokens 3.3e9 --skip-posttrain
        run python scripts/holdout_shard.py --shards "$DATA/shards_proxy_${arm}" --train "$DATA/shards_proxy_${arm}_train" --val "$DATA/shards_proxy_${arm}_val"
    fi
done
[ "$STAGE" = proxy ] && { say "proxy stage done"; exit 0; }

# 3) The 100B-token pretraining shards (about 11 hours on 96 cores), with the SFT and DPO data.
#    The first shard is the validation set; the training list is refreshed here once the build ends.
#    The chat and preference data are built once: when both files are there this step leaves them
#    alone (it would stream both sets again and write over the first build, and this job is
#    resubmitted whenever the shard build is continued).
POST=""
[ -s "$DATA/sft.jsonl" ] && [ -s "$DATA/prefs.jsonl" ] && POST="--skip-posttrain"
run python scripts/prepare_data.py --config "$CONFIG" --mix "$MIX" --shards-out "$DATA/shards" \
    --metrics-out runs/data/metrics.jsonl $POST
run python scripts/holdout_shard.py --shards "$DATA/shards" --train "$DATA/shards_train" --val "$DATA/shards_val_ultra" --val-first

# 4) The decay-phase mix (8B tokens), continuing the code and Wikipedia streams after the rows the
#    pretraining build consumed. Needs data/sft.jsonl from step 3 for its chat share.
run python scripts/fetch_sources.py --mix anneal --root "$SRC" --tokens 8.0e9
run python scripts/prepare_data.py --config "$CONFIG" --mix anneal --shards-out "$DATA/shards_anneal" \
    --max-tokens 8.0e9 --skip-posttrain --continue-from "$DATA/shards/meta.json"
say "all data built. Next: the launch test, then the job chain (see ACES.md or NAIRR.md)"
