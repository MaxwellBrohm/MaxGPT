#!/bin/bash
#SBATCH --job-name=maxgpt-sft
#SBATCH --partition=ai
#SBATCH --nodes=1
#SBATCH --gpus-per-node=4
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --time=12:00:00
#SBATCH --signal=B:USR1@600
#SBATCH --output=logs/%x-%j.out
#
# Chat fine-tuning (SFT) from a base model: a decayed branch's last checkpoint, a merged weights file
# (scripts/merge_weights.py), or a raw checkpoint. Resumes from its own run folder if interrupted.
#     MAXGPT_SFT_INIT=runs/demo/merged_00003814.pt MAXGPT_SFT_OUT=runs/sft_merged \
#     MAXGPT_SFT_LR=2e-4 MAXGPT_SFT_DECAY=0.5 MAXGPT_SFT_SHAPE=linear sbatch -A <allocation> slurm/sft.sbatch
# Settings (environment): MAXGPT_SFT_INIT (required), MAXGPT_SFT_OUT (runs/sft), MAXGPT_SFT_LR (2e-5),
# MAXGPT_SFT_EPOCHS (2), MAXGPT_SFT_WARMUP (0.03), MAXGPT_SFT_DECAY (0.1), MAXGPT_SFT_SHAPE (cosine),
# MAXGPT_SFT_DATA (data/sft.jsonl), MAXGPT_REPLAY (the training shards), MAXGPT_GPUS (4),
# MAXGPT_SFT_SHUFFLE (0: the seed of the mixed order the conversations are read in; -1 reads the file in
# its own order, one source after the other, as every run before 10 Dec 2026 did).
# A base that was already decayed wants the defaults. A base from the constant-rate stretch wants a
# rate near the pretraining peak and a long decay (ACES.md gives the values and their sources).

set -uo pipefail
ROOT="${MAXGPT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "$ROOT" || { echo "[sft] cannot cd to $ROOT"; exit 1; }
[ -f slurm/env.sh ] && source slurm/env.sh
CONFIG="${MAXGPT_CONFIG:-configs/ultra_h100.yaml}"
DATA="${MAXGPT_DATA:-data}"
INIT="${MAXGPT_SFT_INIT:-}"
OUT="${MAXGPT_SFT_OUT:-runs/sft}"
GPUS="${MAXGPT_GPUS:-4}"
LAUNCH="${MAXGPT_LAUNCH:-python -m torch.distributed.run --nnodes=1 --rdzv-backend=c10d --rdzv-endpoint=127.0.0.1:0 --nproc_per_node=$GPUS}"
say() { echo "[sft] $(date '+%F %T') $*"; }
[ -n "$INIT" ] || { say "set MAXGPT_SFT_INIT to the base model (a checkpoint or a merged weights file)"; exit 1; }
[ -f "$INIT" ] || { say "no such file: $INIT"; exit 1; }
SFT_DATA="${MAXGPT_SFT_DATA:-data/sft.jsonl}"
[ -f "$SFT_DATA" ] || { say "no chat data at $SFT_DATA (it is built by slurm/data_build.sbatch, step 3)"; exit 1; }
mkdir -p "$OUT" logs
if [ -f "$OUT/DONE" ]; then say "this fine-tuning run already finished ($(cat "$OUT/DONE"))"; exit 0; fi
STOP="$OUT/STOP"; rm -f "$STOP"
trap 'say "time limit near: asking the trainer to checkpoint and stop"; touch "$STOP"' USR1 TERM
say "base $INIT -> $OUT; lr ${MAXGPT_SFT_LR:-2e-5}, epochs ${MAXGPT_SFT_EPOCHS:-2}, warmup ${MAXGPT_SFT_WARMUP:-0.03}, decay ${MAXGPT_SFT_DECAY:-0.1} ${MAXGPT_SFT_SHAPE:-cosine}"
$LAUNCH scripts/sft.py --config "$CONFIG" --init "$INIT" --tokenizer tokenizer/maxgpt-ultra.tokenizer.json \
    --data "$SFT_DATA" --replay-shards "${MAXGPT_REPLAY:-$DATA/shards_train}" --out "$OUT" --stop-file "$STOP" \
    --lr "${MAXGPT_SFT_LR:-2e-5}" --epochs "${MAXGPT_SFT_EPOCHS:-2}" --warmup-frac "${MAXGPT_SFT_WARMUP:-0.03}" \
    --decay-frac "${MAXGPT_SFT_DECAY:-0.1}" --decay-shape "${MAXGPT_SFT_SHAPE:-cosine}" \
    --shuffle-seed "${MAXGPT_SFT_SHUFFLE:-0}" &
PID=$!
RC=0
while :; do wait "$PID"; RC=$?; kill -0 "$PID" 2>/dev/null || break; done
if [ -f "$OUT/DONE" ]; then say "fine-tuning finished ($(cat "$OUT/DONE")); the model is the newest file in $OUT/checkpoints"; exit 0; fi
[ "$RC" -ne 0 ] && { say "the trainer exited with code $RC; submit again to resume"; exit "$RC"; }
say "stopped before the end; submit again to resume"
exit 0
