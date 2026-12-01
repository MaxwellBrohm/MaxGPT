#!/bin/bash
#SBATCH --job-name=maxgpt-proxy
#SBATCH --partition=ai
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --time=08:00:00
#SBATCH --array=0-9
#SBATCH --signal=B:USR1@600
#SBATCH --output=logs/%x-%A_%a.out
#
# The proxy A/B (docs/research_2026-11-18_restart.md section 7): ten single-GPU runs of the 176M
# proxy, about 3 GPU-hours each, plus two optional data arms. Three baseline seeds give the noise floor; every other run changes
# one thing. Afterwards: python scripts/proxy_verdict.py --runs runs/proxy
#     sbatch -A <allocation> slurm/proxy_ab.sbatch
#     sbatch -A <allocation> --array=10-11 slurm/proxy_ab.sbatch    # the data arms, once their shards exist
# A run that hits the time limit checkpoints and can be resubmitted; a finished run is skipped.
# A watchdog stops a trainer that has logged nothing for MAXGPT_STALL_S seconds (default 45 minutes)
# and kills one that finished but will not exit, so a hung process cannot burn the rest of the limit.

set -uo pipefail
ROOT="${MAXGPT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "$ROOT" || exit 1
[ -f slurm/env.sh ] && source slurm/env.sh
DATA="${MAXGPT_DATA:-data}"
# Indexes 0-7 are the original eight; 8-9 the learning-rate arms added on 2026-11-30; 10-11 the data
# arms, which read their own proxy shards (built by slurm/data_build.sbatch with MAXGPT_ARM_MIXES).
ARMS=(base:0 base:1 base:2 lr_2e-4:0 lr_4.5e-4:0 peri_ln:0 peri_ln_noscale:0 relu2:0 lr_1e-3:0 lr_2e-3:0 plainmix:0 oldmix:0)
PICK="${ARMS[${SLURM_ARRAY_TASK_ID:-0}]:-}"
[ -n "$PICK" ] || { echo "[proxy] no arm with index ${SLURM_ARRAY_TASK_ID:-0}"; exit 1; }
ARM="${PICK%%:*}"; SEED="${PICK##*:}"
OUT="runs/proxy/${ARM}_s${SEED}"
TRAIN="$DATA/shards_proxy_train"; VAL="$DATA/shards_proxy_val"; CFG="configs/proxy/$ARM.yaml"
case "$ARM" in plainmix|oldmix) TRAIN="$DATA/shards_proxy_${ARM}_train"; VAL="$DATA/shards_proxy_${ARM}_val"; CFG="configs/proxy/base.yaml";; esac
mkdir -p "$OUT" logs
say() { echo "[proxy $ARM s$SEED] $(date '+%F %T') $*"; }
[ -f "$TRAIN/meta.json" ] || { say "no shards at $TRAIN (build them first, see NAIRR.md)"; exit 1; }

if [ ! -f "$OUT/DONE" ]; then
    STOP="$OUT/STOP"; rm -f "$STOP"
    trap 'say "time limit near: asking the trainer to stop"; touch "$STOP"' USR1 TERM
    T_START="$(date +%s)"
    python scripts/train.py --config "$CFG" --data "$TRAIN" --eval-data "$VAL" --eval-every 250 \
        --tokenizer tokenizer/maxgpt-ultra.tokenizer.json --seed "$SEED" --out "$OUT" --stop-file "$STOP" &
    PID=$!
    STALL_S="${MAXGPT_STALL_S:-2700}"; EXIT_GRACE_S="${MAXGPT_EXIT_GRACE_S:-600}"
    WATCH_EVERY="${MAXGPT_WATCH_EVERY:-60}"; KILL_WAIT="${MAXGPT_KILL_WAIT:-120}"
    mtime() { stat -c %Y "$1" 2>/dev/null || stat -f %m "$1" 2>/dev/null || echo 0; }   # GNU first, then BSD
    rm -f "$OUT/.stalled"
    watchdog() {                                 # progress is a new line in metrics.jsonl (every 10 steps, and at every evaluation)
        local now last quiet ended=""
        while kill -0 "$PID" 2>/dev/null; do
            sleep "$WATCH_EVERY"
            kill -0 "$PID" 2>/dev/null || break
            now="$(date +%s)"
            if [ -f "$OUT/DONE" ]; then
                [ -n "$ended" ] || ended="$now"
                if [ $((now - ended)) -ge "$EXIT_GRACE_S" ]; then
                    say "WATCHDOG: training finished $((now - ended)) seconds ago and the trainer has not exited: killing it"
                    kill -TERM "$PID" 2>/dev/null; sleep 5; kill -KILL "$PID" 2>/dev/null
                    break
                fi
                continue
            fi
            last="$(mtime "$OUT/metrics.jsonl")"
            [ "$last" -lt "$T_START" ] && last="$T_START"
            quiet=$((now - last))
            if [ "$quiet" -ge "$STALL_S" ]; then
                say "WATCHDOG: no training progress for $quiet seconds: asking the trainer to stop, then killing it"
                echo stall > "$OUT/.stalled"
                touch "$STOP"
                sleep "$KILL_WAIT"
                kill -TERM "$PID" 2>/dev/null; sleep 5; kill -KILL "$PID" 2>/dev/null
                break
            fi
        done
    }
    watchdog &
    WD=$!
    while :; do wait "$PID"; RC=$?; kill -0 "$PID" 2>/dev/null || break; done
    kill "$WD" 2>/dev/null; wait "$WD" 2>/dev/null
    if [ ! -f "$OUT/DONE" ]; then
        if [ -f "$OUT/.stalled" ]; then
            rm -f "$OUT/.stalled"
            say "stopped after $STALL_S seconds without progress; the log above shows where it hung. Resubmit this array index to continue."
            exit 6
        fi
        say "not finished (exit $RC); resubmit this array index to continue"
        exit "${RC:-1}"
    fi
fi
if [ ! -f "$OUT/suite.json" ]; then
    CK="$OUT/checkpoints/$(python3 -c "import json;print(json.load(open('$OUT/checkpoints/latest.json'))['path'])")"
    LIMIT=""                                     # the benchmark pass takes minutes; an hour means it hangs
    command -v timeout >/dev/null 2>&1 && LIMIT="timeout ${MAXGPT_SUITE_TIMEOUT:-3600}"
    $LIMIT python scripts/eval_suite.py --config "$CFG" --checkpoint "$CK" \
        --tokenizer tokenizer/maxgpt-ultra.tokenizer.json --suite-dir data/bench --out "$OUT/suite.json" \
        || { say "the benchmark pass failed or ran out of time; resubmit this array index to run it again"; exit 1; }
fi
say "done: $(python3 -c "import json;print('benchmark average', round(json.load(open('$OUT/suite.json'))['avg'], 4))")"
