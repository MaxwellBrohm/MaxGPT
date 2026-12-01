#!/bin/bash
#SBATCH --job-name=maxgpt-ultra
#SBATCH --partition=ai
#SBATCH --nodes=1
#SBATCH --gpus-per-node=4
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --time=47:30:00
#SBATCH --signal=B:USR1@900
#SBATCH --dependency=singleton
#SBATCH --output=logs/%x-%j.out
#
# One link of the MaxGPT-Ultra pretraining chain. Both NAIRR H100 systems cap a job at 48 hours and the
# run needs about six days, so submit several copies of this script at once:
#
#     mkdir -p logs
#     for i in 1 2 3 4 5; do sbatch -A <allocation> slurm/pretrain_chain.sbatch; done
#
# `--dependency=singleton` lets only one job with this name run at a time; each link resumes from the
# latest checkpoint, and a link that finds the run finished exits in seconds. 15 minutes before the time
# limit Slurm sends USR1 to this script, which asks the trainer to checkpoint and exit cleanly.
# SDSC Expanse AI: add `-p nairr-gpu` (and its GPU request form) on the sbatch command line.
# Everything below runs the same under plain bash, which is how scripts/test_slurm_chain.sh tests it.
#
# Settings come from the environment (slurm/env.sh, or in front of sbatch): MAXGPT_RUN, MAXGPT_CONFIG,
# MAXGPT_DATA (the folder holding shards_train/, shards_val_ultra/ and shards_anneal/), or each of
# those three on its own (MAXGPT_TRAIN_SHARDS, MAXGPT_VAL_SHARDS, MAXGPT_ANNEAL_SHARDS), and
# MAXGPT_EVAL_EVERY / MAXGPT_SUITE_EVERY. The launch test in NAIRR.md uses these to run this same
# script for an hour on the proxy shards before the real chain is queued.
#
# Jobs of different sizes may be queued for the same run (on a busy cluster a one-GPU job starts in
# hours and a four-GPU job in days; slurm/aces/queue_run.sh submits one of each). The run folder holds
# a lock, so only one of them trains at a time, and the bigger one wins: a job with more GPUs asks
# the one that is training to checkpoint and hand over, and a job with as many or fewer exits at
# once. The step count, the schedule and the data read are the same for every GPU count, so the
# run does not notice the change. A watchdog stops a trainer that has gone silent, so a hung
# process cannot burn the rest of the time limit.
#
# With MAXGPT_REQUEUE set (a command that queues one link when a GPU count is appended; on ACES
# "bash slurm/aces/queue_run.sh -A <account>", which queue_run.sh hands to every link it queues;
# the command is split at spaces and run from the repository root) the links keep the queue stocked themselves: a link
# that stops at its time limit queues its successor, and a link that finds the run in bigger hands
# queues itself again for later (MAXGPT_RECHECK, default now+6hours), so a smaller size is always
# there to fall back on. Nothing is queued once the run is finished, paused or halted, when the
# file NOQUEUE is in the run folder, or after three links in a row that made no progress.
#
# A file named HOLD in the run folder keeps every link from training: a link that starts while it
# is there leaves at once and (with MAXGPT_REQUEUE) queues itself again for MAXGPT_HOLD_RECHECK
# (default now+1hour). It lets the big jobs, which wait a day or two, get in line before the run's
# settings are final. Delete HOLD (and wake the waiting links) when they are.

set -uo pipefail
ROOT="${MAXGPT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "$ROOT" || { echo "[chain] cannot cd to $ROOT"; exit 1; }
[ -f slurm/env.sh ] && source slurm/env.sh
RUN="${MAXGPT_RUN:-runs/pretrain}"
CONFIG="${MAXGPT_CONFIG:-configs/ultra_h100.yaml}"
DATA="${MAXGPT_DATA:-data}"
TRAIN="${MAXGPT_TRAIN_SHARDS:-$DATA/shards_train}"
VAL="${MAXGPT_VAL_SHARDS:-$DATA/shards_val_ultra}"
ANNEAL="${MAXGPT_ANNEAL_SHARDS:-$DATA/shards_anneal}"   # handed to the trainer, so it follows MAXGPT_DATA like the others
EVAL_EVERY="${MAXGPT_EVAL_EVERY:-500}"
SUITE_EVERY="${MAXGPT_SUITE_EVERY:-10000}"
say() { echo "[chain] $(date '+%F %T') $*"; }
mkdir -p "$RUN" logs

# How many GPUs: what the job was given, when Slurm says so (a wrong MAXGPT_GPUS would start four
# trainers on one card, or one on four).
HAVE=""
if [ -n "${SLURM_JOB_ID:-}" ] && [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
    HAVE="$(echo "$CUDA_VISIBLE_DEVICES" | tr ',' '\n' | grep -c .)"
fi
GPUS="${MAXGPT_GPUS:-${HAVE:-4}}"
if [ -n "$HAVE" ] && [ "$GPUS" != "$HAVE" ]; then
    say "MAXGPT_GPUS is $GPUS but this job was given $HAVE GPU(s): using $HAVE"
    GPUS="$HAVE"
fi
LAUNCH="${MAXGPT_LAUNCH:-python -m torch.distributed.run --nnodes=1 --rdzv-backend=c10d --rdzv-endpoint=127.0.0.1:0 --nproc_per_node=$GPUS}"

if [ -f "$RUN/DONE" ]; then
    say "training already finished ($(cat "$RUN/DONE")): nothing to do"
    exit 0
fi
if [ -f "$RUN/GRAD_HALT" ]; then
    say "GRAD_HALT is present ($(cat "$RUN/GRAD_HALT")): the gradient watch stopped the run. Not training."
    say "Read NAIRR.md, 'If the gradient watch speaks', then delete $RUN/GRAD_HALT to continue."
    exit 3
fi

if [ -f "$RUN/ANNEAL_MISSING" ]; then
    say "ANNEAL_MISSING is present ($(cat "$RUN/ANNEAL_MISSING")): the run reached the decay phase without its data."
    say "Build $ANNEAL (slurm/data_build.sbatch), then delete $RUN/ANNEAL_MISSING to continue."
    exit 3
fi

if [ -f "$RUN/PAUSED" ]; then
    say "PAUSED is present ($(cat "$RUN/PAUSED")): the run was stopped on purpose at that step. Nothing to do."
    say "To continue the same run: delete $RUN/PAUSED and submit without MAXGPT_PAUSE_AT_STEP (or with a later step)."
    exit 0
fi
PAUSE="${MAXGPT_PAUSE_AT_STEP:-}"               # stop on purpose at this step, for example 19072 (20B tokens)
PAUSE_ARGS=""
[ -n "$PAUSE" ] && PAUSE_ARGS="--pause-at-step $PAUSE"

STOP="$RUN/STOP"

# --- One trainer per run, and the bigger job wins ---------------------------------------------
# $RUN/LOCK is a folder (mkdir either makes it or fails, also on a shared filesystem) holding one
# line: who trains this run ("slurm <job id>" or, outside Slurm, "pid <process id>"), with how many
# GPUs. $RUN/WAITING names a job that has asked for the run and is waiting for the hand-over.
LOCK="$RUN/LOCK"
WAITING="$RUN/WAITING"
ME_KIND=pid; ME_ID=$$
[ -n "${SLURM_JOB_ID:-}" ] && { ME_KIND=slurm; ME_ID="$SLURM_JOB_ID"; }
HANDOFF_WAIT="${MAXGPT_HANDOFF_WAIT:-1800}"     # seconds a bigger job waits for the hand-over before giving up
HANDOFF_POLL="${MAXGPT_HANDOFF_POLL:-5}"
LOCK_RECHECK="${MAXGPT_LOCK_RECHECK:-15}"       # a lock is cleared only after its owner was found gone twice, this far apart
SCHED_TRIES="${MAXGPT_SCHED_TRIES:-15}"         # scheduler queries without an answer before this link gives up
SCHED_POLL="${MAXGPT_SCHED_POLL:-20}"
BLANK_TRIES="${MAXGPT_BLANK_TRIES:-30}"         # looks at a lock folder without an owner line before it is cleared
BLANK_POLL="${MAXGPT_BLANK_POLL:-2}"
ASKED=""                                        # set once this job has asked the trainer in charge to stop
ME_LINE="$ME_KIND $ME_ID $GPUS $(hostname) $(date +%s)"

mtime() { stat -c %Y "$1" 2>/dev/null || stat -f %m "$1" 2>/dev/null || echo 0; }   # GNU first, then BSD
first_line() { [ -f "$1" ] && head -n 1 "$1" 2>/dev/null; return 0; }

# alive KIND ID -> 0 it is running (or queued to run again), 1 it is gone, 2 cannot tell yet.
# A job the scheduler is still winding down (COMPLETING) is in neither camp: its trainer has stopped,
# but calling it alive would send a successor that starts in that minute away for hours, so the
# caller is told to look again.
alive() {
    local out rc
    case "$1" in
        pid) kill -0 "$2" 2>/dev/null && return 0; return 1;;
        slurm)
            out="$(squeue -h -j "$2" -o %T 2>&1)"; rc=$?
            case "$out" in
                *COMPLETING*|*STAGE_OUT*) return 2;;
                *RUNNING*|*PENDING*|*CONFIGURING*|*SUSPENDED*|*REQUEUE*|*RESIZING*|*SIGNALING*) return 0;;
                *"Invalid job id"*) return 1;;
            esac
            [ "$rc" -eq 0 ] && return 1          # the scheduler answered, and the job is not in a live state
            return 2;;
    esac
    return 2
}

# gone KIND ID -> 0 only when the owner was found gone twice in a row; 2 when the scheduler cannot say.
gone() {
    local st
    alive "$1" "$2"; st=$?
    [ "$st" -eq 1 ] || return "$([ "$st" -eq 0 ] && echo 1 || echo 2)"
    sleep "$LOCK_RECHECK"
    alive "$1" "$2"; st=$?
    [ "$st" -eq 1 ] && return 0
    [ "$st" -eq 0 ] && return 1
    return 2
}

# clear_lock OWNER_LINE: remove the lock if it still carries that line. One job clears at a time, and
# it reads the line again first, so a lock that changed hands in the meantime is left alone.
clear_lock() {
    local now
    if ! mkdir "$LOCK.clearing" 2>/dev/null; then
        now="$(date +%s)"
        [ $((now - $(mtime "$LOCK.clearing"))) -gt 120 ] && rmdir "$LOCK.clearing" 2>/dev/null
        sleep 1
        return 1
    fi
    if [ "$(first_line "$LOCK/owner")" = "$1" ]; then
        rm -rf "$LOCK"; rmdir "$LOCK.clearing" 2>/dev/null
        return 0
    fi
    rmdir "$LOCK.clearing" 2>/dev/null
    return 1
}

release_run() {
    case "$(first_line "$LOCK/owner")" in "$ME_KIND $ME_ID "*) rm -rf "$LOCK";; esac
    case "$(first_line "$WAITING")" in "$ME_KIND $ME_ID "*) rm -f "$WAITING";; esac
    return 0
}

acquire_run() {
    local t0 line kind id g st blank=0 silent=0
    t0="$(date +%s)"
    while :; do
        # a job with at least as many GPUs is already waiting for this run: it goes first
        line="$(first_line "$WAITING")"
        if [ -n "$line" ]; then
            set -- $line; kind="${1:-}"; id="${2:-}"; g="${3:-0}"
            if [ "$kind $id" != "$ME_KIND $ME_ID" ]; then
                alive "$kind" "$id"; st=$?
                if [ "$st" -eq 1 ]; then
                    rm -f "$WAITING"
                elif [ "$g" -ge "$GPUS" ]; then
                    say "$kind $id ($g GPU(s)) is waiting to take over this run; this job has $GPUS: nothing to do"
                    queue_again "$RECHECK" "to look again later"
                    exit 0
                fi
            fi
        fi
        if mkdir "$LOCK" 2>/dev/null; then
            echo "$ME_LINE" > "$LOCK/owner"
            case "$(first_line "$WAITING")" in "$ME_KIND $ME_ID "*) rm -f "$WAITING";; esac
            return 0
        fi
        line="$(first_line "$LOCK/owner")"
        if [ -z "$line" ]; then                  # its owner is between making the folder and signing it, or died there
            blank=$((blank + 1))
            if [ "$blank" -ge "$BLANK_TRIES" ]; then
                clear_lock "" && say "cleared a lock folder that never got an owner"
                blank=0
            fi
            sleep "$BLANK_POLL"
            continue
        fi
        blank=0
        set -- $line; kind="${1:-}"; id="${2:-}"; g="${3:-0}"
        if [ "$kind $id" = "$ME_KIND $ME_ID" ]; then  # this same job, started again after a requeue
            echo "$ME_LINE" > "$LOCK/owner"
            return 0
        fi
        gone "$kind" "$id"; st=$?
        if [ "$st" -eq 0 ]; then
            clear_lock "$line" && say "cleared the lock left by $kind $id, which is no longer running"
            continue
        fi
        if [ "$st" -eq 2 ]; then                 # no answer about the owner: never guess that it is gone
            silent=$((silent + 1))
            if [ "$silent" -ge "$SCHED_TRIES" ]; then
                say "cannot tell whether $kind $id still trains this run (the scheduler does not say): not starting"
                queue_again "$RECHECK" "to try again later"
                exit 5
            fi
            sleep "$SCHED_POLL"
            continue
        fi
        silent=0
        if [ "$GPUS" -le "$g" ]; then
            say "$kind $id is training this run on $g GPU(s); this job has $GPUS: nothing to do"
            queue_again "$RECHECK" "to look again later"
            exit 0
        fi
        if [ -z "$ASKED" ]; then
            say "$kind $id is training this run on $g GPU(s); this job has $GPUS: asking it to checkpoint and hand over"
            echo "$ME_LINE" > "$WAITING"
            ASKED=1
        fi
        touch "$STOP"
        if [ $(( $(date +%s) - t0 )) -ge "$HANDOFF_WAIT" ]; then
            say "$kind $id did not hand over within $HANDOFF_WAIT seconds: giving up, it keeps the run"
            rm -f "$STOP"                        # take the request back, or it would stop later with nobody to follow
            queue_again "$RECHECK" "to try again later"
            exit 4
        fi
        sleep "$HANDOFF_POLL"
    done
}

# --- Links that queue their own successors ----------------------------------------------------
REQUEUE="${MAXGPT_REQUEUE:-}"
RECHECK="${MAXGPT_RECHECK:-now+6hours}"
MAX_STRIKES="${MAXGPT_MAX_STRIKES:-3}"
ckpt_step() { sed -n 's/.*"step": *\([0-9][0-9]*\).*/\1/p' "$RUN/checkpoints/latest.json" 2>/dev/null | head -n 1; }

# queue_again WHEN WHY: one more link of this job's size. WHEN is a begin time for the scheduler, or
# "" for as soon as it can run. The command skips the submission when such a link is already waiting.
queue_again() {
    [ -n "$REQUEUE" ] || return 0
    if [ -e "$RUN/NOQUEUE" ]; then
        say "NOQUEUE is present in $RUN: not queueing another link"
        return 0
    fi
    if MAXGPT_BEGIN="$1" MAXGPT_IF_NONE=1 $REQUEUE "$GPUS"; then
        say "asked for another $GPUS-GPU link $2"
    else
        say "could not queue another $GPUS-GPU link $2: queue one by hand (ACES.md 5.4)"
    fi
    return 0
}

if [ -f "$RUN/HOLD" ]; then
    say "HOLD is present in $RUN ($(first_line "$RUN/HOLD")): the run is not to start yet. Not training."
    queue_again "${MAXGPT_HOLD_RECHECK:-now+1hour}" "to look again once the hold may be gone"
    exit 0
fi

trap 'release_run' EXIT
trap 'say "signal received while waiting for the run: leaving"; [ -n "$ASKED" ] && rm -f "$STOP"; exit 143' USR1 TERM
acquire_run
STEP0="$(ckpt_step)"; STEP0="${STEP0:-0}"        # where this link picks the run up

rm -f "$STOP"                                   # a stop request left over from the previous link, or from the hand-over
trap 'say "time limit near: asking the trainer to checkpoint and stop"; touch "$STOP"' USR1
trap 'say "TERM received: asking the trainer to checkpoint and stop"; touch "$STOP"' TERM

say "starting on $(hostname) with $GPUS GPU(s), config $CONFIG, commit $(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
say "shards: train $TRAIN, validation $VAL, decay phase $ANNEAL; eval every $EVAL_EVERY steps, benchmarks every $SUITE_EVERY"
T_START="$(date +%s)"
$LAUNCH scripts/train.py --config "$CONFIG" \
    --data "$TRAIN" --eval-data "$VAL" --anneal-data "$ANNEAL" --eval-every "$EVAL_EVERY" \
    --tokenizer tokenizer/maxgpt-ultra.tokenizer.json --suite-dir data/bench --suite-every "$SUITE_EVERY" \
    --out "$RUN" --stop-file "$STOP" $PAUSE_ARGS &
PID=$!

# --- Watchdog ---------------------------------------------------------------------------------
# Progress is a new line in metrics.jsonl (every 10 steps, and at every evaluation). No line for
# MAXGPT_STALL_S seconds means the trainer hangs: ask it to stop, then kill it. A trainer that has
# written DONE or PAUSED and still has not exited after MAXGPT_EXIT_GRACE_S is killed too (its
# work is on disk). A job that finds the lock in other hands kills its trainer without a checkpoint.
STALL_S="${MAXGPT_STALL_S:-2700}"
EXIT_GRACE_S="${MAXGPT_EXIT_GRACE_S:-600}"
WATCH_EVERY="${MAXGPT_WATCH_EVERY:-60}"
KILL_WAIT="${MAXGPT_KILL_WAIT:-120}"
WD_FLAG="$RUN/.watchdog.$ME_ID"
rm -f "$WD_FLAG"
watchdog() {
    local now last quiet ended="" line strikes=0
    while kill -0 "$PID" 2>/dev/null; do
        sleep "$WATCH_EVERY"
        kill -0 "$PID" 2>/dev/null || break
        now="$(date +%s)"
        line="$(first_line "$LOCK/owner")"
        case "$line" in
            "$ME_KIND $ME_ID "*) strikes=0;;
            "") # the lock or its line cannot be read (a filesystem hiccup, or it was removed by hand): sign it again.
                # A missing line is never a reason to kill a trainer.
                mkdir "$LOCK" 2>/dev/null
                [ -n "$(first_line "$LOCK/owner")" ] || echo "$ME_LINE" > "$LOCK/owner" 2>/dev/null;;
            *)  strikes=$((strikes + 1))                    # another job's name, read twice in a row
                if [ "$strikes" -ge 2 ]; then
                    say "WATCHDOG: the lock of this run now belongs to another job ($line): killing this trainer without a checkpoint"
                    echo lost_lock > "$WD_FLAG"
                    kill -KILL "$PID" 2>/dev/null
                    break
                fi;;
        esac
        if [ -f "$RUN/DONE" ] || [ -f "$RUN/PAUSED" ]; then
            [ -n "$ended" ] || ended="$now"
            if [ $((now - ended)) -ge "$EXIT_GRACE_S" ]; then
                say "WATCHDOG: the trainer finished its work $((now - ended)) seconds ago and has not exited: killing it"
                echo exit_hang > "$WD_FLAG"
                kill -TERM "$PID" 2>/dev/null; sleep 5; kill -KILL "$PID" 2>/dev/null
                break
            fi
            continue
        fi
        last="$(mtime "$RUN/metrics.jsonl")"
        [ "$last" -lt "$T_START" ] && last="$T_START"
        quiet=$((now - last))
        if [ "$quiet" -ge "$STALL_S" ]; then
            say "WATCHDOG: no training progress for $quiet seconds: asking the trainer to stop, then killing it"
            echo stall > "$WD_FLAG"
            touch "$STOP"
            sleep "$KILL_WAIT"
            kill -TERM "$PID" 2>/dev/null; sleep 5; kill -KILL "$PID" 2>/dev/null
            break
        fi
    done
}
watchdog &
WD=$!

RC=0
while :; do                                     # `wait` returns early when a trapped signal arrives
    wait "$PID"; RC=$?
    kill -0 "$PID" 2>/dev/null || break
done
kill "$WD" 2>/dev/null
wait "$WD" 2>/dev/null
WHY="$(first_line "$WD_FLAG")"
rm -f "$WD_FLAG"
NEXT="$(first_line "$WAITING")"                 # who asked for the run, if anyone (the lock is released on exit)

if [ -f "$RUN/DONE" ]; then
    say "pretraining finished ($(cat "$RUN/DONE")). Queued links will exit on their own."
    exit 0
fi
if [ -f "$RUN/GRAD_HALT" ]; then
    say "stopped by the gradient watch; see $RUN/GRAD_HALT and NAIRR.md"
    exit 3
fi
if [ -f "$RUN/ANNEAL_MISSING" ]; then
    say "stopped at the decay start: the anneal shards are missing; see $RUN/ANNEAL_MISSING and NAIRR.md"
    exit 3
fi
if [ -f "$RUN/PAUSED" ] && { [ "$RC" -eq 0 ] || [ "$WHY" = exit_hang ]; }; then
    say "paused on purpose ($(cat "$RUN/PAUSED")). Queued links will exit on their own. The checkpoint to branch from is in $RUN/checkpoints."
    exit 0
fi
if [ "$WHY" = lost_lock ]; then
    say "this job lost the run's lock to another job and stopped without writing a checkpoint. Check that only one job trains $RUN."
    exit 7
fi

# The run is not finished and this link is ending. Did it get anywhere? Three links in a row that
# did not (a crash at start, a hang) stop the links from queueing more of themselves.
STEP1="$(ckpt_step)"; STEP1="${STEP1:-0}"
carry_on() {
    local strikes
    if [ "$STEP1" -gt "$STEP0" ]; then
        rm -f "$RUN/STRIKES"
    else
        strikes="$(first_line "$RUN/STRIKES")"; strikes=$(( ${strikes:-0} + 1 ))
        echo "$strikes" > "$RUN/STRIKES"
        if [ "$strikes" -ge "$MAX_STRIKES" ]; then
            [ -n "$REQUEUE" ] && say "$strikes links in a row ended without progress (still at step $STEP1): not queueing another. Fix the cause, delete $RUN/STRIKES, then queue a link by hand."
            return 0
        fi
    fi
    queue_again "" "to carry on from step $STEP1"
    if [ -n "$REQUEUE" ] && [ ! -e "$RUN/NOQUEUE" ]; then
        $REQUEUE --wake || true                   # links of other sizes that were waiting for a later look
    fi
    return 0
}

if [ "$WHY" = stall ]; then
    say "the trainer was stopped after $STALL_S seconds without progress. The log above shows where it hung; the next link resumes from the last checkpoint."
    carry_on
    exit 6
fi
if [ "$RC" -ne 0 ]; then
    say "the trainer exited with code $RC before finishing. Check the log above; the next link will try to resume."
    carry_on
    exit "$RC"
fi
if [ -n "$NEXT" ]; then
    say "link ended cleanly at step $STEP1: handing the run to $NEXT"
    queue_again "$RECHECK" "to look again later"
else
    say "link ended cleanly before the end of training (step $STEP0 to $STEP1); the next queued link resumes from the checkpoint"
    carry_on
fi
exit 0
