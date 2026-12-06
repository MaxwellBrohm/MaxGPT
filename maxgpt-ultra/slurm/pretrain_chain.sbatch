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
# Jobs of different sizes and lengths may be queued for the same run (on a busy cluster a one-hour
# one-GPU job starts within hours, a two-day one within days, a four-GPU job hardly ever;
# slurm/aces/queue_run.sh submits one of each). The run folder holds a lock, so only one of them
# trains at a time, and the run goes to the job that can train it for longer without ever going
# to a slower one early: each job is measured by its GPUs times the seconds left of its time
# limit, and a job that has at least the speed of the one that is training and can give half as
# much again (and at least MAXGPT_RENEW_GAIN seconds more, default 900) asks it to checkpoint and
# hand over. So a long job takes over from a short one of no more speed, a big one from a small
# one, and a job of the same kind renews the run once the one in charge is a third of the way
# through its limit. A job with less speed never asks: when the one in charge ends within
# MAXGPT_WAIT_END seconds (default 1800) it stays and takes the run the moment that job has
# finished by itself, and otherwise it exits at once and comes back for that moment. A job that
# does not know its limit (outside Slurm) falls back to: the bigger job wins. Speed is the
# number of GPUs times MAXGPT_GPU_WEIGHT, the worth of one of the job's GPUs in hundredths of the
# fastest kind (default 100; an Intel Max 1100 beside H100s is 31 alone and 20 as one of eight),
# so eight slow cards are not taken for more than four fast ones. The step count, the schedule
# and the data read are the same for every GPU count, so the run does not notice a change. A
# watchdog stops a trainer that has gone silent, so a hung process cannot burn the rest of the
# time limit.
#
# Before a job asks a working trainer to stop it shows that it can train: MAXGPT_PREFLIGHT, when
# set, is a command that must succeed, and with MAXGPT_DRYRUN_STEPS above 0 a job with several GPUs
# first runs the trainer for that many steps in a folder of its own, unless a job of its size has
# trained this run before (RAN.g<GPUs> in the run folder). A job that took the run over and then
# got nowhere leaves NO_TAKEOVER.g<GPUs>, which keeps jobs of that size from asking again. The "g"
# in those names is MAXGPT_CARD_TAG, one letter per kind of card.
#
# With MAXGPT_REQUEUE set (a command that queues one link when a GPU count is appended; on ACES
# "bash slurm/aces/queue_run.sh -A <account>", which queue_run.sh hands to every link it queues;
# the command is split at spaces and run from the repository root) the links keep the queue stocked themselves: a link
# that knows its time limit queues its successor when it starts, parked until the moment it could
# take over; a link that stops at its limit queues one too; and a link that finds the run in better
# hands queues itself again for the moment a link like it would be of use (never later than
# MAXGPT_RECHECK, default now+6hours), so there is always something to fall back on. Nothing is
# queued once the run is finished, paused or halted, when the file NOQUEUE is in the run folder, or
# after three links in a row that made no progress.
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
if [ -n "${SLURM_JOB_ID:-}" ]; then
    if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
        HAVE="$(echo "$CUDA_VISIBLE_DEVICES" | tr ',' '\n' | grep -c .)"
    else                                        # cards that are not NVIDIA's (Intel GPUs): Slurm's own count
        case "${SLURM_GPUS_ON_NODE:-}" in ''|*[!0-9]*|0) ;; *) HAVE="$SLURM_GPUS_ON_NODE";; esac
    fi
fi
# A job over several nodes (Intel cards linked card to card, slurm/aces/queue_run.sh <GPUs>n<nodes>): the
# count above is this node's, every node has as many, and the job's GPUs are all of them.
NODES=1
if [ -n "${SLURM_JOB_ID:-}" ]; then
    case "${SLURM_JOB_NUM_NODES:-}" in ''|*[!0-9]*|0|1) ;; *) NODES="$SLURM_JOB_NUM_NODES";; esac
fi
[ -n "$HAVE" ] && [ "$NODES" -gt 1 ] && HAVE=$((HAVE * NODES))
GPUS="${MAXGPT_GPUS:-${HAVE:-4}}"
if [ -n "$HAVE" ] && [ "$GPUS" != "$HAVE" ]; then
    say "MAXGPT_GPUS is $GPUS but this job was given $HAVE GPU(s): using $HAVE"
    GPUS="$HAVE"
fi
SPEC="$GPUS"                                    # what a successor of this job is asked for (slurm/aces/queue_run.sh)
NODES_NOTE=""
if [ "$NODES" -gt 1 ]; then
    # One group over all the nodes: srun starts slurm/node_launch.sh on each, and that starts the
    # node's processes, which meet at a port of this node. The trial (ready_to_take_over) meets at
    # the next port, so it never waits for a meeting point the run itself has just closed.
    SPEC="${GPUS}n$NODES"; NODES_NOTE=" on $NODES nodes (${SLURM_JOB_NODELIST:-?})"
    NODE_SRUN="srun --nodes=$NODES --ntasks=$NODES --ntasks-per-node=1 --cpus-per-task=${SLURM_CPUS_PER_TASK:-1} --input=none"
    PORT0=$(( 21000 + ${SLURM_JOB_ID:-$$} % 9000 ))
    MULTI="$NODE_SRUN --kill-on-bad-exit=1 bash slurm/node_launch.sh $((GPUS / NODES)) $NODES"
    LAUNCH="${MAXGPT_LAUNCH:-$MULTI $(hostname -s):$PORT0 run-${SLURM_JOB_ID:-$$}}"
    DRY_LAUNCH="${MAXGPT_LAUNCH:-$MULTI $(hostname -s):$((PORT0 + 1)) trial-${SLURM_JOB_ID:-$$}}"
else
    LAUNCH="${MAXGPT_LAUNCH:-python -m torch.distributed.run --nnodes=1 --rdzv-backend=c10d --rdzv-endpoint=127.0.0.1:0 --nproc_per_node=$GPUS}"
    DRY_LAUNCH="$LAUNCH"
fi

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
    say "To continue the same run: put a later step (or the word none) in $RUN/PAUSE_AT, or submit without MAXGPT_PAUSE_AT_STEP, and delete $RUN/PAUSED."
    exit 0
fi
PAUSE="${MAXGPT_PAUSE_AT_STEP:-}"               # stop on purpose at this step, for example 19072 (20B tokens)
# $RUN/PAUSE_AT, when it is there, takes the place of that setting for every link that starts from
# then on: one line with a step, or the word none for a run that goes to its end. It is how the
# stopping point of a run is moved when its links are already queued (each link hands its own
# setting on to its successors, so the queue alone would keep the old step for ever). A link that
# is training keeps the step it started with: `touch $RUN/STOP` ends it cleanly, and the links
# that follow read the file.
if [ -f "$RUN/PAUSE_AT" ]; then
    p="$(head -n 1 "$RUN/PAUSE_AT" 2>/dev/null | tr -d '\r')"
    p="${p#"${p%%[![:space:]]*}"}"; p="${p%"${p##*[![:space:]]}"}"      # without the blanks around it
    case "$p" in
        none) PAUSE="";;
        ''|*[!0-9]*|0*) say "PAUSE_AT in $RUN holds '$p', which is neither a step nor the word none: keeping ${PAUSE:-no pause step}";;
        *) PAUSE="$p";;
    esac
fi
PAUSE_ARGS=""
[ -n "$PAUSE" ] && PAUSE_ARGS="--pause-at-step $PAUSE"

STOP="$RUN/STOP"

# --- One trainer per run, and the bigger job wins ---------------------------------------------
# $RUN/LOCK is a folder (mkdir either makes it or fails, also on a shared filesystem) holding one
# line: who trains this run ("slurm <job id>" or, outside Slurm, "pid <process id>"), with how many
# GPUs, on which host, since when, until when (the end of its time limit as Unix time, 0 when
# unknown), and what one of its GPUs is worth (MAXGPT_GPU_WEIGHT). $RUN/WAITING holds the same line for a job that has asked for the run and is waiting
# for the hand-over.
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
RENEW_GAIN="${MAXGPT_RENEW_GAIN:-900}"          # a take-over must add at least this many seconds of training (per GPU)
WAIT_END="${MAXGPT_WAIT_END:-1800}"             # a job with less speed stays and waits when the one in charge ends within this many seconds
MIN_LOOK="${MAXGPT_MIN_LOOK:-300}"              # a link that leaves is not followed by another look sooner than this
PREFLIGHT="${MAXGPT_PREFLIGHT:-}"               # a command that must succeed before this job asks a working trainer to stop
[ "$NODES" -gt 1 ] && [ -n "$PREFLIGHT" ] && PREFLIGHT="$NODE_SRUN $PREFLIGHT"   # on every node of the job
DRYRUN_STEPS="${MAXGPT_DRYRUN_STEPS:-0}"        # steps of the trial a job with several GPUs runs first (0: no trial)
DRYRUN_TIMEOUT="${MAXGPT_DRYRUN_TIMEOUT:-2400}" # the trial includes the compile of the first step
KILL_WAIT="${MAXGPT_KILL_WAIT:-120}"            # seconds between asking a process to end and killing it
WEIGHT="${MAXGPT_GPU_WEIGHT:-100}"              # the worth of one of this job's GPUs, in hundredths of the fastest kind of card
case "$WEIGHT" in ''|*[!0-9]*|0) WEIGHT=100;; esac
TAG="${MAXGPT_CARD_TAG:-g}"                     # the letter for this job's kind of card in RAN.<tag><GPUs> and its kin
ASKED=""                                        # the job this one has asked to stop ("slurm <id>" or "pid <id>"), once it has
STAYS=""                                        # the job whose own end this one is waiting for, once it has said so
CHECKED=""                                      # set once MAXGPT_PREFLIGHT has passed for this job outside a hand-over
READY=""                                        # set once this job has shown that it can train (ready_to_take_over)
TOOK_OVER=""                                    # set when this job got the run from a trainer it asked to stop
DRY_PID=""

# How long this job can still train. DEADLINE is the second (Unix time) at which its time limit
# ends and LIMIT_S the whole limit of a job like it; 0 when unknown. Slurm gives both
# (SLURM_JOB_END_TIME and SLURM_JOB_START_TIME); MAXGPT_LIMIT_S (seconds from now) stands in
# anywhere else, and in the tests.
is_num() { case "${1:-}" in ''|*[!0-9]*) return 1;; esac; return 0; }
DEADLINE=0; LIMIT_S=0
if is_num "${MAXGPT_LIMIT_S:-}" && [ "$MAXGPT_LIMIT_S" -gt 0 ]; then
    LIMIT_S="$MAXGPT_LIMIT_S"; DEADLINE=$(( $(date +%s) + LIMIT_S ))
elif is_num "${SLURM_JOB_END_TIME:-}" && [ "$SLURM_JOB_END_TIME" -gt 0 ]; then
    DEADLINE="$SLURM_JOB_END_TIME"
    if is_num "${SLURM_JOB_START_TIME:-}" && [ "$SLURM_JOB_START_TIME" -lt "$DEADLINE" ]; then
        LIMIT_S=$((DEADLINE - SLURM_JOB_START_TIME))
    fi
fi
ME_LINE="$ME_KIND $ME_ID $GPUS $(hostname) $(date +%s) $DEADLINE $WEIGHT"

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

# units G WEIGHT -> what a job's GPUs come to: the count times the worth of one (100 when not given).
units() {
    local g="${1:-0}" w="${2:-100}"
    is_num "$g" || g=0
    case "$w" in ''|*[!0-9]*|0) w=100;; esac
    echo $(( g * w ))
}

# takes_over G DEADLINE WEIGHT -> 0 when this job should ask a job with G GPUs (each worth
# WEIGHT), and that deadline, for the run. Each is measured by what it can still give the run:
# GPUs times their worth times seconds left. This job asks when its GPUs come to at least as much
# as the other's (a job with less speed never stops a faster one, however long it could go on
# itself: see waits_for_end), it can give half as much again as the other, and at least
# RENEW_GAIN seconds of its own GPUs more (a restart has to pay for itself). When a deadline is
# unknown, the job whose GPUs come to more wins.
takes_over() {
    local hd="${2:-0}" now mine theirs me them
    [ -e "$RUN/NO_TAKEOVER.$TAG$GPUS" ] && return 1
    me="$(units "$GPUS" "$WEIGHT")"; them="$(units "${1:-0}" "${3:-100}")"
    is_num "$hd" || hd=0
    if [ "$DEADLINE" -gt 0 ] && [ "$hd" -gt 0 ]; then
        [ "$me" -ge "$them" ] || return 1
        now="$(date +%s)"
        mine=$(( me * (DEADLINE - now) )); theirs=$(( them * (hd - now) ))
        [ "$theirs" -lt 0 ] && theirs=0
        [ "$mine" -ge $(( theirs + me * RENEW_GAIN )) ] && [ $(( mine * 2 )) -ge $(( theirs * 3 )) ]
        return
    fi
    [ "$me" -gt "$them" ]
}

# waits_for_end G DEADLINE WEIGHT -> 0 when this job should stay and wait for a job with G GPUs
# (each worth WEIGHT) and that deadline to finish by itself: that job has more speed, so it is
# not asked to stop; it ends within WAIT_END seconds (and is not that long overdue); and this job
# can then go on for at least RENEW_GAIN seconds more.
waits_for_end() {
    local hd="${2:-0}" now me them
    me="$(units "$GPUS" "$WEIGHT")"; them="$(units "${1:-0}" "${3:-100}")"
    is_num "$hd" || hd=0
    { [ "$DEADLINE" -gt 0 ] && [ "$hd" -gt 0 ] && [ "$me" -lt "$them" ]; } || return 1
    now="$(date +%s)"
    [ $((hd - now)) -le "$WAIT_END" ] && [ $((now - hd)) -le "$WAIT_END" ] && [ $((DEADLINE - hd)) -ge "$RENEW_GAIN" ]
}

# past_waiter G WEIGHT -> 0 when this job need not give way to a waiting job with G GPUs (each
# worth WEIGHT) although it could not take the run from that job: the waiting job has less speed
# than the one in charge, so it only waits for that one's end, and this job could ask the one in
# charge for the run now (a link of the same kind that comes to renew it, for one).
past_waiter() {
    local wg="${1:-0}" ww="${2:-100}" line
    line="$(first_line "$LOCK/owner")"
    [ -n "$line" ] || return 1
    set -- $line
    [ "$(units "$wg" "$ww")" -lt "$(units "${3:-0}" "${7:-100}")" ] && takes_over "${3:-0}" "${6:-0}" "${7:-100}"
}

# next_look G DEADLINE WEIGHT -> a begin time for the next link like this one, given the job that
# has the run: the moment such a link could take over (takes_over, solved for the other's time
# left) or, for a link with less speed, the moment it would stay and wait for the other's end
# (waits_for_end); not sooner than MIN_LOOK seconds and not later than RECHECK.
next_look() {
    local hd="${2:-0}" now left a b x me them
    me="$(units "$GPUS" "$WEIGHT")"; them="$(units "${1:-0}" "${3:-100}")"
    is_num "$hd" || hd=0
    if [ "$LIMIT_S" -le 0 ] || [ "$hd" -le 0 ] || [ "$them" -le 0 ] || [ -e "$RUN/NO_TAKEOVER.$TAG$GPUS" ]; then
        echo "$RECHECK"; return 0
    fi
    now="$(date +%s)"; left=$((hd - now))
    a=$(( me * (LIMIT_S - RENEW_GAIN) / them )); [ "$a" -lt 0 ] && a=0   # the other's time left at which the first test passes
    b=$(( 2 * me * LIMIT_S / (3 * them) ))                                # and the second
    [ "$b" -lt "$a" ] && a="$b"
    if [ "$me" -lt "$them" ]; then                                        # less speed: the time left at which this link would stay,
        a="$WAIT_END"                                                     # and no early look at a job that is long past its own deadline
        [ $((0 - left)) -gt "$WAIT_END" ] && { echo "$RECHECK"; return 0; }
    fi
    x=$((left - a)); [ "$x" -lt "$MIN_LOOK" ] && x="$MIN_LOOK"
    if [ "$x" -ge "$RECHECK_S" ]; then echo "$RECHECK"; else echo "now+$(( (x + 59) / 60 ))minutes"; fi
    return 0
}

# seconds in a begin time of the form now+<count><unit>; 21600 for anything else
begin_seconds() {
    local s="${1#now+}" n u
    [ "$s" != "$1" ] || { echo 21600; return 0; }
    n="${s%%[!0-9]*}"; u="${s#$n}"
    is_num "$n" || { echo 21600; return 0; }
    case "$u" in
        ""|s|sec|second|seconds) echo "$n";;
        m|min|minute|minutes) echo $((n * 60));;
        h|hour|hours) echo $((n * 3600));;
        d|day|days) echo $((n * 86400));;
        w|week|weeks) echo $((n * 604800));;
        *) echo 21600;;
    esac
    return 0
}

# a few words for the log on what the two jobs can still give the run
lease_note() {
    local hd="${2:-0}" now theirs me them
    if [ -e "$RUN/NO_TAKEOVER.$TAG$GPUS" ]; then
        echo " (NO_TAKEOVER.$TAG$GPUS is there: a $GPUS-GPU job that took this run over got nowhere. Delete the file once the cause is fixed)"
        return 0
    fi
    me="$(units "$GPUS" "$WEIGHT")"; them="$(units "${1:-0}" "${3:-100}")"
    is_num "$hd" || hd=0
    if [ "$DEADLINE" -gt 0 ] && [ "$hd" -gt 0 ]; then                # in minutes of one full-speed GPU
        now="$(date +%s)"; theirs=$(( them * (hd - now) )); [ "$theirs" -lt 0 ] && theirs=0
        echo " (it can still train for $(( (theirs + 3000) / 6000 )) GPU-minutes, this job for $(( (me * (DEADLINE - now) + 3000) / 6000 )))"
    fi
    return 0
}

# ready_to_take_over -> 0 when this job has shown that it can train. Run once, before a working
# trainer is asked to stop: MAXGPT_PREFLIGHT must succeed, and a job with several GPUs, when no
# job of its size has trained this run yet, runs the trainer for DRYRUN_STEPS steps in a folder of
# its own (a fresh model on the same data: it proves the launcher, the cards and the checkpoint
# write, and touches nothing of the run).
ready_to_take_over() {
    local dry t0 rc step
    if [ -n "$PREFLIGHT" ] && ! $PREFLIGHT; then
        say "the check before a hand-over failed ($PREFLIGHT): this job leaves the trainer in charge alone"
        return 1
    fi
    { [ "$DRYRUN_STEPS" -gt 0 ] && [ "$GPUS" -gt 1 ] && [ ! -e "$RUN/RAN.$TAG$GPUS" ]; } || return 0
    dry="$RUN/.dryrun.$ME_ID"
    rm -rf "$dry"; mkdir -p "$dry"
    say "no $GPUS-GPU job has trained this run yet: trying the trainer for $DRYRUN_STEPS steps in $dry before anyone is asked to stop"
    $DRY_LAUNCH scripts/train.py --config "$CONFIG" --data "$TRAIN" --out "$dry" --max-steps "$DRYRUN_STEPS" &
    DRY_PID=$!; t0="$(date +%s)"
    while kill -0 "$DRY_PID" 2>/dev/null; do
        if [ $(( $(date +%s) - t0 )) -ge "$DRYRUN_TIMEOUT" ]; then
            say "the trial did not finish within $DRYRUN_TIMEOUT seconds: stopping it"
            kill -TERM "$DRY_PID" 2>/dev/null; sleep "$KILL_WAIT"; kill -KILL "$DRY_PID" 2>/dev/null
            break
        fi
        sleep "$HANDOFF_POLL"
    done
    wait "$DRY_PID" 2>/dev/null; rc=$?; DRY_PID=""
    step="$(sed -n 's/.*"step": *\([0-9][0-9]*\).*/\1/p' "$dry/checkpoints/latest.json" 2>/dev/null | head -n 1)"
    rm -rf "$dry"
    if [ "$rc" -eq 0 ] && [ "${step:-0}" -ge "$DRYRUN_STEPS" ]; then
        say "the trial passed ($(( $(date +%s) - t0 )) seconds)"
        rm -f "$RUN/TRIAL_FAILED.$TAG$GPUS"
        return 0
    fi
    say "the trial failed (exit code $rc, checkpoint step ${step:-none}): this job leaves the trainer in charge alone. The trial's output is above."
    echo "$(date '+%F %T') $ME_KIND $ME_ID: exit code $rc, checkpoint step ${step:-none}" > "$RUN/TRIAL_FAILED.$TAG$GPUS"
    return 1
}

acquire_run() {
    local t0 line kind id g hd w st mins blank=0 silent=0
    t0="$(date +%s)"
    while :; do
        # another job is already waiting for this run: it goes first, unless this one would take the run from it too
        line="$(first_line "$WAITING")"
        if [ -n "$line" ]; then
            set -- $line; kind="${1:-}"; id="${2:-}"; g="${3:-0}"; hd="${6:-0}"; w="${7:-100}"
            if [ "$kind $id" != "$ME_KIND $ME_ID" ]; then
                alive "$kind" "$id"; st=$?
                if [ "$st" -eq 1 ]; then
                    rm -f "$WAITING"
                elif ! takes_over "$g" "$hd" "$w" && ! past_waiter "$g" "$w"; then
                    say "$kind $id ($g GPU(s)) is waiting to take over this run; this job has $GPUS: nothing to do"
                    queue_again "$(next_look "$g" "$hd" "$w")" "to look again later"
                    exit 0
                fi
            fi
        fi
        if mkdir "$LOCK" 2>/dev/null; then
            echo "$ME_LINE" > "$LOCK/owner"
            [ -n "$ASKED" ] && TOOK_OVER=1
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
        set -- $line; kind="${1:-}"; id="${2:-}"; g="${3:-0}"; hd="${6:-0}"; w="${7:-100}"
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
        if [ -n "$ASKED" ] && [ "$kind $id" != "$ASKED" ]; then     # the run changed hands while this job waited: its request was to the other job
            rm -f "$STOP"
            case "$(first_line "$WAITING")" in "$ME_KIND $ME_ID "*) rm -f "$WAITING";; esac
            ASKED=""
        fi
        # The question is asked once. While this job waits for the hand-over the answer is not looked at again:
        # the seconds that pass count against the job with more GPUs, and a job that has asked must not walk away.
        if [ -z "$ASKED" ] && ! takes_over "$g" "$hd" "$w" && waits_for_end "$g" "$hd" "$w"; then
            if [ -z "$CHECKED" ] && [ -n "$PREFLIGHT" ]; then          # a job that stays must be able to train when its turn comes
                if ! $PREFLIGHT; then
                    say "the check of this job's cards failed ($PREFLIGHT): not staying for the end of $kind $id"
                    queue_again "$RECHECK" "to try again later"
                    exit 8
                fi
                CHECKED=1
            fi
            if [ "$STAYS" != "$kind $id" ]; then  # said once per job in charge; the others are told through WAITING, as by a job that asked
                STAYS="$kind $id"; mins=$(( (hd - $(date +%s) + 59) / 60 )); [ "$mins" -lt 0 ] && mins=0
                say "$kind $id is training this run on $g GPU(s) and its time ends in $mins minute(s); this job has $GPUS: staying to take the run when it has finished (it is not asked to stop)"
                echo "$ME_LINE" > "$WAITING"
            fi
            sleep "$HANDOFF_POLL"
            continue
        fi
        if [ -z "$ASKED" ] && ! takes_over "$g" "$hd" "$w"; then
            say "$kind $id is training this run on $g GPU(s); this job has $GPUS: nothing to do$(lease_note "$g" "$hd" "$w")"
            queue_again "$(next_look "$g" "$hd" "$w")" "to look again later"
            exit 0
        fi
        if [ -z "$READY" ]; then                 # first this job shows that it can train (ready_to_take_over)
            READY=1
            if ! ready_to_take_over; then
                queue_again "$RECHECK" "to try again later"
                exit 8
            fi
            continue                             # that can take minutes: look at the run afresh
        fi
        if [ -z "$ASKED" ]; then
            say "$kind $id is training this run on $g GPU(s); this job has $GPUS: asking it to checkpoint and hand over$(lease_note "$g" "$hd" "$w")"
            echo "$ME_LINE" > "$WAITING"
            ASKED="$kind $id"; t0="$(date +%s)"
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
RECHECK_S="$(begin_seconds "$RECHECK")"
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
    if MAXGPT_BEGIN="$1" MAXGPT_IF_NONE=1 $REQUEUE "$SPEC"; then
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
trap 'say "signal received while waiting for the run: leaving"; [ -n "$ASKED" ] && rm -f "$STOP"; [ -n "$DRY_PID" ] && kill "$DRY_PID" 2>/dev/null; rm -rf "$RUN/.dryrun.$ME_ID"; exit 143' USR1 TERM
acquire_run
STEP0="$(ckpt_step)"; STEP0="${STEP0:-0}"        # where this link picks the run up

# A job that found the run free has not shown yet that its cards answer (ready_to_take_over runs
# only before a hand-over), and a card that hangs would cost the run 45 minutes here, until the
# watchdog. So the same check comes first, and a job that fails it leaves the run to the others.
# It does not wake them: were the check to fail everywhere, every link would start at once, fail
# and wake the rest again.
if [ -z "$READY" ] && [ -z "$CHECKED" ] && [ -n "$PREFLIGHT" ] && ! $PREFLIGHT; then
    say "the check of this job's cards failed ($PREFLIGHT): not training on $(hostname). The run is left free for another link."
    queue_again "$RECHECK" "to try again later"
    exit 8                                       # the lock goes with the job (release_run, on EXIT)
fi

rm -f "$STOP"                                   # a stop request left over from the previous link, or from the hand-over
trap 'say "time limit near: asking the trainer to checkpoint and stop"; touch "$STOP"' USR1
trap 'say "TERM received: asking the trainer to checkpoint and stop"; touch "$STOP"' TERM

say "starting on $(hostname) with $GPUS GPU(s)$NODES_NOTE, config $CONFIG, commit $(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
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
WD_FLAG="$RUN/.watchdog.$ME_ID"
rm -f "$WD_FLAG"
watchdog() {
    local now last quiet ended="" line strikes=0 s
    while kill -0 "$PID" 2>/dev/null; do
        sleep "$WATCH_EVERY"
        kill -0 "$PID" 2>/dev/null || break
        now="$(date +%s)"
        if [ ! -e "$RUN/RAN.$TAG$GPUS" ]; then   # a checkpoint past the one this link began from: a job of this size can train the run
            s="$(ckpt_step)"; [ "${s:-0}" -gt "$STEP0" ] && : > "$RUN/RAN.$TAG$GPUS"
        fi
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

# A link that knows when it must stop puts its successor in line now, parked until the moment a
# link like it could take over (next_look): the run is then renewed in the first opening after
# that, and a link that is killed without a word is still followed. Not after a link that got
# nowhere: then the next one first has to show that it trains.
if [ -n "$REQUEUE" ] && [ "$DEADLINE" -gt 0 ] && [ ! -e "$RUN/STRIKES" ]; then
    queue_again "$(next_look "$GPUS" "$DEADLINE" "$WEIGHT")" "to take the run over later"
fi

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
STEP1="$(ckpt_step)"; STEP1="${STEP1:-0}"
if [ "$STEP1" -gt "$STEP0" ]; then               # this link trained: a job of its size can, whatever was noted before
    : > "$RUN/RAN.$TAG$GPUS"; rm -f "$RUN/NO_TAKEOVER.$TAG$GPUS"
fi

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
carry_on() {
    local strikes
    if [ "$STEP1" -gt "$STEP0" ]; then
        rm -f "$RUN/STRIKES"
    else
        if [ -n "$TOOK_OVER" ]; then
            echo "$(date '+%F %T') $ME_KIND $ME_ID took the run over at step $STEP0 and ended without progress" > "$RUN/NO_TAKEOVER.$TAG$GPUS"
            say "this job took the run over from a working trainer and got nowhere: NO_TAKEOVER.$TAG$GPUS now keeps $GPUS-GPU jobs from asking for it again. Delete the file once the cause is fixed."
        fi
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
    set -- $NEXT                                  # its GPUs and its deadline say when a link like this one is of use again
    queue_again "$(next_look "${3:-0}" "${6:-0}" "${7:-100}")" "to look again later"
else
    say "link ended cleanly before the end of training (step $STEP0 to $STEP1); the next queued link resumes from the checkpoint"
    carry_on
fi
exit 0
