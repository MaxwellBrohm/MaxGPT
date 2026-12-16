#!/bin/bash
# Queue links of one training run on TAMU ACES, in several job sizes and lengths at once. From maxgpt-ultra/:
#
#     MAXGPT_PAUSE_AT_STEP=19072 bash slurm/aces/queue_run.sh -A <account> 1@0:55:00 1 2 4
#     bash slurm/aces/queue_run.sh --no-pause -A <account> 1 2 4          # a run that goes to its end
#     MAXGPT_PAUSE_AT_STEP=19072 bash slurm/aces/queue_run.sh -n -A <account> 1 2 4    # only print
#
# A link is asked for as <GPUs> (it gets the partition's two days) or as <GPUs>@<time limit>, the
# limit written the way sbatch takes it (minutes, H:M:S, D-H:M:S).
#
#     MAXGPT_PAUSE_AT_STEP=19072 bash slurm/aces/queue_run.sh --pvc -A <account> 8 4
#
# --pvc asks for Intel Data Center GPU Max cards (the pvc partition) instead of H100s. There are
# about a hundred of them and one is about a third as fast as an H100. Such a link trains the same
# run from configs/ultra_pvc.yaml and is named maxgpt-ultra-p<GPUs>. Measured on 3 and 4 Dec 2026,
# in tokens per second through the trainer (an H100 does 42,000):
#
#     cards   cores   tokens/s   worth of one card (hundredths of an H100)
#       1       1      12,900        31
#       2       2      23,350        28
#       4       4      45,200        27
#       8      16      66,000        20      (36,000 on 8 cores)
#
# --pvc also takes <GPUs>n<nodes>: one group spread over that many nodes whose cards are linked card to
# card (8n2 = 4 + 4 cards on two `xelink4` nodes, 8n4 = 2 + 2 + 2 + 2 on four `xelink2` nodes). Such a link
# trains from configs/ultra_pvc_nodes.yaml (the gradient in pieces of 512 MB; across nodes one piece of
# 4 GiB or more came back wrong), is named maxgpt-ultra-p<GPUs>n<nodes>, keeps its notes in the run folder
# under its own letters (RAN.n2p8 and the like), and counts each card as worth 26 for 4 + 4, 28 for 2 + 2
# and 23 for four nodes of two, which are not measured (MAXGPT_PVC_WEIGHT overrides): 2 + 2 linked cards
# on two nodes did 46,600 tokens per second, twice two cards on one node (5 Dec 2026), and 4 + 4 did
# 87,400 against 66,000 for eight cards on one node without a link (6 Dec 2026).
#
# MAXGPT_PVC_FEATURE=<Slurm feature> puts a link over several nodes on nodes of that kind instead of
# the linked ones (no_xelink: cards without a link, which then meet over the network only). Such a
# link is named maxgpt-ultra-p<GPUs>u<nodes>, keeps its notes under u<nodes>p, so it and a link over
# linked nodes are two kinds, and has to be told what one of its cards is worth (MAXGPT_PVC_WEIGHT):
# nothing about such nodes is measured in this file.
#
# The worth is what the links count with when they decide who trains (MAXGPT_GPU_WEIGHT in
# slurm/pretrain_chain.sbatch); MAXGPT_PVC_WEIGHT overrides it for every size. A link of eight
# cards gets two cores per card: next to the thread that feeds the card runs oneCCL's worker
# thread, and eight processes on eight cores ran at half speed (four on four did not).
# MAXGPT_PVC_CORES_PER_GPU overrides that; MAXGPT_CORES_PER_GPU is for H100 links only.
# A link of several Intel cards has to hold every Intel card of its node (oneCCL opens all of a
# node's cards and stops when one belongs to another job), so it is kept off every node that does
# not have exactly that many: 8 cards on an 8-card node, 4 on a 4-card node. That night six
# one-card jobs started within 25 seconds each, eleven four-card jobs within 30 seconds and three
# more after 24 to 38 minutes, and three eight-card jobs after 1, 7 and 53 minutes.
#
# Where the run stops has to be said, one way or the other: a run costs units for as long as it is
# allowed to go on. A link queued here also queues its own successors (it is handed this command
# as MAXGPT_REQUEUE, and its own limit as MAXGPT_TIME when that is not two days); --once queues
# links that do not.
#
# Why several kinds: ACES has about 20 H100s for everyone, and a job's place in line is its
# account's fair share. The job records of November and December 2026 show, for an account low in
# that order: a one-GPU job of twenty minutes starts within about three hours and one of an hour
# within about half a day, even on days when nothing longer starts at all (the scheduler fits a
# short job into a gap in front of a bigger one that is still waiting for its cards); a one-GPU
# job of two days starts in a lull, after hours on a quiet day and not for days on a busy one;
# a two-GPU job waits longer, and a long four-GPU job about two days at best. The
# run folder's lock (slurm/pretrain_chain.sbatch) lets only one job train at a time and hands the
# run to the job that can train it for longer, so the run uses whatever comes first and moves up
# when something better starts.
#
# Each kind has its own job name: maxgpt-ultra-g<GPUs> for a two-day link, and
# maxgpt-ultra-g<GPUs>-<minutes>m for any other limit. Run this again for more links.
#
# A second run on the same account needs names of its own, or its links and the first run's take
# each other for their own kind (one skips its successor because the other's waits, and --wake
# wakes both): put MAXGPT_NAME=<name> in front, next to MAXGPT_RUN, and the jobs are called
# <name>-p4 and so on. A link hands the name on to its successors.
#
# Cores: a job's place in the queue falls with the CPU-hours its account has used (GPUs do not
# count), so each GPU gets only the cores it needs. MAXGPT_CORES_PER_GPU (H100 links) and
# MAXGPT_MEM_G_PER_GPU override the defaults below; MAXGPT_TIME is the limit of a link asked for
# without one.
#
# MAXGPT_EXCLUDE names nodes that no link may run on, as a list with commas the way sbatch takes it
# (on 4 Dec 2026 the first card of one node hung on every operation; slurm/pretrain_chain.sbatch
# checks a job's cards before it takes a run over, but a job that never lands there loses nothing).
# A link hands on the list it has when it queues its successors, and it has read slurm/env.sh by
# then: a list that is to last is set in that file (slurm/aces/env.example.sh), where every link
# queued from then on gets it. A node added only to a waiting job (scontrol update ... ExcNodeList)
# is forgotten by the links that job queues: on 4 Dec 2026 two links lost a node that way.
#
# The links call this script themselves when MAXGPT_REQUEUE names it (slurm/pretrain_chain.sbatch):
#   MAXGPT_BEGIN=now+6hours   the new link may not start before then (a later look at a run in better hands)
#   MAXGPT_IF_NONE=1          skip a kind that already has a link waiting in the queue (with MAXGPT_BEGIN,
#                             that link's own start is moved to it, if it may not start yet)
#   --wake                    let every waiting link of this run start as soon as it can (no sizes needed)
# Neither touches a link that may already start: a new start would only keep it from nodes that come
# free in the meantime, and the age that ranks it would count from zero again (16 Dec 2026).
set -uo pipefail
ACCOUNT=""; DRY=""; WAKE=""; NOPAUSE=""; ONCE=""; PVC=""
while [ $# -gt 0 ]; do
    case "$1" in
        -A) ACCOUNT="${2:-}"; shift 2;;
        --pvc) PVC=1; shift;;
        -n|--dry-run) DRY=1; shift;;
        --wake) WAKE=1; shift;;
        --no-pause) NOPAUSE=1; shift;;
        --once) ONCE=1; shift;;
        *) break;;
    esac
done
ME="${USER:-$(id -un)}"
# The first part of every job name. A link finds the waiting links of its own kind by name, and --wake
# wakes by name, so a second run on the same account (a side run, a test) is given a name of its own.
NAME="${MAXGPT_NAME:-maxgpt-ultra}"
case "$NAME" in ''|*[!A-Za-z0-9_-]*) echo "MAXGPT_NAME must be letters, digits, - and _ only, not '$NAME'"; exit 2;; esac
# may_start JOBID: 0 the waiting job may already start, 1 its start is still ahead, 2 the scheduler does not say
may_start() {
    local from
    from="$(scontrol show job "$1" 2>/dev/null | sed -n 's/.* EligibleTime=\([0-9-]*T[0-9:]*\).*/\1/p' | tr -dc 0-9)"
    [ "${#from}" -eq 14 ] || return 2             # YYYYMMDDHHMMSS, so that two times compare as numbers
    [ "$from" -le "$(date +%Y%m%d%H%M%S)" ]
}
if [ -n "$WAKE" ]; then
    for id in $(squeue -h -u "$ME" -t PENDING -o "%i %j" 2>/dev/null | awk -v p="$NAME" '$2 ~ ("^" p "-[gp][0-9]+([nu][0-9]+)?(-[0-9]+m)?$") {print $1}'); do
        if may_start "$id"; then echo "link $id may start as soon as it can"; continue; fi
        if [ -n "$DRY" ]; then echo "would run: scontrol update JobId=$id StartTime=now"; continue; fi
        scontrol update JobId="$id" StartTime=now && echo "link $id may start as soon as it can"
    done
    [ $# -eq 0 ] && exit 0
fi
if [ -z "$ACCOUNT" ] || [ $# -eq 0 ]; then
    echo "usage: [MAXGPT_PAUSE_AT_STEP=<step>] bash slurm/aces/queue_run.sh [-n] [--no-pause] [--once] [--wake] [--pvc] -A <account> <GPUs>[n<nodes>][@<time limit>] ...   (GPUs: 1, 2, 4 or 8)"
    exit 2
fi
cd "$(dirname "$0")/../.." || exit 1
CORES="${MAXGPT_CORES_PER_GPU:-2}"
MEM="${MAXGPT_MEM_G_PER_GPU:-32}"
# The kind of card: the letter in the job name, the partition and resource asked for, and what
# the link is told about itself (its config, the worth of one card, the letter for its markers).
LETTER=g; GRES="gpu:h100"; PART=()
if [ -n "$PVC" ]; then
    LETTER=p; GRES="gpu:pvc"; PART=(-p pvc); MEM="${MAXGPT_MEM_G_PER_GPU:-24}"
fi
# Intel cards, by how many share a step (the table at the top of this file): the worth of one card
# in hundredths of an H100, and the cores each process needs.
pvc_weight() { case "$1" in 1) echo 31;; 2) echo 28;; 4) echo 27;; *) echo 20;; esac; }
pvc_cores() { case "$1" in 8) echo 2;; *) echo 1;; esac; }
# The same worth for one group over linked nodes, by cards in all and nodes: 4 + 4 cards did 87,400
# tokens per second (6 Dec 2026) and 2 + 2 did 46,600; four nodes of two are not measured.
pvc_nodes_weight() { case "$1n$2" in 8n2) echo 26;; 4n2) echo 28;; *) echo 23;; esac; }
is_count() { case "${1:-}" in ''|*[!0-9]*|0) return 1;; esac; return 0; }
TWO_DAYS="2-00:00:00"; TWO_DAYS_S=172800

# to_seconds LIMIT: a time limit as sbatch takes it (M, M:S, H:M:S, D-H, D-H:M, D-H:M:S) in seconds
to_seconds() {
    local t="$1" d=0 h=0 m=0 s=0 rest v
    case "$t" in ''|*[!0-9:-]*) return 1;; esac
    case "$t" in
        *-*) d="${t%%-*}"; rest="${t#*-}"
             case "$rest" in
                 *:*:*) h="${rest%%:*}"; rest="${rest#*:}"; m="${rest%%:*}"; s="${rest#*:}";;
                 *:*)   h="${rest%%:*}"; m="${rest#*:}";;
                 *)     h="$rest";;
             esac;;
        *:*:*) h="${t%%:*}"; rest="${t#*:}"; m="${rest%%:*}"; s="${rest#*:}";;
        *:*)   m="${t%%:*}"; s="${t#*:}";;
        *)     m="$t";;
    esac
    for v in "$d" "$h" "$m" "$s"; do case "$v" in ''|*[!0-9]*) return 1;; esac; done
    echo $(( 10#$d * 86400 + 10#$h * 3600 + 10#$m * 60 + 10#$s ))
}

# Every request is checked before anything is submitted.
# split_spec SPEC -> g (GPUs in all), nn (nodes), t (limit or ""), pn (GPUs on each node)
split_spec() {
    g="${1%%@*}"; t=""; case "$1" in *@*) t="${1#*@}";; esac
    nn=1; case "$g" in *n*) nn="${g#*n}"; g="${g%%n*}";; esac
    pn="$g"; is_count "$nn" && [ "$nn" -gt 1 ] && pn=$((g / nn))
    return 0
}
for spec in "$@"; do
    split_spec "$spec"
    case "$g" in 1|2|4|8) ;; *) echo "the GPU count must be 1, 2, 4 or 8 (a step is 64 micro-batches, shared equally): $spec"; exit 2;; esac
    if [ "$nn" != 1 ]; then
        [ -n "$PVC" ] || { echo "a link over several nodes is for the Intel cards (--pvc): $spec"; exit 2; }
        { is_count "$nn" && [ "$nn" -gt 1 ] && [ $((pn * nn)) -eq "$g" ] && { [ "$pn" = 2 ] || [ "$pn" = 4 ]; }; } || {
            echo "a link over several nodes is <GPUs>n<nodes> with 2 or 4 linked cards on each node (8n2, 8n4, 4n2): $spec"; exit 2; }
    fi
    case "$spec" in *@*) [ -n "$t" ] || { echo "no time limit after the @: $spec"; exit 2; };; esac
    t="${t:-${MAXGPT_TIME:-$TWO_DAYS}}"
    secs="$(to_seconds "$t")" && [ "$secs" -ge 600 ] && [ "$secs" -le "$TWO_DAYS_S" ] || {
        echo "the time limit must be between 10 minutes and two days, written as sbatch takes it (55, 0:55:00, 1-12:00:00): $spec"; exit 2; }
done
EXCLUDE="${MAXGPT_EXCLUDE:-}"
case "$EXCLUDE" in *[!A-Za-z0-9,_.-]*|,*|*,|*,,*) echo "MAXGPT_EXCLUDE must be node names with commas between them (ac089,ac090), not '$EXCLUDE'"; exit 2;; esac
is_count "$CORES" || { echo "MAXGPT_CORES_PER_GPU must be a whole number above 0, not '$CORES'"; exit 2; }
is_count "$MEM" || { echo "MAXGPT_MEM_G_PER_GPU must be a whole number above 0, not '$MEM'"; exit 2; }
if [ -n "$PVC" ]; then
    for v in MAXGPT_PVC_CORES_PER_GPU MAXGPT_PVC_WEIGHT; do
        [ -z "${!v:-}" ] || is_count "${!v}" || { echo "$v must be a whole number above 0, not '${!v}'"; exit 2; }
    done
fi
# Another kind of node for the links over several nodes (see the top of this file).
FEATURE="${MAXGPT_PVC_FEATURE:-}"; NK=n
if [ -n "$FEATURE" ]; then
    case "$FEATURE" in *[!A-Za-z0-9_]*) echo "MAXGPT_PVC_FEATURE must be one Slurm feature (no_xelink), not '$FEATURE'"; exit 2;; esac
    [ -n "${MAXGPT_PVC_WEIGHT:-}" ] || { echo "MAXGPT_PVC_FEATURE needs MAXGPT_PVC_WEIGHT beside it: what a card is worth on such nodes is not known here"; exit 2; }
    NK=u
fi
if [ -z "$NOPAUSE" ] && [ -z "${MAXGPT_PAUSE_AT_STEP:-}" ]; then
    echo "say where the run stops: put MAXGPT_PAUSE_AT_STEP=<step> in front (19072 is 20B tokens), or pass --no-pause to let it run to its end"
    exit 2
fi
# What a link queued here uses to queue its successors: this script again, with the same choices.
AGAIN="bash slurm/aces/queue_run.sh${NOPAUSE:+ --no-pause}${PVC:+ --pvc} -A $ACCOUNT"
[ -n "$ONCE" ] && AGAIN=""
for spec in "$@"; do
    split_spec "$spec"
    t="${t:-${MAXGPT_TIME:-$TWO_DAYS}}"
    secs="$(to_seconds "$t")"
    name="$NAME-$LETTER$g"; [ "$nn" -gt 1 ] && name="${name}$NK$nn"
    [ "$secs" -eq "$TWO_DAYS_S" ] || name="$name-$((secs / 60))m"
    # The job is told to stop this long before its limit: time for the step in hand and the last
    # checkpoint. A tenth of the limit, between 5 and 15 minutes.
    lead=$((secs / 10)); [ "$lead" -gt 900 ] && lead=900; [ "$lead" -lt 300 ] && lead=300
    if [ -n "${MAXGPT_IF_NONE:-}" ]; then
        have="$(squeue -h -u "$ME" -n "$name" -t PENDING -o %i 2>/dev/null | head -n 1)"
        if [ -n "$have" ]; then
            note=""
            if [ -n "${MAXGPT_BEGIN:-}" ]; then      # the link that waits is the next of its kind: it gets the start this one would have had
                may_start "$have"; case $? in
                    0) note=", and it keeps its place in line: it may start as soon as it can";;
                    1) if [ -n "$DRY" ]; then note=" (would run: scontrol update JobId=$have StartTime=$MAXGPT_BEGIN)"
                       elif scontrol update JobId="$have" StartTime="$MAXGPT_BEGIN"; then note=", and it may start from $MAXGPT_BEGIN"; fi;;
                    *) note=", and its start is left as it is: the scheduler does not say when that is";;
                esac
            fi
            echo "a $g-GPU link is already waiting (job $have): not queueing another$note"
            continue
        fi
    fi
    cores="$CORES"; card=(); where=()
    if [ -n "$PVC" ] && [ "$nn" -gt 1 ]; then     # one group over nn nodes with pn linked cards each
        cores="${MAXGPT_PVC_CORES_PER_GPU:-2}"
        card=(MAXGPT_CONFIG="${MAXGPT_PVC_NODES_CONFIG:-configs/ultra_pvc_nodes.yaml}" MAXGPT_GPU_WEIGHT="${MAXGPT_PVC_WEIGHT:-$(pvc_nodes_weight "$g" "$nn")}" MAXGPT_CARD_TAG="$NK${nn}p")
        where=(--nodes="$nn" --ntasks-per-node=1 --constraint="${FEATURE:-xelink$pn}")
    elif [ -n "$PVC" ]; then
        cores="${MAXGPT_PVC_CORES_PER_GPU:-$(pvc_cores "$g")}"
        card=(MAXGPT_CONFIG="${MAXGPT_PVC_CONFIG:-configs/ultra_pvc.yaml}" MAXGPT_GPU_WEIGHT="${MAXGPT_PVC_WEIGHT:-$(pvc_weight "$g")}" MAXGPT_CARD_TAG=p)
    fi
    cmd=(sbatch --parsable -A "$ACCOUNT" -J "$name" ${PART[@]+"${PART[@]}"} ${where[@]+"${where[@]}"} --gres="$GRES:$pn"
         --cpus-per-task="$((pn * cores))" --mem="$((32 + pn * MEM))G" -t "$t" --signal="B:USR1@$lead")
    off="$EXCLUDE"
    if [ -n "$PVC" ] && [ "$pn" -gt 1 ]; then     # only nodes with exactly pn Intel cards (see the top of this file)
        nodes="$(sinfo -p pvc -h -N -o "%N %G" 2>/dev/null | sort -u)"
        # Counted from what grep prints, not taken from the pipeline's exit status: as `echo "$nodes" | grep -q`,
        # grep left at its first match, the echo still writing behind it was cut off (SIGPIPE), and under
        # pipefail that read as "no such node" (now and then on a busy Mac, 6 Dec 2026).
        if [ "$(echo "$nodes" | grep -c "gpu:pvc:$pn\([^0-9]\|\$\)")" = 0 ]; then
            echo "no node with exactly $pn Intel cards is listed by sinfo: not queueing a $g-card link (a job that shares its node's cards cannot start its trainer)"
            exit 1
        fi
        other="$(echo "$nodes" | awk -v g="$pn" '{n = 0; if (match($2, /gpu:pvc:[0-9]+/)) {s = substr($2, RSTART, RLENGTH); sub(/.*:/, "", s); n = s + 0} if (n != g) print $1}' | paste -sd, -)"
        [ -n "$other" ] && off="$other${off:+,$off}"
    fi
    [ -n "$off" ] && cmd+=(--exclude="$off")
    [ -n "${MAXGPT_BEGIN:-}" ] && cmd+=(--begin="$MAXGPT_BEGIN")
    cmd+=(slurm/aces/pretrain.sbatch)
    if [ -n "$DRY" ]; then
        stop="${MAXGPT_PAUSE_AT_STEP:-}"; [ -n "$NOPAUSE" ] && stop=none
        echo "would run: MAXGPT_GPUS=$g MAXGPT_PAUSE_AT_STEP=$stop ${cmd[*]}"
        continue
    fi
    # Called from inside a job, the new job must not inherit that job's own facts (its id, its GPUs,
    # its temporary folder): every SLURM_ and SBATCH_ variable and the per-job ones are dropped.
    drop=(-u MAXGPT_BEGIN -u MAXGPT_IF_NONE -u MAXGPT_TIME -u MAXGPT_GPU_WEIGHT -u MAXGPT_CARD_TAG
          -u CUDA_VISIBLE_DEVICES -u GPU_DEVICE_ORDINAL -u ROCR_VISIBLE_DEVICES -u ZE_AFFINITY_MASK -u TMPDIR)
    [ -n "$PVC" ] || [ -z "${MAXGPT_CARD_TAG:-}" ] || drop+=(-u MAXGPT_CONFIG)   # asked for from an Intel-card link: its config is not ours
    for v in $(compgen -e); do case "$v" in SLURM_*|SBATCH_*) drop+=(-u "$v");; esac; done
    [ -n "$NOPAUSE" ] && drop+=(-u MAXGPT_PAUSE_AT_STEP)
    keep=(MAXGPT_GPUS="$g" MAXGPT_REQUEUE="$AGAIN" ${card[@]+"${card[@]}"})
    [ "$secs" -eq "$TWO_DAYS_S" ] || keep+=(MAXGPT_TIME="$t")      # so that its successors are of its own kind
    id="$(env "${drop[@]}" "${keep[@]}" "${cmd[@]}")" || { echo "sbatch failed for the $g-GPU link"; exit 1; }
    echo "queued a $g-GPU link: job ${id%%;*} ($name, limit $t, $((g * cores)) cores${MAXGPT_BEGIN:+, not before $MAXGPT_BEGIN})"
done
