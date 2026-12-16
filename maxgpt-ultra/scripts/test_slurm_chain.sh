#!/bin/bash
# Tests slurm/pretrain_chain.sbatch under plain bash with a stand-in for the training launcher.
# Run from maxgpt-ultra/:  bash scripts/test_slurm_chain.sh
set -u
# Start from a clean slate: settings exported by slurm/env.sh in the calling shell (MAXGPT_DATA and
# friends) would otherwise leak into the script under test and change its defaults.
for v in $(env | sed -n 's/^\(MAXGPT_[A-Za-z0-9_]*\)=.*/\1/p'); do unset "$v"; done
unset SLURM_SUBMIT_DIR STAGE FAKE_MODE 2>/dev/null
cd "$(dirname "$0")/.." || exit 1
SCRIPT="$PWD/slurm/pretrain_chain.sbatch"
T="$(mktemp -d /tmp/mgu_chain_XXXXXX)"
fail() { echo "FAIL: $*"; exit 1; }

# The stand-in launcher: finds --out and --stop-file in its arguments and acts out FAKE_MODE.
cat > "$T/fake_launch.sh" <<'FAKE'
#!/bin/bash
out=""; stop=""; all=" $* "
while [ $# -gt 0 ]; do
    case "$1" in --out) out="$2"; shift;; --stop-file) stop="$2"; shift;; esac
    shift
done
case "$all" in *" --max-steps "*)       # the trial a job runs in a folder of its own before it asks for a hand-over
    echo "$all" >> "${DRY_LOG:-/dev/null}"
    [ -n "${DRY_LOG:-}" ] && echo $$ > "$DRY_LOG.pid"
    case "${FAKE_DRY:-ok}" in
        ok)     mkdir -p "$out/checkpoints"; echo '{"path": "ckpt.pt", "step": 2}' > "$out/checkpoints/latest.json"; exit 0;;
        slow)   for _ in $(seq 1 $(( ${FAKE_DRY_SECS:-4} * 10 ))); do sleep 0.1; done
                mkdir -p "$out/checkpoints"; echo '{"path": "ckpt.pt", "step": 2}' > "$out/checkpoints/latest.json"; exit 0;;
        late)   mkdir -p "$out/checkpoints"; echo '{"path": "ckpt.pt", "step": 2}' > "$out/checkpoints/latest.json"; exit 3;;
        short)  mkdir -p "$out/checkpoints"; echo '{"path": "ckpt.pt", "step": 1}' > "$out/checkpoints/latest.json"; exit 0;;
        nockpt) exit 0;;
        fail)   exit 1;;
        hang)   trap '' TERM; for _ in $(seq 1 300); do sleep 0.1; done; exit 9;;
    esac;;
esac
echo "invoked" >> "$out/LAUNCHED"
echo "$all" > "$out/ARGS"
cp "$out/LOCK/owner" "$out/OWNER_SEEN" 2>/dev/null       # the lock line as the trainer finds it
[ -n "${FAKE_STEP:-}" ] && { mkdir -p "$out/checkpoints"; echo "{\"path\": \"ckpt.pt\", \"step\": $FAKE_STEP}" > "$out/checkpoints/latest.json"; }
[ -e "$stop" ] && echo "stale" >> "$out/STALE_STOP_SEEN"
case "${FAKE_MODE:-finish}" in
    finish) echo '{"step": 5, "total_steps": 5}' > "$out/DONE"; exit 0;;
    paused) echo '{"step": 7, "pause_at_step": 7}' > "$out/PAUSED"; exit 0;;
    halt)   echo '{"event": "grad_halt"}' > "$out/GRAD_HALT"; exit 0;;
    crash)  exit 7;;
    pause)  for _ in $(seq 1 200); do [ -e "$stop" ] && exit 0; sleep 0.1; done; exit 9;;
    train)  # logs progress until asked to stop, as a healthy trainer does
            for _ in $(seq 1 300); do [ -e "$stop" ] && exit 0; echo '{"step": 1}' >> "$out/metrics.jsonl"; sleep 0.1; done; exit 9;;
    stubborn) # logs progress and ignores the stop request for FAKE_SECS, like a trainer inside a long evaluation
            for _ in $(seq 1 $(( ${FAKE_SECS:-4} * 10 ))); do echo '{"step": 1}' >> "$out/metrics.jsonl"; sleep 0.1; done
            [ -n "${FAKE_THEN_DONE:-}" ] && echo '{"step": 5, "total_steps": 5}' > "$out/DONE"; exit 0;;
    hang)   trap '' TERM; for _ in $(seq 1 150); do sleep 0.1; done; exit 9;;      # no progress, deaf to stop and TERM
    done_hang)   echo '{"step": 5, "total_steps": 5}' > "$out/DONE"; trap '' TERM; for _ in $(seq 1 150); do sleep 0.1; done; exit 9;;
    paused_hang) echo '{"step": 7, "pause_at_step": 7}' > "$out/PAUSED"; trap '' TERM; for _ in $(seq 1 150); do sleep 0.1; done; exit 9;;
esac
FAKE
chmod +x "$T/fake_launch.sh"
run() { ( cd "$T" && MAXGPT_ROOT="$T" MAXGPT_RUN="$1" MAXGPT_LAUNCH="$T/fake_launch.sh" FAKE_MODE="$2" bash "$SCRIPT" ) > "$T/$1.log" 2>&1; }

echo "[1] a link that reaches the end reports it and exits 0"
mkdir -p "$T/r1"; run r1 finish; rc=$?
[ $rc -eq 0 ] && [ -f "$T/r1/DONE" ] && grep -q "pretraining finished" "$T/r1.log" || fail "finish: rc=$rc $(cat "$T/r1.log")"

echo "[2] a link that finds DONE does not start the trainer"
mkdir -p "$T/r2"; echo '{"step": 5}' > "$T/r2/DONE"; run r2 finish; rc=$?
[ $rc -eq 0 ] && [ ! -f "$T/r2/LAUNCHED" ] && grep -q "nothing to do" "$T/r2.log" || fail "done: rc=$rc launched=$(ls "$T/r2")"

echo "[3] a link that finds GRAD_HALT refuses to train and exits 3"
mkdir -p "$T/r3"; echo '{"event": "grad_halt"}' > "$T/r3/GRAD_HALT"; run r3 finish; rc=$?
[ $rc -eq 3 ] && [ ! -f "$T/r3/LAUNCHED" ] || fail "grad halt: rc=$rc launched=$(ls "$T/r3")"

echo "[4] a stale STOP is cleared, and USR1 makes the trainer stop cleanly (exit 0, no DONE)"
mkdir -p "$T/r4"; touch "$T/r4/STOP"
# `exec` makes the background process the job script itself, so $! is the process Slurm would signal.
# Without it some bash versions keep a wrapper subshell there (3.2 does, 5.3 does not), and USR1 kills
# the wrapper instead of reaching the script's trap: this case then fails for a reason of its own.
( cd "$T" && MAXGPT_ROOT="$T" MAXGPT_RUN=r4 MAXGPT_LAUNCH="$T/fake_launch.sh" FAKE_MODE=pause exec bash "$SCRIPT" ) > "$T/r4.log" 2>&1 &
pid=$!
for _ in $(seq 1 100); do [ -f "$T/r4/LAUNCHED" ] && break; sleep 0.1; done
[ -f "$T/r4/LAUNCHED" ] || fail "the trainer never started: $(cat "$T/r4.log")"
sleep 0.5
[ ! -f "$T/r4/STALE_STOP_SEEN" ] || fail "the trainer saw a STOP file left over from the previous link"
kill -USR1 "$pid"; wait "$pid"; rc=$?
[ $rc -eq 0 ] && [ -f "$T/r4/STOP" ] && [ ! -f "$T/r4/DONE" ] && grep -q "next queued link resumes" "$T/r4.log" || fail "usr1: rc=$rc $(cat "$T/r4.log")"

echo "[5] a trainer crash is passed on as a non-zero exit"
mkdir -p "$T/r5"; run r5 crash; rc=$?
[ $rc -eq 7 ] && grep -q "exited with code 7" "$T/r5.log" || fail "crash: rc=$rc $(cat "$T/r5.log")"

echo "[6] a halt raised during the link exits 3"
mkdir -p "$T/r6"; run r6 halt; rc=$?
[ $rc -eq 3 ] && grep -q "stopped by the gradient watch" "$T/r6.log" || fail "halt: rc=$rc"

echo "[7] a link that finds ANNEAL_MISSING refuses to train and exits 3"
mkdir -p "$T/r7"; echo '{"step": 16}' > "$T/r7/ANNEAL_MISSING"; run r7 finish; rc=$?
[ $rc -eq 3 ] && [ ! -f "$T/r7/LAUNCHED" ] || fail "anneal missing: rc=$rc launched=$(ls "$T/r7")"

echo "[8] the trainer is told where all three shard folders are: under MAXGPT_DATA by default, or each on its own"
has() { grep -q -F -- " $2 " "$T/$1/ARGS" || fail "$1: expected '$2' in the trainer's arguments, got:$(cat "$T/$1/ARGS")"; }
runwith() { ( cd "$T" && export MAXGPT_ROOT="$T" MAXGPT_RUN="$1" MAXGPT_LAUNCH="$T/fake_launch.sh" FAKE_MODE=finish && shift && export "$@" && bash "$SCRIPT" ) > "$T/$1.log" 2>&1; }
mkdir -p "$T/r8a"; run r8a finish
has r8a "--data data/shards_train"; has r8a "--eval-data data/shards_val_ultra"; has r8a "--anneal-data data/shards_anneal"
has r8a "--eval-every 500"; has r8a "--suite-every 10000"
mkdir -p "$T/r8b"; runwith r8b MAXGPT_DATA=/big/store
has r8b "--data /big/store/shards_train"; has r8b "--eval-data /big/store/shards_val_ultra"; has r8b "--anneal-data /big/store/shards_anneal"
mkdir -p "$T/r8c"; runwith r8c MAXGPT_DATA=/big/store MAXGPT_TRAIN_SHARDS=p/train MAXGPT_VAL_SHARDS=p/val MAXGPT_ANNEAL_SHARDS=p/anneal MAXGPT_EVAL_EVERY=50 MAXGPT_SUITE_EVERY=100
has r8c "--data p/train"; has r8c "--eval-data p/val"; has r8c "--anneal-data p/anneal"; has r8c "--eval-every 50"; has r8c "--suite-every 100"
grep -q "decay phase p/anneal" "$T/r8c.log" || fail "the link's log should name the shard folders it used: $(cat "$T/r8c.log")"

echo "[9] a pause on purpose: the step reaches the trainer, a paused run reports it, and later links do nothing"
lacks() { grep -q -F -- "$2" "$T/$1/ARGS" && fail "$1: '$2' must not be in the trainer's arguments, got:$(cat "$T/$1/ARGS")"; return 0; }
lacks r8a "--pause-at-step"
mkdir -p "$T/r9a"; ( cd "$T" && export MAXGPT_ROOT="$T" MAXGPT_RUN=r9a MAXGPT_LAUNCH="$T/fake_launch.sh" FAKE_MODE=paused MAXGPT_PAUSE_AT_STEP=7 && bash "$SCRIPT" ) > "$T/r9a.log" 2>&1; rc=$?
[ $rc -eq 0 ] && grep -q "paused on purpose" "$T/r9a.log" || fail "pause: rc=$rc $(cat "$T/r9a.log")"
has r9a "--pause-at-step 7"
rm -f "$T/r9a/LAUNCHED"; run r9a finish; rc=$?
[ $rc -eq 0 ] && [ ! -f "$T/r9a/LAUNCHED" ] && [ ! -f "$T/r9a/DONE" ] && grep -q "stopped on purpose" "$T/r9a.log" || fail "a link after the pause must not train: rc=$rc $(ls "$T/r9a") $(cat "$T/r9a.log")"
rm -f "$T/r9a/PAUSED"; run r9a finish; rc=$?
[ $rc -eq 0 ] && [ -f "$T/r9a/LAUNCHED" ] && [ -f "$T/r9a/DONE" ] || fail "with PAUSED deleted the run must continue: rc=$rc $(ls "$T/r9a")"
mkdir -p "$T/r9b"; echo '{"step": 7}' > "$T/r9b/PAUSED"; run r9b crash; rc=$?
[ $rc -eq 0 ] && [ ! -f "$T/r9b/LAUNCHED" ] || fail "PAUSED must be checked before the trainer starts: rc=$rc"
# a file in the run folder moves the stopping point for every link that starts from then on, whatever step it was queued with
mkdir -p "$T/r9c"; echo 55 > "$T/r9c/PAUSE_AT"; runwith r9c MAXGPT_PAUSE_AT_STEP=7
has r9c "--pause-at-step 55"; lacks r9c "--pause-at-step 7"
mkdir -p "$T/r9d"; printf '  60 \n# moved on 4 Dec\n' > "$T/r9d/PAUSE_AT"; run r9d finish     # also for a link queued without a step; only the first line counts
has r9d "--pause-at-step 60"
mkdir -p "$T/r9e"; echo none > "$T/r9e/PAUSE_AT"; runwith r9e MAXGPT_PAUSE_AT_STEP=7          # the word none: the run goes to its end
lacks r9e "--pause-at-step"
for bad in soon 12a -5 0 007 "5 5" ""; do                                                   # anything else is not obeyed, and the link says so
    mkdir -p "$T/r9f"; rm -f "$T/r9f/DONE" "$T/r9f/ARGS"; printf '%s\n' "$bad" > "$T/r9f/PAUSE_AT"; runwith r9f MAXGPT_PAUSE_AT_STEP=7
    has r9f "--pause-at-step 7"
    grep -q -F "PAUSE_AT in r9f holds '$bad', which is neither a step nor the word none: keeping 7" "$T/r9f.log" || fail "r9f: a PAUSE_AT of '$bad' must be reported: $(cat "$T/r9f.log")"
done
mkdir -p "$T/r9g"; echo soon > "$T/r9g/PAUSE_AT"; run r9g finish
lacks r9g "--pause-at-step"; grep -q "keeping no pause step" "$T/r9g.log" || fail "r9g: $(cat "$T/r9g.log")"
mkdir -p "$T/r9h"; echo '{"step": 7}' > "$T/r9h/PAUSED"; echo 99 > "$T/r9h/PAUSE_AT"; run r9h finish; rc=$?    # the file moves the stop; the PAUSED marker still has to be deleted by hand
[ $rc -eq 0 ] && [ ! -f "$T/r9h/LAUNCHED" ] && grep -q "put a later step (or the word none) in r9h/PAUSE_AT" "$T/r9h.log" || fail "r9h: rc=$rc $(cat "$T/r9h.log")"

echo "[10] the ACES header script hands over to the same logic, and the time-limit signal still reaches it"
REPO="$PWD"; WRAP="$PWD/slurm/aces/pretrain.sbatch"
mkdir -p "$T/r10a"; ( cd "$T" && export SLURM_SUBMIT_DIR="$REPO" MAXGPT_ROOT="$T" MAXGPT_RUN=r10a MAXGPT_LAUNCH="$T/fake_launch.sh" FAKE_MODE=finish && bash "$WRAP" ) > "$T/r10a.log" 2>&1; rc=$?
[ $rc -eq 0 ] && [ -f "$T/r10a/DONE" ] && grep -q "pretraining finished" "$T/r10a.log" || fail "aces finish: rc=$rc $(cat "$T/r10a.log")"
mkdir -p "$T/r10b"
( cd "$T" && SLURM_SUBMIT_DIR="$REPO" MAXGPT_ROOT="$T" MAXGPT_RUN=r10b MAXGPT_LAUNCH="$T/fake_launch.sh" FAKE_MODE=pause exec bash "$WRAP" ) > "$T/r10b.log" 2>&1 &
pid=$!
for _ in $(seq 1 100); do [ -f "$T/r10b/LAUNCHED" ] && break; sleep 0.1; done
[ -f "$T/r10b/LAUNCHED" ] || fail "aces: the trainer never started: $(cat "$T/r10b.log")"
sleep 0.5
kill -USR1 "$pid"; wait "$pid"; rc=$?
[ $rc -eq 0 ] && [ -f "$T/r10b/STOP" ] && grep -q "next queued link resumes" "$T/r10b.log" || fail "aces usr1: rc=$rc $(cat "$T/r10b.log")"
for f in slurm/aces/*.sbatch; do
    tail -n 1 "$f" | grep -q '^exec bash "\${SLURM_SUBMIT_DIR:-\$PWD}/slurm/' || fail "$f must end by exec-ing its generic script"
    gen="slurm/$(tail -n 1 "$f" | sed 's|.*/slurm/||; s|"$||')"; [ -f "$gen" ] || fail "$f points at $gen, which does not exist"
done

# ---- one trainer per run, the bigger job wins, and the watchdog -------------------------------
# Short waits everywhere; the real defaults are minutes.
FAST="MAXGPT_HANDOFF_POLL=0.2 MAXGPT_HANDOFF_WAIT=8 MAXGPT_LOCK_RECHECK=0.2 MAXGPT_SCHED_TRIES=3 MAXGPT_SCHED_POLL=0.2 MAXGPT_BLANK_TRIES=3 MAXGPT_BLANK_POLL=0.2 MAXGPT_WATCH_EVERY=0.3 MAXGPT_STALL_S=60 MAXGPT_EXIT_GRACE_S=60 MAXGPT_KILL_WAIT=0.5"
# bg LOG VAR=value...: start a link in the background; BG is the pid of the job script itself (its lock id)
bg() { local log="$1"; shift; ( cd "$T" && export MAXGPT_ROOT="$T" MAXGPT_LAUNCH="$T/fake_launch.sh" $FAST "$@" && exec bash "$SCRIPT" ) > "$T/$log.log" 2>&1 & BG=$!; }
# fg LOG VAR=value...: run a link to its end; its exit code is the return value
fg() { local log="$1"; shift; ( cd "$T" && export MAXGPT_ROOT="$T" MAXGPT_LAUNCH="$T/fake_launch.sh" $FAST "$@" && bash "$SCRIPT" ) > "$T/$log.log" 2>&1; }
until_true() { local i; for i in $(seq 1 "${2:-150}"); do eval "$1" && return 0; sleep 0.1; done; return 1; }
launches() { [ -f "$T/$1/LAUNCHED" ] && grep -c invoked "$T/$1/LAUNCHED" || echo 0; }
owner() { head -n 1 "$T/$1/LOCK/owner" 2>/dev/null; }
dead_pid() { ( : ) & local p=$!; wait "$p" 2>/dev/null; echo "$p"; }

echo "[11] a second job of the same size finds the run taken and does nothing"
mkdir -p "$T/r11"; bg r11a MAXGPT_RUN=r11 MAXGPT_GPUS=1 FAKE_MODE=train; A=$BG
until_true '[ -f "$T/r11/LAUNCHED" ]' || fail "r11: the first link never started: $(cat "$T/r11a.log")"
case "$(owner r11)" in "pid $A 1 "*) ;; *) fail "r11: the lock should name the first link (pid $A, 1 GPU): '$(owner r11)'";; esac
fg r11b MAXGPT_RUN=r11 MAXGPT_GPUS=1 FAKE_MODE=finish; rc=$?
[ $rc -eq 0 ] && grep -q "is training this run on 1 GPU(s); this job has 1: nothing to do" "$T/r11b.log" || fail "r11: second link rc=$rc $(cat "$T/r11b.log")"
[ "$(launches r11)" = 1 ] && [ ! -f "$T/r11/DONE" ] && [ ! -f "$T/r11/STOP" ] || fail "r11: the second link must not train or ask for a stop: launches=$(launches r11) $(ls "$T/r11")"
case "$(owner r11)" in "pid $A 1 "*) ;; *) fail "r11: the second link disturbed the lock: '$(owner r11)'";; esac
touch "$T/r11/STOP"; wait "$A"; rc=$?
[ $rc -eq 0 ] && [ ! -e "$T/r11/LOCK" ] || fail "r11: the first link should end cleanly and release the lock: rc=$rc $(ls "$T/r11")"

echo "[12] a bigger job asks the smaller one to hand over, waits for it, then trains with a clean stop file"
mkdir -p "$T/r12"; bg r12a MAXGPT_RUN=r12 MAXGPT_GPUS=1 FAKE_MODE=train; A=$BG
until_true '[ -f "$T/r12/LAUNCHED" ]' || fail "r12: the small link never started"
bg r12b MAXGPT_RUN=r12 MAXGPT_GPUS=4 FAKE_MODE=train; B=$BG
wait "$A"; rc=$?
[ $rc -eq 0 ] && grep -q "handing the run to pid $B 4 " "$T/r12a.log" || fail "r12: the small link should stop cleanly and name its successor: rc=$rc $(cat "$T/r12a.log")"
until_true '[ "$(launches r12)" = 2 ]' || fail "r12: the big link never started training: $(cat "$T/r12b.log")"
grep -q "is training this run on 1 GPU(s); this job has 4: asking it to checkpoint and hand over" "$T/r12b.log" || fail "r12: $(cat "$T/r12b.log")"
[ ! -f "$T/r12/STALE_STOP_SEEN" ] || fail "r12: the big link's trainer started with the hand-over's stop file still there"
case "$(owner r12)" in "pid $B 4 "*) ;; *) fail "r12: the lock should now name the big link: '$(owner r12)'";; esac
[ ! -e "$T/r12/WAITING" ] || fail "r12: WAITING should be gone once the big link holds the run"
kill -0 "$B" 2>/dev/null || fail "r12: the big link should still be training"
touch "$T/r12/STOP"; wait "$B"; rc=$?
[ $rc -eq 0 ] && [ ! -e "$T/r12/LOCK" ] || fail "r12: big link end rc=$rc $(ls "$T/r12")"

echo "[13] while a bigger job waits for the hand-over, a smaller newcomer steps aside"
mkdir -p "$T/r13"; bg r13a MAXGPT_RUN=r13 MAXGPT_GPUS=1 FAKE_MODE=stubborn FAKE_SECS=3; A=$BG
until_true '[ -f "$T/r13/LAUNCHED" ]' || fail "r13: the small link never started"
bg r13b MAXGPT_RUN=r13 MAXGPT_GPUS=4 FAKE_MODE=finish; B=$BG
until_true '[ -f "$T/r13/WAITING" ]' || fail "r13: the big link never announced itself: $(cat "$T/r13b.log")"
fg r13c MAXGPT_RUN=r13 MAXGPT_GPUS=2 FAKE_MODE=finish; rc=$?
[ $rc -eq 0 ] && grep -q "pid $B (4 GPU(s)) is waiting to take over this run; this job has 2: nothing to do" "$T/r13c.log" || fail "r13: the middle link should step aside: rc=$rc $(cat "$T/r13c.log")"
wait "$A"; wait "$B"; rc=$?
[ $rc -eq 0 ] && [ -f "$T/r13/DONE" ] && [ "$(launches r13)" = 2 ] || fail "r13: the big link should have trained after the small one: rc=$rc launches=$(launches r13) $(cat "$T/r13b.log")"

echo "[14] a lock left by a dead job is cleared; a live owner's lock is not; an unsigned lock folder is cleared after a wait"
P=$(dead_pid)
mkdir -p "$T/r14a/LOCK"; echo "pid $P 4 somewhere 0" > "$T/r14a/LOCK/owner"
fg r14a MAXGPT_RUN=r14a MAXGPT_GPUS=1 FAKE_MODE=finish; rc=$?
[ $rc -eq 0 ] && [ -f "$T/r14a/DONE" ] && grep -q "cleared the lock left by pid $P, which is no longer running" "$T/r14a.log" || fail "r14a: rc=$rc $(cat "$T/r14a.log")"
mkdir -p "$T/r14b/LOCK"; echo "pid $$ 4 somewhere 0" > "$T/r14b/LOCK/owner"      # this test script is alive
fg r14b MAXGPT_RUN=r14b MAXGPT_GPUS=1 FAKE_MODE=finish; rc=$?
[ $rc -eq 0 ] && [ ! -f "$T/r14b/LAUNCHED" ] && [ "$(owner r14b)" = "pid $$ 4 somewhere 0" ] || fail "r14b: a live owner's lock must stay: rc=$rc '$(owner r14b)' $(cat "$T/r14b.log")"
mkdir -p "$T/r14c/LOCK"
fg r14c MAXGPT_RUN=r14c MAXGPT_GPUS=1 FAKE_MODE=finish; rc=$?
[ $rc -eq 0 ] && [ -f "$T/r14c/DONE" ] && grep -q "never got an owner" "$T/r14c.log" || fail "r14c: rc=$rc $(cat "$T/r14c.log")"
mkdir -p "$T/r14d"; echo "pid $P 8 somewhere 0" > "$T/r14d/WAITING"              # a waiter that died
fg r14d MAXGPT_RUN=r14d MAXGPT_GPUS=1 FAKE_MODE=finish; rc=$?
[ $rc -eq 0 ] && [ -f "$T/r14d/DONE" ] && [ ! -e "$T/r14d/WAITING" ] || fail "r14d: a dead waiter must not block the run: rc=$rc $(cat "$T/r14d.log")"

P=$(dead_pid)                                                                  # the lock changes hands while a link is clearing it
mkdir -p "$T/r14e/LOCK"; echo "pid $P 1 somewhere 0" > "$T/r14e/LOCK/owner"
bg r14e MAXGPT_RUN=r14e MAXGPT_GPUS=1 FAKE_MODE=finish MAXGPT_LOCK_RECHECK=3; A=$BG
sleep 1; echo "pid $$ 4 elsewhere 0" > "$T/r14e/LOCK/owner"
wait "$A"; rc=$?
[ $rc -eq 0 ] && [ ! -f "$T/r14e/LAUNCHED" ] && [ "$(owner r14e)" = "pid $$ 4 elsewhere 0" ] || fail "r14e: a lock that changed hands must not be cleared on old news: rc=$rc '$(owner r14e)' $(cat "$T/r14e.log")"

echo "[15] a trainer that does not hand over in time keeps the run: the bigger job gives up and takes its request back"
mkdir -p "$T/r15"; bg r15a MAXGPT_RUN=r15 MAXGPT_GPUS=1 FAKE_MODE=stubborn FAKE_SECS=6; A=$BG
until_true '[ -f "$T/r15/LAUNCHED" ]' || fail "r15: the small link never started"
fg r15b MAXGPT_RUN=r15 MAXGPT_GPUS=4 FAKE_MODE=finish MAXGPT_HANDOFF_WAIT=2; rc=$?
[ $rc -eq 4 ] && grep -q "did not hand over within 2 seconds" "$T/r15b.log" || fail "r15: rc=$rc $(cat "$T/r15b.log")"
[ "$(launches r15)" = 1 ] && [ ! -e "$T/r15/WAITING" ] && [ ! -e "$T/r15/STOP" ] || fail "r15: the big link must leave nothing behind: launches=$(launches r15) $(ls "$T/r15")"
case "$(owner r15)" in "pid $A 1 "*) ;; *) fail "r15: the small link should still hold the run: '$(owner r15)'";; esac
kill -0 "$A" 2>/dev/null || fail "r15: the small link should still be running"
wait "$A"

echo "[16] the watchdog: a silent trainer is stopped, a healthy one is left alone, a trainer that will not exit is killed"
mkdir -p "$T/r16a"; t0=$(date +%s)
fg r16a MAXGPT_RUN=r16a MAXGPT_GPUS=1 FAKE_MODE=hang MAXGPT_STALL_S=2; rc=$?
[ $rc -eq 6 ] && grep -q "WATCHDOG: no training progress" "$T/r16a.log" && grep -q "without progress" "$T/r16a.log" || fail "r16a: rc=$rc $(cat "$T/r16a.log")"
[ $(( $(date +%s) - t0 )) -lt 12 ] && [ ! -e "$T/r16a/LOCK" ] || fail "r16a: the hung trainer should be gone within seconds and the lock released: $(ls "$T/r16a")"
[ -f "$T/r16a/STOP" ] || fail "r16a: the watchdog must ask the trainer to stop (so it can checkpoint) before it kills it"
mkdir -p "$T/r16b"; bg r16b MAXGPT_RUN=r16b MAXGPT_GPUS=1 FAKE_MODE=train MAXGPT_STALL_S=2; A=$BG
until_true '[ -f "$T/r16b/LAUNCHED" ]' || fail "r16b: never started"
sleep 4
kill -0 "$A" 2>/dev/null && ! grep -q WATCHDOG "$T/r16b.log" || fail "r16b: a trainer that keeps logging must be left alone: $(cat "$T/r16b.log")"
touch "$T/r16b/STOP"; wait "$A"; rc=$?
[ $rc -eq 0 ] || fail "r16b: rc=$rc"
mkdir -p "$T/r16c"; fg r16c MAXGPT_RUN=r16c MAXGPT_GPUS=1 FAKE_MODE=done_hang MAXGPT_EXIT_GRACE_S=1; rc=$?
[ $rc -eq 0 ] && grep -q "has not exited: killing it" "$T/r16c.log" && grep -q "pretraining finished" "$T/r16c.log" || fail "r16c: rc=$rc $(cat "$T/r16c.log")"
mkdir -p "$T/r16d"; fg r16d MAXGPT_RUN=r16d MAXGPT_GPUS=1 FAKE_MODE=paused_hang MAXGPT_EXIT_GRACE_S=1 MAXGPT_PAUSE_AT_STEP=7; rc=$?
[ $rc -eq 0 ] && grep -q "paused on purpose" "$T/r16d.log" || fail "r16d: rc=$rc $(cat "$T/r16d.log")"
mkdir -p "$T/r16e"; fg r16e MAXGPT_RUN=r16e MAXGPT_GPUS=1 FAKE_MODE=stubborn FAKE_SECS=3 FAKE_THEN_DONE=1 MAXGPT_EXIT_GRACE_S=1; rc=$?
[ $rc -eq 0 ] && ! grep -q WATCHDOG "$T/r16e.log" || fail "r16e: a trainer that finishes and exits must not be touched: rc=$rc $(cat "$T/r16e.log")"

echo "[17] under Slurm: the lock follows the scheduler's word, and no answer is never read as 'gone'"
mkdir -p "$T/bin"
cat > "$T/bin/squeue" <<'SQ'
#!/bin/bash
# stand-in: `squeue -h -j ID -o %T` answered from $SQ_DIR/<ID> (a state per line, one consumed per call, the last one repeats)
id=""; name=""; all=" $* "
while [ $# -gt 0 ]; do [ "$1" = "-j" ] && id="$2"; [ "$1" = "-n" ] && name="$2"; shift; done
if [ -n "$name" ]; then cat "$SQ_DIR/name_$name" 2>/dev/null; exit 0; fi           # pending jobs with that name
case "$all" in *"%i %j"*) cat "$SQ_DIR/pending" 2>/dev/null; exit 0;; esac         # every pending job: id and name
[ -e "$SQ_DIR/DOWN" ] && { echo "slurm_load_jobs error: Socket timed out on send/recv operation" >&2; exit 1; }
f="$SQ_DIR/$id"
[ -s "$f" ] || { echo "slurm_load_jobs error: Invalid job id specified" >&2; exit 1; }
st="$(head -n 1 "$f")"
[ "$(wc -l < "$f")" -gt 1 ] && { tail -n +2 "$f" > "$f.t"; mv "$f.t" "$f"; }
[ "$st" = INVALID ] && { echo "slurm_load_jobs error: Invalid job id specified" >&2; exit 1; }
echo "$st"
SQ
chmod +x "$T/bin/squeue"
sl() { local log="$1"; shift; ( cd "$T" && export PATH="$T/bin:$PATH" SQ_DIR="$T/sq" MAXGPT_ROOT="$T" MAXGPT_LAUNCH="$T/fake_launch.sh" $FAST "$@" && bash "$SCRIPT" ) > "$T/$log.log" 2>&1; }
mkdir -p "$T/sq"; echo RUNNING > "$T/sq/111"
mkdir -p "$T/r17a/LOCK"; echo "slurm 111 4 node 0" > "$T/r17a/LOCK/owner"
sl r17a MAXGPT_RUN=r17a SLURM_JOB_ID=222 CUDA_VISIBLE_DEVICES=0 FAKE_MODE=finish; rc=$?
[ $rc -eq 0 ] && [ ! -f "$T/r17a/LAUNCHED" ] && grep -q "slurm 111 is training this run on 4 GPU(s); this job has 1: nothing to do" "$T/r17a.log" || fail "r17a: rc=$rc $(cat "$T/r17a.log")"
mkdir -p "$T/r17b/LOCK"; echo "slurm 112 1 node 0" > "$T/r17b/LOCK/owner"       # 112 is unknown to the scheduler
sl r17b MAXGPT_RUN=r17b SLURM_JOB_ID=222 CUDA_VISIBLE_DEVICES=0 FAKE_MODE=finish; rc=$?
[ $rc -eq 0 ] && [ -f "$T/r17b/DONE" ] && grep -q "cleared the lock left by slurm 112" "$T/r17b.log" || fail "r17b: rc=$rc $(cat "$T/r17b.log")"
echo COMPLETED > "$T/sq/113"
mkdir -p "$T/r17c/LOCK"; echo "slurm 113 1 node 0" > "$T/r17c/LOCK/owner"
sl r17c MAXGPT_RUN=r17c SLURM_JOB_ID=222 CUDA_VISIBLE_DEVICES=0 FAKE_MODE=finish; rc=$?
[ $rc -eq 0 ] && [ -f "$T/r17c/DONE" ] || fail "r17c: a finished owner's lock should be cleared: rc=$rc $(cat "$T/r17c.log")"
mkdir -p "$T/r17d/LOCK"; echo "slurm 111 1 node 0" > "$T/r17d/LOCK/owner"
( cd "$T" && export PATH="$T/bin:$PATH" SQ_DIR="$T/sqdown" MAXGPT_ROOT="$T" MAXGPT_LAUNCH="$T/fake_launch.sh" $FAST MAXGPT_RUN=r17d SLURM_JOB_ID=222 CUDA_VISIBLE_DEVICES=0,1,2,3 FAKE_MODE=finish && mkdir -p "$SQ_DIR" && touch "$SQ_DIR/DOWN" && bash "$SCRIPT" ) > "$T/r17d.log" 2>&1; rc=$?
[ $rc -eq 5 ] && [ ! -f "$T/r17d/LAUNCHED" ] && [ "$(owner r17d)" = "slurm 111 1 node 0" ] && [ ! -e "$T/r17d/STOP" ] && grep -q "the scheduler does not say" "$T/r17d.log" || fail "r17d: a silent scheduler must not be read as 'the owner is gone': rc=$rc '$(owner r17d)' $(cat "$T/r17d.log")"
printf 'INVALID\nRUNNING\n' > "$T/sq/114"                                       # one wrong 'gone', then the truth
mkdir -p "$T/r17e/LOCK"; echo "slurm 114 4 node 0" > "$T/r17e/LOCK/owner"
sl r17e MAXGPT_RUN=r17e SLURM_JOB_ID=222 CUDA_VISIBLE_DEVICES=0 FAKE_MODE=finish; rc=$?
[ $rc -eq 0 ] && [ ! -f "$T/r17e/LAUNCHED" ] && [ "$(owner r17e)" = "slurm 114 4 node 0" ] || fail "r17e: one 'gone' answer must not clear a lock: rc=$rc '$(owner r17e)' $(cat "$T/r17e.log")"
echo PENDING > "$T/sq/115"                                                      # a requeued owner will train again
mkdir -p "$T/r17f/LOCK"; echo "slurm 115 4 node 0" > "$T/r17f/LOCK/owner"
sl r17f MAXGPT_RUN=r17f SLURM_JOB_ID=222 CUDA_VISIBLE_DEVICES=0 FAKE_MODE=finish; rc=$?
[ $rc -eq 0 ] && [ ! -f "$T/r17f/LAUNCHED" ] || fail "r17f: a requeued owner keeps its lock: rc=$rc $(cat "$T/r17f.log")"
echo RUNNING > "$T/sq/222"                                                      # as the scheduler sees this very job
mkdir -p "$T/r17g/LOCK"; echo "slurm 222 1 node 0" > "$T/r17g/LOCK/owner"       # this same job, before a requeue
sl r17g MAXGPT_RUN=r17g SLURM_JOB_ID=222 CUDA_VISIBLE_DEVICES=0 FAKE_MODE=finish; rc=$?
[ $rc -eq 0 ] && [ -f "$T/r17g/DONE" ] || fail "r17g: a job must be able to take its own lock back: rc=$rc $(cat "$T/r17g.log")"

printf 'COMPLETING\nCOMPLETING\nINVALID\n' > "$T/sq/116"                         # the previous link is being wound down, then it is gone
mkdir -p "$T/r17h/LOCK"; echo "slurm 116 1 node 0" > "$T/r17h/LOCK/owner"
sl r17h MAXGPT_RUN=r17h SLURM_JOB_ID=222 CUDA_VISIBLE_DEVICES=0 FAKE_MODE=finish; rc=$?
[ $rc -eq 0 ] && [ -f "$T/r17h/DONE" ] && grep -q "cleared the lock left by slurm 116" "$T/r17h.log" || fail "r17h: a successor that starts while the old link is being wound down must wait a moment, then train: rc=$rc $(cat "$T/r17h.log")"
echo COMPLETING > "$T/sq/117"                                                   # wound down forever: do not guess, come back later
mkdir -p "$T/r17i/LOCK"; echo "slurm 117 1 node 0" > "$T/r17i/LOCK/owner"
( cd "$T" && export PATH="$T/bin:$PATH" SQ_DIR="$T/sq" MAXGPT_ROOT="$T" MAXGPT_LAUNCH="$T/fake_launch.sh" $FAST MAXGPT_RUN=r17i SLURM_JOB_ID=222 CUDA_VISIBLE_DEVICES=0 FAKE_MODE=finish \
  "MAXGPT_REQUEUE=bash $T/fake_requeue17.sh" RQ_LOG="$T/r17i.rq" && printf '#!/bin/bash\necho "begin=${MAXGPT_BEGIN:-}|args=$*" >> "$RQ_LOG"\n' > "$T/fake_requeue17.sh" && bash "$SCRIPT" ) > "$T/r17i.log" 2>&1; rc=$?
[ $rc -eq 5 ] && [ ! -f "$T/r17i/LAUNCHED" ] && [ "$(owner r17i)" = "slurm 117 1 node 0" ] && [ "$(cat "$T/r17i.rq" 2>/dev/null)" = "begin=now+6hours|args=1" ] || fail "r17i: rc=$rc '$(owner r17i)' '$(cat "$T/r17i.rq" 2>&1)' $(cat "$T/r17i.log")"

echo "[18] the GPU count is what the job was given, whatever MAXGPT_GPUS says, and it reaches the launcher"
cat > "$T/bin/python" <<'PYFAKE'
#!/bin/bash
echo " $* " > "$PY_ARGS"
PYFAKE
chmod +x "$T/bin/python"
mkdir -p "$T/r18a"
( cd "$T" && export PATH="$T/bin:$PATH" SQ_DIR="$T/sq" PY_ARGS="$T/r18a/PYARGS" MAXGPT_ROOT="$T" $FAST MAXGPT_RUN=r18a SLURM_JOB_ID=223 CUDA_VISIBLE_DEVICES=0,1 MAXGPT_GPUS=4 && bash "$SCRIPT" ) > "$T/r18a.log" 2>&1; rc=$?
[ $rc -eq 0 ] && grep -q "MAXGPT_GPUS is 4 but this job was given 2 GPU(s): using 2" "$T/r18a.log" && grep -q "with 2 GPU(s)" "$T/r18a.log" || fail "r18a: rc=$rc $(cat "$T/r18a.log")"
grep -q -F -- " --nproc_per_node=2 scripts/train.py " "$T/r18a/PYARGS" || fail "r18a: the launcher should start 2 processes: $(cat "$T/r18a/PYARGS")"
mkdir -p "$T/r18b"
( cd "$T" && export PATH="$T/bin:$PATH" SQ_DIR="$T/sq" PY_ARGS="$T/r18b/PYARGS" MAXGPT_ROOT="$T" $FAST MAXGPT_RUN=r18b SLURM_JOB_ID=224 CUDA_VISIBLE_DEVICES=3 && bash "$SCRIPT" ) > "$T/r18b.log" 2>&1
grep -q -F -- " --nproc_per_node=1 scripts/train.py " "$T/r18b/PYARGS" || fail "r18b: one card means one process: $(cat "$T/r18b/PYARGS" 2>&1) $(cat "$T/r18b.log")"
mkdir -p "$T/r18c"
( cd "$T" && export PATH="$T/bin:$PATH" PY_ARGS="$T/r18c/PYARGS" MAXGPT_ROOT="$T" $FAST MAXGPT_RUN=r18c && bash "$SCRIPT" ) > "$T/r18c.log" 2>&1
grep -q -F -- " --nproc_per_node=4 scripts/train.py " "$T/r18c/PYARGS" || fail "r18c: outside Slurm the default stays 4: $(cat "$T/r18c/PYARGS" 2>&1)"

echo "[19] a job that finds its lock in other hands kills its trainer; a lock line that went missing is signed again"
mkdir -p "$T/r19a"; bg r19a MAXGPT_RUN=r19a MAXGPT_GPUS=1 FAKE_MODE=train; A=$BG
until_true '[ -f "$T/r19a/LAUNCHED" ]' || fail "r19a: never started"
echo "pid $$ 4 elsewhere 0" > "$T/r19a/LOCK/owner"
wait "$A"; rc=$?
[ $rc -eq 7 ] && grep -q "now belongs to another job" "$T/r19a.log" && [ "$(owner r19a)" = "pid $$ 4 elsewhere 0" ] || fail "r19a: rc=$rc '$(owner r19a)' $(cat "$T/r19a.log")"
mkdir -p "$T/r19b"; bg r19b MAXGPT_RUN=r19b MAXGPT_GPUS=1 FAKE_MODE=train; A=$BG
until_true '[ -f "$T/r19b/LAUNCHED" ]' || fail "r19b: never started"
rm -rf "$T/r19b/LOCK"
until_true 'case "$(owner r19b)" in "pid '"$A"' 1 "*) true;; *) false;; esac' 40 || fail "r19b: the lock should be signed again by its owner: '$(owner r19b)'"
kill -0 "$A" 2>/dev/null || fail "r19b: a missing lock line must not stop the trainer: $(cat "$T/r19b.log")"
touch "$T/r19b/STOP"; wait "$A"; rc=$?
[ $rc -eq 0 ] || fail "r19b: rc=$rc $(cat "$T/r19b.log")"

echo "[20] a job told to leave while it waits takes its stop request back and leaves the run to its owner"
mkdir -p "$T/r20"; bg r20a MAXGPT_RUN=r20 MAXGPT_GPUS=1 FAKE_MODE=stubborn FAKE_SECS=5; A=$BG
until_true '[ -f "$T/r20/LAUNCHED" ]' || fail "r20: never started"
bg r20b MAXGPT_RUN=r20 MAXGPT_GPUS=4 FAKE_MODE=finish; B=$BG
until_true '[ -f "$T/r20/WAITING" ] && [ -f "$T/r20/STOP" ]' || fail "r20: the big link never asked: $(cat "$T/r20b.log")"
kill -TERM "$B"; wait "$B"; rc=$?
[ $rc -eq 143 ] && [ ! -e "$T/r20/WAITING" ] && [ ! -e "$T/r20/STOP" ] && [ "$(launches r20)" = 1 ] || fail "r20: rc=$rc $(ls "$T/r20") $(cat "$T/r20b.log")"
case "$(owner r20)" in "pid $A 1 "*) ;; *) fail "r20: the owner must be unchanged: '$(owner r20)'";; esac
wait "$A"

echo "[21] queue_run.sh asks for one link per size, each with its own name, cores, memory, limit and stop signal"
QR="$PWD/slurm/aces/queue_run.sh"
cat > "$T/bin/sbatch" <<'SB'
#!/bin/bash
echo "${MAXGPT_GPUS:-unset}|${MAXGPT_PAUSE_AT_STEP:-unset}| $* " >> "$SB_LOG"
echo "excl=${MAXGPT_EXCLUDE:-unset} job=${SLURM_JOB_ID:-unset} mem=${SLURM_MEM_PER_NODE:-unset} sb=${SBATCH_TIMELIMIT:-unset} tmp=${TMPDIR:-unset} cuda=${CUDA_VISIBLE_DEVICES:-unset} card=${MAXGPT_CARD_TAG:-unset}/${MAXGPT_GPU_WEIGHT:-unset}/${MAXGPT_CONFIG:-unset} begin=${MAXGPT_BEGIN:-unset} ifnone=${MAXGPT_IF_NONE:-unset} time=${MAXGPT_TIME:-unset} run=${MAXGPT_RUN:-unset} pause=${MAXGPT_PAUSE_AT_STEP:-unset} requeue=[${MAXGPT_REQUEUE-unset}]" >> "$SB_LOG.env"
echo "9001;aces"
SB
chmod +x "$T/bin/sbatch"
out="$(PATH="$T/bin:$PATH" SB_LOG="$T/sb.log" MAXGPT_PAUSE_AT_STEP=19072 bash "$QR" -A acct9 1 2 4)"; rc=$?
[ $rc -eq 0 ] && [ "$(wc -l < "$T/sb.log" | tr -d ' ')" = 3 ] || fail "queue_run: rc=$rc $out $(cat "$T/sb.log" 2>&1)"
sbhas() { grep -q -F -- "$1" "$T/sb.log" || fail "queue_run: expected '$1' in: $(cat "$T/sb.log")"; }
sbhas "1|19072| --parsable -A acct9 -J maxgpt-ultra-g1 --gres=gpu:h100:1 --cpus-per-task=2 --mem=64G -t 2-00:00:00 --signal=B:USR1@900 slurm/aces/pretrain.sbatch "
sbhas "2|19072| --parsable -A acct9 -J maxgpt-ultra-g2 --gres=gpu:h100:2 --cpus-per-task=4 --mem=96G -t 2-00:00:00 --signal=B:USR1@900 slurm/aces/pretrain.sbatch "
sbhas "4|19072| --parsable -A acct9 -J maxgpt-ultra-g4 --gres=gpu:h100:4 --cpus-per-task=8 --mem=160G -t 2-00:00:00 --signal=B:USR1@900 slurm/aces/pretrain.sbatch "
echo "$out" | grep -q "queued a 4-GPU link: job 9001 (maxgpt-ultra-g4, limit 2-00:00:00, 8 cores)" || fail "queue_run: $out"
[ "$(grep -c "pause=19072 requeue=\[bash slurm/aces/queue_run.sh -A acct9\]$" "$T/sb.log.env")" = 3 ] || fail "queue_run: each link must be told how to queue its successor, with the pause step: $(cat "$T/sb.log.env")"
rm -f "$T/sb.log" "$T/sb.log.env"
out="$(PATH="$T/bin:$PATH" SB_LOG="$T/sb.log" MAXGPT_PAUSE_AT_STEP=19072 bash "$QR" -n -A acct9 1 4)"; rc=$?
[ $rc -eq 0 ] && [ ! -e "$T/sb.log" ] && [ "$(echo "$out" | grep -c "^would run: MAXGPT_GPUS=. MAXGPT_PAUSE_AT_STEP=19072 sbatch ")" = 2 ] || fail "queue_run -n must submit nothing: rc=$rc $out"
out="$(PATH="$T/bin:$PATH" SB_LOG="$T/sb.log" MAXGPT_PAUSE_AT_STEP=19072 bash "$QR" -A acct9 1 3)"; rc=$?
[ $rc -eq 2 ] && [ ! -e "$T/sb.log" ] || fail "queue_run must refuse 3 GPUs before submitting anything: rc=$rc $out"
out="$(PATH="$T/bin:$PATH" SB_LOG="$T/sb.log" MAXGPT_PAUSE_AT_STEP=19072 bash "$QR" 1 2)"; rc=$?
[ $rc -eq 2 ] && [ ! -e "$T/sb.log" ] || fail "queue_run without an account must stop: rc=$rc $out"
out="$(PATH="$T/bin:$PATH" SB_LOG="$T/sb.log" bash "$QR" -A acct9 1 2)"; rc=$?
[ $rc -eq 2 ] && [ ! -e "$T/sb.log" ] && echo "$out" | grep -q "say where the run stops" || fail "queue_run must not queue a run without being told where it stops: rc=$rc $out"
out="$(PATH="$T/bin:$PATH" SB_LOG="$T/sb.log" bash "$QR" -n -A acct9 1)"; rc=$?
[ $rc -eq 2 ] || fail "queue_run -n must ask for the same choice: rc=$rc $out"
out="$(PATH="$T/bin:$PATH" SB_LOG="$T/sb.log" MAXGPT_PAUSE_AT_STEP=19072 bash "$QR" -n --no-pause -A acct9 1)"; rc=$?
[ $rc -eq 0 ] && echo "$out" | grep -q "^would run: MAXGPT_GPUS=1 MAXGPT_PAUSE_AT_STEP=none sbatch " && [ ! -e "$T/sb.log" ] || fail "queue_run -n --no-pause: rc=$rc $out"
out="$(PATH="$T/bin:$PATH" SB_LOG="$T/sb.log" MAXGPT_PAUSE_AT_STEP=19072 bash "$QR" --no-pause -A acct9 1)"; rc=$?     # the flag wins over a leftover setting
[ $rc -eq 0 ] && grep -q "pause=unset requeue=\[bash slurm/aces/queue_run.sh --no-pause -A acct9\]$" "$T/sb.log.env" || fail "queue_run --no-pause: rc=$rc $(cat "$T/sb.log.env" 2>&1)"
rm -f "$T/sb.log" "$T/sb.log.env"
out="$(PATH="$T/bin:$PATH" SB_LOG="$T/sb.log" MAXGPT_PAUSE_AT_STEP=19072 MAXGPT_REQUEUE="left over" bash "$QR" --once -A acct9 1)"; rc=$?
[ $rc -eq 0 ] && grep -q "pause=19072 requeue=\[\]$" "$T/sb.log.env" || fail "queue_run --once must queue a link that queues nothing itself: rc=$rc $(cat "$T/sb.log.env" 2>&1)"
rm -f "$T/sb.log" "$T/sb.log.env"
out="$(PATH="$T/bin:$PATH" SB_LOG="$T/sb.log" MAXGPT_PAUSE_AT_STEP=19072 MAXGPT_CORES_PER_GPU=3 MAXGPT_TIME=06:00:00 bash "$QR" -A acct9 2)"; rc=$?
sbhas "-J maxgpt-ultra-g2-360m --gres=gpu:h100:2 --cpus-per-task=6 --mem=96G -t 06:00:00 --signal=B:USR1@900 slurm/aces/pretrain.sbatch "
grep -q "time=06:00:00 run=unset pause=19072 requeue=\[bash slurm/aces/queue_run.sh -A acct9\]$" "$T/sb.log.env" || fail "queue_run: a link with a limit of its own must carry it, for its successors: $(cat "$T/sb.log.env")"

echo "[22] with MAXGPT_REQUEUE the links keep the queue stocked: a successor at the time limit, a later look when the run is in bigger hands"
cat > "$T/fake_requeue.sh" <<'RQ'
#!/bin/bash
echo "begin=${MAXGPT_BEGIN:-}|ifnone=${MAXGPT_IF_NONE:-}|args=$*" >> "$RQ_LOG"
exit "${RQ_RC:-0}"
RQ
RQ="MAXGPT_REQUEUE=bash $T/fake_requeue.sh"
rq() { cat "$T/$1.rq" 2>/dev/null; }
rqn() { [ -f "$T/$1.rq" ] && grep -c . "$T/$1.rq" || echo 0; }
# a link that stops at its limit having trained: one successor now, and the waiting links of other sizes are woken
mkdir -p "$T/r22a"; bg r22a MAXGPT_RUN=r22a MAXGPT_GPUS=1 FAKE_MODE=train FAKE_STEP=40 "$RQ" RQ_LOG="$T/r22a.rq"; A=$BG
until_true '[ -f "$T/r22a/LAUNCHED" ]' || fail "r22a: never started"
touch "$T/r22a/STOP"; wait "$A"; rc=$?
[ $rc -eq 0 ] && [ "$(rq r22a)" = "begin=|ifnone=1|args=1
begin=|ifnone=|args=--wake" ] || fail "r22a: rc=$rc requeue calls: '$(rq r22a)' $(cat "$T/r22a.log")"
grep -q "asked for another 1-GPU link to carry on from step 40" "$T/r22a.log" && [ ! -e "$T/r22a/STRIKES" ] || fail "r22a: $(cat "$T/r22a.log") $(ls "$T/r22a")"
# the same ending without MAXGPT_REQUEUE queues nothing
mkdir -p "$T/r22b"; bg r22b MAXGPT_RUN=r22b MAXGPT_GPUS=1 FAKE_MODE=train FAKE_STEP=40 RQ_LOG="$T/r22b.rq"; A=$BG
until_true '[ -f "$T/r22b/LAUNCHED" ]' || fail "r22b: never started"
touch "$T/r22b/STOP"; wait "$A"
[ "$(rqn r22b)" = 0 ] && ! grep -q "another 1-GPU link" "$T/r22b.log" || fail "r22b: nothing may be queued, or tried, unless MAXGPT_REQUEUE is set: '$(rq r22b)' $(cat "$T/r22b.log")"
# a link that finds the run in bigger hands asks for a later look, with the delay it was given
mkdir -p "$T/r22c/LOCK"; echo "pid $$ 4 somewhere 0" > "$T/r22c/LOCK/owner"
fg r22c MAXGPT_RUN=r22c MAXGPT_GPUS=1 FAKE_MODE=finish "$RQ" RQ_LOG="$T/r22c.rq" MAXGPT_RECHECK=now+2hours; rc=$?
[ $rc -eq 0 ] && [ "$(rq r22c)" = "begin=now+2hours|ifnone=1|args=1" ] && [ ! -f "$T/r22c/LAUNCHED" ] || fail "r22c: rc=$rc '$(rq r22c)' $(cat "$T/r22c.log")"
# so does a link that steps aside for a bigger job that is still waiting for the hand-over
mkdir -p "$T/r22n"; bg r22n MAXGPT_RUN=r22n MAXGPT_GPUS=1 FAKE_MODE=stubborn FAKE_SECS=3; A=$BG
until_true '[ -f "$T/r22n/LAUNCHED" ]' || fail "r22n: never started"
bg r22n_big MAXGPT_RUN=r22n MAXGPT_GPUS=4 FAKE_MODE=finish; B=$BG
until_true '[ -f "$T/r22n/WAITING" ]' || fail "r22n: the big link never announced itself"
fg r22n_mid MAXGPT_RUN=r22n MAXGPT_GPUS=2 FAKE_MODE=finish "$RQ" RQ_LOG="$T/r22n.rq"; rc=$?
[ $rc -eq 0 ] && [ "$(rq r22n)" = "begin=now+6hours|ifnone=1|args=2" ] || fail "r22n: rc=$rc '$(rq r22n)' $(cat "$T/r22n_mid.log")"
wait "$A"; wait "$B"
# a link that hands the run to a bigger job stays in the queue for later (default delay), and wakes nobody
mkdir -p "$T/r22d"; bg r22d MAXGPT_RUN=r22d MAXGPT_GPUS=1 FAKE_MODE=train FAKE_STEP=10 "$RQ" RQ_LOG="$T/r22d.rq"; A=$BG
until_true '[ -f "$T/r22d/LAUNCHED" ]' || fail "r22d: never started"
bg r22d_big MAXGPT_RUN=r22d MAXGPT_GPUS=4 FAKE_MODE=finish; B=$BG
wait "$A"; rc=$?; wait "$B"
[ $rc -eq 0 ] && [ "$(rq r22d)" = "begin=now+6hours|ifnone=1|args=1" ] && grep -q "handing the run to pid $B 4 " "$T/r22d.log" || fail "r22d: rc=$rc '$(rq r22d)' $(cat "$T/r22d.log")"
# a finished or paused run queues nothing
mkdir -p "$T/r22e"; fg r22e MAXGPT_RUN=r22e MAXGPT_GPUS=1 FAKE_MODE=finish "$RQ" RQ_LOG="$T/r22e.rq"
fg r22e MAXGPT_RUN=r22e MAXGPT_GPUS=1 FAKE_MODE=finish "$RQ" RQ_LOG="$T/r22e.rq"                 # and a link that finds DONE
mkdir -p "$T/r22f"; fg r22f MAXGPT_RUN=r22f MAXGPT_GPUS=1 FAKE_MODE=paused MAXGPT_PAUSE_AT_STEP=7 "$RQ" RQ_LOG="$T/r22e.rq"
mkdir -p "$T/r22g"; fg r22g MAXGPT_RUN=r22g MAXGPT_GPUS=1 FAKE_MODE=halt "$RQ" RQ_LOG="$T/r22e.rq"
[ "$(rqn r22e)" = 0 ] || fail "r22e-g: a finished, paused or halted run must queue nothing: '$(rq r22e)'"
# links that get nowhere: the first two ask for a successor, the third stops asking; progress clears the count
mkdir -p "$T/r22h"
fg r22h MAXGPT_RUN=r22h MAXGPT_GPUS=1 FAKE_MODE=crash "$RQ" RQ_LOG="$T/r22h.rq"; rc=$?
[ $rc -eq 7 ] && [ "$(rqn r22h)" = 2 ] && [ "$(cat "$T/r22h/STRIKES")" = 1 ] || fail "r22h first crash: rc=$rc '$(rq r22h)' $(ls "$T/r22h")"
fg r22h MAXGPT_RUN=r22h MAXGPT_GPUS=1 FAKE_MODE=crash "$RQ" RQ_LOG="$T/r22h.rq"
[ "$(rqn r22h)" = 4 ] && [ "$(cat "$T/r22h/STRIKES")" = 2 ] || fail "r22h second crash: '$(rq r22h)'"
fg r22h MAXGPT_RUN=r22h MAXGPT_GPUS=1 FAKE_MODE=crash "$RQ" RQ_LOG="$T/r22h.rq"; rc=$?
[ $rc -eq 7 ] && [ "$(rqn r22h)" = 4 ] && [ "$(cat "$T/r22h/STRIKES")" = 3 ] && grep -q "3 links in a row ended without progress" "$T/r22h.log" || fail "r22h third crash must not queue: rc=$rc '$(rq r22h)' $(cat "$T/r22h.log")"
bg r22h MAXGPT_RUN=r22h MAXGPT_GPUS=1 FAKE_MODE=train FAKE_STEP=5 "$RQ" RQ_LOG="$T/r22h.rq"; A=$BG
until_true '[ "$(launches r22h)" = 4 ]' || fail "r22h: the fourth link never started"
touch "$T/r22h/STOP"; wait "$A"
[ "$(rqn r22h)" = 6 ] && [ ! -e "$T/r22h/STRIKES" ] || fail "r22h: progress must clear the count and queue again: '$(rq r22h)' $(ls "$T/r22h")"
# the same step twice is not progress, even with a checkpoint on disk
mkdir -p "$T/r22i/checkpoints"; echo '{"path": "ckpt.pt", "step": 5}' > "$T/r22i/checkpoints/latest.json"
fg r22i MAXGPT_RUN=r22i MAXGPT_GPUS=1 FAKE_MODE=crash FAKE_STEP=5 "$RQ" RQ_LOG="$T/r22i.rq"
[ "$(cat "$T/r22i/STRIKES" 2>/dev/null)" = 1 ] || fail "r22i: a link that ends on the step it started from made no progress: $(ls "$T/r22i") $(cat "$T/r22i.log")"
# NOQUEUE switches it off; a failing queue command changes nothing about the link's own ending
mkdir -p "$T/r22j"; touch "$T/r22j/NOQUEUE"
fg r22j MAXGPT_RUN=r22j MAXGPT_GPUS=1 FAKE_MODE=crash "$RQ" RQ_LOG="$T/r22j.rq"; rc=$?
[ $rc -eq 7 ] && [ "$(rqn r22j)" = 0 ] && grep -q "NOQUEUE is present" "$T/r22j.log" || fail "r22j: rc=$rc '$(rq r22j)' $(cat "$T/r22j.log")"
mkdir -p "$T/r22k"; bg r22k MAXGPT_RUN=r22k MAXGPT_GPUS=1 FAKE_MODE=train FAKE_STEP=3 "$RQ" RQ_LOG="$T/r22k.rq" RQ_RC=1; A=$BG
until_true '[ -f "$T/r22k/LAUNCHED" ]' || fail "r22k: never started"
touch "$T/r22k/STOP"; wait "$A"; rc=$?
[ $rc -eq 0 ] && grep -q "could not queue another 1-GPU link" "$T/r22k.log" || fail "r22k: rc=$rc $(cat "$T/r22k.log")"
# a bigger job that gives up waiting asks for a later try; a stalled link asks for a successor
mkdir -p "$T/r22l"; bg r22l MAXGPT_RUN=r22l MAXGPT_GPUS=1 FAKE_MODE=stubborn FAKE_SECS=5; A=$BG
until_true '[ -f "$T/r22l/LAUNCHED" ]' || fail "r22l: never started"
fg r22l_big MAXGPT_RUN=r22l MAXGPT_GPUS=4 FAKE_MODE=finish MAXGPT_HANDOFF_WAIT=2 "$RQ" RQ_LOG="$T/r22l.rq"; rc=$?
[ $rc -eq 4 ] && [ "$(rq r22l)" = "begin=now+6hours|ifnone=1|args=4" ] || fail "r22l: rc=$rc '$(rq r22l)' $(cat "$T/r22l_big.log")"
wait "$A"
mkdir -p "$T/r22m"; fg r22m MAXGPT_RUN=r22m MAXGPT_GPUS=2 FAKE_MODE=hang MAXGPT_STALL_S=2 "$RQ" RQ_LOG="$T/r22m.rq"; rc=$?
[ $rc -eq 6 ] && [ "$(rq r22m)" = "begin=|ifnone=1|args=2
begin=|ifnone=|args=--wake" ] && [ "$(cat "$T/r22m/STRIKES")" = 1 ] || fail "r22m: rc=$rc '$(rq r22m)' $(cat "$T/r22m.log")"

echo "[22b] HOLD keeps every link from training, whatever its size, and each one asks for a later look"
mkdir -p "$T/r22p"; echo "settings not final" > "$T/r22p/HOLD"
fg r22p MAXGPT_RUN=r22p MAXGPT_GPUS=4 FAKE_MODE=finish "$RQ" RQ_LOG="$T/r22p.rq"; rc=$?
[ $rc -eq 0 ] && [ ! -f "$T/r22p/LAUNCHED" ] && [ ! -e "$T/r22p/LOCK" ] && [ "$(rq r22p)" = "begin=now+1hour|ifnone=1|args=4" ] && grep -q "HOLD is present in r22p (settings not final)" "$T/r22p.log" || fail "r22p: rc=$rc '$(rq r22p)' $(ls "$T/r22p") $(cat "$T/r22p.log")"
fg r22p MAXGPT_RUN=r22p MAXGPT_GPUS=1 FAKE_MODE=finish "$RQ" RQ_LOG="$T/r22p.rq" MAXGPT_HOLD_RECHECK=now+10minutes
[ "$(rq r22p | tail -n 1)" = "begin=now+10minutes|ifnone=1|args=1" ] && [ ! -f "$T/r22p/LAUNCHED" ] || fail "r22p: the delay for the next look is a setting: '$(rq r22p)'"
fg r22p_plain MAXGPT_RUN=r22p MAXGPT_GPUS=1 FAKE_MODE=finish; rc=$?                      # without the queueing command it only leaves
[ $rc -eq 0 ] && [ ! -f "$T/r22p/LAUNCHED" ] && [ "$(rqn r22p)" = 2 ] || fail "r22p plain: rc=$rc"
mkdir -p "$T/r22q/LOCK"; echo "pid $$ 1 somewhere 0" > "$T/r22q/LOCK/owner"; touch "$T/r22q/HOLD"   # a hold is checked before anyone is asked to hand over
fg r22q MAXGPT_RUN=r22q MAXGPT_GPUS=4 FAKE_MODE=finish; rc=$?
[ $rc -eq 0 ] && [ ! -e "$T/r22q/STOP" ] && [ ! -e "$T/r22q/WAITING" ] || fail "r22q: a held link must not ask a running trainer to stop: $(ls "$T/r22q")"
rm -f "$T/r22p/HOLD"
fg r22p MAXGPT_RUN=r22p MAXGPT_GPUS=1 FAKE_MODE=finish "$RQ" RQ_LOG="$T/r22p.rq"; rc=$?
[ $rc -eq 0 ] && [ -f "$T/r22p/DONE" ] || fail "r22p: with HOLD gone the run must train: rc=$rc $(cat "$T/r22p.log")"

echo "[23] queue_run.sh: a begin time, no second link of a size that is already waiting, waking, and a clean environment for the new job"
mkdir -p "$T/sq2"; rm -f "$T/sb.log" "$T/sb.log.env"
cat > "$T/bin/scontrol" <<'SC'
#!/bin/bash
# stand-in: `scontrol show job ID` is answered from $SQ_DIR/show_ID (no such file: an unknown job); every other call is a change and is noted
if [ "${1:-} ${2:-}" = "show job" ]; then
    cat "$SQ_DIR/show_$3" 2>/dev/null && exit 0
    echo "slurm_load_jobs error: Invalid job id specified" >&2; exit 1
fi
echo "$*" >> "$SC_LOG"
SC
chmod +x "$T/bin/scontrol"
# ts SECONDS: the time that many seconds from now, as the scheduler writes it
ts() { local t=$(( $(date +%s) + $1 )); date -r "$t" +%Y-%m-%dT%H:%M:%S 2>/dev/null || date -d "@$t" +%Y-%m-%dT%H:%M:%S; }
# shown DIR JOB ELIGIBLE EXPECTED: what `scontrol show job` says of a waiting job that may start from ELIGIBLE and that the scheduler expects to start at EXPECTED
shown() { printf 'JobId=%s JobName=maxgpt-ultra-g1\n   JobState=PENDING Reason=None Dependency=(null)\n   RunTime=00:00:00 TimeLimit=2-00:00:00 TimeMin=N/A\n   SubmitTime=2026-12-01T17:51:52 EligibleTime=%s\n   AccrueTime=Unknown\n   StartTime=%s EndTime=Unknown Deadline=N/A\n' "$2" "$3" "$4" > "$T/$1/show_$2"; }
echo 777 > "$T/sq2/name_maxgpt-ultra-g1"; shown sq2 777 "$(ts 3600)" "$(ts 3600)"
out="$(PATH="$T/bin:$PATH" SQ_DIR="$T/sq2" SB_LOG="$T/sb.log" SC_LOG="$T/sc.log" MAXGPT_BEGIN=now+6hours MAXGPT_IF_NONE=1 MAXGPT_RUN=runs/x \
       SLURM_JOB_ID=999 SLURM_MEM_PER_NODE=2048 SBATCH_TIMELIMIT=5 TMPDIR=/tmp/job.999 CUDA_VISIBLE_DEVICES=0 bash "$QR" --no-pause -A acct9 1 2)"; rc=$?
[ $rc -eq 0 ] && [ "$(wc -l < "$T/sb.log" | tr -d ' ')" = 1 ] || fail "queue_run if-none: rc=$rc $out $(cat "$T/sb.log" 2>&1)"
echo "$out" | grep -q "a 1-GPU link is already waiting (job 777): not queueing another, and it may start from now+6hours$" || fail "queue_run if-none: $out"
[ "$(cat "$T/sc.log" 2>/dev/null)" = "update JobId=777 StartTime=now+6hours" ] || fail "queue_run if-none: the waiting link's start should be moved: '$(cat "$T/sc.log" 2>&1)'"
sbhas "2|unset| --parsable -A acct9 -J maxgpt-ultra-g2 --gres=gpu:h100:2 --cpus-per-task=4 --mem=96G -t 2-00:00:00 --signal=B:USR1@900 --begin=now+6hours slurm/aces/pretrain.sbatch "
echo "$out" | grep -q "queued a 2-GPU link: job 9001 (maxgpt-ultra-g2, limit 2-00:00:00, 4 cores, not before now+6hours)" || fail "queue_run begin: $out"
[ "$(cat "$T/sb.log.env")" = "excl=unset job=unset mem=unset sb=unset tmp=unset cuda=unset card=unset/unset/unset begin=unset ifnone=unset time=unset run=runs/x pause=unset requeue=[bash slurm/aces/queue_run.sh --no-pause -A acct9]" ] || fail "queue_run: the new job must not inherit the calling job's own facts, and must keep the run's settings: $(cat "$T/sb.log.env")"
rm -f "$T/sb.log" "$T/sb.log.env" "$T/sc.log"
out="$(PATH="$T/bin:$PATH" SQ_DIR="$T/sq2" SB_LOG="$T/sb.log" SC_LOG="$T/sc.log" MAXGPT_IF_NONE=1 bash "$QR" --no-pause -A acct9 1)"
[ ! -e "$T/sc.log" ] && [ ! -e "$T/sb.log" ] && echo "$out" | grep -q "a 1-GPU link is already waiting (job 777): not queueing another$" || fail "queue_run if-none without a begin time must change nothing: $out '$(cat "$T/sc.log" 2>&1)'"
out="$(PATH="$T/bin:$PATH" SQ_DIR="$T/sq2" SB_LOG="$T/sb.log" SC_LOG="$T/sc.log" MAXGPT_IF_NONE=1 MAXGPT_BEGIN=now+9minutes bash "$QR" -n --no-pause -A acct9 1)"
[ ! -e "$T/sc.log" ] && [ ! -e "$T/sb.log" ] && echo "$out" | grep -q "not queueing another (would run: scontrol update JobId=777 StartTime=now+9minutes)$" || fail "queue_run -n if-none must change nothing: $out"
# A waiting link that may already start keeps its start. It is the one that gets the nodes its own kind has just left, and a new
# start also takes the age that ranks it. On 16 Dec 2026 a link that had been in line for two days was moved to "five minutes from
# now" as the one before it ended, and 30 seconds later another job had one of the two nodes.
if_none() { rm -f "$T/sb.log" "$T/sc.log"; out="$(PATH="$T/bin:$PATH" SQ_DIR="$T/sq2" SB_LOG="$T/sb.log" SC_LOG="$T/sc.log" MAXGPT_IF_NONE=1 MAXGPT_BEGIN=now+5minutes bash "$QR" "$@" --no-pause -A acct9 1 2>&1)"; }
shown sq2 777 "$(ts -60)" "$(ts 36000)"                 # it may start, and is expected to in ten hours: the first is what counts
for dry in "" -n; do
    if_none $dry
    [ ! -e "$T/sc.log" ] && [ ! -e "$T/sb.log" ] && echo "$out" | grep -q "a 1-GPU link is already waiting (job 777): not queueing another, and it keeps its place in line: it may start as soon as it can$" \
        || fail "queue_run if-none $dry: a link that may already start must keep its start: $out '$(cat "$T/sc.log" 2>&1)'"
done
shown sq2 777 "$(ts 300)" Unknown                       # five minutes ahead is still ahead
if_none; [ "$(cat "$T/sc.log" 2>/dev/null)" = "update JobId=777 StartTime=now+5minutes" ] || fail "queue_run if-none: a start that is still ahead is moved: $out '$(cat "$T/sc.log" 2>&1)'"
for answer in none Unknown "Today 13:20"; do            # no word on when it may start: whoever does not know leaves it alone
    if [ "$answer" = none ]; then rm -f "$T/sq2/show_777"; else shown sq2 777 "$answer" "$(ts 3600)"; fi
    if_none
    [ ! -e "$T/sc.log" ] && [ ! -e "$T/sb.log" ] && echo "$out" | grep -q "a 1-GPU link is already waiting (job 777): not queueing another, and its start is left as it is: the scheduler does not say when that is$" \
        || fail "queue_run if-none: a start that cannot be read ($answer) must be left alone: $out '$(cat "$T/sc.log" 2>&1)'"
done
out="$(PATH="$T/bin:$PATH" SQ_DIR="$T/sq2" SB_LOG="$T/sb.log" bash "$QR" --no-pause -A acct9 1)"          # without MAXGPT_IF_NONE the waiting link is no obstacle
[ "$(wc -l < "$T/sb.log" | tr -d ' ')" = 1 ] && ! grep -q -- "--begin" "$T/sb.log" || fail "queue_run plain: $out $(cat "$T/sb.log" 2>&1)"
printf '501 maxgpt-ultra-g1\n502 maxgpt-proxy\n503 maxgpt-ultra-g4\n504 maxgpt-ultra-g4x\n505 maxgpt-ultra-g1-55m\n506 maxgpt-ultra-g1-55\n507 maxgpt-ultra-g1-m\n' > "$T/sq2/pending"
rm -f "$T/sb.log" "$T/sc.log"
out="$(PATH="$T/bin:$PATH" SQ_DIR="$T/sq2" SB_LOG="$T/sb.log" SC_LOG="$T/sc.log" bash "$QR" -A acct9 --wake)"; rc=$?
[ $rc -eq 0 ] && [ ! -e "$T/sb.log" ] && [ "$(cat "$T/sc.log")" = "update JobId=501 StartTime=now
update JobId=503 StartTime=now
update JobId=505 StartTime=now" ] || fail "queue_run --wake must touch only this run's waiting links and submit nothing: rc=$rc '$(cat "$T/sc.log" 2>&1)' $out"
rm -f "$T/sc.log"
out="$(PATH="$T/bin:$PATH" SQ_DIR="$T/sq2" SB_LOG="$T/sb.log" SC_LOG="$T/sc.log" bash "$QR" -n -A acct9 --wake)"
[ ! -e "$T/sc.log" ] && [ "$(echo "$out" | grep -c "^would run: scontrol update JobId=")" = 3 ] || fail "queue_run -n --wake must change nothing: $out"
shown sq2 501 "$(ts -60)" "$(ts 36000)"; shown sq2 503 "$(ts 3600)" Unknown      # 501 is awake and would only lose its age; nothing is known of 505, so it is woken
out="$(PATH="$T/bin:$PATH" SQ_DIR="$T/sq2" SB_LOG="$T/sb.log" SC_LOG="$T/sc.log" bash "$QR" -A acct9 --wake)"; rc=$?
[ $rc -eq 0 ] && [ "$(cat "$T/sc.log")" = "update JobId=503 StartTime=now
update JobId=505 StartTime=now" ] && [ "$(echo "$out" | grep -c "may start as soon as it can")" = 3 ] || fail "queue_run --wake must leave a link that may already start alone: rc=$rc '$(cat "$T/sc.log" 2>&1)' $out"
rm -f "$T/sc.log" "$T/sq2"/show_*

echo "[24] the two scripts together: a link queued by queue_run.sh that stops at its limit queues its successor through it"
rm -f "$T/sb.log" "$T/sb.log.env" "$T/sc.log"; mkdir -p "$T/sq3"
mkdir -p "$T/slurm/aces"; cp "$QR" "$T/slurm/aces/queue_run.sh"      # reached by the relative path a link is handed, from the run's root
printf '601 maxgpt-ultra-g4\n602 maxgpt-proxy\n' > "$T/sq3/pending"
mkdir -p "$T/r24"
( cd "$T" && export PATH="$T/bin:$PATH" SQ_DIR="$T/sq3" SB_LOG="$T/sb.log" SC_LOG="$T/sc.log" MAXGPT_ROOT="$T" MAXGPT_LAUNCH="$T/fake_launch.sh" $FAST \
  MAXGPT_RUN=r24 MAXGPT_GPUS=2 FAKE_MODE=train FAKE_STEP=12 MAXGPT_PAUSE_AT_STEP=19072 "MAXGPT_REQUEUE=bash slurm/aces/queue_run.sh -A acct9" && exec bash "$SCRIPT" ) > "$T/r24.log" 2>&1 &
A=$!
until_true '[ -f "$T/r24/LAUNCHED" ]' || fail "r24: never started: $(cat "$T/r24.log")"
touch "$T/r24/STOP"; wait "$A"; rc=$?
[ $rc -eq 0 ] && [ "$(wc -l < "$T/sb.log" | tr -d ' ')" = 1 ] || fail "r24: rc=$rc $(cat "$T/sb.log" 2>&1) $(cat "$T/r24.log")"
sbhas "2|19072| --parsable -A acct9 -J maxgpt-ultra-g2 --gres=gpu:h100:2 --cpus-per-task=4 --mem=96G -t 2-00:00:00 --signal=B:USR1@900 slurm/aces/pretrain.sbatch "
grep -q "begin=unset ifnone=unset time=unset run=r24 pause=19072 requeue=\[bash slurm/aces/queue_run.sh -A acct9\]$" "$T/sb.log.env" || fail "r24: the successor's settings: $(cat "$T/sb.log.env")"
[ "$(cat "$T/sc.log")" = "update JobId=601 StartTime=now" ] || fail "r24: the waiting 4-GPU link should have been woken, and only it: '$(cat "$T/sc.log" 2>&1)'"
grep -q "queued a 2-GPU link: job 9001" "$T/r24.log" && grep -q "asked for another 2-GPU link to carry on from step 12" "$T/r24.log" || fail "r24: $(cat "$T/r24.log")"
# and when a link of that size is already waiting, the stopping link does not add a second one
echo 610 > "$T/sq3/name_maxgpt-ultra-g2"; rm -f "$T/sb.log" "$T/sb.log.env"; mkdir -p "$T/r24b"
( cd "$T" && export PATH="$T/bin:$PATH" SQ_DIR="$T/sq3" SB_LOG="$T/sb.log" SC_LOG="$T/sc.log" MAXGPT_ROOT="$T" MAXGPT_LAUNCH="$T/fake_launch.sh" $FAST \
  MAXGPT_RUN=r24b MAXGPT_GPUS=2 FAKE_MODE=train FAKE_STEP=12 MAXGPT_PAUSE_AT_STEP=19072 "MAXGPT_REQUEUE=bash slurm/aces/queue_run.sh -A acct9" && exec bash "$SCRIPT" ) > "$T/r24b.log" 2>&1 &
A=$!
until_true '[ -f "$T/r24b/LAUNCHED" ]' || fail "r24b: never started"
touch "$T/r24b/STOP"; wait "$A"
[ ! -e "$T/sb.log" ] && grep -q "a 2-GPU link is already waiting (job 610): not queueing another" "$T/r24b.log" || fail "r24b: $(cat "$T/sb.log" 2>&1) $(cat "$T/r24b.log")"
# The hand-over of 16 Dec 2026: a link stops for another job while the next of its own kind waits. That one keeps its start when it
# may already use it (r24e), and gets the start of the next look when its own is still ahead (r24f).
for case in "r24e|-60" "r24f|7200"; do
    r="${case%%|*}"
    shown sq3 610 "$(ts "${case#*|}")" "$(ts 36000)"; rm -f "$T/sb.log" "$T/sb.log.env" "$T/sc.log"; mkdir -p "$T/$r"
    ( cd "$T" && export PATH="$T/bin:$PATH" SQ_DIR="$T/sq3" SB_LOG="$T/sb.log" SC_LOG="$T/sc.log" MAXGPT_ROOT="$T" MAXGPT_LAUNCH="$T/fake_launch.sh" $FAST \
      MAXGPT_RUN="$r" MAXGPT_GPUS=2 FAKE_MODE=train FAKE_STEP=12 MAXGPT_PAUSE_AT_STEP=19072 "MAXGPT_REQUEUE=bash slurm/aces/queue_run.sh -A acct9" && exec bash "$SCRIPT" ) > "$T/$r.log" 2>&1 &
    A=$!
    until_true '[ -f "$T/$r/LAUNCHED" ]' || fail "$r: never started: $(cat "$T/$r.log")"
    echo "pid $$ 4 node 0 0 100" > "$T/$r/WAITING"; touch "$T/$r/STOP"; wait "$A"
    grep -q "handing the run to pid $$ 4 " "$T/$r.log" && grep -q "a 2-GPU link is already waiting (job 610): not queueing another" "$T/$r.log" && [ ! -e "$T/sb.log" ] || fail "$r: $(cat "$T/sb.log" 2>&1) $(cat "$T/$r.log")"
done
[ "$(cat "$T/sc.log" 2>/dev/null)" = "update JobId=610 StartTime=now+6hours" ] || fail "r24f: a start that is still ahead is moved to the next look: '$(cat "$T/sc.log" 2>&1)' $(cat "$T/r24f.log")"
grep -q "(job 610): not queueing another, and it keeps its place in line: it may start as soon as it can$" "$T/r24e.log" || fail "r24e: the next link must keep the start it has: $(cat "$T/r24e.log")"
rm -f "$T/sq3/show_610"
# The nodes no link may be given: a link hands on the list it was queued with (r24c), and when the settings
# file it reads at its start names a list, that one, whatever the link was queued with (r24d). The second is
# what keeps a node off a run for good: a node added only to a waiting job is not in what that job hands on.
rm -f "$T/sq3/name_maxgpt-ultra-g2"
for case in "r24c||nOld" "r24d|nA,nB|nA,nB"; do
    r="${case%%|*}"; rest="${case#*|}"; infile="${rest%%|*}"; want="${rest#*|}"
    rm -f "$T/sb.log" "$T/sb.log.env" "$T/slurm/env.sh"; mkdir -p "$T/$r"
    [ -n "$infile" ] && echo "export MAXGPT_EXCLUDE=\"$infile\"" > "$T/slurm/env.sh"
    ( cd "$T" && export PATH="$T/bin:$PATH" SQ_DIR="$T/sq3" SB_LOG="$T/sb.log" SC_LOG="$T/sc.log" MAXGPT_ROOT="$T" MAXGPT_LAUNCH="$T/fake_launch.sh" $FAST \
      MAXGPT_RUN="$r" MAXGPT_GPUS=2 FAKE_MODE=train FAKE_STEP=12 MAXGPT_PAUSE_AT_STEP=19072 MAXGPT_EXCLUDE=nOld "MAXGPT_REQUEUE=bash slurm/aces/queue_run.sh -A acct9" && exec bash "$SCRIPT" ) > "$T/$r.log" 2>&1 &
    A=$!
    until_true '[ -f "$T/$r/LAUNCHED" ]' || { rm -f "$T/slurm/env.sh"; fail "$r: never started: $(cat "$T/$r.log")"; }
    touch "$T/$r/STOP"; wait "$A"; rc=$?
    rm -f "$T/slurm/env.sh"                                          # the other tests run without a settings file
    [ $rc -eq 0 ] && [ "$(wc -l < "$T/sb.log" | tr -d ' ')" = 1 ] || fail "$r: rc=$rc $(cat "$T/sb.log" 2>&1) $(cat "$T/$r.log")"
    sbhas "2|19072| --parsable -A acct9 -J maxgpt-ultra-g2 --gres=gpu:h100:2 --cpus-per-task=4 --mem=96G -t 2-00:00:00 --signal=B:USR1@900 --exclude=$want slurm/aces/pretrain.sbatch "
    grep -q "^excl=$want job=" "$T/sb.log.env" || fail "$r: the successor must be handed the list '$want': $(cat "$T/sb.log.env")"
done

echo "[25] a job that knows its time limit signs the lock with it, and the run goes to the job that can train it for longer"
mkdir -p "$T/r25a"; t0=$(date +%s); bg r25a MAXGPT_RUN=r25a MAXGPT_GPUS=1 FAKE_MODE=train MAXGPT_LIMIT_S=1000; A=$BG
until_true '[ -f "$T/r25a/LAUNCHED" ]' || fail "r25a: never started"
set -- $(owner r25a)
[ "$#" -eq 7 ] && [ "$1 $2 $3 $7" = "pid $A 1 100" ] && [ "$6" -ge $((t0 + 1000)) ] && [ "$6" -le $((t0 + 1015)) ] || fail "r25a: the lock line should carry the job's deadline ($t0 + 1000) and the worth of its GPUs (100): '$(owner r25a)'"
bg r25a2 MAXGPT_RUN=r25a MAXGPT_GPUS=1 FAKE_MODE=train MAXGPT_LIMIT_S=50000; B=$BG      # same size, far more time: it takes over
wait "$A"; rc=$?
[ $rc -eq 0 ] && grep -q "handing the run to pid $B 1 " "$T/r25a.log" || fail "r25a: the link with little time left should hand over: rc=$rc $(cat "$T/r25a.log") $(cat "$T/r25a2.log")"
until_true '[ "$(launches r25a)" = 2 ]' || fail "r25a: the link with more time never trained: $(cat "$T/r25a2.log")"
grep -q "is training this run on 1 GPU(s); this job has 1: asking it to checkpoint and hand over (it can still train for [0-9]* GPU-minutes, this job for 833)" "$T/r25a2.log" || fail "r25a: $(cat "$T/r25a2.log")"
case "$(owner r25a)" in "pid $B 1 "*) ;; *) fail "r25a: the lock should now name the newcomer: '$(owner r25a)'";; esac
touch "$T/r25a/STOP"; wait "$B"
# a link that hands the run over asks for its next look by the newcomer's deadline
mkdir -p "$T/r25n"; bg r25n MAXGPT_RUN=r25n MAXGPT_GPUS=1 FAKE_MODE=train FAKE_STEP=2 MAXGPT_LIMIT_S=2000 "$RQ" RQ_LOG="$T/r25n.rq"; A=$BG
until_true '[ "$(rqn r25n)" = 1 ]' || fail "r25n: never started"
bg r25n2 MAXGPT_RUN=r25n MAXGPT_GPUS=1 FAKE_MODE=finish MAXGPT_LIMIT_S=4100; B=$BG
wait "$A"; wait "$B"
[ "$(rq r25n | tail -n 1)" = "begin=now+50minutes|ifnone=1|args=1" ] && [ "$(rqn r25n)" = 2 ] || fail "r25n: '$(rq r25n)' $(cat "$T/r25n.log")"
# under Slurm the deadline is the one the scheduler gave the job
mkdir -p "$T/r25h"
sl r25h MAXGPT_RUN=r25h SLURM_JOB_ID=225 CUDA_VISIBLE_DEVICES=0 SLURM_JOB_START_TIME=1999990000 SLURM_JOB_END_TIME=1999999999 FAKE_MODE=finish
set -- $(cat "$T/r25h/OWNER_SEEN" 2>/dev/null); [ "$#" -eq 7 ] && [ "$1 $2 $3 $6 $7" = "slurm 225 1 1999999999 100" ] || fail "r25h: under Slurm the deadline is SLURM_JOB_END_TIME: '$(cat "$T/r25h/OWNER_SEEN" 2>&1)' $(cat "$T/r25h.log")"
# same size and about the same time left: the newcomer leaves, and asks for a look when a link like it would be of use
mkdir -p "$T/r25b"; bg r25b MAXGPT_RUN=r25b MAXGPT_GPUS=1 FAKE_MODE=train MAXGPT_LIMIT_S=36000; A=$BG
until_true '[ -f "$T/r25b/LAUNCHED" ]' || fail "r25b: never started"
fg r25b2 MAXGPT_RUN=r25b MAXGPT_GPUS=1 FAKE_MODE=finish MAXGPT_LIMIT_S=36000 "$RQ" RQ_LOG="$T/r25b.rq"; rc=$?
[ $rc -eq 0 ] && [ "$(rq r25b)" = "begin=now+200minutes|ifnone=1|args=1" ] && [ "$(launches r25b)" = 1 ] && [ ! -e "$T/r25b/STOP" ] && [ ! -e "$T/r25b/WAITING" ] || fail "r25b: rc=$rc '$(rq r25b)' $(ls "$T/r25b") $(cat "$T/r25b2.log")"
grep -q "this job has 1: nothing to do (it can still train for [0-9]* GPU-minutes, this job for 600)" "$T/r25b2.log" || fail "r25b: $(cat "$T/r25b2.log")"
# more time, but less than half as much again: not worth a restart
fg r25b3 MAXGPT_RUN=r25b MAXGPT_GPUS=1 FAKE_MODE=finish MAXGPT_LIMIT_S=40500 "$RQ" RQ_LOG="$T/r25b3.rq"; rc=$?
[ $rc -eq 0 ] && [ "$(rq r25b3)" = "begin=now+150minutes|ifnone=1|args=1" ] && [ ! -e "$T/r25b/STOP" ] || fail "r25b3: rc=$rc '$(rq r25b3)' $(cat "$T/r25b3.log")"
# half as much again is enough
bg r25b4 MAXGPT_RUN=r25b MAXGPT_GPUS=1 FAKE_MODE=finish MAXGPT_LIMIT_S=54100; B=$BG
wait "$A"; wait "$B"; rc=$?
[ $rc -eq 0 ] && [ -f "$T/r25b/DONE" ] && [ "$(launches r25b)" = 2 ] || fail "r25b4: a job with half as much time again should take over: rc=$rc $(cat "$T/r25b4.log")"
# many times the other's time, but under the least gain a take-over must bring (15 minutes)
mkdir -p "$T/r25f"; bg r25f MAXGPT_RUN=r25f MAXGPT_GPUS=1 FAKE_MODE=train MAXGPT_LIMIT_S=100; A=$BG
until_true '[ -f "$T/r25f/LAUNCHED" ]' || fail "r25f: never started"
fg r25f2 MAXGPT_RUN=r25f MAXGPT_GPUS=1 FAKE_MODE=finish MAXGPT_LIMIT_S=600 "$RQ" RQ_LOG="$T/r25f.rq"; rc=$?
[ $rc -eq 0 ] && [ "$(rq r25f)" = "begin=now+5minutes|ifnone=1|args=1" ] && [ ! -e "$T/r25f/STOP" ] && [ "$(launches r25f)" = 1 ] || fail "r25f: rc=$rc '$(rq r25f)' $(cat "$T/r25f2.log")"
fg r25f3 MAXGPT_RUN=r25f MAXGPT_GPUS=1 FAKE_MODE=finish MAXGPT_LIMIT_S=600 MAXGPT_RENEW_GAIN=400 MAXGPT_HANDOFF_WAIT=20; rc=$?   # the least gain is a setting
wait "$A"
[ $rc -eq 0 ] && [ -f "$T/r25f/DONE" ] || fail "r25f3: with a least gain of 400 seconds the job should take over: rc=$rc $(cat "$T/r25f3.log")"
# a smaller job with far more time does not stop a bigger one that is about to end: it stays, and has the run the moment that one has finished by itself
mkdir -p "$T/r25c"; bg r25c MAXGPT_RUN=r25c MAXGPT_GPUS=4 FAKE_MODE=train FAKE_STEP=3 MAXGPT_LIMIT_S=30 "$RQ" RQ_LOG="$T/r25c.rq"; A=$BG
until_true '[ -f "$T/r25c/LAUNCHED" ]' || fail "r25c: never started"
bg r25c2 MAXGPT_RUN=r25c MAXGPT_GPUS=1 FAKE_MODE=finish MAXGPT_LIMIT_S=50000; B=$BG
until_true 'case "$(head -n 1 "$T/r25c/WAITING" 2>/dev/null)" in "pid '"$B"' 1 "*) true;; *) false;; esac' || fail "r25c2: the smaller job never signed up to wait: $(cat "$T/r25c2.log")"
sleep 1
[ ! -e "$T/r25c/STOP" ] && kill -0 "$A" 2>/dev/null && kill -0 "$B" 2>/dev/null && [ "$(launches r25c)" = 1 ] || fail "r25c2: a job with less speed must neither stop the one in charge nor leave when that one is about to end: $(ls "$T/r25c") $(cat "$T/r25c2.log")"
grep -q "pid $A is training this run on 4 GPU(s) and its time ends in 1 minute(s); this job has 1: staying to take the run when it has finished (it is not asked to stop)" "$T/r25c2.log" || fail "r25c2: $(cat "$T/r25c2.log")"
[ "$(grep -c "staying to take the run" "$T/r25c2.log")" = 1 ] || fail "r25c2: that it stays is said once, not at every look: $(cat "$T/r25c2.log")"
kill -USR1 "$A"; wait "$A"; rc=$?                                    # the bigger job reaches its own limit
[ $rc -eq 0 ] && grep -q "link ended cleanly at step 3: handing the run to pid $B 1 " "$T/r25c.log" || fail "r25c: at its own end the bigger job should name the job that stayed: rc=$rc $(cat "$T/r25c.log")"
[ "$(rq r25c | tail -n 1)" = "begin=now+6hours|ifnone=1|args=4" ] && [ "$(rqn r25c)" = 2 ] || fail "r25c: the bigger link asks for a later look (a link of 30 seconds like it could never take the run back), and wakes nobody: '$(rq r25c)'"
wait "$B"; rc=$?
[ $rc -eq 0 ] && [ -f "$T/r25c/DONE" ] && [ "$(launches r25c)" = 2 ] && [ ! -e "$T/r25c/WAITING" ] || fail "r25c2: the job that stayed should have trained: rc=$rc $(ls "$T/r25c") $(cat "$T/r25c2.log")"
# when the bigger one is not about to end, the smaller one leaves, and asks for a look for the moment it would stay (half an hour before that end)
mkdir -p "$T/r25r"; bg r25r MAXGPT_RUN=r25r MAXGPT_GPUS=4 FAKE_MODE=train MAXGPT_LIMIT_S=10000; A=$BG
until_true '[ -f "$T/r25r/LAUNCHED" ]' || fail "r25r: never started"
fg r25r2 MAXGPT_RUN=r25r MAXGPT_GPUS=1 FAKE_MODE=finish MAXGPT_LIMIT_S=900000 "$RQ" RQ_LOG="$T/r25r.rq"; rc=$?
[ $rc -eq 0 ] && [ "$(rq r25r)" = "begin=now+137minutes|ifnone=1|args=1" ] && [ ! -e "$T/r25r/STOP" ] && [ ! -e "$T/r25r/WAITING" ] && [ "$(launches r25r)" = 1 ] || fail "r25r2: rc=$rc '$(rq r25r)' $(ls "$T/r25r") $(cat "$T/r25r2.log")"
grep -q "pid $A is training this run on 4 GPU(s); this job has 1: nothing to do (it can still train for 66[67] GPU-minutes, this job for 15000)" "$T/r25r2.log" || fail "r25r2: $(cat "$T/r25r2.log")"
# how long before that end it stays is a setting
fg r25r3 MAXGPT_RUN=r25r MAXGPT_GPUS=1 FAKE_MODE=finish MAXGPT_LIMIT_S=900000 MAXGPT_WAIT_END=4000 "$RQ" RQ_LOG="$T/r25r3.rq"; rc=$?
[ $rc -eq 0 ] && [ "$(rq r25r3)" = "begin=now+100minutes|ifnone=1|args=1" ] && [ ! -e "$T/r25r/WAITING" ] || fail "r25r3: rc=$rc '$(rq r25r3)' $(cat "$T/r25r3.log")"
bg r25r4 MAXGPT_RUN=r25r MAXGPT_GPUS=1 FAKE_MODE=finish MAXGPT_LIMIT_S=900000 MAXGPT_WAIT_END=10000; B=$BG
until_true 'case "$(head -n 1 "$T/r25r/WAITING" 2>/dev/null)" in "pid '"$B"' 1 "*) true;; *) false;; esac' || fail "r25r4: with a longer wait allowed the smaller job should stay: $(cat "$T/r25r4.log")"
grep -q "its time ends in 16[67] minute(s); this job has 1: staying" "$T/r25r4.log" || fail "r25r4: $(cat "$T/r25r4.log")"
# a job of the bigger one's own kind that comes to renew the run is not held back by the smaller one that waits: it asks, and the smaller one leaves
bg r25r5 MAXGPT_RUN=r25r MAXGPT_GPUS=4 FAKE_MODE=train MAXGPT_LIMIT_S=40000 MAXGPT_HANDOFF_WAIT=30; C=$BG
wait "$A"; rc=$?
[ $rc -eq 0 ] && grep -q "handing the run to pid $C 4 " "$T/r25r.log" || fail "r25r5: the link that renews the run should get it: rc=$rc $(cat "$T/r25r.log") $(cat "$T/r25r5.log")"
wait "$B"; rc=$?
[ $rc -eq 0 ] && grep -q "pid $C (4 GPU(s)) is waiting to take over this run; this job has 1: nothing to do" "$T/r25r4.log" || fail "r25r4: the smaller job should give way to the link that asked: rc=$rc $(cat "$T/r25r4.log")"
until_true '[ "$(launches r25r)" = 2 ]' || fail "r25r5: never trained: $(cat "$T/r25r5.log")"
case "$(owner r25r)" in "pid $C 4 "*) ;; *) fail "r25r5: '$(owner r25r)'";; esac
touch "$T/r25r/STOP"; wait "$C"
# a smaller job that could not go on for a quarter of an hour after the bigger one's end has no reason to stay
mkdir -p "$T/r25s"; bg r25s MAXGPT_RUN=r25s MAXGPT_GPUS=4 FAKE_MODE=train MAXGPT_LIMIT_S=200; A=$BG
until_true '[ -f "$T/r25s/LAUNCHED" ]' || fail "r25s: never started"
fg r25s2 MAXGPT_RUN=r25s MAXGPT_GPUS=1 FAKE_MODE=finish MAXGPT_LIMIT_S=1000; rc=$?
[ $rc -eq 0 ] && [ ! -e "$T/r25s/WAITING" ] && [ ! -e "$T/r25s/STOP" ] && grep -q "this job has 1: nothing to do" "$T/r25s2.log" || fail "r25s2: rc=$rc $(ls "$T/r25s") $(cat "$T/r25s2.log")"
# of two smaller jobs that would both stay, the one that could take the run from the other keeps the place
bg r25s3 MAXGPT_RUN=r25s MAXGPT_GPUS=1 FAKE_MODE=finish MAXGPT_LIMIT_S=5000; W=$BG
until_true 'case "$(head -n 1 "$T/r25s/WAITING" 2>/dev/null)" in "pid '"$W"' 1 "*) true;; *) false;; esac' || fail "r25s3: never signed up to wait: $(cat "$T/r25s3.log")"
fg r25s4 MAXGPT_RUN=r25s MAXGPT_GPUS=1 FAKE_MODE=finish MAXGPT_LIMIT_S=6000; rc=$?
[ $rc -eq 0 ] && grep -q "pid $W (1 GPU(s)) is waiting to take over this run; this job has 1: nothing to do" "$T/r25s4.log" || fail "r25s4: a job like the one that waits must leave it its place: rc=$rc $(cat "$T/r25s4.log")"
bg r25s5 MAXGPT_RUN=r25s MAXGPT_GPUS=2 FAKE_MODE=train MAXGPT_LIMIT_S=5000; N=$BG
wait "$W"; rc=$?
[ $rc -eq 0 ] && grep -q "pid $N (2 GPU(s)) is waiting to take over this run; this job has 1: nothing to do" "$T/r25s3.log" || fail "r25s3: one card should give its place to two that also wait: rc=$rc $(cat "$T/r25s3.log") $(cat "$T/r25s5.log")"
[ ! -e "$T/r25s/STOP" ] && kill -0 "$A" 2>/dev/null || fail "r25s5: two cards do not stop four either: $(ls "$T/r25s")"
kill -USR1 "$A"; wait "$A"
until_true '[ "$(launches r25s)" = 2 ]' || fail "r25s5: the two-card job that stayed never trained: $(cat "$T/r25s5.log")"
case "$(owner r25s)" in "pid $N 2 "*) ;; *) fail "r25s5: '$(owner r25s)'";; esac
touch "$T/r25s/STOP"; wait "$N"
# a job of the SAME speed with a little more time does not stay either: staying is for jobs that may not ask; this one comes back when it can
mkdir -p "$T/r25t"; bg r25t MAXGPT_RUN=r25t MAXGPT_GPUS=1 FAKE_MODE=train MAXGPT_LIMIT_S=1700; A=$BG
until_true '[ -f "$T/r25t/LAUNCHED" ]' || fail "r25t: never started"
fg r25t2 MAXGPT_RUN=r25t MAXGPT_GPUS=1 FAKE_MODE=finish MAXGPT_LIMIT_S=2000 MAXGPT_RENEW_GAIN=100 "$RQ" RQ_LOG="$T/r25t.rq"; rc=$?
[ $rc -eq 0 ] && [ "$(rq r25t)" = "begin=now+7minutes|ifnone=1|args=1" ] && [ ! -e "$T/r25t/WAITING" ] && [ ! -e "$T/r25t/STOP" ] && ! grep -q "staying" "$T/r25t2.log" || fail "r25t2: rc=$rc '$(rq r25t)' $(ls "$T/r25t") $(cat "$T/r25t2.log")"
touch "$T/r25t/STOP"; wait "$A"
# a bigger job that is long past its own deadline and still there (its limit was raised, or the line is wrong): the smaller one neither stays nor looks every five minutes
mkdir -p "$T/r25u/LOCK"; echo "pid $$ 4 somewhere 0 $(( $(date +%s) - 5000 )) 100" > "$T/r25u/LOCK/owner"
fg r25u MAXGPT_RUN=r25u MAXGPT_GPUS=1 FAKE_MODE=finish MAXGPT_LIMIT_S=50000 "$RQ" RQ_LOG="$T/r25u.rq"; rc=$?
[ $rc -eq 0 ] && [ ! -f "$T/r25u/LAUNCHED" ] && [ ! -e "$T/r25u/WAITING" ] && [ ! -e "$T/r25u/STOP" ] && [ "$(rq r25u)" = "begin=now+6hours|ifnone=1|args=1" ] || fail "r25u: rc=$rc '$(rq r25u)' $(ls "$T/r25u") $(cat "$T/r25u.log")"
echo "pid $$ 4 somewhere 0 $(( $(date +%s) - 600 )) 100" > "$T/r25u/LOCK/owner"       # ten minutes past it: that is still "about to end"
fg r25u3 MAXGPT_RUN=r25u MAXGPT_GPUS=1 FAKE_MODE=finish MAXGPT_LIMIT_S=200 "$RQ" RQ_LOG="$T/r25u3.rq"; rc=$?   # too short a job to stay, but a look five minutes on is in order
[ $rc -eq 0 ] && [ ! -e "$T/r25u/WAITING" ] && [ "$(rq r25u3)" = "begin=now+5minutes|ifnone=1|args=1" ] || fail "r25u3: rc=$rc '$(rq r25u3)' $(cat "$T/r25u3.log")"
bg r25u2 MAXGPT_RUN=r25u MAXGPT_GPUS=1 FAKE_MODE=finish MAXGPT_LIMIT_S=50000; B=$BG
until_true 'case "$(head -n 1 "$T/r25u/WAITING" 2>/dev/null)" in "pid '"$B"' 1 "*) true;; *) false;; esac' || fail "r25u2: never signed up to wait: $(cat "$T/r25u2.log")"
grep -q "its time ends in 0 minute(s); this job has 1: staying" "$T/r25u2.log" || fail "r25u2: $(cat "$T/r25u2.log")"
rm -rf "$T/r25u/LOCK"; wait "$B"; rc=$?
[ $rc -eq 0 ] && [ -f "$T/r25u/DONE" ] || fail "r25u2: rc=$rc $(cat "$T/r25u2.log")"
# a bigger job with little time leaves a smaller one with a lot alone
mkdir -p "$T/r25d"; bg r25d MAXGPT_RUN=r25d MAXGPT_GPUS=1 FAKE_MODE=train MAXGPT_LIMIT_S=30000; A=$BG
until_true '[ -f "$T/r25d/LAUNCHED" ]' || fail "r25d: never started"
fg r25d2 MAXGPT_RUN=r25d MAXGPT_GPUS=2 FAKE_MODE=finish MAXGPT_LIMIT_S=1000 "$RQ" RQ_LOG="$T/r25d.rq"; rc=$?
[ $rc -eq 0 ] && [ "$(rq r25d)" = "begin=now+6hours|ifnone=1|args=2" ] && [ ! -e "$T/r25d/STOP" ] && [ "$(launches r25d)" = 1 ] || fail "r25d: rc=$rc '$(rq r25d)' $(cat "$T/r25d2.log")"
# when only one of the two deadlines is known the old rule holds: the bigger job wins, an equal one leaves
fg r25d3 MAXGPT_RUN=r25d MAXGPT_GPUS=1 FAKE_MODE=finish "$RQ" RQ_LOG="$T/r25d3.rq"; rc=$?
[ $rc -eq 0 ] && [ "$(rq r25d3)" = "begin=now+6hours|ifnone=1|args=1" ] && [ ! -e "$T/r25d/STOP" ] || fail "r25d3: rc=$rc '$(rq r25d3)' $(cat "$T/r25d3.log")"
touch "$T/r25d/STOP"; wait "$A"
mkdir -p "$T/r25j"; bg r25j MAXGPT_RUN=r25j MAXGPT_GPUS=1 FAKE_MODE=train MAXGPT_LIMIT_S=7200; A=$BG   # a newcomer that does not know its own limit cannot say when it would be of use
until_true '[ -f "$T/r25j/LAUNCHED" ]' || fail "r25j: never started"
fg r25j2 MAXGPT_RUN=r25j MAXGPT_GPUS=1 FAKE_MODE=finish "$RQ" RQ_LOG="$T/r25j.rq"; rc=$?
[ $rc -eq 0 ] && [ "$(rq r25j)" = "begin=now+6hours|ifnone=1|args=1" ] || fail "r25j: rc=$rc '$(rq r25j)' $(cat "$T/r25j2.log")"
touch "$T/r25j/STOP"; wait "$A"
mkdir -p "$T/r25o"; bg r25o MAXGPT_RUN=r25o MAXGPT_GPUS=1 FAKE_MODE=train MAXGPT_LIMIT_S=150000; A=$BG   # a later look of a week does not cut a computed one short
until_true '[ -f "$T/r25o/LAUNCHED" ]' || fail "r25o: never started"
fg r25o2 MAXGPT_RUN=r25o MAXGPT_GPUS=1 FAKE_MODE=finish MAXGPT_LIMIT_S=600 MAXGPT_RECHECK=now+1week "$RQ" RQ_LOG="$T/r25o.rq"
[ "$(rq r25o)" = "begin=now+2500minutes|ifnone=1|args=1" ] || fail "r25o: '$(rq r25o)' $(cat "$T/r25o2.log")"
touch "$T/r25o/STOP"; wait "$A"
mkdir -p "$T/r25e"; bg r25e MAXGPT_RUN=r25e MAXGPT_GPUS=1 FAKE_MODE=train; A=$BG          # the one in charge does not know its limit
until_true '[ -f "$T/r25e/LAUNCHED" ]' || fail "r25e: never started"
fg r25e2 MAXGPT_RUN=r25e MAXGPT_GPUS=1 FAKE_MODE=finish MAXGPT_LIMIT_S=900000 "$RQ" RQ_LOG="$T/r25e.rq"; rc=$?
[ $rc -eq 0 ] && [ "$(launches r25e)" = 1 ] && [ ! -e "$T/r25e/STOP" ] && [ "$(rq r25e)" = "begin=now+6hours|ifnone=1|args=1" ] || fail "r25e2: an equal job must leave when a deadline is unknown, for the usual later look: rc=$rc '$(rq r25e)' $(cat "$T/r25e2.log")"
bg r25e3 MAXGPT_RUN=r25e MAXGPT_GPUS=2 FAKE_MODE=finish MAXGPT_LIMIT_S=10; B=$BG
wait "$A"; wait "$B"; rc=$?
[ $rc -eq 0 ] && [ -f "$T/r25e/DONE" ] || fail "r25e3: a bigger job wins when a deadline is unknown: rc=$rc $(cat "$T/r25e3.log")"
# with the same time left, four cards take over from one; and one card with three times the time leaves four alone
mkdir -p "$T/r25l"; bg r25l MAXGPT_RUN=r25l MAXGPT_GPUS=1 FAKE_MODE=train MAXGPT_LIMIT_S=10000; A=$BG
until_true '[ -f "$T/r25l/LAUNCHED" ]' || fail "r25l: never started"
bg r25l2 MAXGPT_RUN=r25l MAXGPT_GPUS=4 FAKE_MODE=train MAXGPT_LIMIT_S=10000; B=$BG
wait "$A"; rc=$?
[ $rc -eq 0 ] || fail "r25l: the one-card link should hand over to four cards with the same time left: rc=$rc $(cat "$T/r25l2.log")"
until_true '[ "$(launches r25l)" = 2 ]' || fail "r25l2: never trained: $(cat "$T/r25l2.log")"
grep -q "this job has 4: asking it to checkpoint and hand over (it can still train for 16[67] GPU-minutes, this job for 66[67])" "$T/r25l2.log" || fail "r25l2: $(cat "$T/r25l2.log")"
fg r25l3 MAXGPT_RUN=r25l MAXGPT_GPUS=1 FAKE_MODE=finish MAXGPT_LIMIT_S=30000; rc=$?
[ $rc -eq 0 ] && [ ! -e "$T/r25l/STOP" ] && [ "$(launches r25l)" = 2 ] || fail "r25l3: one card for 30,000 seconds is less than four for 10,000: rc=$rc $(cat "$T/r25l3.log")"
touch "$T/r25l/STOP"; wait "$B"
# a job that has asked for the run does not walk away because the seconds it waits count against it
mkdir -p "$T/r25p"; bg r25p MAXGPT_RUN=r25p MAXGPT_GPUS=1 FAKE_MODE=stubborn FAKE_SECS=8 MAXGPT_LIMIT_S=4000; A=$BG
until_true '[ -f "$T/r25p/LAUNCHED" ]' || fail "r25p: never started"
sleep 3
fg r25p2 MAXGPT_RUN=r25p MAXGPT_GPUS=4 FAKE_MODE=finish MAXGPT_LIMIT_S=1900 MAXGPT_HANDOFF_WAIT=30; rc=$?
wait "$A"
[ $rc -eq 0 ] && [ -f "$T/r25p/DONE" ] && [ "$(launches r25p)" = 2 ] || fail "r25p2: rc=$rc $(ls "$T/r25p") $(cat "$T/r25p2.log")"
# the run changes hands while a job waits for it: its request is withdrawn and the question asked afresh
mkdir -p "$T/r25q"; bg r25q MAXGPT_RUN=r25q MAXGPT_GPUS=1 FAKE_MODE=stubborn FAKE_SECS=5; A=$BG
until_true '[ -f "$T/r25q/LAUNCHED" ]' || fail "r25q: never started"
bg r25q2 MAXGPT_RUN=r25q MAXGPT_GPUS=4 FAKE_MODE=finish MAXGPT_HANDOFF_WAIT=30; B=$BG
until_true '[ -f "$T/r25q/WAITING" ] && [ -f "$T/r25q/STOP" ]' || fail "r25q2: never asked: $(cat "$T/r25q2.log")"
echo "pid $$ 8 elsewhere 0 0" > "$T/r25q/LOCK/owner"
wait "$B"; rc=$?
[ $rc -eq 0 ] && [ ! -e "$T/r25q/STOP" ] && [ ! -e "$T/r25q/WAITING" ] && [ ! -f "$T/r25q/DONE" ] && grep -q "pid $$ is training this run on 8 GPU(s); this job has 4: nothing to do" "$T/r25q2.log" || fail "r25q2: rc=$rc $(ls "$T/r25q") $(cat "$T/r25q2.log")"
wait "$A"; rm -rf "$T/r25q/LOCK"
# the least gain counts per GPU: two cards for 800 seconds are not 15 minutes of training
mkdir -p "$T/r25i"; bg r25i MAXGPT_RUN=r25i MAXGPT_GPUS=1 FAKE_MODE=train MAXGPT_LIMIT_S=100; A=$BG
until_true '[ -f "$T/r25i/LAUNCHED" ]' || fail "r25i: never started"
fg r25i2 MAXGPT_RUN=r25i MAXGPT_GPUS=2 FAKE_MODE=finish MAXGPT_LIMIT_S=800; rc=$?
[ $rc -eq 0 ] && [ ! -e "$T/r25i/STOP" ] && [ "$(launches r25i)" = 1 ] || fail "r25i2: rc=$rc $(cat "$T/r25i2.log")"
touch "$T/r25i/STOP"; wait "$A"
# a lock line with a GPU count of 0 (damaged) still gets a later look at the usual time, not at once
mkdir -p "$T/r25k/LOCK"; echo "pid $$ 0 somewhere 0 $(( $(date +%s) + 5000 ))" > "$T/r25k/LOCK/owner"
fg r25k MAXGPT_RUN=r25k MAXGPT_GPUS=1 FAKE_MODE=finish MAXGPT_LIMIT_S=600 "$RQ" RQ_LOG="$T/r25k.rq"; rc=$?
[ $rc -eq 0 ] && [ ! -f "$T/r25k/LAUNCHED" ] && [ "$(rq r25k)" = "begin=now+6hours|ifnone=1|args=1" ] || fail "r25k: rc=$rc '$(rq r25k)' $(cat "$T/r25k.log")"
# two jobs want the run: the one already waiting keeps its place unless the newcomer can do half as much again
mkdir -p "$T/r25g"; bg r25g MAXGPT_RUN=r25g MAXGPT_GPUS=1 FAKE_MODE=stubborn FAKE_SECS=6 MAXGPT_LIMIT_S=1000; A=$BG
until_true '[ -f "$T/r25g/LAUNCHED" ]' || fail "r25g: never started"
bg r25g_w MAXGPT_RUN=r25g MAXGPT_GPUS=1 FAKE_MODE=finish MAXGPT_LIMIT_S=5000 MAXGPT_HANDOFF_WAIT=30; W=$BG
until_true 'case "$(head -n 1 "$T/r25g/WAITING" 2>/dev/null)" in "pid '"$W"' "*) true;; *) false;; esac' || fail "r25g: the first job never asked: $(cat "$T/r25g_w.log")"
fg r25g_n1 MAXGPT_RUN=r25g MAXGPT_GPUS=1 FAKE_MODE=finish MAXGPT_LIMIT_S=6000; rc=$?
[ $rc -eq 0 ] && grep -q "pid $W (1 GPU(s)) is waiting to take over this run; this job has 1: nothing to do" "$T/r25g_n1.log" || fail "r25g: a newcomer with about as much time must leave the waiting job its place: rc=$rc $(cat "$T/r25g_n1.log")"
case "$(head -n 1 "$T/r25g/WAITING" 2>/dev/null)" in "pid $W "*) ;; *) fail "r25g: the waiting job lost its place: '$(cat "$T/r25g/WAITING" 2>&1)'";; esac
bg r25g_n2 MAXGPT_RUN=r25g MAXGPT_GPUS=1 FAKE_MODE=train MAXGPT_LIMIT_S=50000 MAXGPT_HANDOFF_WAIT=30; N=$BG
wait "$W"; rc=$?
[ $rc -eq 0 ] && grep -q "pid $N (1 GPU(s)) is waiting to take over this run; this job has 1: nothing to do" "$T/r25g_w.log" || fail "r25g: the first waiting job should give way to one with ten times its time: rc=$rc $(cat "$T/r25g_w.log")"
wait "$A"
until_true '[ "$(launches r25g)" = 2 ]' || fail "r25g: the job with the most time never trained: $(cat "$T/r25g_n2.log")"
case "$(owner r25g)" in "pid $N 1 "*) ;; *) fail "r25g: the lock should name the job with the most time: '$(owner r25g)'";; esac
touch "$T/r25g/STOP"; wait "$N"

echo "[26] a link that knows its limit puts its successor in line when it starts, for the moment it could take over"
mkdir -p "$T/r26a"; bg r26a MAXGPT_RUN=r26a MAXGPT_GPUS=1 FAKE_MODE=train FAKE_STEP=9 MAXGPT_LIMIT_S=36000 "$RQ" RQ_LOG="$T/r26a.rq"; A=$BG
until_true '[ "$(rqn r26a)" = 1 ]' || fail "r26a: nothing was queued at the start: $(cat "$T/r26a.log")"
kill -0 "$A" 2>/dev/null && [ "$(rq r26a)" = "begin=now+200minutes|ifnone=1|args=1" ] || fail "r26a: '$(rq r26a)' $(cat "$T/r26a.log")"
grep -q "asked for another 1-GPU link to take the run over later" "$T/r26a.log" || fail "r26a: $(cat "$T/r26a.log")"
touch "$T/r26a/STOP"; wait "$A"; rc=$?
[ $rc -eq 0 ] && [ "$(rq r26a)" = "begin=now+200minutes|ifnone=1|args=1
begin=|ifnone=1|args=1
begin=|ifnone=|args=--wake" ] || fail "r26a: at its end the link still asks for a successor and wakes the others: rc=$rc '$(rq r26a)'"
mkdir -p "$T/r26b"; echo 1 > "$T/r26b/STRIKES"            # after a link that got nowhere, the next one waits to see that it trains
bg r26b MAXGPT_RUN=r26b MAXGPT_GPUS=1 FAKE_MODE=train FAKE_STEP=9 MAXGPT_LIMIT_S=36000 "$RQ" RQ_LOG="$T/r26b.rq"; A=$BG
until_true '[ -f "$T/r26b/LAUNCHED" ]' || fail "r26b: never started"
sleep 1; [ "$(rqn r26b)" = 0 ] || fail "r26b: no successor may be queued at the start while STRIKES is there: '$(rq r26b)'"
touch "$T/r26b/STOP"; wait "$A"
[ "$(rqn r26b)" = 2 ] && [ ! -e "$T/r26b/STRIKES" ] || fail "r26b: '$(rq r26b)'"
mkdir -p "$T/r26c"; touch "$T/r26c/NOQUEUE"
fg r26c MAXGPT_RUN=r26c MAXGPT_GPUS=1 FAKE_MODE=finish MAXGPT_LIMIT_S=36000 "$RQ" RQ_LOG="$T/r26c.rq"
[ "$(rqn r26c)" = 0 ] || fail "r26c: NOQUEUE must also keep a starting link from queueing: '$(rq r26c)'"
mkdir -p "$T/r26d"; fg r26d MAXGPT_RUN=r26d MAXGPT_GPUS=2 FAKE_MODE=finish MAXGPT_LIMIT_S=172800 "$RQ" RQ_LOG="$T/r26d.rq"
[ "$(rq r26d)" = "begin=now+6hours|ifnone=1|args=2" ] || fail "r26d: a successor is never parked for longer than the later look: '$(rq r26d)'"
mkdir -p "$T/r26e"; fg r26e MAXGPT_RUN=r26e MAXGPT_GPUS=1 FAKE_MODE=finish MAXGPT_LIMIT_S=3300 MAXGPT_RECHECK=now+10minutes "$RQ" RQ_LOG="$T/r26e.rq"
[ "$(rq r26e)" = "begin=now+10minutes|ifnone=1|args=1" ] || fail "r26e: the later look is a setting, read in minutes, hours or days: '$(rq r26e)'"
mkdir -p "$T/r26f"; fg r26f MAXGPT_RUN=r26f MAXGPT_GPUS=1 FAKE_MODE=finish MAXGPT_LIMIT_S=3600 "$RQ" RQ_LOG="$T/r26f.rq"
[ "$(rq r26f)" = "begin=now+20minutes|ifnone=1|args=1" ] || fail "r26f: a one-hour link's successor is of use after a third of it: '$(rq r26f)'"
mkdir -p "$T/r26g"; fg r26g MAXGPT_RUN=r26g MAXGPT_GPUS=1 FAKE_MODE=finish MAXGPT_LIMIT_S=600 "$RQ" RQ_LOG="$T/r26g.rq"
[ "$(rq r26g)" = "begin=now+10minutes|ifnone=1|args=1" ] || fail "r26g: a link shorter than the least gain is followed when it ends: '$(rq r26g)'"
mkdir -p "$T/r26h"; fg r26h MAXGPT_RUN=r26h MAXGPT_GPUS=1 FAKE_MODE=finish MAXGPT_LIMIT_S=200 "$RQ" RQ_LOG="$T/r26h.rq"
[ "$(rq r26h)" = "begin=now+5minutes|ifnone=1|args=1" ] || fail "r26h: never sooner than five minutes: '$(rq r26h)'"
mkdir -p "$T/r26i"; fg r26i MAXGPT_RUN=r26i MAXGPT_GPUS=1 FAKE_MODE=finish MAXGPT_LIMIT_S=60 MAXGPT_MIN_LOOK=90 "$RQ" RQ_LOG="$T/r26i.rq"
[ "$(rq r26i)" = "begin=now+2minutes|ifnone=1|args=1" ] || fail "r26i: the shortest wait is a setting, and a begin time is rounded up to whole minutes: '$(rq r26i)'"
r26() { mkdir -p "$T/$1"; fg "$1" MAXGPT_RUN="$1" MAXGPT_GPUS=1 FAKE_MODE=finish MAXGPT_LIMIT_S="$2" "MAXGPT_RECHECK=$3" "$RQ" RQ_LOG="$T/$1.rq"
        [ "$(rq "$1")" = "begin=$4|ifnone=1|args=1" ] || fail "$1: a limit of $2 seconds with a later look of '$3' should give '$4': '$(rq "$1")'"; }
r26 r26j 3600 now+30minutes now+20minutes          # 20 minutes is sooner than the later look
r26 r26j2 3600 now+15minutes now+15minutes
r26 r26k 172800 now+1day now+960minutes
r26 r26k2 172800 now+12hours now+12hours
r26 r26l 3600 now+900 now+900                      # a bare number is seconds
r26 r26l2 3600 now+1500 now+20minutes
r26 r26m 3600 tomorrow now+20minutes               # any other begin time counts as six hours
r26 r26m2 172800 tomorrow tomorrow
r26 r26n 3600 now+soon now+20minutes
r26 r26o 172800 now+1week now+960minutes
r26 r26o2 3600 now+3blinks now+20minutes

echo "[27] before a running trainer is asked to stop, the newcomer's own check must pass"
cat > "$T/pf.sh" <<'PF'
#!/bin/bash
echo "called $*" >> "$PF_LOG"
exit "${PF_RC:-0}"
PF
mkdir -p "$T/r27a"; bg r27a MAXGPT_RUN=r27a MAXGPT_GPUS=1 FAKE_MODE=train; A=$BG
until_true '[ -f "$T/r27a/LAUNCHED" ]' || fail "r27a: never started"
fg r27a2 MAXGPT_RUN=r27a MAXGPT_GPUS=4 FAKE_MODE=finish "MAXGPT_PREFLIGHT=bash $T/pf.sh" PF_LOG="$T/r27a.pf" PF_RC=1 "$RQ" RQ_LOG="$T/r27a.rq"; rc=$?
[ $rc -eq 8 ] && [ "$(cat "$T/r27a.pf")" = "called " ] && [ ! -e "$T/r27a/STOP" ] && [ ! -e "$T/r27a/WAITING" ] && [ "$(launches r27a)" = 1 ] || fail "r27a: rc=$rc $(ls "$T/r27a") $(cat "$T/r27a2.log")"
[ "$(rq r27a)" = "begin=now+6hours|ifnone=1|args=4" ] && grep -q "the check before a hand-over failed" "$T/r27a2.log" || fail "r27a: '$(rq r27a)' $(cat "$T/r27a2.log")"
kill -0 "$A" 2>/dev/null || fail "r27a: the trainer in charge must be left alone"
bg r27a3 MAXGPT_RUN=r27a MAXGPT_GPUS=4 FAKE_MODE=finish "MAXGPT_PREFLIGHT=bash $T/pf.sh" PF_LOG="$T/r27a3.pf" DRY_LOG="$T/r27a3.dry"; B=$BG
wait "$A"; wait "$B"; rc=$?
[ ! -e "$T/r27a3.dry" ] || fail "r27a3: no trial may run unless MAXGPT_DRYRUN_STEPS asks for one"
[ $rc -eq 0 ] && [ -f "$T/r27a/DONE" ] && [ "$(grep -c called "$T/r27a3.pf")" = 1 ] || fail "r27a3: with the check passing the hand-over goes ahead, and the check runs once: rc=$rc $(cat "$T/r27a3.pf" 2>&1) $(cat "$T/r27a3.log")"
# a run nobody is training: the check still comes before the trainer (a card that hangs would hold the run until the watchdog), and a job that fails it leaves the run free
mkdir -p "$T/r27b"; fg r27b MAXGPT_RUN=r27b MAXGPT_GPUS=4 FAKE_MODE=finish "MAXGPT_PREFLIGHT=bash $T/pf.sh" PF_LOG="$T/r27b.pf" PF_RC=1 "$RQ" RQ_LOG="$T/r27b.rq"; rc=$?
[ $rc -eq 8 ] && [ ! -e "$T/r27b/LAUNCHED" ] && [ ! -e "$T/r27b/DONE" ] && [ ! -e "$T/r27b/LOCK" ] && [ "$(cat "$T/r27b.pf")" = "called " ] || fail "r27b: with its check failing a job must not train an idle run either: rc=$rc $(ls "$T/r27b") $(cat "$T/r27b.log")"
[ "$(rq r27b)" = "begin=now+6hours|ifnone=1|args=4" ] && grep -q "the check of this job's cards failed (bash $T/pf.sh): not training on " "$T/r27b.log" || fail "r27b: it asks for one later try and wakes nobody (were the check to fail everywhere, the links would wake each other for ever): '$(rq r27b)' $(cat "$T/r27b.log")"
fg r27b2 MAXGPT_RUN=r27b MAXGPT_GPUS=4 FAKE_MODE=finish "MAXGPT_PREFLIGHT=bash $T/pf.sh" PF_LOG="$T/r27b2.pf"; rc=$?
[ $rc -eq 0 ] && [ -f "$T/r27b/DONE" ] && [ "$(grep -c called "$T/r27b2.pf")" = 1 ] || fail "r27b2: with the check passing the idle run is trained, after one check: rc=$rc $(cat "$T/r27b2.pf" 2>&1) $(cat "$T/r27b2.log")"
# a job that stays for the end of a faster one checks its cards when it decides to stay, once
mkdir -p "$T/r27c"; bg r27c MAXGPT_RUN=r27c MAXGPT_GPUS=4 FAKE_MODE=train FAKE_STEP=2 MAXGPT_LIMIT_S=60; A=$BG
until_true '[ -f "$T/r27c/LAUNCHED" ]' || fail "r27c: never started"
fg r27c2 MAXGPT_RUN=r27c MAXGPT_GPUS=1 FAKE_MODE=finish MAXGPT_LIMIT_S=50000 "MAXGPT_PREFLIGHT=bash $T/pf.sh" PF_LOG="$T/r27c2.pf" PF_RC=1 "$RQ" RQ_LOG="$T/r27c2.rq"; rc=$?
[ $rc -eq 8 ] && [ ! -e "$T/r27c/WAITING" ] && [ ! -e "$T/r27c/STOP" ] && [ "$(rq r27c2)" = "begin=now+6hours|ifnone=1|args=1" ] && grep -q "the check of this job's cards failed (bash $T/pf.sh): not staying for the end of pid $A" "$T/r27c2.log" || fail "r27c2: a job whose check fails must not sign up to wait: rc=$rc '$(rq r27c2)' $(ls "$T/r27c") $(cat "$T/r27c2.log")"
bg r27c3 MAXGPT_RUN=r27c MAXGPT_GPUS=1 FAKE_MODE=finish MAXGPT_LIMIT_S=50000 "MAXGPT_PREFLIGHT=bash $T/pf.sh" PF_LOG="$T/r27c3.pf"; B=$BG
until_true 'case "$(head -n 1 "$T/r27c/WAITING" 2>/dev/null)" in "pid '"$B"' 1 "*) true;; *) false;; esac' || fail "r27c3: never signed up to wait: $(cat "$T/r27c3.log")"
kill -USR1 "$A"; wait "$A"; wait "$B"; rc=$?
[ $rc -eq 0 ] && [ -f "$T/r27c/DONE" ] && [ "$(grep -c called "$T/r27c3.pf")" = 1 ] || fail "r27c3: the job that stayed trains after ONE check: rc=$rc $(cat "$T/r27c3.pf" 2>&1) $(cat "$T/r27c3.log")"

echo "[28] a job with several GPUs, when none of its size has trained the run, tries the trainer in a folder of its own first"
mkdir -p "$T/r28a"; bg r28a MAXGPT_RUN=r28a MAXGPT_GPUS=1 FAKE_MODE=train; A=$BG
until_true '[ -f "$T/r28a/LAUNCHED" ]' || fail "r28a: never started"
fg r28a_f MAXGPT_RUN=r28a MAXGPT_GPUS=4 FAKE_MODE=finish MAXGPT_DRYRUN_STEPS=2 FAKE_DRY=fail DRY_LOG="$T/r28a_f.dry" "$RQ" RQ_LOG="$T/r28a.rq"; rc=$?
[ $rc -eq 8 ] && [ ! -e "$T/r28a/STOP" ] && [ ! -e "$T/r28a/WAITING" ] && [ "$(launches r28a)" = 1 ] && [ "$(rq r28a)" = "begin=now+6hours|ifnone=1|args=4" ] || fail "r28a_f: rc=$rc '$(rq r28a)' $(ls -a "$T/r28a") $(cat "$T/r28a_f.log")"
grep -q -- " --data data/shards_train --out r28a/.dryrun.[0-9]* --max-steps 2 $" "$T/r28a_f.dry" && ! grep -q -e "--stop-file" -e "--pause-at-step" -e "--eval-data" "$T/r28a_f.dry" || fail "r28a_f: the trial's arguments: $(cat "$T/r28a_f.dry" 2>&1)"
[ -z "$(ls -a "$T/r28a" | grep dryrun)" ] && [ -f "$T/r28a/TRIAL_FAILED.g4" ] && grep -q "the trial failed" "$T/r28a_f.log" || fail "r28a_f: the trial folder must be removed and the failure recorded: $(ls -a "$T/r28a") $(cat "$T/r28a_f.log")"
fg r28a_n MAXGPT_RUN=r28a MAXGPT_GPUS=4 FAKE_MODE=finish MAXGPT_DRYRUN_STEPS=2 FAKE_DRY=nockpt; rc=$?
[ $rc -eq 8 ] && [ ! -e "$T/r28a/STOP" ] || fail "r28a_n: a trial that leaves no checkpoint has failed: rc=$rc $(cat "$T/r28a_n.log")"
fg r28a_s MAXGPT_RUN=r28a MAXGPT_GPUS=4 FAKE_MODE=finish MAXGPT_DRYRUN_STEPS=2 FAKE_DRY=short; rc=$?
[ $rc -eq 8 ] && [ ! -e "$T/r28a/STOP" ] || fail "r28a_s: a trial that stops short of its steps has failed: rc=$rc $(cat "$T/r28a_s.log")"
fg r28a_l MAXGPT_RUN=r28a MAXGPT_GPUS=4 FAKE_MODE=finish MAXGPT_DRYRUN_STEPS=2 FAKE_DRY=late; rc=$?
[ $rc -eq 8 ] && [ ! -e "$T/r28a/STOP" ] || fail "r28a_l: a trial that ends with an error has failed, checkpoint or not: rc=$rc $(cat "$T/r28a_l.log")"
bg r28a_t MAXGPT_RUN=r28a MAXGPT_GPUS=4 FAKE_MODE=finish MAXGPT_DRYRUN_STEPS=2 FAKE_DRY=slow FAKE_DRY_SECS=20 DRY_LOG="$T/r28a_t.dry"; B=$BG   # told to leave in the middle of its trial
until_true '[ -s "$T/r28a_t.dry.pid" ]' || fail "r28a_t: the trial never started: $(cat "$T/r28a_t.log")"
kill -TERM "$B"; wait "$B"; rc=$?
[ $rc -eq 143 ] && [ -z "$(ls -a "$T/r28a" | grep dryrun)" ] && [ ! -e "$T/r28a/STOP" ] && [ ! -e "$T/r28a/WAITING" ] || fail "r28a_t: rc=$rc $(ls -a "$T/r28a") $(cat "$T/r28a_t.log")"
until_true '! kill -0 "$(cat "$T/r28a_t.dry.pid")" 2>/dev/null' 30 || fail "r28a_t: the trial must be stopped when its job is told to leave"
t0=$(date +%s); fg r28a_h MAXGPT_RUN=r28a MAXGPT_GPUS=4 FAKE_MODE=finish MAXGPT_DRYRUN_STEPS=2 FAKE_DRY=hang MAXGPT_DRYRUN_TIMEOUT=1; rc=$?
[ $rc -eq 8 ] && [ $(( $(date +%s) - t0 )) -lt 15 ] && grep -q "did not finish within 1 seconds" "$T/r28a_h.log" && [ ! -e "$T/r28a/STOP" ] || fail "r28a_h: a trial that hangs is stopped: rc=$rc $(cat "$T/r28a_h.log")"
kill -0 "$A" 2>/dev/null || fail "r28a: the trainer in charge must be left alone by failed trials"
fg r28a_1 MAXGPT_RUN=r28a MAXGPT_GPUS=1 FAKE_MODE=finish MAXGPT_DRYRUN_STEPS=2 DRY_LOG="$T/r28a_1.dry"            # an equal job leaves (no deadlines); nothing is tried
[ ! -e "$T/r28a_1.dry" ] || fail "r28a_1: a job that does not ask for the run must not run a trial"
bg r28a_ok MAXGPT_RUN=r28a MAXGPT_GPUS=4 FAKE_MODE=train FAKE_STEP=7 MAXGPT_DRYRUN_STEPS=2 FAKE_DRY=ok DRY_LOG="$T/r28a_ok.dry"; B=$BG
wait "$A"; rc=$?
[ $rc -eq 0 ] || fail "r28a_ok: the trainer in charge should hand over after a passed trial: rc=$rc $(cat "$T/r28a_ok.log")"
until_true '[ "$(launches r28a)" = 2 ] && [ -f "$T/r28a/RAN.g4" ]' || fail "r28a_ok: after the trial the job trains, and a job that has made a checkpoint leaves RAN.g4: $(ls -a "$T/r28a") $(cat "$T/r28a_ok.log")"
[ "$(grep -c . "$T/r28a_ok.dry")" = 1 ] && [ -z "$(ls -a "$T/r28a" | grep dryrun)" ] && [ ! -e "$T/r28a/TRIAL_FAILED.g4" ] || fail "r28a_ok: one trial, its folder removed, the earlier failure note cleared: $(ls -a "$T/r28a")"
touch "$T/r28a/STOP"; wait "$B"
bg r28b MAXGPT_RUN=r28a MAXGPT_GPUS=2 FAKE_MODE=train FAKE_STEP=8; A=$BG                     # a 2-GPU job now trains the run (no trial asked for)
until_true '[ "$(launches r28a)" = 3 ]' || fail "r28b: never started"
bg r28b2 MAXGPT_RUN=r28a MAXGPT_GPUS=4 FAKE_MODE=finish MAXGPT_DRYRUN_STEPS=2 FAKE_DRY=fail DRY_LOG="$T/r28b2.dry"; B=$BG
wait "$A"; wait "$B"; rc=$?
[ $rc -eq 0 ] && [ -f "$T/r28a/DONE" ] && [ ! -e "$T/r28b2.dry" ] || fail "r28b2: with RAN.g4 there, a 4-GPU job needs no trial: rc=$rc $(cat "$T/r28b2.dry" 2>&1) $(cat "$T/r28b2.log")"
mkdir -p "$T/r28c"; bg r28c MAXGPT_RUN=r28c MAXGPT_GPUS=1 FAKE_MODE=train MAXGPT_LIMIT_S=100; A=$BG
until_true '[ -f "$T/r28c/LAUNCHED" ]' || fail "r28c: never started"
bg r28c2 MAXGPT_RUN=r28c MAXGPT_GPUS=1 FAKE_MODE=finish MAXGPT_LIMIT_S=50000 MAXGPT_DRYRUN_STEPS=2 FAKE_DRY=fail DRY_LOG="$T/r28c2.dry"; B=$BG
wait "$A"; wait "$B"; rc=$?
[ $rc -eq 0 ] && [ -f "$T/r28c/DONE" ] && [ ! -e "$T/r28c2.dry" ] || fail "r28c2: a one-GPU job needs no trial: rc=$rc $(cat "$T/r28c2.log")"
mkdir -p "$T/r28d"; fg r28d MAXGPT_RUN=r28d MAXGPT_GPUS=4 FAKE_MODE=finish MAXGPT_DRYRUN_STEPS=2 FAKE_DRY=fail DRY_LOG="$T/r28d.dry"; rc=$?
[ $rc -eq 0 ] && [ -f "$T/r28d/DONE" ] && [ ! -e "$T/r28d.dry" ] || fail "r28d: a run nobody is training needs no trial: rc=$rc"
# the trainer in charge ends while the newcomer is still in its trial: the newcomer then simply trains, and has asked nobody
mkdir -p "$T/r28e"; bg r28e MAXGPT_RUN=r28e MAXGPT_GPUS=1 FAKE_MODE=stubborn FAKE_SECS=2; A=$BG
until_true '[ -f "$T/r28e/LAUNCHED" ]' || fail "r28e: never started"
fg r28e2 MAXGPT_RUN=r28e MAXGPT_GPUS=4 FAKE_MODE=crash MAXGPT_DRYRUN_STEPS=2 FAKE_DRY=slow FAKE_DRY_SECS=4; rc=$?
wait "$A"
[ $rc -eq 7 ] && [ "$(launches r28e)" = 2 ] && ! grep -q "asking it to checkpoint" "$T/r28e2.log" && [ ! -e "$T/r28e/NO_TAKEOVER.g4" ] || fail "r28e2: rc=$rc $(ls "$T/r28e") $(cat "$T/r28e2.log")"
# the wait for a hand-over is counted from the moment of asking, not from the start of the trial
mkdir -p "$T/r28f"; bg r28f MAXGPT_RUN=r28f MAXGPT_GPUS=1 FAKE_MODE=stubborn FAKE_SECS=9; A=$BG
until_true '[ -f "$T/r28f/LAUNCHED" ]' || fail "r28f: never started"
fg r28f2 MAXGPT_RUN=r28f MAXGPT_GPUS=4 FAKE_MODE=finish MAXGPT_DRYRUN_STEPS=2 FAKE_DRY=slow FAKE_DRY_SECS=4 MAXGPT_HANDOFF_WAIT=7; rc=$?
wait "$A"
[ $rc -eq 0 ] && [ -f "$T/r28f/DONE" ] || fail "r28f2: rc=$rc $(cat "$T/r28f2.log")"
# a job that has not made a checkpoint of its own leaves no RAN note, while it runs or after
mkdir -p "$T/r28g/checkpoints"; echo '{"path": "ckpt.pt", "step": 5}' > "$T/r28g/checkpoints/latest.json"
bg r28g MAXGPT_RUN=r28g MAXGPT_GPUS=2 FAKE_MODE=train; A=$BG
until_true '[ -f "$T/r28g/LAUNCHED" ]' || fail "r28g: never started"
sleep 1.5; [ ! -e "$T/r28g/RAN.g2" ] || fail "r28g: RAN.g2 appeared without a new checkpoint"
touch "$T/r28g/STOP"; wait "$A"
[ ! -e "$T/r28g/RAN.g2" ] || fail "r28g: RAN.g2 was left by a link that made no progress"

echo "[29] a job that took the run over and got nowhere keeps jobs of its size from taking it over again"
mkdir -p "$T/r29"; bg r29a MAXGPT_RUN=r29 MAXGPT_GPUS=1 FAKE_MODE=train FAKE_STEP=3; A=$BG
until_true '[ -f "$T/r29/LAUNCHED" ]' || fail "r29: never started"
bg r29b MAXGPT_RUN=r29 MAXGPT_GPUS=4 FAKE_MODE=crash FAKE_STEP=3; B=$BG
wait "$A"; wait "$B"; rc=$?
[ $rc -eq 7 ] && [ -f "$T/r29/NO_TAKEOVER.g4" ] && [ "$(cat "$T/r29/STRIKES")" = 1 ] && grep -q "NO_TAKEOVER.g4" "$T/r29b.log" || fail "r29b: rc=$rc $(ls "$T/r29") $(cat "$T/r29b.log")"
[ ! -e "$T/r29/RAN.g4" ] || fail "r29b: a job that got nowhere must not leave RAN.g4"
bg r29c MAXGPT_RUN=r29 MAXGPT_GPUS=1 FAKE_MODE=train FAKE_STEP=4 MAXGPT_LIMIT_S=100; A=$BG
until_true '[ "$(launches r29)" = 3 ]' || fail "r29c: the next one-GPU link never started"
fg r29d MAXGPT_RUN=r29 MAXGPT_GPUS=4 FAKE_MODE=finish MAXGPT_LIMIT_S=50000 "$RQ" RQ_LOG="$T/r29d.rq"; rc=$?
[ $rc -eq 0 ] && [ ! -e "$T/r29/STOP" ] && [ "$(launches r29)" = 3 ] && grep -q "nothing to do (NO_TAKEOVER.g4 is there" "$T/r29d.log" && [ "$(rq r29d)" = "begin=now+6hours|ifnone=1|args=4" ] || fail "r29d: rc=$rc '$(rq r29d)' $(cat "$T/r29d.log")"
bg r29e MAXGPT_RUN=r29 MAXGPT_GPUS=2 FAKE_MODE=train FAKE_STEP=5; B=$BG                      # another size is not held back
wait "$A"; rc=$?
[ $rc -eq 0 ] || fail "r29e: a 2-GPU job may still take over: rc=$rc $(cat "$T/r29e.log")"
until_true '[ "$(launches r29)" = 4 ]' || fail "r29e: never trained"
touch "$T/r29/STOP"; wait "$B"
[ ! -e "$T/r29/NO_TAKEOVER.g2" ] || fail "r29e: a job that trained must leave no such note"
bg r29f MAXGPT_RUN=r29 MAXGPT_GPUS=4 FAKE_MODE=train FAKE_STEP=6; A=$BG                      # on a run nobody trains, a 4-GPU job may try again
until_true '[ "$(launches r29)" = 5 ]' || fail "r29f: a 4-GPU job should train a run nobody is training: $(cat "$T/r29f.log")"
touch "$T/r29/STOP"; wait "$A"
[ ! -e "$T/r29/NO_TAKEOVER.g4" ] && [ -f "$T/r29/RAN.g4" ] || fail "r29f: progress clears the note: $(ls "$T/r29")"
mkdir -p "$T/r29g"; bg r29g MAXGPT_RUN=r29g MAXGPT_GPUS=1 FAKE_MODE=train FAKE_STEP=3; A=$BG  # handing on to a still bigger job at once is not a failure
until_true '[ -f "$T/r29g/LAUNCHED" ]' || fail "r29g: never started"
bg r29g2 MAXGPT_RUN=r29g MAXGPT_GPUS=2 FAKE_MODE=train FAKE_STEP=3; B=$BG
wait "$A"; until_true '[ "$(launches r29g)" = 2 ]' || fail "r29g2: never trained"
bg r29g3 MAXGPT_RUN=r29g MAXGPT_GPUS=4 FAKE_MODE=finish; C=$BG
wait "$B"; wait "$C"
[ ! -e "$T/r29g/NO_TAKEOVER.g2" ] && [ ! -e "$T/r29g/STRIKES" ] || fail "r29g: $(ls "$T/r29g")"

echo "[30] queue_run.sh: links of several lengths, each kind with its own name, and a link's successors are of its own kind"
rm -f "$T/sb.log" "$T/sb.log.env"; mkdir -p "$T/sq4"
out="$(PATH="$T/bin:$PATH" SQ_DIR="$T/sq4" SB_LOG="$T/sb.log" MAXGPT_PAUSE_AT_STEP=19072 bash "$QR" -A acct9 1@0:55:00 1@2:25:00 1 4@1-00:00:00 2@48:00:00 1@10)"; rc=$?
[ $rc -eq 0 ] && [ "$(wc -l < "$T/sb.log" | tr -d ' ')" = 6 ] || fail "kinds: rc=$rc $out $(cat "$T/sb.log" 2>&1)"
sbhas "1|19072| --parsable -A acct9 -J maxgpt-ultra-g1-55m --gres=gpu:h100:1 --cpus-per-task=2 --mem=64G -t 0:55:00 --signal=B:USR1@330 slurm/aces/pretrain.sbatch "
sbhas "1|19072| --parsable -A acct9 -J maxgpt-ultra-g1-145m --gres=gpu:h100:1 --cpus-per-task=2 --mem=64G -t 2:25:00 --signal=B:USR1@870 slurm/aces/pretrain.sbatch "
sbhas "1|19072| --parsable -A acct9 -J maxgpt-ultra-g1 --gres=gpu:h100:1 --cpus-per-task=2 --mem=64G -t 2-00:00:00 --signal=B:USR1@900 slurm/aces/pretrain.sbatch "
sbhas "4|19072| --parsable -A acct9 -J maxgpt-ultra-g4-1440m --gres=gpu:h100:4 --cpus-per-task=8 --mem=160G -t 1-00:00:00 --signal=B:USR1@900 slurm/aces/pretrain.sbatch "
sbhas "2|19072| --parsable -A acct9 -J maxgpt-ultra-g2 --gres=gpu:h100:2 --cpus-per-task=4 --mem=96G -t 48:00:00 --signal=B:USR1@900 slurm/aces/pretrain.sbatch "
sbhas "1|19072| --parsable -A acct9 -J maxgpt-ultra-g1-10m --gres=gpu:h100:1 --cpus-per-task=2 --mem=64G -t 10 --signal=B:USR1@300 slurm/aces/pretrain.sbatch "
[ "$(sed -n 's/.* time=\([^ ]*\) run=.*/\1/p' "$T/sb.log.env" | tr '\n' ' ')" = "0:55:00 2:25:00 unset 1-00:00:00 unset 10 " ] || fail "kinds: each link carries its own limit unless it is the two days: $(cat "$T/sb.log.env")"
echo "$out" | grep -q "queued a 1-GPU link: job 9001 (maxgpt-ultra-g1-55m, limit 0:55:00, 2 cores)" || fail "kinds: $out"
rm -f "$T/sb.log" "$T/sb.log.env"                                    # the way a 55-minute link asks for its successor
out="$(PATH="$T/bin:$PATH" SQ_DIR="$T/sq4" SB_LOG="$T/sb.log" MAXGPT_PAUSE_AT_STEP=19072 MAXGPT_TIME=0:55:00 MAXGPT_BEGIN=now+19minutes MAXGPT_IF_NONE=1 bash "$QR" -A acct9 1)"; rc=$?
[ $rc -eq 0 ] || fail "kinds successor: rc=$rc $out"
sbhas "1|19072| --parsable -A acct9 -J maxgpt-ultra-g1-55m --gres=gpu:h100:1 --cpus-per-task=2 --mem=64G -t 0:55:00 --signal=B:USR1@330 --begin=now+19minutes slurm/aces/pretrain.sbatch "
grep -q "begin=unset ifnone=unset time=0:55:00 run=unset pause=19072 requeue=\[bash slurm/aces/queue_run.sh -A acct9\]$" "$T/sb.log.env" || fail "kinds successor: $(cat "$T/sb.log.env")"
rm -f "$T/sb.log" "$T/sb.log.env"; echo 777 > "$T/sq4/name_maxgpt-ultra-g1"   # a waiting two-day link is no reason to skip a 55-minute one, and the other way round
out="$(PATH="$T/bin:$PATH" SQ_DIR="$T/sq4" SB_LOG="$T/sb.log" MAXGPT_PAUSE_AT_STEP=19072 MAXGPT_IF_NONE=1 bash "$QR" -A acct9 1 1@0:55:00)"
[ "$(wc -l < "$T/sb.log" | tr -d ' ')" = 1 ] && grep -q -- "-J maxgpt-ultra-g1-55m " "$T/sb.log" && echo "$out" | grep -q "a 1-GPU link is already waiting (job 777)" || fail "kinds if-none: $out $(cat "$T/sb.log" 2>&1)"
rm -f "$T/sb.log" "$T/sb.log.env" "$T/sq4/name_maxgpt-ultra-g1"; echo 778 > "$T/sq4/name_maxgpt-ultra-g1-55m"
out="$(PATH="$T/bin:$PATH" SQ_DIR="$T/sq4" SB_LOG="$T/sb.log" MAXGPT_PAUSE_AT_STEP=19072 MAXGPT_IF_NONE=1 bash "$QR" -A acct9 1 1@55)"
[ "$(wc -l < "$T/sb.log" | tr -d ' ')" = 1 ] && grep -q -- "-J maxgpt-ultra-g1 " "$T/sb.log" && echo "$out" | grep -q "a 1-GPU link is already waiting (job 778)" || fail "kinds if-none (2): $out $(cat "$T/sb.log" 2>&1)"
rm -f "$T/sb.log" "$T/sb.log.env" "$T/sq4/name_maxgpt-ultra-g1-55m"
for bad in 1@abc 1@ 1@0 1@5 1@3-00:00:00 1@1:2:3:4 3@1:00:00 @1:00:00 1@-5 "1@1 00" 1@1-2-3 1@1::2 1@:30; do
    out="$(PATH="$T/bin:$PATH" SQ_DIR="$T/sq4" SB_LOG="$T/sb.log" MAXGPT_PAUSE_AT_STEP=19072 bash "$QR" -A acct9 1 "$bad" 2 2>&1)"; rc=$?
    [ $rc -eq 2 ] && [ ! -e "$T/sb.log" ] || fail "kinds: '$bad' must be refused before anything is submitted: rc=$rc $out"
    [ "$(echo "$out" | grep -c .)" = 1 ] || fail "kinds: '$bad' must be refused with one line, not with the shell's own errors: $out"
done
out="$(PATH="$T/bin:$PATH" SQ_DIR="$T/sq4" SB_LOG="$T/sb.log" MAXGPT_PAUSE_AT_STEP=19072 bash "$QR" -n -A acct9 1@55:00 1@1-12 1@1-12:30 1@90 1@0-0:30:00)"   # minutes:seconds, days-hours, days-hours:minutes, minutes
for want in "maxgpt-ultra-g1-55m .* -t 55:00 --signal=B:USR1@330 " "maxgpt-ultra-g1-2160m .* -t 1-12 --signal=B:USR1@900 " "maxgpt-ultra-g1-2190m .* -t 1-12:30 --signal=B:USR1@900 " \
            "maxgpt-ultra-g1-90m .* -t 90 --signal=B:USR1@540 " "maxgpt-ultra-g1-30m .* -t 0-0:30:00 --signal=B:USR1@300 "; do
    echo "$out" | grep -q -- "-J $want" || fail "kinds: every way sbatch writes a limit must be read the way sbatch reads it; missing '$want' in: $out"
done
out="$(PATH="$T/bin:$PATH" SQ_DIR="$T/sq4" SB_LOG="$T/sb.log" MAXGPT_PAUSE_AT_STEP=19072 MAXGPT_TIME=nonsense bash "$QR" -A acct9 1)"; rc=$?
[ $rc -eq 2 ] && [ ! -e "$T/sb.log" ] || fail "kinds: a bad MAXGPT_TIME must be refused: rc=$rc $out"
out="$(PATH="$T/bin:$PATH" SQ_DIR="$T/sq4" SB_LOG="$T/sb.log" MAXGPT_PAUSE_AT_STEP=19072 bash "$QR" -n -A acct9 1@08:09:10)"
echo "$out" | grep -q "^would run: MAXGPT_GPUS=1 MAXGPT_PAUSE_AT_STEP=19072 sbatch --parsable -A acct9 -J maxgpt-ultra-g1-489m .* -t 08:09:10 --signal=B:USR1@900 slurm/aces/pretrain.sbatch$" || fail "kinds: leading zeros are decimal: $out"
rm -f "$T/sb.log" "$T/sb.log.env"                                    # a two-day link asked for by name does not carry a limit left over in the environment
out="$(PATH="$T/bin:$PATH" SQ_DIR="$T/sq4" SB_LOG="$T/sb.log" MAXGPT_PAUSE_AT_STEP=19072 MAXGPT_TIME=0:55:00 bash "$QR" -A acct9 1@2-00:00:00)"
grep -q -- "-J maxgpt-ultra-g1 " "$T/sb.log" && grep -q " time=unset run=" "$T/sb.log.env" || fail "kinds: $out $(cat "$T/sb.log" "$T/sb.log.env" 2>&1)"
grep -q '^#SBATCH --dependency' slurm/aces/pretrain.sbatch && fail "slurm/aces/pretrain.sbatch must not carry a job dependency: a link's successor has to be able to start while the link runs"
# the two scripts together: a one-hour link puts its successor in line when it starts, through queue_run.sh
mkdir -p "$T/r30"; rm -f "$T/sb.log" "$T/sb.log.env"
( cd "$T" && export PATH="$T/bin:$PATH" SQ_DIR="$T/sq4" SB_LOG="$T/sb.log" SC_LOG="$T/sc.log" MAXGPT_ROOT="$T" MAXGPT_LAUNCH="$T/fake_launch.sh" $FAST \
  MAXGPT_RUN=r30 MAXGPT_GPUS=1 FAKE_MODE=train FAKE_STEP=4 MAXGPT_PAUSE_AT_STEP=19072 MAXGPT_LIMIT_S=3600 MAXGPT_TIME=1:00:00 "MAXGPT_REQUEUE=bash slurm/aces/queue_run.sh -A acct9" && exec bash "$SCRIPT" ) > "$T/r30.log" 2>&1 &
A=$!
until_true '[ -f "$T/sb.log" ]' || fail "r30: nothing was queued at the start: $(cat "$T/r30.log")"
sbhas "1|19072| --parsable -A acct9 -J maxgpt-ultra-g1-60m --gres=gpu:h100:1 --cpus-per-task=2 --mem=64G -t 1:00:00 --signal=B:USR1@360 --begin=now+20minutes slurm/aces/pretrain.sbatch "
touch "$T/r30/STOP"; wait "$A"

echo "[31] cards of unequal speed: each job's GPUs count for what they are worth, and each kind of card keeps its own notes"
# eight slow cards (31 hundredths each, 2.48 in all) take over from one full-speed card with the same time left
mkdir -p "$T/r31a"; bg r31a MAXGPT_RUN=r31a MAXGPT_GPUS=1 FAKE_MODE=train MAXGPT_LIMIT_S=10000; A=$BG
until_true '[ -f "$T/r31a/LAUNCHED" ]' || fail "r31a: never started"
bg r31a2 MAXGPT_RUN=r31a MAXGPT_GPUS=8 MAXGPT_GPU_WEIGHT=31 MAXGPT_CARD_TAG=p FAKE_MODE=train FAKE_STEP=3 MAXGPT_LIMIT_S=10000; B=$BG
wait "$A"; rc=$?
[ $rc -eq 0 ] || fail "r31a: one full-speed card should hand over to eight cards worth 2.48: rc=$rc $(cat "$T/r31a2.log")"
until_true '[ "$(launches r31a)" = 2 ] && [ -f "$T/r31a/RAN.p8" ]' || fail "r31a2: never trained, or left no RAN.p8: $(ls "$T/r31a") $(cat "$T/r31a2.log")"
set -- $(owner r31a); [ "$#" -eq 7 ] && [ "$3 $7" = "8 31" ] || fail "r31a2: the lock line should say 8 GPUs worth 31 each: '$(owner r31a)'"
grep -q "this job has 8: asking it to checkpoint and hand over (it can still train for 16[67] GPU-minutes, this job for 41[23])" "$T/r31a2.log" || fail "r31a2: $(cat "$T/r31a2.log")"
[ ! -e "$T/r31a/RAN.g8" ] || fail "r31a2: the note must carry this kind of card's letter, not g"
# four full-speed cards take over from those eight; two more slow cards would not
fg r31a3 MAXGPT_RUN=r31a MAXGPT_GPUS=2 MAXGPT_GPU_WEIGHT=31 MAXGPT_CARD_TAG=p FAKE_MODE=finish MAXGPT_LIMIT_S=30000 "$RQ" RQ_LOG="$T/r31a3.rq"; rc=$?
[ $rc -eq 0 ] && [ ! -e "$T/r31a/STOP" ] && [ "$(launches r31a)" = 2 ] || fail "r31a3: two slow cards for three times as long are less than eight: rc=$rc $(cat "$T/r31a3.log")"
bg r31a4 MAXGPT_RUN=r31a MAXGPT_GPUS=4 FAKE_MODE=finish MAXGPT_LIMIT_S=10000; C=$BG
wait "$B"; wait "$C"; rc=$?
[ $rc -eq 0 ] && [ -f "$T/r31a/DONE" ] || fail "r31a4: four full-speed cards (4.0) should take over from eight slow ones (2.48): rc=$rc $(cat "$T/r31a4.log")"
[ -f "$T/r31a/RAN.p8" ] && [ ! -e "$T/r31a/RAN.g8" ] || fail "r31a: at its end too, the note carries the kind of card's letter: $(ls "$T/r31a")"
# and the other way round they do not: eight slow cards leave four full-speed ones alone
mkdir -p "$T/r31b"; bg r31b MAXGPT_RUN=r31b MAXGPT_GPUS=4 FAKE_MODE=train MAXGPT_LIMIT_S=10000; A=$BG
until_true '[ -f "$T/r31b/LAUNCHED" ]' || fail "r31b: never started"
fg r31b2 MAXGPT_RUN=r31b MAXGPT_GPUS=8 MAXGPT_GPU_WEIGHT=31 MAXGPT_CARD_TAG=p FAKE_MODE=finish MAXGPT_LIMIT_S=10000; rc=$?
[ $rc -eq 0 ] && [ ! -e "$T/r31b/STOP" ] && [ "$(launches r31b)" = 1 ] || fail "r31b2: rc=$rc $(cat "$T/r31b2.log")"
# the same without deadlines: the job whose cards come to more wins
fg r31b3 MAXGPT_RUN=r31b MAXGPT_GPUS=8 MAXGPT_GPU_WEIGHT=31 FAKE_MODE=finish; rc=$?
[ $rc -eq 0 ] && [ ! -e "$T/r31b/STOP" ] || fail "r31b3: rc=$rc $(cat "$T/r31b3.log")"
touch "$T/r31b/STOP"; wait "$A"
mkdir -p "$T/r31c"; bg r31c MAXGPT_RUN=r31c MAXGPT_GPUS=2 MAXGPT_GPU_WEIGHT=31 FAKE_MODE=train; A=$BG
until_true '[ -f "$T/r31c/LAUNCHED" ]' || fail "r31c: never started"
bg r31c2 MAXGPT_RUN=r31c MAXGPT_GPUS=1 FAKE_MODE=finish; B=$BG
wait "$A"; wait "$B"; rc=$?
[ $rc -eq 0 ] && [ -f "$T/r31c/DONE" ] || fail "r31c2: one full-speed card (1.0) should take over from two slow ones (0.62): rc=$rc $(cat "$T/r31c2.log")"
# a slow link never takes the run from a faster card, however much longer it could go on: its next look is for the moment it would stay, half an hour before that card's time ends
mkdir -p "$T/r31d"; bg r31d MAXGPT_RUN=r31d MAXGPT_GPUS=1 FAKE_MODE=train MAXGPT_LIMIT_S=19440; A=$BG
until_true '[ -f "$T/r31d/LAUNCHED" ]' || fail "r31d: never started"
fg r31d2 MAXGPT_RUN=r31d MAXGPT_GPUS=1 MAXGPT_GPU_WEIGHT=31 FAKE_MODE=finish MAXGPT_LIMIT_S=36000 "$RQ" RQ_LOG="$T/r31d.rq"; rc=$?
[ $rc -eq 0 ] && [ "$(rq r31d)" = "begin=now+294minutes|ifnone=1|args=1" ] || fail "r31d2: rc=$rc '$(rq r31d)' $(cat "$T/r31d2.log")"
fg r31d3 MAXGPT_RUN=r31d MAXGPT_GPUS=3 MAXGPT_GPU_WEIGHT=31 FAKE_MODE=finish MAXGPT_LIMIT_S=900000; rc=$?   # three slow cards (0.93) with forty times the time are still slower than one fast card
[ $rc -eq 0 ] && [ ! -e "$T/r31d/STOP" ] && [ ! -e "$T/r31d/WAITING" ] && [ "$(launches r31d)" = 1 ] || fail "r31d3: rc=$rc $(ls "$T/r31d") $(cat "$T/r31d3.log")"
bg r31d4 MAXGPT_RUN=r31d MAXGPT_GPUS=4 MAXGPT_GPU_WEIGHT=25 FAKE_MODE=finish MAXGPT_LIMIT_S=900000; B=$BG   # four cards worth 25 each come to the same speed as the fast card: with more time they may ask
wait "$A"; wait "$B"; rc=$?
[ $rc -eq 0 ] && [ -f "$T/r31d/DONE" ] && grep -q "this job has 4: asking it to checkpoint and hand over" "$T/r31d4.log" || fail "r31d4: a job of the same speed with far more time should take over: rc=$rc $(cat "$T/r31d4.log")"
# a worth that is not a number counts as 100
mkdir -p "$T/r31e"; bg r31e MAXGPT_RUN=r31e MAXGPT_GPUS=1 MAXGPT_GPU_WEIGHT=fast FAKE_MODE=train; A=$BG
until_true '[ -f "$T/r31e/LAUNCHED" ]' || fail "r31e: never started"
set -- $(owner r31e); [ "${7:-}" = 100 ] || fail "r31e: '$(owner r31e)'"
touch "$T/r31e/STOP"; wait "$A"
# and so does one in a lock line (0, a word, or none at all): two slow cards (0.62) leave that card alone, four (1.24) ask it for the run
for w in 0 fast ""; do
    mkdir -p "$T/r31n/LOCK"; echo "pid $$ 1 somewhere 0 0 $w" > "$T/r31n/LOCK/owner"
    fg r31n MAXGPT_RUN=r31n MAXGPT_GPUS=2 MAXGPT_GPU_WEIGHT=31 FAKE_MODE=finish; rc=$?
    [ $rc -eq 0 ] && [ ! -e "$T/r31n/STOP" ] && [ "$(launches r31n)" = 0 ] && grep -q "is training this run on 1 GPU(s); this job has 2: nothing to do" "$T/r31n.log" \
        || fail "r31n: a worth of '$w' in the lock line is a full-speed card's: rc=$rc $(cat "$T/r31n.log")"
    mkdir -p "$T/r31o/LOCK"; rm -f "$T/r31o/STOP" "$T/r31o/DONE"; echo "pid $$ 1 somewhere 0 0 $w" > "$T/r31o/LOCK/owner"
    bg r31o MAXGPT_RUN=r31o MAXGPT_GPUS=4 MAXGPT_GPU_WEIGHT=31 FAKE_MODE=finish; A=$BG
    until_true '[ -e "$T/r31o/STOP" ]' || fail "r31o: four slow cards should ask a card whose worth is '$w' for the run: $(cat "$T/r31o.log")"
    rm -rf "$T/r31o/LOCK"; wait "$A"; rc=$?
    [ $rc -eq 0 ] && [ -f "$T/r31o/DONE" ] || fail "r31o: with a worth of '$w': rc=$rc $(cat "$T/r31o.log")"
done
# the notes of one kind of card say nothing about another: a trial is still due for four slow cards when RAN.g4 is there
mkdir -p "$T/r31f"; : > "$T/r31f/RAN.g4"; bg r31f MAXGPT_RUN=r31f MAXGPT_GPUS=1 MAXGPT_GPU_WEIGHT=31 FAKE_MODE=train; A=$BG
until_true '[ -f "$T/r31f/LAUNCHED" ]' || fail "r31f: never started"
fg r31f2 MAXGPT_RUN=r31f MAXGPT_GPUS=4 MAXGPT_GPU_WEIGHT=31 MAXGPT_CARD_TAG=p FAKE_MODE=finish MAXGPT_DRYRUN_STEPS=2 FAKE_DRY=fail DRY_LOG="$T/r31f2.dry"; rc=$?
[ $rc -eq 8 ] && [ -f "$T/r31f/TRIAL_FAILED.p4" ] && [ ! -e "$T/r31f/TRIAL_FAILED.g4" ] && [ -s "$T/r31f2.dry" ] || fail "r31f2: rc=$rc $(ls "$T/r31f") $(cat "$T/r31f2.log")"
bg r31f3 MAXGPT_RUN=r31f MAXGPT_GPUS=4 MAXGPT_GPU_WEIGHT=31 MAXGPT_CARD_TAG=p FAKE_MODE=crash MAXGPT_DRYRUN_STEPS=2 FAKE_DRY=ok; B=$BG       # its trial passes, it takes over and gets nowhere
wait "$A"; wait "$B"; rc=$?
[ $rc -eq 7 ] && [ -f "$T/r31f/NO_TAKEOVER.p4" ] && [ ! -e "$T/r31f/NO_TAKEOVER.g4" ] && [ ! -e "$T/r31f/TRIAL_FAILED.p4" ] || fail "r31f3: rc=$rc $(ls "$T/r31f") $(cat "$T/r31f3.log")"
bg r31f4 MAXGPT_RUN=r31f MAXGPT_GPUS=1 MAXGPT_GPU_WEIGHT=31 FAKE_MODE=train; A=$BG
until_true '[ "$(launches r31f)" = 3 ]' || fail "r31f4: never started"
fg r31f4b MAXGPT_RUN=r31f MAXGPT_GPUS=4 MAXGPT_GPU_WEIGHT=31 MAXGPT_CARD_TAG=p FAKE_MODE=finish; rc=$?       # the same kind and size may not ask again
[ $rc -eq 0 ] && [ ! -e "$T/r31f/STOP" ] && [ "$(launches r31f)" = 3 ] && grep -q "nothing to do (NO_TAKEOVER.p4 is there" "$T/r31f4b.log" || fail "r31f4b: rc=$rc $(cat "$T/r31f4b.log")"
bg r31f5 MAXGPT_RUN=r31f MAXGPT_GPUS=4 FAKE_MODE=finish; B=$BG       # full-speed cards are not held back by the slow kind's note
wait "$A"; wait "$B"; rc=$?
[ $rc -eq 0 ] && [ -f "$T/r31f/DONE" ] || fail "r31f5: NO_TAKEOVER.p4 must not hold back a g4 job: rc=$rc $(cat "$T/r31f5.log")"
# a job that waits is measured with the worth of its cards as well: two slow cards (0.62) stay for the end of one fast card, and a fast card that comes to renew the run is not held back by them
mkdir -p "$T/r31q"; bg r31q MAXGPT_RUN=r31q MAXGPT_GPUS=1 FAKE_MODE=train FAKE_STEP=2 MAXGPT_LIMIT_S=60; A=$BG
until_true '[ -f "$T/r31q/LAUNCHED" ]' || fail "r31q: never started"
bg r31q_w MAXGPT_RUN=r31q MAXGPT_GPUS=2 MAXGPT_GPU_WEIGHT=31 FAKE_MODE=finish MAXGPT_LIMIT_S=50000; W=$BG
until_true 'case "$(head -n 1 "$T/r31q/WAITING" 2>/dev/null)" in "pid '"$W"' 2 "*) true;; *) false;; esac' || fail "r31q_w: two slow cards should stay for the end of one fast card: $(cat "$T/r31q_w.log")"
bg r31q_c MAXGPT_RUN=r31q MAXGPT_GPUS=1 FAKE_MODE=train MAXGPT_LIMIT_S=10000 MAXGPT_HANDOFF_WAIT=30; C=$BG
wait "$A"; rc=$?
[ $rc -eq 0 ] && grep -q "handing the run to pid $C 1 " "$T/r31q.log" || fail "r31q_c: the fast card that renews the run should get it: rc=$rc $(cat "$T/r31q.log") $(cat "$T/r31q_c.log")"
wait "$W"; rc=$?
[ $rc -eq 0 ] && grep -q "pid $C (1 GPU(s)) is waiting to take over this run; this job has 2: nothing to do" "$T/r31q_w.log" || fail "r31q_w: rc=$rc $(cat "$T/r31q_w.log")"
until_true '[ "$(launches r31q)" = 2 ]' || fail "r31q_c: never trained: $(cat "$T/r31q_c.log")"
case "$(owner r31q)" in "pid $C 1 "*) ;; *) fail "r31q_c: '$(owner r31q)'";; esac
touch "$T/r31q/STOP"; wait "$C"
# a faster link that cannot take the run yet (its limit is too short) works out its next look with the slow cards' worth
mkdir -p "$T/r31p"; bg r31p MAXGPT_RUN=r31p MAXGPT_GPUS=2 MAXGPT_GPU_WEIGHT=31 FAKE_MODE=train MAXGPT_LIMIT_S=12000; A=$BG
until_true '[ -f "$T/r31p/LAUNCHED" ]' || fail "r31p: never started"
fg r31p2 MAXGPT_RUN=r31p MAXGPT_GPUS=1 FAKE_MODE=finish MAXGPT_LIMIT_S=3600 "$RQ" RQ_LOG="$T/r31p.rq"; rc=$?
[ $rc -eq 0 ] && [ "$(rq r31p)" = "begin=now+136minutes|ifnone=1|args=1" ] && [ ! -e "$T/r31p/STOP" ] && [ ! -e "$T/r31p/WAITING" ] || fail "r31p2: rc=$rc '$(rq r31p)' $(cat "$T/r31p2.log")"
touch "$T/r31p/STOP"; wait "$A"
# a full-speed link's next look at a run in the hands of slow cards that come to more than it
mkdir -p "$T/r31j"; bg r31j MAXGPT_RUN=r31j MAXGPT_GPUS=8 MAXGPT_GPU_WEIGHT=31 FAKE_MODE=train MAXGPT_LIMIT_S=6367; A=$BG
until_true '[ -f "$T/r31j/LAUNCHED" ]' || fail "r31j: never started"
fg r31j2 MAXGPT_RUN=r31j MAXGPT_GPUS=1 FAKE_MODE=finish MAXGPT_LIMIT_S=3600 "$RQ" RQ_LOG="$T/r31j.rq"; rc=$?
[ $rc -eq 0 ] && [ "$(rq r31j)" = "begin=now+77minutes|ifnone=1|args=1" ] || fail "r31j2: one fast card is slower than eight slow ones (1.0 against 2.48), so it looks again half an hour before their time ends: rc=$rc '$(rq r31j)' $(cat "$T/r31j2.log")"
touch "$T/r31j/STOP"; wait "$A"
# a waiting job's cards count for what they are worth: four full-speed cards go ahead of eight slow ones that wait
mkdir -p "$T/r31k"; bg r31k MAXGPT_RUN=r31k MAXGPT_GPUS=1 FAKE_MODE=stubborn FAKE_SECS=6; A=$BG
until_true '[ -f "$T/r31k/LAUNCHED" ]' || fail "r31k: never started"
bg r31k_w MAXGPT_RUN=r31k MAXGPT_GPUS=8 MAXGPT_GPU_WEIGHT=31 FAKE_MODE=finish MAXGPT_HANDOFF_WAIT=30; W=$BG
until_true 'case "$(head -n 1 "$T/r31k/WAITING" 2>/dev/null)" in "pid '"$W"' "*) true;; *) false;; esac' || fail "r31k: the slow cards never asked: $(cat "$T/r31k_w.log")"
bg r31k_n MAXGPT_RUN=r31k MAXGPT_GPUS=4 FAKE_MODE=train MAXGPT_HANDOFF_WAIT=30; N=$BG
wait "$W"; rc=$?
[ $rc -eq 0 ] && grep -q "pid $N (4 GPU(s)) is waiting to take over this run; this job has 8: nothing to do" "$T/r31k_w.log" || fail "r31k: eight slow cards should give way to four full-speed ones: rc=$rc $(cat "$T/r31k_w.log") $(cat "$T/r31k_n.log")"
wait "$A"
until_true '[ "$(launches r31k)" = 2 ]' || fail "r31k: the full-speed job never trained: $(cat "$T/r31k_n.log")"
case "$(owner r31k)" in "pid $N 4 "*) ;; *) fail "r31k: '$(owner r31k)'";; esac
touch "$T/r31k/STOP"; wait "$N"
# a link that hands the run to slow cards asks for its next look by their worth
mkdir -p "$T/r31l"; bg r31l MAXGPT_RUN=r31l MAXGPT_GPUS=1 FAKE_MODE=train FAKE_STEP=2 MAXGPT_LIMIT_S=2000 "$RQ" RQ_LOG="$T/r31l.rq"; A=$BG
until_true '[ "$(rqn r31l)" = 1 ]' || fail "r31l: never started"
bg r31l2 MAXGPT_RUN=r31l MAXGPT_GPUS=8 MAXGPT_GPU_WEIGHT=31 FAKE_MODE=finish MAXGPT_LIMIT_S=4043; B=$BG
wait "$A"; wait "$B"
[ "$(rq r31l | tail -n 1)" = "begin=now+38minutes|ifnone=1|args=1" ] && [ "$(rqn r31l)" = 2 ] || fail "r31l: the link that handed over is the slower one now, and looks again half an hour before the eight slow cards' time ends: '$(rq r31l)' $(cat "$T/r31l.log")"
# and a slow link's own successor is parked as for any link of its kind: a third of the way through
mkdir -p "$T/r31m"; fg r31m MAXGPT_RUN=r31m MAXGPT_GPUS=2 MAXGPT_GPU_WEIGHT=31 FAKE_MODE=finish MAXGPT_LIMIT_S=36000 "$RQ" RQ_LOG="$T/r31m.rq"
[ "$(rq r31m)" = "begin=now+200minutes|ifnone=1|args=2" ] || fail "r31m: '$(rq r31m)'"
# under Slurm, cards that are not NVIDIA's are counted from the scheduler's own number
mkdir -p "$T/r31g"
( cd "$T" && export PATH="$T/bin:$PATH" SQ_DIR="$T/sq" PY_ARGS="$T/r31g/PYARGS" MAXGPT_ROOT="$T" $FAST MAXGPT_RUN=r31g SLURM_JOB_ID=231 SLURM_GPUS_ON_NODE=8 MAXGPT_GPUS=4 && bash "$SCRIPT" ) > "$T/r31g.log" 2>&1; rc=$?
[ $rc -eq 0 ] && grep -q "MAXGPT_GPUS is 4 but this job was given 8 GPU(s): using 8" "$T/r31g.log" && grep -q -F -- " --nproc_per_node=8 scripts/train.py " "$T/r31g/PYARGS" || fail "r31g: rc=$rc $(cat "$T/r31g/PYARGS" 2>&1) $(cat "$T/r31g.log")"
mkdir -p "$T/r31h"
( cd "$T" && export PATH="$T/bin:$PATH" SQ_DIR="$T/sq" PY_ARGS="$T/r31h/PYARGS" MAXGPT_ROOT="$T" $FAST MAXGPT_RUN=r31h SLURM_JOB_ID=232 SLURM_GPUS_ON_NODE=8 CUDA_VISIBLE_DEVICES=0,1 && bash "$SCRIPT" ) > "$T/r31h.log" 2>&1
grep -q -F -- " --nproc_per_node=2 scripts/train.py " "$T/r31h/PYARGS" || fail "r31h: with NVIDIA cards their own list counts: $(cat "$T/r31h/PYARGS" 2>&1)"
for bad in 0 many ""; do
    mkdir -p "$T/r31i"; rm -f "$T/r31i/DONE"
    ( cd "$T" && export PATH="$T/bin:$PATH" SQ_DIR="$T/sq" PY_ARGS="$T/r31i/PYARGS" MAXGPT_ROOT="$T" $FAST MAXGPT_RUN=r31i SLURM_JOB_ID=233 "SLURM_GPUS_ON_NODE=$bad" MAXGPT_GPUS=2 && bash "$SCRIPT" ) > "$T/r31i.log" 2>&1
    grep -q -F -- " --nproc_per_node=2 scripts/train.py " "$T/r31i/PYARGS" || fail "r31i: a count of '$bad' from the scheduler is no count: $(cat "$T/r31i/PYARGS" 2>&1) $(cat "$T/r31i.log")"
done

echo "[32] queue_run.sh --pvc: links on the Intel cards, told what they are, and kept on nodes whose cards they hold alone"
rm -f "$T/sb.log" "$T/sb.log.env" "$T/sc.log"; mkdir -p "$T/sq5"
cat > "$T/bin/sinfo" <<'SI'
#!/bin/bash
cat "$SQ_DIR/sinfo" 2>/dev/null
SI
chmod +x "$T/bin/sinfo"
printf 'n1 gpu:pvc:8(S:0)\nn2 gpu:pvc:4\nn3 gpu:pvc:4(S:0-1)\nn4 gpu:pvc:2\nn5 (null)\nn6 gpu:pvc:6\nn3 gpu:pvc:4(S:0-1)\nn7 gpu:pvc:48\n' > "$T/sq5/sinfo"
out="$(PATH="$T/bin:$PATH" SQ_DIR="$T/sq5" SB_LOG="$T/sb.log" MAXGPT_PAUSE_AT_STEP=19072 bash "$QR" --pvc -A acct9 8 4@0:55:00 1)"; rc=$?
[ $rc -eq 0 ] && [ "$(wc -l < "$T/sb.log" | tr -d ' ')" = 3 ] || fail "pvc: rc=$rc $out $(cat "$T/sb.log" 2>&1)"
sbhas "8|19072| --parsable -A acct9 -J maxgpt-ultra-p8 -p pvc --gres=gpu:pvc:8 --cpus-per-task=16 --mem=224G -t 2-00:00:00 --signal=B:USR1@900 --exclude=n2,n3,n4,n5,n6,n7 slurm/aces/pretrain.sbatch "
sbhas "4|19072| --parsable -A acct9 -J maxgpt-ultra-p4-55m -p pvc --gres=gpu:pvc:4 --cpus-per-task=4 --mem=128G -t 0:55:00 --signal=B:USR1@330 --exclude=n1,n4,n5,n6,n7 slurm/aces/pretrain.sbatch "
sbhas "1|19072| --parsable -A acct9 -J maxgpt-ultra-p1 -p pvc --gres=gpu:pvc:1 --cpus-per-task=1 --mem=56G -t 2-00:00:00 --signal=B:USR1@900 slurm/aces/pretrain.sbatch "
[ "$(grep -c "card=p/[0-9]*/configs/ultra_pvc.yaml begin=unset ifnone=unset time=[^ ]* run=unset pause=19072 requeue=\[bash slurm/aces/queue_run.sh --pvc -A acct9\]$" "$T/sb.log.env")" = 3 ] || fail "pvc: each link must be told its config, the worth of a card, its letter, and how to queue its like: $(cat "$T/sb.log.env")"
# what one card is worth depends on how many share a step (the more cards, the bigger the part of a step they spend exchanging gradients)
[ "$(sed -n 's/.*card=p\/\([0-9]*\)\/.*/\1/p' "$T/sb.log.env" | tr '\n' ' ')" = "20 27 31 " ] || fail "pvc: 8, 4 and 1 cards are worth 20, 27 and 31 each: $(cat "$T/sb.log.env")"
rm -f "$T/sb.log" "$T/sb.log.env"
out="$(PATH="$T/bin:$PATH" SQ_DIR="$T/sq5" SB_LOG="$T/sb.log" MAXGPT_PVC_WEIGHT=28 MAXGPT_PVC_CONFIG=configs/other.yaml MAXGPT_MEM_G_PER_GPU=10 bash "$QR" --no-pause --pvc -A acct9 2)"
sbhas "2|unset| --parsable -A acct9 -J maxgpt-ultra-p2 -p pvc --gres=gpu:pvc:2 --cpus-per-task=2 --mem=52G -t 2-00:00:00 --signal=B:USR1@900 --exclude=n1,n2,n3,n5,n6,n7 slurm/aces/pretrain.sbatch "
grep -q "card=p/28/configs/other.yaml .* requeue=\[bash slurm/aces/queue_run.sh --no-pause --pvc -A acct9\]$" "$T/sb.log.env" || fail "pvc settings: $(cat "$T/sb.log.env")"
rm -f "$T/sb.log" "$T/sb.log.env"                                    # two cards are worth 28 each by themselves, and a worth given by hand holds for every size
out="$(PATH="$T/bin:$PATH" SQ_DIR="$T/sq5" SB_LOG="$T/sb.log" bash "$QR" --no-pause --pvc -A acct9 2)"
grep -q "card=p/28/configs/ultra_pvc.yaml " "$T/sb.log.env" || fail "pvc: two cards are worth 28 each: $(cat "$T/sb.log.env")"
rm -f "$T/sb.log" "$T/sb.log.env"
out="$(PATH="$T/bin:$PATH" SQ_DIR="$T/sq5" SB_LOG="$T/sb.log" MAXGPT_PVC_WEIGHT=33 bash "$QR" --no-pause --pvc -A acct9 8 4 2 1)"
[ "$(grep -c "card=p/33/" "$T/sb.log.env")" = 4 ] || fail "pvc: MAXGPT_PVC_WEIGHT is the worth of a card whatever the size: $(cat "$T/sb.log.env")"
# cores: one per card up to four cards, two each for eight; the H100 setting says nothing about them, their own setting does
rm -f "$T/sb.log" "$T/sb.log.env"
out="$(PATH="$T/bin:$PATH" SQ_DIR="$T/sq5" SB_LOG="$T/sb.log" MAXGPT_CORES_PER_GPU=1 bash "$QR" --no-pause --pvc -A acct9 8 4 2 1)"
[ "$(sed -n 's/.*--cpus-per-task=\([0-9]*\) .*/\1/p' "$T/sb.log" | tr '\n' ' ')" = "16 4 2 1 " ] || fail "pvc cores: $(cat "$T/sb.log")"
echo "$out" | grep -q "queued a 8-GPU link: job [0-9]* (maxgpt-ultra-p8, limit 2-00:00:00, 16 cores)" || fail "pvc cores: the line that reports a link must give its real cores: $out"
rm -f "$T/sb.log" "$T/sb.log.env"
out="$(PATH="$T/bin:$PATH" SQ_DIR="$T/sq5" SB_LOG="$T/sb.log" MAXGPT_PVC_CORES_PER_GPU=3 bash "$QR" --no-pause --pvc -A acct9 8 1)"
[ "$(sed -n 's/.*--cpus-per-task=\([0-9]*\) .*/\1/p' "$T/sb.log" | tr '\n' ' ')" = "24 3 " ] || fail "pvc cores, set by hand: $(cat "$T/sb.log")"
rm -f "$T/sb.log" "$T/sb.log.env"
out="$(PATH="$T/bin:$PATH" SQ_DIR="$T/sq5" SB_LOG="$T/sb.log" MAXGPT_PVC_CORES_PER_GPU=3 MAXGPT_PVC_WEIGHT=33 bash "$QR" --no-pause -A acct9 4)"
sbhas "--gres=gpu:h100:4 --cpus-per-task=8 --mem=160G "
grep -q "card=unset/unset/unset " "$T/sb.log.env" || fail "pvc: the Intel settings must not reach an H100 link: $(cat "$T/sb.log.env")"
for bad in "MAXGPT_PVC_CORES_PER_GPU=two" "MAXGPT_PVC_CORES_PER_GPU=0" "MAXGPT_PVC_WEIGHT=0.3" "MAXGPT_PVC_WEIGHT=-5" "MAXGPT_CORES_PER_GPU=x" "MAXGPT_MEM_G_PER_GPU=24G"; do
    rm -f "$T/sb.log" "$T/sb.log.env"
    out="$(PATH="$T/bin:$PATH" SQ_DIR="$T/sq5" SB_LOG="$T/sb.log" env "$bad" bash "$QR" --no-pause --pvc -A acct9 1 2>&1)"; rc=$?
    [ $rc -eq 2 ] && [ ! -e "$T/sb.log" ] && [ "$(echo "$out" | grep -c .)" = 1 ] && echo "$out" | grep -q "^${bad%%=*} must be a whole number above 0" || fail "pvc: '$bad' must be refused with one line before anything is submitted: rc=$rc $out"
done
rm -f "$T/sb.log" "$T/sb.log.env"                                    # the Intel settings are not looked at for H100 links, so a bad one does not stop them
out="$(PATH="$T/bin:$PATH" SQ_DIR="$T/sq5" SB_LOG="$T/sb.log" MAXGPT_PVC_CORES_PER_GPU=two bash "$QR" --no-pause -A acct9 1)"; rc=$?
[ $rc -eq 0 ] && [ -e "$T/sb.log" ] || fail "pvc: rc=$rc $out"
# an H100 link asked for from inside an Intel-card link's environment is told nothing of that
rm -f "$T/sb.log" "$T/sb.log.env"
out="$(PATH="$T/bin:$PATH" SQ_DIR="$T/sq5" SB_LOG="$T/sb.log" MAXGPT_PAUSE_AT_STEP=19072 MAXGPT_CARD_TAG=p MAXGPT_GPU_WEIGHT=31 MAXGPT_CONFIG=configs/ultra_pvc.yaml bash "$QR" -A acct9 1)"
sbhas "1|19072| --parsable -A acct9 -J maxgpt-ultra-g1 --gres=gpu:h100:1 --cpus-per-task=2 --mem=64G -t 2-00:00:00 --signal=B:USR1@900 slurm/aces/pretrain.sbatch "
grep -q "card=unset/unset/unset " "$T/sb.log.env" || fail "pvc: an H100 link must not inherit an Intel-card link's settings: $(cat "$T/sb.log.env")"
rm -f "$T/sb.log" "$T/sb.log.env"                                    # but a config of the caller's own choosing is kept
out="$(PATH="$T/bin:$PATH" SQ_DIR="$T/sq5" SB_LOG="$T/sb.log" MAXGPT_PAUSE_AT_STEP=19072 MAXGPT_CONFIG=configs/mine.yaml bash "$QR" -A acct9 1)"
grep -q "card=unset/unset/configs/mine.yaml " "$T/sb.log.env" || fail "pvc: $(cat "$T/sb.log.env")"
# --wake reaches the Intel-card links too; a waiting link of one kind of card says nothing about the other
printf '701 maxgpt-ultra-p8\n702 maxgpt-ultra-p4-55m\n703 maxgpt-ultra-g1\n704 maxgpt-ultra-x8\n705 maxgpt-ultra-p\n' > "$T/sq5/pending"
rm -f "$T/sc.log"
PATH="$T/bin:$PATH" SQ_DIR="$T/sq5" SB_LOG="$T/sb.log" SC_LOG="$T/sc.log" bash "$QR" -A acct9 --wake > /dev/null
[ "$(cat "$T/sc.log")" = "update JobId=701 StartTime=now
update JobId=702 StartTime=now
update JobId=703 StartTime=now" ] || fail "pvc wake: '$(cat "$T/sc.log" 2>&1)'"
rm -f "$T/sb.log" "$T/sb.log.env"; echo 801 > "$T/sq5/name_maxgpt-ultra-g8"
out="$(PATH="$T/bin:$PATH" SQ_DIR="$T/sq5" SB_LOG="$T/sb.log" MAXGPT_PAUSE_AT_STEP=19072 MAXGPT_IF_NONE=1 bash "$QR" --pvc -A acct9 8)"
[ "$(wc -l < "$T/sb.log" | tr -d ' ')" = 1 ] || fail "pvc if-none: a waiting H100 link is no reason to skip an Intel-card one: $out"
# with a begin time the node list still comes before it, and an H100 link is never kept off any node
rm -f "$T/sb.log" "$T/sb.log.env"
out="$(PATH="$T/bin:$PATH" SQ_DIR="$T/sq5" SB_LOG="$T/sb.log" MAXGPT_PAUSE_AT_STEP=19072 MAXGPT_BEGIN=now+1hour bash "$QR" --pvc -A acct9 4)"
sbhas "--signal=B:USR1@900 --exclude=n1,n4,n5,n6,n7 --begin=now+1hour slurm/aces/pretrain.sbatch "
rm -f "$T/sb.log" "$T/sb.log.env"
out="$(PATH="$T/bin:$PATH" SQ_DIR="$T/sq5" SB_LOG="$T/sb.log" MAXGPT_PAUSE_AT_STEP=19072 bash "$QR" -A acct9 4)"
grep -q -- "--exclude" "$T/sb.log" && fail "pvc: an H100 link must not be kept off nodes: $(cat "$T/sb.log")"
# no node with that many cards (or no answer from sinfo): a link of several cards is not queued; a one-card link is
rm -f "$T/sb.log" "$T/sb.log.env"; printf 'n1 gpu:pvc:8(S:0)\nn4 gpu:pvc:2\nn8 gpu:pvc:14\nn9 gpu:pvc:40\n' > "$T/sq5/sinfo"
out="$(PATH="$T/bin:$PATH" SQ_DIR="$T/sq5" SB_LOG="$T/sb.log" MAXGPT_PAUSE_AT_STEP=19072 bash "$QR" --pvc -A acct9 4)"; rc=$?
[ $rc -eq 1 ] && [ ! -e "$T/sb.log" ] && echo "$out" | grep -q "no node with exactly 4 Intel cards" || fail "pvc: rc=$rc $out $(cat "$T/sb.log" 2>&1)"
rm -f "$T/sq5/sinfo"
out="$(PATH="$T/bin:$PATH" SQ_DIR="$T/sq5" SB_LOG="$T/sb.log" MAXGPT_PAUSE_AT_STEP=19072 bash "$QR" --pvc -A acct9 8)"; rc=$?
[ $rc -eq 1 ] && [ ! -e "$T/sb.log" ] || fail "pvc: without a node list a link of several cards must not be queued: rc=$rc $out"
out="$(PATH="$T/bin:$PATH" SQ_DIR="$T/sq5" SB_LOG="$T/sb.log" MAXGPT_PAUSE_AT_STEP=19072 bash "$QR" --pvc -A acct9 1)"; rc=$?
[ $rc -eq 0 ] && grep -q -- "-J maxgpt-ultra-p1 -p pvc --gres=gpu:pvc:1 " "$T/sb.log" && ! grep -q -- "--exclude" "$T/sb.log" || fail "pvc: a one-card link needs no node list: rc=$rc $out"
# a node list longer than a pipe holds: a node of that size is found all the same. The answer must not depend on how fast
# the list is written: asked as `echo "$nodes" | grep -q`, grep left at its first match, the echo behind it was cut off,
# and under pipefail that read as "no such node" (now and then with a short list on a busy machine, every time with this one)
rm -f "$T/sb.log" "$T/sb.log.env"; { printf 'n1 gpu:pvc:8(S:0)\nn4 gpu:pvc:2\n'; seq -f 'm%g gpu:pvc:4' 1 20000; } > "$T/sq5/sinfo"
out="$(PATH="$T/bin:$PATH" SQ_DIR="$T/sq5" SB_LOG="$T/sb.log" MAXGPT_PAUSE_AT_STEP=19072 bash "$QR" --pvc -A acct9 4 2>&1)"; rc=$?
[ $rc -eq 0 ] && grep -q -- "--signal=B:USR1@900 --exclude=n1,n4 slurm/aces/pretrain.sbatch " "$T/sb.log" || fail "pvc: a long node list must be read like a short one: rc=$rc $(echo "$out" | cut -c1-200)"
# nodes named in MAXGPT_EXCLUDE are kept off every link, beside the ones a link of several Intel cards avoids anyway, and the successors are told
rm -f "$T/sb.log" "$T/sb.log.env"; printf 'n1 gpu:pvc:8(S:0)\nn2 gpu:pvc:4\nn3 gpu:pvc:4(S:0-1)\nn4 gpu:pvc:2\n' > "$T/sq5/sinfo"
out="$(PATH="$T/bin:$PATH" SQ_DIR="$T/sq5" SB_LOG="$T/sb.log" MAXGPT_PAUSE_AT_STEP=19072 MAXGPT_EXCLUDE=n3,nx bash "$QR" --pvc -A acct9 4 1)"; rc=$?
[ $rc -eq 0 ] || fail "exclude: rc=$rc $out"
sbhas "-J maxgpt-ultra-p4 -p pvc --gres=gpu:pvc:4 --cpus-per-task=4 --mem=128G -t 2-00:00:00 --signal=B:USR1@900 --exclude=n1,n4,n3,nx slurm/aces/pretrain.sbatch "
sbhas "-J maxgpt-ultra-p1 -p pvc --gres=gpu:pvc:1 --cpus-per-task=1 --mem=56G -t 2-00:00:00 --signal=B:USR1@900 --exclude=n3,nx slurm/aces/pretrain.sbatch "
[ "$(grep -c "^excl=n3,nx job=" "$T/sb.log.env")" = 2 ] || fail "exclude: a link must hand the list on to its successors: $(cat "$T/sb.log.env")"
rm -f "$T/sb.log" "$T/sb.log.env"
out="$(PATH="$T/bin:$PATH" SQ_DIR="$T/sq5" SB_LOG="$T/sb.log" MAXGPT_PAUSE_AT_STEP=19072 MAXGPT_EXCLUDE=ac-9.x_1 MAXGPT_BEGIN=now+1hour bash "$QR" -A acct9 2)"
sbhas "-J maxgpt-ultra-g2 --gres=gpu:h100:2 --cpus-per-task=4 --mem=96G -t 2-00:00:00 --signal=B:USR1@900 --exclude=ac-9.x_1 --begin=now+1hour slurm/aces/pretrain.sbatch "
rm -f "$T/sb.log" "$T/sb.log.env"
out="$(PATH="$T/bin:$PATH" SQ_DIR="$T/sq5" SB_LOG="$T/sb.log" MAXGPT_PAUSE_AT_STEP=19072 bash "$QR" --pvc -A acct9 4)"
sbhas "--signal=B:USR1@900 --exclude=n1,n4 slurm/aces/pretrain.sbatch "
grep -q "^excl=unset job=" "$T/sb.log.env" || fail "exclude: nothing to hand on when no node is named: $(cat "$T/sb.log.env")"
for bad in "n1;touch $T/oops" "n1 n2" 'n1,$HOME' "n1,,n2" ",n1" "n1," "n1'" 'n1"n2'; do
    rm -f "$T/sb.log" "$T/sb.log.env"
    out="$(PATH="$T/bin:$PATH" SQ_DIR="$T/sq5" SB_LOG="$T/sb.log" MAXGPT_PAUSE_AT_STEP=19072 MAXGPT_EXCLUDE="$bad" bash "$QR" --pvc -A acct9 1 2>&1)"; rc=$?
    [ $rc -eq 2 ] && [ ! -e "$T/sb.log" ] && [ ! -e "$T/oops" ] && [ "$(echo "$out" | grep -c .)" = 1 ] || fail "exclude: '$bad' must be refused with one line before anything is submitted: rc=$rc $out"
done
rm -f "$T/sq5/sinfo"

echo "[33] the ACES settings file: each kind of card gets its own PyTorch, compile cache, check and config, whatever the submitting shell had exported"
E="$PWD/slurm/aces/env.example.sh"
mkdir -p "$T/scr/maxgpt-venv/bin" "$T/scr/maxgpt-venv-xpu/bin"
echo 'VENV_SEEN="${VENV_SEEN:-}h100"' > "$T/scr/maxgpt-venv/bin/activate"; echo 'VENV_SEEN="${VENV_SEEN:-}xpu"' > "$T/scr/maxgpt-venv-xpu/bin/activate"
# settings VAR=value...: what a job that starts with those variables ends up with after sourcing the file
settings() {
    ( for v in $(env | sed -n 's/^\(MAXGPT_[A-Za-z0-9_]*\)=.*/\1/p'); do unset "$v"; done
      unset SLURM_JOB_PARTITION SLURM_JOB_ID CUDA_VISIBLE_DEVICES TORCHINDUCTOR_CACHE_DIR VENV_SEEN
      module() { echo "$*" >> "$T/modules.log"; }
      export SCRATCH="$T/scr"; [ $# -gt 0 ] && export "$@"
      cd "$T" && source "$E" > /dev/null 2>&1
      echo "${VENV_SEEN:-none}|$MAXGPT_PREFLIGHT|${TORCHINDUCTOR_CACHE_DIR#"$T/scr/"}|$MAXGPT_CONFIG|$MAXGPT_CORES_PER_GPU" )
}
H="h100|python scripts/gpu_preflight.py --min-free-gb 60|maxgpt-inductor-cache|configs/ultra_h100.yaml|1"
P="xpu|python scripts/gpu_preflight.py --min-free-gb 40|maxgpt-inductor-cache-xpu|configs/ultra_pvc.yaml|1"
got="$(settings)"; [ "$got" = "$H" ] || fail "settings on a login node: '$got'"
got="$(settings SLURM_JOB_PARTITION=gpu SLURM_JOB_ID=5)"; [ "$got" = "$H" ] || fail "settings in an H100 job: '$got'"
got="$(settings SLURM_JOB_PARTITION=pvc SLURM_JOB_ID=5)"; [ "$got" = "$P" ] || fail "settings in an Intel-card job: '$got'"
# a job inherits what its submitter exported: an Intel-card job sent off from a shell with the H100 settings, and the other way round
got="$(settings SLURM_JOB_PARTITION=pvc SLURM_JOB_ID=5 "MAXGPT_PREFLIGHT=python scripts/gpu_preflight.py --min-free-gb 60" "TORCHINDUCTOR_CACHE_DIR=$T/scr/maxgpt-inductor-cache" MAXGPT_CONFIG=configs/ultra_pvc.yaml)"
[ "$got" = "$P" ] || fail "settings in an Intel-card job submitted from an H100 one: '$got'"
got="$(settings SLURM_JOB_PARTITION=gpu SLURM_JOB_ID=5 "MAXGPT_PREFLIGHT=python scripts/gpu_preflight.py --min-free-gb 40" "TORCHINDUCTOR_CACHE_DIR=$T/scr/maxgpt-inductor-cache-xpu")"
[ "$got" = "$H" ] || fail "settings in an H100 job submitted from an Intel-card one: '$got'"
# what the submitter chose on purpose is kept: a config, and the cores per card
got="$(settings SLURM_JOB_PARTITION=pvc MAXGPT_CONFIG=configs/mine.yaml MAXGPT_CORES_PER_GPU=3)"
[ "$got" = "xpu|python scripts/gpu_preflight.py --min-free-gb 40|maxgpt-inductor-cache-xpu|configs/mine.yaml|3" ] || fail "settings with choices of the submitter's own: '$got'"
# a side run names a compile cache of its own (so it never writes into the one the main run reads) and keeps it whatever it inherits; the kind of card is still added
got="$(settings SLURM_JOB_PARTITION=pvc SLURM_JOB_ID=5 "MAXGPT_SIDE_CACHE=$T/scr/side" "TORCHINDUCTOR_CACHE_DIR=$T/scr/maxgpt-inductor-cache-xpu")"
[ "$got" = "xpu|python scripts/gpu_preflight.py --min-free-gb 40|side-xpu|configs/ultra_pvc.yaml|1" ] || fail "settings of a side run on Intel cards: '$got'"
got="$(settings SLURM_JOB_PARTITION=gpu SLURM_JOB_ID=5 "MAXGPT_SIDE_CACHE=$T/scr/side")"
[ "$got" = "h100|python scripts/gpu_preflight.py --min-free-gb 60|side|configs/ultra_h100.yaml|1" ] || fail "settings of a side run on H100s: '$got'"
grep -q "^load GCCcore" "$T/modules.log" && [ "$(head -n 1 "$T/modules.log")" = purge ] || fail "settings: the modules must be loaded after a purge: $(cat "$T/modules.log")"

echo "[34] a job over several nodes: all its cards count, every node is checked, one group is launched over all of them"
cat > "$T/bin/srun" <<'SR'
#!/bin/bash
echo "$*" >> "$SRUN_LOG"
case "$*" in *gpu_preflight*) exit "${SRUN_PRE_RC:-0}";; esac
exit 0
SR
chmod +x "$T/bin/srun"
H33="$(hostname -s)"
s33() { local run="$1"; shift; mkdir -p "$T/$run"; ( cd "$T" && export PATH="$T/bin:$PATH" SQ_DIR="$T/sq" SRUN_LOG="$T/$run/SRUN" MAXGPT_ROOT="$T" $FAST MAXGPT_RUN="$run" SLURM_CPUS_PER_TASK=8 "SLURM_JOB_NODELIST=n[1-2]" "MAXGPT_PREFLIGHT=python scripts/gpu_preflight.py --min-free-gb 40" "$@" && bash "$SCRIPT" ) > "$T/$run.log" 2>&1; }
s33 r33a SLURM_JOB_ID=241 SLURM_GPUS_ON_NODE=4 SLURM_JOB_NUM_NODES=2
grep -q "with 8 GPU(s) on 2 nodes (n\[1-2\]), config" "$T/r33a.log" || fail "r33a: two nodes of four cards are eight: $(cat "$T/r33a.log")"
[ "$(sed -n 1p "$T/r33a/SRUN")" = "--nodes=2 --ntasks=2 --ntasks-per-node=1 --cpus-per-task=8 --input=none python scripts/gpu_preflight.py --min-free-gb 40" ] \
    || fail "r33a: the cards of every node are checked first: $(cat "$T/r33a/SRUN")"
sed -n 2p "$T/r33a/SRUN" | grep -q -F -- "--nodes=2 --ntasks=2 --ntasks-per-node=1 --cpus-per-task=8 --input=none --kill-on-bad-exit=1 bash slurm/node_launch.sh 4 2 $H33:21241 run-241 scripts/train.py --config " \
    || fail "r33a: one group over both nodes, four processes on each, meeting on this node: $(cat "$T/r33a/SRUN")"
[ "$(grep -c . "$T/r33a/SRUN")" = 2 ] || fail "r33a: $(cat "$T/r33a/SRUN")"
# four nodes of two cards
s33 r33b SLURM_JOB_ID=9243 SLURM_GPUS_ON_NODE=2 SLURM_JOB_NUM_NODES=4 MAXGPT_GPUS=2
grep -q "MAXGPT_GPUS is 2 but this job was given 8 GPU(s): using 8" "$T/r33b.log" && grep -q "with 8 GPU(s) on 4 nodes" "$T/r33b.log" || fail "r33b: $(cat "$T/r33b.log")"
grep -q -F -- "--nodes=4 --ntasks=4 --ntasks-per-node=1 --cpus-per-task=8 --input=none --kill-on-bad-exit=1 bash slurm/node_launch.sh 2 4 $H33:21243 run-9243 scripts/train.py " "$T/r33b/SRUN" || fail "r33b: $(cat "$T/r33b/SRUN")"
# a card that fails on one node: the job trains nowhere and leaves the run to the others
s33 r33c SLURM_JOB_ID=244 SLURM_GPUS_ON_NODE=4 SLURM_JOB_NUM_NODES=2 SRUN_PRE_RC=1; rc=$?
[ $rc -eq 8 ] && grep -q "the check of this job's cards failed (srun --nodes=2 " "$T/r33c.log" && ! grep -q node_launch "$T/r33c/SRUN" \
    || fail "r33c: rc=$rc $(cat "$T/r33c.log") $(cat "$T/r33c/SRUN")"
# one node is one node: no srun, the usual launcher, and the check where it always ran
mkdir -p "$T/r33d"
( cd "$T" && export PATH="$T/bin:$PATH" SQ_DIR="$T/sq" SRUN_LOG="$T/r33d/SRUN" PY_ARGS="$T/r33d/PYARGS" MAXGPT_ROOT="$T" $FAST MAXGPT_RUN=r33d SLURM_JOB_ID=245 SLURM_GPUS_ON_NODE=4 SLURM_JOB_NUM_NODES=1 && bash "$SCRIPT" ) > "$T/r33d.log" 2>&1
[ ! -e "$T/r33d/SRUN" ] && grep -q -F -- " --nproc_per_node=4 scripts/train.py " "$T/r33d/PYARGS" && ! grep -q " nodes (" "$T/r33d.log" || fail "r33d: $(cat "$T/r33d.log")"
# outside Slurm a node count in the environment means nothing
mkdir -p "$T/r33e"
( cd "$T" && export PATH="$T/bin:$PATH" SRUN_LOG="$T/r33e/SRUN" PY_ARGS="$T/r33e/PYARGS" MAXGPT_ROOT="$T" $FAST MAXGPT_RUN=r33e SLURM_JOB_NUM_NODES=2 MAXGPT_GPUS=2 && bash "$SCRIPT" ) > "$T/r33e.log" 2>&1
[ ! -e "$T/r33e/SRUN" ] && grep -q -F -- " --nproc_per_node=2 scripts/train.py " "$T/r33e/PYARGS" || fail "r33e: $(cat "$T/r33e.log")"
# its successors are of its own kind: <GPUs>n<nodes>
mkdir -p "$T/r33f"
( cd "$T" && export PATH="$T/bin:$PATH" SQ_DIR="$T/sq" SRUN_LOG="$T/r33f/SRUN" MAXGPT_ROOT="$T" MAXGPT_LAUNCH="$T/fake_launch.sh" $FAST MAXGPT_RUN=r33f SLURM_JOB_ID=246 SLURM_GPUS_ON_NODE=4 SLURM_JOB_NUM_NODES=2 FAKE_MODE=finish MAXGPT_LIMIT_S=36000 "$RQ" RQ_LOG="$T/r33f.rq" && bash "$SCRIPT" ) > "$T/r33f.log" 2>&1
[ "$(rq r33f | head -n 1 | sed 's/.*|args=//')" = 8n2 ] || fail "r33f: the successor of an 8-card job over two nodes is one too: '$(rq r33f)' $(cat "$T/r33f.log")"

echo "[35] queue_run.sh --pvc <GPUs>n<nodes>: one group over linked nodes, with its own name, config, notes and worth"
rm -f "$T/sb.log" "$T/sb.log.env"
printf 'n1 gpu:pvc:8\nn2 gpu:pvc:4\nn3 gpu:pvc:4(S:0)\nn4 gpu:pvc:2\nn5 gpu:pvc:2\n' > "$T/sq5/sinfo"
out="$(PATH="$T/bin:$PATH" SQ_DIR="$T/sq5" SB_LOG="$T/sb.log" MAXGPT_PAUSE_AT_STEP=19072 bash "$QR" --pvc -A acct9 8n2 8n4@0:55:00)"; rc=$?
[ $rc -eq 0 ] && [ "$(wc -l < "$T/sb.log" | tr -d ' ')" = 2 ] || fail "nodes: rc=$rc $out $(cat "$T/sb.log" 2>&1)"
sbhas "8|19072| --parsable -A acct9 -J maxgpt-ultra-p8n2 -p pvc --nodes=2 --ntasks-per-node=1 --constraint=xelink4 --gres=gpu:pvc:4 --cpus-per-task=8 --mem=128G -t 2-00:00:00 --signal=B:USR1@900 --exclude=n1,n4,n5 slurm/aces/pretrain.sbatch "
sbhas "8|19072| --parsable -A acct9 -J maxgpt-ultra-p8n4-55m -p pvc --nodes=4 --ntasks-per-node=1 --constraint=xelink2 --gres=gpu:pvc:2 --cpus-per-task=4 --mem=80G -t 0:55:00 --signal=B:USR1@330 --exclude=n1,n2,n3 slurm/aces/pretrain.sbatch "
grep -q "card=n2p/26/configs/ultra_pvc_nodes.yaml .*requeue=\[bash slurm/aces/queue_run.sh --pvc -A acct9\]$" "$T/sb.log.env" \
    && grep -q "card=n4p/23/configs/ultra_pvc_nodes.yaml " "$T/sb.log.env" || fail "nodes: each link must be told its config, its letters and its worth: $(cat "$T/sb.log.env")"
for bad in 8n3 2n2 8n8 3n1 8nx 8n 4n4; do
    rm -f "$T/sb.log"
    out="$(PATH="$T/bin:$PATH" SQ_DIR="$T/sq5" SB_LOG="$T/sb.log" MAXGPT_PAUSE_AT_STEP=19072 bash "$QR" --pvc -A acct9 "$bad" 2>&1)"; rc=$?
    [ $rc -eq 2 ] && [ ! -e "$T/sb.log" ] && [ "$(echo "$out" | grep -c .)" = 1 ] || fail "nodes: '$bad' must be refused with one line before anything is submitted: rc=$rc $out"
done
rm -f "$T/sb.log"                                  # and without --pvc: H100 nodes have no such links
out="$(PATH="$T/bin:$PATH" SQ_DIR="$T/sq5" SB_LOG="$T/sb.log" MAXGPT_PAUSE_AT_STEP=19072 bash "$QR" -A acct9 8n2 2>&1)"; rc=$?
[ $rc -eq 2 ] && [ ! -e "$T/sb.log" ] && echo "$out" | grep -q "a link over several nodes is for the Intel cards (--pvc): 8n2" || fail "nodes: an H100 link over several nodes must be refused: rc=$rc $out"
rm -f "$T/sb.log"                                  # 4n2: two nodes of two linked cards
out="$(PATH="$T/bin:$PATH" SQ_DIR="$T/sq5" SB_LOG="$T/sb.log" bash "$QR" --no-pause --pvc -A acct9 4n2)"
sbhas "4|unset| --parsable -A acct9 -J maxgpt-ultra-p4n2 -p pvc --nodes=2 --ntasks-per-node=1 --constraint=xelink2 --gres=gpu:pvc:2 --cpus-per-task=4 --mem=80G -t 2-00:00:00 --signal=B:USR1@900 --exclude=n1,n2,n3 slurm/aces/pretrain.sbatch "
grep -q "card=n2p/28/configs/ultra_pvc_nodes.yaml " "$T/sb.log.env" || fail "nodes: 2 + 2 cards are worth 28 each: $(cat "$T/sb.log.env")"
rm -f "$T/sb.log" "$T/sb.log.env"                  # the worth set by hand holds for every layout
out="$(PATH="$T/bin:$PATH" SQ_DIR="$T/sq5" SB_LOG="$T/sb.log" MAXGPT_PVC_WEIGHT=31 bash "$QR" --no-pause --pvc -A acct9 8n2 4n2 8n4)"
[ "$(grep -c "p/31/configs/ultra_pvc_nodes.yaml " "$T/sb.log.env")" = 3 ] || fail "nodes: MAXGPT_PVC_WEIGHT is the worth of a card whatever the layout: $(cat "$T/sb.log.env")"
rm -f "$T/sb.log" "$T/sb.log.env"                  # another kind of node (cards without a link): its own name, letters and feature, and the worth has to be said
out="$(PATH="$T/bin:$PATH" SQ_DIR="$T/sq5" SB_LOG="$T/sb.log" MAXGPT_PVC_FEATURE=no_xelink MAXGPT_PVC_WEIGHT=21 bash "$QR" --no-pause --pvc -A acct9 8n2 4)"; rc=$?
[ $rc -eq 0 ] && [ "$(wc -l < "$T/sb.log" | tr -d ' ')" = 2 ] || fail "nodes of another kind: rc=$rc $out $(cat "$T/sb.log" 2>&1)"
sbhas "8|unset| --parsable -A acct9 -J maxgpt-ultra-p8u2 -p pvc --nodes=2 --ntasks-per-node=1 --constraint=no_xelink --gres=gpu:pvc:4 --cpus-per-task=8 --mem=128G -t 2-00:00:00 --signal=B:USR1@900 --exclude=n1,n4,n5 slurm/aces/pretrain.sbatch "
sbhas "4|unset| --parsable -A acct9 -J maxgpt-ultra-p4 -p pvc --gres=gpu:pvc:4 "
grep -q "card=u2p/21/configs/ultra_pvc_nodes.yaml " "$T/sb.log.env" || fail "nodes of another kind: the link's letters are u2p and its worth the one given: $(cat "$T/sb.log.env")"
grep -q "card=p/21/configs/ultra_pvc.yaml " "$T/sb.log.env" || fail "nodes of another kind: a link on one node keeps its letter: $(cat "$T/sb.log.env")"
for badf in "no_xelink|gen4" "a b" "x,y"; do
    rm -f "$T/sb.log"
    out="$(PATH="$T/bin:$PATH" SQ_DIR="$T/sq5" SB_LOG="$T/sb.log" MAXGPT_PVC_FEATURE="$badf" MAXGPT_PVC_WEIGHT=21 bash "$QR" --no-pause --pvc -A acct9 8n2 2>&1)"; rc=$?
    [ $rc -eq 2 ] && [ ! -e "$T/sb.log" ] && echo "$out" | grep -c "must be one Slurm feature" | grep -x 1 > /dev/null || fail "nodes of another kind: the feature '$badf' must be refused: rc=$rc $out"
done
rm -f "$T/sb.log"
out="$(PATH="$T/bin:$PATH" SQ_DIR="$T/sq5" SB_LOG="$T/sb.log" MAXGPT_PVC_FEATURE=no_xelink bash "$QR" --no-pause --pvc -A acct9 8n2 2>&1)"; rc=$?
[ $rc -eq 2 ] && [ ! -e "$T/sb.log" ] && echo "$out" | grep -c "needs MAXGPT_PVC_WEIGHT" | grep -x 1 > /dev/null || fail "nodes of another kind: without a worth nothing is queued: rc=$rc $out"
rm -f "$T/sb.log"; printf 'n1 gpu:pvc:8\nn4 gpu:pvc:2\n' > "$T/sq5/sinfo"
out="$(PATH="$T/bin:$PATH" SQ_DIR="$T/sq5" SB_LOG="$T/sb.log" MAXGPT_PAUSE_AT_STEP=19072 bash "$QR" --pvc -A acct9 8n2)"; rc=$?
[ $rc -eq 1 ] && [ ! -e "$T/sb.log" ] && echo "$out" | grep -q "no node with exactly 4 Intel cards" || fail "nodes: without four-card nodes no 8n2 link: rc=$rc $out"
printf '#!/bin/bash\necho "4001 maxgpt-ultra-p8n2"; echo "4002 maxgpt-ultra-p8n4-55m"; echo "4003 maxgpt-ultra-p8nx"; echo "4004 maxgpt-ultra-p8u2"; echo "4005 maxgpt-ultra-p8v2"\n' > "$T/bin/squeue.wake"
rm -f "$T/sc.log"; mkdir -p "$T/bin33"; cp "$T/bin/squeue.wake" "$T/bin33/squeue"; chmod +x "$T/bin33/squeue"
PATH="$T/bin33:$T/bin:$PATH" SC_LOG="$T/sc.log" bash "$QR" --wake > /dev/null 2>&1
[ "$(grep -c . "$T/sc.log" 2>/dev/null)" = 3 ] && grep -q "JobId=4001 " "$T/sc.log" && grep -q "JobId=4002 " "$T/sc.log" && grep -q "JobId=4004 " "$T/sc.log" || fail "nodes wake: the links over several nodes are woken too, of either kind: $(cat "$T/sc.log" 2>&1)"

echo "[36] MAXGPT_NAME: a second run's links carry its name, see only their own kind waiting, and wake only their own"
rm -f "$T/sb.log" "$T/sb.log.env" "$T"/sq5/name_*
printf 'n1 gpu:pvc:8\nn2 gpu:pvc:4\nn3 gpu:pvc:4(S:0)\nn4 gpu:pvc:2\nn5 gpu:pvc:2\n' > "$T/sq5/sinfo"
mkdir -p "$T/bin36" "$T/bin36w"
printf '#!/bin/bash\necho "name=${MAXGPT_NAME:-unset} run=${MAXGPT_RUN:-unset} $* " >> "$SB_LOG"\necho "9002;aces"\n' > "$T/bin36/sbatch"; chmod +x "$T/bin36/sbatch"
qn() { PATH="$T/bin36:$T/bin:$PATH" SQ_DIR="$T/sq5" SB_LOG="$T/sb.log" MAXGPT_PAUSE_AT_STEP=19072 "$@"; }
out="$(qn env MAXGPT_NAME=side20 MAXGPT_RUN=runs/demo20 bash "$QR" --pvc -A acct9 4 1@0:55:00 4n2)"; rc=$?
[ $rc -eq 0 ] && [ "$(wc -l < "$T/sb.log" | tr -d ' ')" = 3 ] || fail "name: rc=$rc $out $(cat "$T/sb.log" 2>&1)"
grep -q "^name=side20 run=runs/demo20 .* -J side20-p4 " "$T/sb.log" && grep -q -- " -J side20-p1-55m " "$T/sb.log" && grep -q -- " -J side20-p4n2 " "$T/sb.log" \
    || fail "name: every link is called after its run and is handed the name and the run folder: $(cat "$T/sb.log")"
grep -q "maxgpt-ultra" "$T/sb.log" && fail "name: no link of a named run may carry the first run's name: $(cat "$T/sb.log")"
echo "$out" | grep -q "(side20-p4, limit 2-00:00:00" || fail "name: the line that reports the job must give its name: $out"
rm -f "$T/sb.log"; echo 801 > "$T/sq5/name_maxgpt-ultra-p4"      # the first run's waiting link is not this run's
out="$(qn env MAXGPT_NAME=side20 MAXGPT_IF_NONE=1 bash "$QR" --pvc -A acct9 4)"
[ "$(wc -l < "$T/sb.log" 2>/dev/null | tr -d ' ')" = 1 ] && grep -q -- " -J side20-p4 " "$T/sb.log" || fail "name: another run's waiting link must not stop this run's: $out $(cat "$T/sb.log" 2>&1)"
rm -f "$T/sb.log"; echo 802 > "$T/sq5/name_side20-p4"            # its own waiting link is
out="$(qn env MAXGPT_NAME=side20 MAXGPT_IF_NONE=1 bash "$QR" --pvc -A acct9 4)"
[ ! -e "$T/sb.log" ] && echo "$out" | grep -q "already waiting (job 802)" || fail "name: the run's own waiting link must be found: $out $(cat "$T/sb.log" 2>&1)"
rm -f "$T/sb.log" "$T/sq5/name_maxgpt-ultra-p4"                  # and the first run is not held up by the named run's link
out="$(qn env MAXGPT_IF_NONE=1 bash "$QR" --pvc -A acct9 4)"
[ "$(wc -l < "$T/sb.log" 2>/dev/null | tr -d ' ')" = 1 ] && grep -q "^name=unset .* -J maxgpt-ultra-p4 " "$T/sb.log" || fail "name: the first run must not see the named run's link as its own: $out $(cat "$T/sb.log" 2>&1)"
rm -f "$T/sb.log" "$T/sq5/name_side20-p4"
printf '#!/bin/bash\necho "5001 maxgpt-ultra-p8"; echo "5002 side20-p4"; echo "5003 side20-p4n2-55m"; echo "5004 side20x-p4"; echo "5005 xside20-p4"; echo "5006 side20-q4"\n' > "$T/bin36w/squeue"; chmod +x "$T/bin36w/squeue"
rm -f "$T/sc.log"
PATH="$T/bin36w:$T/bin:$PATH" SC_LOG="$T/sc.log" MAXGPT_NAME=side20 bash "$QR" --wake > /dev/null 2>&1
[ "$(grep -c . "$T/sc.log" 2>/dev/null)" = 2 ] && grep -q "JobId=5002 " "$T/sc.log" && grep -q "JobId=5003 " "$T/sc.log" || fail "name wake: a named run wakes its own links and no others: $(cat "$T/sc.log" 2>&1)"
rm -f "$T/sc.log"
PATH="$T/bin36w:$T/bin:$PATH" SC_LOG="$T/sc.log" bash "$QR" --wake > /dev/null 2>&1
[ "$(grep -c . "$T/sc.log" 2>/dev/null)" = 1 ] && grep -q "JobId=5001 " "$T/sc.log" || fail "name wake: the first run wakes its own links and no others: $(cat "$T/sc.log" 2>&1)"
for bad in "a b" "a.b" "x*" "a/b"; do
    rm -f "$T/sb.log" "$T/sc.log"
    out="$(qn env MAXGPT_NAME="$bad" bash "$QR" --pvc -A acct9 4 2>&1)"; rc=$?
    [ $rc -eq 2 ] && [ ! -e "$T/sb.log" ] && echo "$out" | grep -q "MAXGPT_NAME must be" || fail "name: '$bad' must be refused before anything is submitted: rc=$rc $out"
    PATH="$T/bin36w:$T/bin:$PATH" SC_LOG="$T/sc.log" MAXGPT_NAME="$bad" bash "$QR" --wake > /dev/null 2>&1; rc=$?
    [ $rc -eq 2 ] && [ ! -e "$T/sc.log" ] || fail "name: '$bad' must wake nothing: rc=$rc $(cat "$T/sc.log" 2>&1)"
done

rm -rf "$T"
echo "ALL CHECKS PASSED"
