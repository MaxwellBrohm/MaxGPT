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
echo "invoked" >> "$out/LAUNCHED"
echo "$all" > "$out/ARGS"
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

echo "[21] queue_run.sh asks for one link per size, each with its own name, cores, memory and limit"
QR="$PWD/slurm/aces/queue_run.sh"
cat > "$T/bin/sbatch" <<'SB'
#!/bin/bash
echo "${MAXGPT_GPUS:-unset}|${MAXGPT_PAUSE_AT_STEP:-unset}| $* " >> "$SB_LOG"
echo "job=${SLURM_JOB_ID:-unset} mem=${SLURM_MEM_PER_NODE:-unset} sb=${SBATCH_TIMELIMIT:-unset} tmp=${TMPDIR:-unset} cuda=${CUDA_VISIBLE_DEVICES:-unset} begin=${MAXGPT_BEGIN:-unset} ifnone=${MAXGPT_IF_NONE:-unset} run=${MAXGPT_RUN:-unset} pause=${MAXGPT_PAUSE_AT_STEP:-unset} requeue=[${MAXGPT_REQUEUE-unset}]" >> "$SB_LOG.env"
echo "9001;aces"
SB
chmod +x "$T/bin/sbatch"
out="$(PATH="$T/bin:$PATH" SB_LOG="$T/sb.log" MAXGPT_PAUSE_AT_STEP=19072 bash "$QR" -A acct9 1 2 4)"; rc=$?
[ $rc -eq 0 ] && [ "$(wc -l < "$T/sb.log" | tr -d ' ')" = 3 ] || fail "queue_run: rc=$rc $out $(cat "$T/sb.log" 2>&1)"
sbhas() { grep -q -F -- "$1" "$T/sb.log" || fail "queue_run: expected '$1' in: $(cat "$T/sb.log")"; }
sbhas "1|19072| --parsable -A acct9 -J maxgpt-ultra-g1 --gres=gpu:h100:1 --cpus-per-task=2 --mem=64G -t 2-00:00:00 slurm/aces/pretrain.sbatch "
sbhas "2|19072| --parsable -A acct9 -J maxgpt-ultra-g2 --gres=gpu:h100:2 --cpus-per-task=4 --mem=96G -t 2-00:00:00 slurm/aces/pretrain.sbatch "
sbhas "4|19072| --parsable -A acct9 -J maxgpt-ultra-g4 --gres=gpu:h100:4 --cpus-per-task=8 --mem=160G -t 1-00:00:00 slurm/aces/pretrain.sbatch "
echo "$out" | grep -q "queued a 4-GPU link: job 9001 (maxgpt-ultra-g4, limit 1-00:00:00, 8 cores)" || fail "queue_run: $out"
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
sbhas "--gres=gpu:h100:2 --cpus-per-task=6 --mem=96G -t 06:00:00 "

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
echo "$*" >> "$SC_LOG"
SC
chmod +x "$T/bin/scontrol"
echo 777 > "$T/sq2/name_maxgpt-ultra-g1"
out="$(PATH="$T/bin:$PATH" SQ_DIR="$T/sq2" SB_LOG="$T/sb.log" MAXGPT_BEGIN=now+6hours MAXGPT_IF_NONE=1 MAXGPT_RUN=runs/x \
       SLURM_JOB_ID=999 SLURM_MEM_PER_NODE=2048 SBATCH_TIMELIMIT=5 TMPDIR=/tmp/job.999 CUDA_VISIBLE_DEVICES=0 bash "$QR" --no-pause -A acct9 1 2)"; rc=$?
[ $rc -eq 0 ] && [ "$(wc -l < "$T/sb.log" | tr -d ' ')" = 1 ] || fail "queue_run if-none: rc=$rc $out $(cat "$T/sb.log" 2>&1)"
echo "$out" | grep -q "a 1-GPU link is already waiting (job 777): not queueing another" || fail "queue_run if-none: $out"
sbhas "2|unset| --parsable -A acct9 -J maxgpt-ultra-g2 --gres=gpu:h100:2 --cpus-per-task=4 --mem=96G -t 2-00:00:00 --begin=now+6hours slurm/aces/pretrain.sbatch "
echo "$out" | grep -q "queued a 2-GPU link: job 9001 (maxgpt-ultra-g2, limit 2-00:00:00, 4 cores, not before now+6hours)" || fail "queue_run begin: $out"
[ "$(cat "$T/sb.log.env")" = "job=unset mem=unset sb=unset tmp=unset cuda=unset begin=unset ifnone=unset run=runs/x pause=unset requeue=[bash slurm/aces/queue_run.sh --no-pause -A acct9]" ] || fail "queue_run: the new job must not inherit the calling job's own facts, and must keep the run's settings: $(cat "$T/sb.log.env")"
rm -f "$T/sb.log" "$T/sb.log.env"
out="$(PATH="$T/bin:$PATH" SQ_DIR="$T/sq2" SB_LOG="$T/sb.log" bash "$QR" --no-pause -A acct9 1)"          # without MAXGPT_IF_NONE the waiting link is no obstacle
[ "$(wc -l < "$T/sb.log" | tr -d ' ')" = 1 ] && ! grep -q -- "--begin" "$T/sb.log" || fail "queue_run plain: $out $(cat "$T/sb.log" 2>&1)"
printf '501 maxgpt-ultra-g1\n502 maxgpt-proxy\n503 maxgpt-ultra-g4\n504 maxgpt-ultra-g4x\n' > "$T/sq2/pending"
rm -f "$T/sb.log" "$T/sc.log"
out="$(PATH="$T/bin:$PATH" SQ_DIR="$T/sq2" SB_LOG="$T/sb.log" SC_LOG="$T/sc.log" bash "$QR" -A acct9 --wake)"; rc=$?
[ $rc -eq 0 ] && [ ! -e "$T/sb.log" ] && [ "$(cat "$T/sc.log")" = "update JobId=501 StartTime=now
update JobId=503 StartTime=now" ] || fail "queue_run --wake must touch only this run's waiting links and submit nothing: rc=$rc '$(cat "$T/sc.log" 2>&1)' $out"
rm -f "$T/sc.log"
out="$(PATH="$T/bin:$PATH" SQ_DIR="$T/sq2" SB_LOG="$T/sb.log" SC_LOG="$T/sc.log" bash "$QR" -n -A acct9 --wake)"
[ ! -e "$T/sc.log" ] && [ "$(echo "$out" | grep -c "^would run: scontrol update JobId=")" = 2 ] || fail "queue_run -n --wake must change nothing: $out"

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
sbhas "2|19072| --parsable -A acct9 -J maxgpt-ultra-g2 --gres=gpu:h100:2 --cpus-per-task=4 --mem=96G -t 2-00:00:00 slurm/aces/pretrain.sbatch "
grep -q "begin=unset ifnone=unset run=r24 pause=19072 requeue=\[bash slurm/aces/queue_run.sh -A acct9\]$" "$T/sb.log.env" || fail "r24: the successor's settings: $(cat "$T/sb.log.env")"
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

rm -rf "$T"
echo "ALL CHECKS PASSED"
