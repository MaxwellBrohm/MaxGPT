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
[ -e "$stop" ] && echo "stale" >> "$out/STALE_STOP_SEEN"
case "${FAKE_MODE:-finish}" in
    finish) echo '{"step": 5, "total_steps": 5}' > "$out/DONE"; exit 0;;
    paused) echo '{"step": 7, "pause_at_step": 7}' > "$out/PAUSED"; exit 0;;
    halt)   echo '{"event": "grad_halt"}' > "$out/GRAD_HALT"; exit 0;;
    crash)  exit 7;;
    pause)  for _ in $(seq 1 200); do [ -e "$stop" ] && exit 0; sleep 0.1; done; exit 9;;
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

rm -rf "$T"
echo "ALL CHECKS PASSED"
