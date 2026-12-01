#!/bin/bash
# Tests slurm/proxy_ab.sbatch under plain bash with a stand-in for python.
# Run from maxgpt-ultra/:  bash scripts/test_slurm_proxy.sh
set -u
for v in $(env | sed -n 's/^\(MAXGPT_[A-Za-z0-9_]*\)=.*/\1/p'); do unset "$v"; done
unset SLURM_SUBMIT_DIR SLURM_ARRAY_TASK_ID FAKE_MODE 2>/dev/null
cd "$(dirname "$0")/.." || exit 1
SCRIPT="$PWD/slurm/proxy_ab.sbatch"
T="$(mktemp -d /tmp/mgu_proxy_XXXXXX)"
fail() { echo "FAIL: $*"; exit 1; }
mkdir -p "$T/bin" "$T/data/shards_proxy_train" "$T/data/shards_proxy_val" "$T/data/shards_proxy_plainmix_train"
echo '{}' > "$T/data/shards_proxy_train/meta.json"; echo '{}' > "$T/data/shards_proxy_plainmix_train/meta.json"

# The stand-in: `python scripts/train.py ...` acts out FAKE_MODE, `python scripts/eval_suite.py ...` writes a score.
cat > "$T/bin/python" <<'FAKE'
#!/bin/bash
what="$1"; out=""; stop=""; all=" $* "
while [ $# -gt 0 ]; do
    case "$1" in --out) out="$2"; shift;; --stop-file) stop="$2"; shift;; esac
    shift
done
case "$what" in
  scripts/train.py)
    echo "$all" > "$out/ARGS"; echo invoked >> "$out/LAUNCHED"
    finish() { mkdir -p "$out/checkpoints"; echo '{"path": "ckpt_5.pt", "step": 5}' > "$out/checkpoints/latest.json"; echo '{"step": 5}' > "$out/DONE"; }
    case "${FAKE_MODE:-finish}" in
        finish) finish; exit 0;;
        crash)  exit 7;;
        train)  for _ in $(seq 1 300); do [ -e "$stop" ] && exit 0; echo '{"step": 1}' >> "$out/metrics.jsonl"; sleep 0.1; done; exit 9;;
        slow)   for _ in $(seq 1 40); do echo '{"step": 1}' >> "$out/metrics.jsonl"; sleep 0.1; done; finish; exit 0;;
        warmup) sleep 1.5; finish; exit 0;;        # silent at first, as while compiling, then done
        hang)   trap '' TERM; for _ in $(seq 1 150); do sleep 0.1; done; exit 9;;
        done_hang) finish; trap '' TERM; for _ in $(seq 1 150); do sleep 0.1; done; exit 9;;
    esac;;
  scripts/eval_suite.py)
    echo "$all" > "$(dirname "$out")/SUITE_ARGS"
    [ "${FAKE_SUITE:-ok}" = hang ] && { for _ in $(seq 1 150); do sleep 0.1; done; exit 9; }
    [ "${FAKE_SUITE:-ok}" = fail ] && exit 3
    echo '{"avg": 0.4321}' > "$out"; exit 0;;
esac
exit 99
FAKE
chmod +x "$T/bin/python"
FAST="MAXGPT_WATCH_EVERY=0.3 MAXGPT_STALL_S=60 MAXGPT_EXIT_GRACE_S=60 MAXGPT_KILL_WAIT=0.5"
# arm INDEX LOG VAR=value...: run one array task to its end; its exit code is the return value
arm() { local i="$1" log="$2"; shift 2; ( cd "$T" && export PATH="$T/bin:$PATH" MAXGPT_ROOT="$T" SLURM_ARRAY_TASK_ID="$i" $FAST "$@" && bash "$SCRIPT" ) > "$T/$log.log" 2>&1; }
until_true() { local i; for i in $(seq 1 "${2:-150}"); do eval "$1" && return 0; sleep 0.1; done; return 1; }

echo "[1] a healthy arm trains, is scored, and reports its benchmark average; the arm, seed and shards are the index's"
arm 0 a1; rc=$?
O="$T/runs/proxy/base_s0"
[ $rc -eq 0 ] && [ -f "$O/DONE" ] && [ -f "$O/suite.json" ] && grep -q "done: benchmark average 0.4321" "$T/a1.log" || fail "a1: rc=$rc $(cat "$T/a1.log")"
grep -q -F -- " --config configs/proxy/base.yaml --data data/shards_proxy_train --eval-data data/shards_proxy_val --eval-every 250 " "$O/ARGS" && grep -q -F -- " --seed 0 --out runs/proxy/base_s0 " "$O/ARGS" || fail "a1 args: $(cat "$O/ARGS")"
grep -q -F -- " --checkpoint runs/proxy/base_s0/checkpoints/ckpt_5.pt " "$O/SUITE_ARGS" || fail "a1 suite args: $(cat "$O/SUITE_ARGS")"
! grep -q WATCHDOG "$T/a1.log" || fail "a1: the watchdog spoke on a healthy run: $(cat "$T/a1.log")"
arm 2 a1b; O2="$T/runs/proxy/base_s2"
grep -q -F -- " --seed 2 --out runs/proxy/base_s2 " "$O2/ARGS" || fail "a1b: the third baseline is seed 2: $(cat "$O2/ARGS")"
arm 8 a1c; grep -q -F -- " --config configs/proxy/lr_1e-3.yaml " "$T/runs/proxy/lr_1e-3_s0/ARGS" || fail "a1c: index 8 is the 1e-3 arm"
arm 10 a1d; grep -q -F -- " --config configs/proxy/base.yaml --data data/shards_proxy_plainmix_train --eval-data data/shards_proxy_plainmix_val " "$T/runs/proxy/plainmix_s0/ARGS" || fail "a1d: the data arm uses the base config on its own shards: $(cat "$T/runs/proxy/plainmix_s0/ARGS")"

echo "[2] a finished arm is not trained again"
arm 0 a2; rc=$?
[ $rc -eq 0 ] && [ "$(grep -c invoked "$O/LAUNCHED")" = 1 ] || fail "a2: rc=$rc launches=$(grep -c invoked "$O/LAUNCHED")"

echo "[3] a trainer that goes silent is stopped and the job ends with 6"
t0=$(date +%s); arm 1 a3 FAKE_MODE=hang MAXGPT_STALL_S=2; rc=$?
O1="$T/runs/proxy/base_s1"
[ $rc -eq 6 ] && grep -q "WATCHDOG: no training progress" "$T/a3.log" && grep -q "without progress" "$T/a3.log" && [ ! -f "$O1/DONE" ] && [ ! -f "$O1/suite.json" ] || fail "a3: rc=$rc $(cat "$T/a3.log")"
[ $(( $(date +%s) - t0 )) -lt 12 ] && [ ! -e "$O1/.stalled" ] || fail "a3: the hung trainer should be gone within seconds: $(ls -a "$O1")"
[ -f "$O1/STOP" ] || fail "a3: the watchdog must ask the trainer to stop (so it can checkpoint) before it kills it"

echo "[4] a trainer that keeps logging is left alone, however long it takes"
arm 3 a4 FAKE_MODE=slow MAXGPT_STALL_S=2; rc=$?
[ $rc -eq 0 ] && ! grep -q WATCHDOG "$T/a4.log" && [ -f "$T/runs/proxy/lr_2e-4_s0/suite.json" ] || fail "a4: rc=$rc $(cat "$T/a4.log")"

rm -rf "$T/runs/proxy/base_s2"                       # silence is counted from the job's start, not from the beginning of time
arm 2 a4b FAKE_MODE=warmup; rc=$?
[ $rc -eq 0 ] && ! grep -q WATCHDOG "$T/a4b.log" && [ -f "$T/runs/proxy/base_s2/suite.json" ] || fail "a4b: a trainer that is quiet while it starts up must be left alone: rc=$rc $(cat "$T/a4b.log")"

echo "[5] a trainer that finished but will not exit is killed, and the arm is still scored"
arm 4 a5 FAKE_MODE=done_hang MAXGPT_EXIT_GRACE_S=1; rc=$?
[ $rc -eq 0 ] && grep -q "has not exited: killing it" "$T/a5.log" && [ -f "$T/runs/proxy/lr_4.5e-4_s0/suite.json" ] || fail "a5: rc=$rc $(cat "$T/a5.log")"

echo "[6] a crash is passed on; the time-limit signal stops the trainer and the unfinished arm says so"
arm 5 a6 FAKE_MODE=crash; rc=$?
[ $rc -eq 7 ] && grep -q "not finished (exit 7)" "$T/a6.log" || fail "a6: rc=$rc $(cat "$T/a6.log")"
( cd "$T" && export PATH="$T/bin:$PATH" MAXGPT_ROOT="$T" SLURM_ARRAY_TASK_ID=6 $FAST FAKE_MODE=train && exec bash "$SCRIPT" ) > "$T/a6b.log" 2>&1 &
pid=$!; O6="$T/runs/proxy/peri_ln_noscale_s0"
until_true '[ -f "$O6/LAUNCHED" ]' || fail "a6b: never started: $(cat "$T/a6b.log")"
sleep 0.5; kill -USR1 "$pid"; wait "$pid"; rc=$?
[ $rc -eq 0 ] && [ -f "$O6/STOP" ] && [ ! -f "$O6/DONE" ] && grep -q "not finished (exit 0)" "$T/a6b.log" || fail "a6b: rc=$rc $(cat "$T/a6b.log")"

echo "[7] a benchmark pass that fails, or never ends, fails the job and leaves no score"
arm 7 a7 FAKE_SUITE=fail; rc=$?
[ $rc -eq 1 ] && [ ! -f "$T/runs/proxy/relu2_s0/suite.json" ] && grep -q "the benchmark pass failed" "$T/a7.log" || fail "a7: rc=$rc $(cat "$T/a7.log")"
if command -v timeout >/dev/null 2>&1; then
    t0=$(date +%s); arm 9 a7b FAKE_SUITE=hang MAXGPT_SUITE_TIMEOUT=2; rc=$?
    [ $rc -eq 1 ] && [ $(( $(date +%s) - t0 )) -lt 10 ] && [ ! -f "$T/runs/proxy/lr_2e-3_s0/suite.json" ] || fail "a7b: rc=$rc $(cat "$T/a7b.log")"
else
    echo "    (no timeout command here: the never-ending case is skipped)"
fi
arm 7 a7c; rc=$?                                     # resubmitted: the training is done, only the score is made
[ $rc -eq 0 ] && [ -f "$T/runs/proxy/relu2_s0/suite.json" ] && [ "$(grep -c invoked "$T/runs/proxy/relu2_s0/LAUNCHED")" = 1 ] || fail "a7c: rc=$rc"

echo "[8] an index without an arm, or an arm without its shards, stops before anything runs"
arm 12 a8; rc=$?
[ $rc -eq 1 ] && grep -q "no arm with index 12" "$T/a8.log" || fail "a8: rc=$rc $(cat "$T/a8.log")"
arm 11 a8b; rc=$?
[ $rc -eq 1 ] && grep -q "no shards at" "$T/a8b.log" && [ ! -f "$T/runs/proxy/oldmix_s0/LAUNCHED" ] || fail "a8b: rc=$rc $(cat "$T/a8b.log")"

rm -rf "$T"
echo "ALL CHECKS PASSED"
