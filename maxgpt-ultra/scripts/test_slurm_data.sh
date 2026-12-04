#!/bin/bash
# Tests slurm/data_build.sbatch under plain bash with a stand-in for python that records its calls.
# Run from maxgpt-ultra/:  bash scripts/test_slurm_data.sh
set -u
for v in $(env | sed -n 's/^\(MAXGPT_[A-Za-z0-9_]*\)=.*/\1/p'); do unset "$v"; done
unset SLURM_SUBMIT_DIR SLURM_CPUS_PER_TASK STAGE 2>/dev/null
cd "$(dirname "$0")/.." || exit 1
SCRIPT="$PWD/slurm/data_build.sbatch"
T="$(mktemp -d /tmp/mgu_data_XXXXXX)"
fail() { echo "FAIL: $*"; exit 1; }
mkdir -p "$T/bin"
cat > "$T/bin/python" <<'FAKE'
#!/bin/bash
echo "$*" >> "$CALLS"
case " $* " in *" ${FAIL_ON:-nothing-fails} "*) exit 3;; esac
exit 0
FAKE
printf '#!/bin/bash\nshift; exec "$@"\n' > "$T/bin/timeout"      # macOS has no timeout(1); the script's own use of it is not what is tested
chmod +x "$T/bin/python" "$T/bin/timeout"
# build NAME VAR=value...: run the job script in a root of its own; its python calls land in NAME.calls
build() { local n="$1"; shift; mkdir -p "$T/$n"; ( cd "$T/$n" && export PATH="$T/bin:$PATH" MAXGPT_ROOT="$T/$n" CALLS="$T/$n.calls" HF_TOKEN=x "$@" && bash "$SCRIPT" ) > "$T/$n.log" 2>&1; }
calls() { cat "$T/$1.calls" 2>/dev/null; }
nth() { sed -n "${2}p" "$T/$1.calls"; }

echo "[1] a first build: sources, their check, the proxy shards, the long shards with the chat data, the training list, then the decay-phase mix"
build a; rc=$?
[ $rc -eq 0 ] && [ "$(calls a | wc -l | tr -d ' ')" = 8 ] || fail "first build: rc=$rc $(calls a) $(cat "$T/a.log")"
[ "$(nth a 1)" = "scripts/fetch_sources.py --mix pretrain --root data/sources --tokens 1.0e11" ] || fail "step 1: '$(nth a 1)'"
[ "$(nth a 2)" = "scripts/probe_sources.py --mix pretrain --sources-root data/sources" ] || fail "step 1 check: '$(nth a 2)'"
[ "$(nth a 3)" = "scripts/prepare_data.py --config configs/ultra_h100.yaml --mix pretrain --shards-out data/shards_proxy --max-tokens 3.3e9 --skip-posttrain" ] || fail "proxy shards: '$(nth a 3)'"
[ "$(nth a 4)" = "scripts/holdout_shard.py --shards data/shards_proxy --train data/shards_proxy_train --val data/shards_proxy_val" ] || fail "proxy split: '$(nth a 4)'"
[ "$(nth a 5)" = "scripts/prepare_data.py --config configs/ultra_h100.yaml --mix pretrain --shards-out data/shards --metrics-out runs/data/metrics.jsonl" ] || fail "the long build must also build the chat data when there is none: '$(nth a 5)'"
[ "$(nth a 6)" = "scripts/holdout_shard.py --shards data/shards --train data/shards_train --val data/shards_val_ultra --val-first" ] || fail "training list: '$(nth a 6)'"
[ "$(nth a 7)" = "scripts/fetch_sources.py --mix anneal --root data/sources --tokens 8.0e9" ] || fail "decay-phase sources: '$(nth a 7)'"
[ "$(nth a 8)" = "scripts/prepare_data.py --config configs/ultra_h100.yaml --mix anneal --shards-out data/shards_anneal --max-tokens 8.0e9 --skip-posttrain --continue-from data/shards/meta.json" ] || fail "decay-phase shards: '$(nth a 8)'"

echo "[2] chat and preference data that are already there are left alone, and only then"
mkdir -p "$T/b/data"; echo '{"x": 1}' > "$T/b/data/sft.jsonl"; echo '{"y": 1}' > "$T/b/data/prefs.jsonl"
build b; rc=$?
[ $rc -eq 0 ] && [ "$(nth b 5)" = "scripts/prepare_data.py --config configs/ultra_h100.yaml --mix pretrain --shards-out data/shards --metrics-out runs/data/metrics.jsonl --skip-posttrain" ] || fail "with both files present the long build must not rebuild them: rc=$rc '$(nth b 5)'"
for missing in sft prefs; do
    n="c_$missing"; mkdir -p "$T/$n/data"; echo '{"x": 1}' > "$T/$n/data/sft.jsonl"; echo '{"y": 1}' > "$T/$n/data/prefs.jsonl"; rm "$T/$n/data/$missing.jsonl"
    build "$n"
    case "$(nth "$n" 5)" in *--skip-posttrain*) fail "without $missing.jsonl the chat data must be built: '$(nth "$n" 5)'";; esac
    n="d_$missing"; mkdir -p "$T/$n/data"; echo '{"x": 1}' > "$T/$n/data/sft.jsonl"; echo '{"y": 1}' > "$T/$n/data/prefs.jsonl"; : > "$T/$n/data/$missing.jsonl"
    build "$n"
    case "$(nth "$n" 5)" in *--skip-posttrain*) fail "an empty $missing.jsonl is no chat data: '$(nth "$n" 5)'";; esac
done
mkdir -p "$T/e/big"; echo '{"x": 1}' > "$T/e/big/sft.jsonl"; echo '{"y": 1}' > "$T/e/big/prefs.jsonl"      # the files are looked for where the data lives
build e MAXGPT_DATA=big
case "$(nth e 5)" in "scripts/prepare_data.py --config configs/ultra_h100.yaml --mix pretrain --shards-out big/shards --metrics-out runs/data/metrics.jsonl --skip-posttrain") ;; *) fail "with MAXGPT_DATA=big: '$(nth e 5)'";; esac

echo "[3] proxy shards that exist are not rebuilt, the mix and the data arms are settings, and the proxy stage stops after them"
mkdir -p "$T/f/data/shards_proxy_val"; echo '{}' > "$T/f/data/shards_proxy_val/meta.json"
build f MAXGPT_MIX=pretrain-nemotron MAXGPT_ARM_MIXES="plainmix=pretrain" STAGE=proxy; rc=$?
[ $rc -eq 0 ] && [ "$(calls f | wc -l | tr -d ' ')" = 6 ] && grep -q "proxy stage done" "$T/f.log" || fail "proxy stage: rc=$rc $(calls f) $(cat "$T/f.log")"
[ "$(nth f 1)" = "scripts/fetch_sources.py --mix pretrain-nemotron --root data/sources --tokens 1.0e11" ] || fail "the mix is a setting: '$(nth f 1)'"
[ "$(nth f 3)" = "scripts/fetch_sources.py --mix pretrain --root data/sources --tokens 3.3e9" ] || fail "data arm sources: '$(nth f 3)'"
[ "$(nth f 5)" = "scripts/prepare_data.py --config configs/ultra_h100.yaml --mix pretrain --shards-out data/shards_proxy_plainmix --max-tokens 3.3e9 --skip-posttrain" ] || fail "data arm shards: '$(nth f 5)'"
[ "$(nth f 6)" = "scripts/holdout_shard.py --shards data/shards_proxy_plainmix --train data/shards_proxy_plainmix_train --val data/shards_proxy_plainmix_val" ] || fail "data arm split: '$(nth f 6)'"

echo "[4] a step that fails stops the build there, with exit code 1"
build g FAIL_ON=scripts/holdout_shard.py; rc=$?
[ $rc -eq 1 ] && [ "$(calls g | wc -l | tr -d ' ')" = 4 ] && grep -q "FAILED: python scripts/holdout_shard.py" "$T/g.log" || fail "a failing step: rc=$rc $(calls g) $(cat "$T/g.log")"

echo "[5] the ACES header hands over to this script"
tail -n 1 slurm/aces/data.sbatch | grep -q '^exec bash "\${SLURM_SUBMIT_DIR:-\$PWD}/slurm/data_build.sbatch"$' || fail "slurm/aces/data.sbatch must end by exec-ing slurm/data_build.sbatch"
grep -q '^#SBATCH --cpus-per-task=8$' slurm/aces/data.sbatch || fail "the ACES data job asks for 8 cores (docs/aces_field_notes.md, section 5)"
grep -q '^#SBATCH --dependency=singleton$' slurm/aces/data.sbatch || fail "two data builds must never run at once"

rm -rf "$T"
echo "ALL CHECKS PASSED"
