#!/bin/bash
# Tests slurm/node_launch.sh with a stand-in python: the head node passes its launcher's exit code on, any
# other node exits 0 and says what its launcher returned, psm3 is the transport unless one is named, and a
# TERM reaches the launcher. Run from maxgpt-ultra/:  bash scripts/test_node_launch.sh
set -u
cd "$(dirname "$0")/.." || exit 1
T=$(mktemp -d); mkdir -p $T/bin; cat > $T/bin/python <<'P'
#!/bin/bash
echo "$*" >> "$ARGS"
echo "fi=$FI_PROVIDER" >> "$ARGS"
trap 'echo TERM >> "$ARGS"; exit 143' TERM
if [ "${FAKE_SLEEP:-0}" -gt 0 ]; then sleep "$FAKE_SLEEP" & wait $!; fi
exit "${FAKE_RC:-0}"
P
chmod +x $T/bin/python
bad=0
for c in "0 0 0" "0 1 1" "1 1 0" "1 0 0" "0 3 3" "2 7 0"; do set -- $c; rm -f $T/args
  PATH=$T/bin:$PATH ARGS=$T/args SLURM_NODEID=$1 FAKE_RC=$2 bash slurm/node_launch.sh 4 2 head:21001 r7 scripts/train.py --x 1 > $T/out 2>&1; rc=$?
  [ $rc = $3 ] || { bad=1; echo "WRONG: node $1, launcher exit $2 -> $rc, want $3"; }
  if [ "$1" != 0 ] && [ "$2" != 0 ]; then grep -q "the launcher on this node (node $1 of 2) ended with exit code $2" $T/out || { bad=1; echo "WRONG: no note: $(cat $T/out)"; }; fi
  if [ "$1" = 0 ] || [ "$2" = 0 ]; then [ -s $T/out ] && { bad=1; echo "WRONG: unexpected output: $(cat $T/out)"; }; fi
  grep -q -x -- "-m torch.distributed.run --nnodes=2 --nproc_per_node=4 --rdzv-backend=c10d --rdzv-endpoint=head:21001 --rdzv-id=r7 scripts/train.py --x 1" $T/args || { bad=1; echo "WRONG args: $(cat $T/args)"; }
done
rm -f $T/args; PATH=$T/bin:$PATH ARGS=$T/args FI_PROVIDER=tcp bash slurm/node_launch.sh 1 2 h:1 r x > /dev/null 2>&1; grep -q "^fi=tcp$" $T/args || { bad=1; echo "WRONG: FI_PROVIDER set by hand must win"; }
rm -f $T/args; (unset FI_PROVIDER; PATH=$T/bin:$PATH ARGS=$T/args bash slurm/node_launch.sh 1 2 h:1 r x > /dev/null 2>&1); grep -q "^fi=psm3$" $T/args || { bad=1; echo "WRONG: psm3 by default"; }
rm -f $T/args; (PATH=$T/bin:$PATH ARGS=$T/args SLURM_NODEID=0 FAKE_SLEEP=30 exec bash slurm/node_launch.sh 4 2 h:1 r x) > $T/out 2>&1 & L=$!
sleep 2; kill -TERM $L; wait $L; rc=$?; sleep 1
grep -q "^TERM$" $T/args && [ $rc = 143 ] || { bad=1; echo "WRONG: TERM must reach the launcher and its code come back: rc=$rc $(cat $T/args)"; }
rm -rf $T
[ $bad = 0 ] && echo "node_launch: ALL CHECKS PASSED" || { echo "node_launch: FAILED"; exit 1; }
