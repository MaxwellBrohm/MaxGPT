#!/bin/bash
# One per node of a training job that spans several nodes, started on every node by srun
# (slurm/pretrain_chain.sbatch does that when Slurm gave the job more than one node):
#
#     node_launch.sh PROCS_PER_NODE NODES HEAD:PORT RUN_ID program [args...]
#
# It starts this node's processes of the one group with torch.distributed.run, which meets the
# other nodes at HEAD:PORT. Two things differ from one node:
# - The transport between nodes is psm3 unless FI_PROVIDER says otherwise: oneCCL's own choice
#   (tcp) took 38 seconds for an exchange that psm3 does in under two (docs/aces_field_notes.md, 11).
# - The exit code is the head node's. When the head's launcher finishes it closes the meeting
#   point, and the launcher on every other node then ends with exit code 1 although its processes
#   finished their work (5 Dec 2026). A node other than the head says what its launcher returned
#   and exits 0; a real failure there shows on the head too, whose processes then lose a partner.
# A TERM, INT or USR1 is passed on to the launcher here, which passes it to its processes.
N="$1"; NODES="$2"; ENDPOINT="$3"; ID="$4"
shift 4 || { echo "usage: node_launch.sh PROCS_PER_NODE NODES HEAD:PORT RUN_ID program [args...]"; exit 2; }
export FI_PROVIDER="${FI_PROVIDER:-psm3}"
NODE="${SLURM_NODEID:-0}"
python -m torch.distributed.run --nnodes="$NODES" --nproc_per_node="$N" --rdzv-backend=c10d \
    --rdzv-endpoint="$ENDPOINT" --rdzv-id="$ID" "$@" &
PID=$!
trap 'kill -TERM "$PID" 2>/dev/null' TERM INT USR1
RC=0
while :; do                                     # `wait` returns early when a trapped signal arrives
    wait "$PID"; RC=$?
    kill -0 "$PID" 2>/dev/null || break
done
if [ "$NODE" != 0 ]; then
    [ "$RC" -ne 0 ] && echo "[node $(hostname -s)] the launcher on this node (node $NODE of $NODES) ended with exit code $RC; the head node's code is the job's"
    exit 0
fi
exit "$RC"
