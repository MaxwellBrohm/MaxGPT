# TAMU ACES settings. Copy to slurm/env.sh (not tracked by git) and edit the lines marked EDIT.
# Every job script sources slurm/env.sh. Keep secrets out of it: put `export HF_TOKEN=...` in
# ~/.bashrc on the cluster yourself.

module purge
module load WebProxy                         # compute nodes have no internet except through this proxy
module load GCCcore/13.3.0 Python/3.12.3     # EDIT: any Python 3.10+ that `module spider Python` lists on ACES
# The pvc partition's cards are Intel GPUs (Data Center GPU Max 1100) and need PyTorch's build for them:
# an environment made the same way with `torch==<version> --index-url https://download.pytorch.org/whl/xpu`.
MAXGPT_INTEL=""
[ "${SLURM_JOB_PARTITION:-}" = pvc ] && MAXGPT_INTEL=1
if [ -n "$MAXGPT_INTEL" ]; then
    source "$SCRATCH/maxgpt-venv-xpu/bin/activate"
else
    source "$SCRATCH/maxgpt-venv/bin/activate"   # EDIT if the virtual environment lives elsewhere (never in $HOME: 10 GB, 10,000 files)
    # Optional second environment with a PyTorch built for an older CUDA (make it the same way, install
    # e.g. `torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126`, then `touch` its READY file).
    # A GPU job switches to it by itself when the default build cannot use the card on its node.
    if [ -n "${SLURM_JOB_ID:-}" ] && [ -n "${CUDA_VISIBLE_DEVICES:-}" ] && [ -f "$SCRATCH/maxgpt-venv-cu126/READY" ]; then
        if ! python -c "import torch; torch.zeros(1, device='cuda')" >/dev/null 2>&1; then
            echo "[env] the default PyTorch build cannot use this node's GPU: switching to the CUDA 12.6 build"
            deactivate 2>/dev/null
            source "$SCRATCH/maxgpt-venv-cu126/bin/activate"
        fi
    fi
fi

# Big files. The repository should sit in the allocation's 5 TB project space (/scratch/group/<project>/<you>),
# not in $HOME and not in the 1 TB personal scratch. Keep the folder private: chmod 700 it once, because
# the NVIDIA data may not be readable by anyone else.
export MAXGPT_DATA="${MAXGPT_DATA:-$PWD/data}"
export MAXGPT_SOURCES_ROOT="${MAXGPT_SOURCES_ROOT:-$PWD/data/sources}"
export HF_HOME="${HF_HOME:-$PWD/.hf_cache}"          # the default cache is in $HOME and would fill it
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-$PWD/.pip_cache}"

# The long run's data mix, and the data arm the proxy test compares it with.
export MAXGPT_MIX="${MAXGPT_MIX:-pretrain-nemotron}"
export MAXGPT_ARM_MIXES="${MAXGPT_ARM_MIXES:-plainmix=pretrain}"

export MAXGPT_RUN="${MAXGPT_RUN:-runs/pretrain}"
# The same run on either kind of card: only the micro-batch differs (configs/ultra_pvc.yaml).
if [ -n "$MAXGPT_INTEL" ]; then
    export MAXGPT_CONFIG="${MAXGPT_CONFIG:-configs/ultra_pvc.yaml}"
else
    export MAXGPT_CONFIG="${MAXGPT_CONFIG:-configs/ultra_h100.yaml}"
fi
# MAXGPT_GPUS is not set here: a job uses the GPUs Slurm gave it (slurm/pretrain_chain.sbatch counts them).
export PYTHONUNBUFFERED=1
# torch.compile keeps its tuned kernels in the job's own /tmp by default, so every job would spend its first
# 15 to 25 minutes tuning them again. On scratch (Lustre, mounted with flock) every job and rank shares one cache,
# one per kind of card. This and the check below are set from the kind of card and from nothing else: a job
# inherits the environment of the shell or the job that submitted it, and that one may be of the other kind.
# A side run, a test or chat tuning names a folder of its own (MAXGPT_SIDE_CACHE=<folder>, handed on to its
# successors), so that it never writes into the cache the main run reads. The kind of card is still added here.
export TORCHINDUCTOR_CACHE_DIR="${MAXGPT_SIDE_CACHE:-$SCRATCH/maxgpt-inductor-cache}${MAXGPT_INTEL:+-xpu}"
# Before a job asks a working trainer to hand a run over (slurm/pretrain_chain.sbatch): every card of the job
# must answer and be empty, and a job with several cards first runs the trainer for two steps in a folder of its
# own, unless a job of its size has trained that run before.
# (An H100 has 80 GB and the model takes 48; an Intel Max 1100 has 48 and the model takes 26 at half the micro-batch.)
if [ -n "$MAXGPT_INTEL" ]; then
    export MAXGPT_PREFLIGHT="python scripts/gpu_preflight.py --min-free-gb 40"
else
    export MAXGPT_PREFLIGHT="python scripts/gpu_preflight.py --min-free-gb 60"
fi
export MAXGPT_DRYRUN_STEPS="${MAXGPT_DRYRUN_STEPS:-2}"
# Cores per card for the links slurm/aces/queue_run.sh queues (a link hands this on to its successors). A job's
# place in the ACES queue is its account's core-hours and nothing else, and a training process keeps about one
# core busy (docs/aces_field_notes.md, section 5).
export MAXGPT_CORES_PER_GPU="${MAXGPT_CORES_PER_GPU:-1}"
# Nodes no link may be given, with commas between them (slurm/aces/queue_run.sh passes the list to sbatch): a
# node with a card that hangs or is gone. Set here and from nothing else, like the cache and the check above:
# a link queues its successors with the environment it has, and it reads this file first, so a node written
# here is avoided by every link queued from then on, whatever was exported when the first one was submitted.
# Use real node names (sbatch refuses a submission over one name it does not know). Jobs that are already
# waiting keep the list they were queued with: scontrol update JobId=<id> ExcNodeList=<its list>,<node>.
# MAXGPT_EXCLUDE_ALSO is the one opening, and it is part of the line: more nodes for one run only, put in front
# of queue_run.sh and handed on by every link (a side run stays off the nodes the main run may want).
# export MAXGPT_EXCLUDE="ac089,ac024${MAXGPT_EXCLUDE_ALSO:+,$MAXGPT_EXCLUDE_ALSO}"   # EDIT: no line at first; the nodes found faulty, as they are found
# If Hugging Face downloads stall behind the proxy, try:  export HF_HUB_DISABLE_XET=1
