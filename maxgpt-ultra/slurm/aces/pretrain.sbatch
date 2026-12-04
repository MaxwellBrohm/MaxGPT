#!/bin/bash
#SBATCH --job-name=maxgpt-ultra
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=160G
#SBATCH --gres=gpu:h100:4
#SBATCH --time=47:30:00
#SBATCH --signal=B:USR1@900
#SBATCH --output=logs/%x-%j.out
#
# TAMU ACES header for slurm/pretrain_chain.sbatch (which carries the logic and its own notes).
# Submit from maxgpt-ultra/:   sbatch -A <account> slurm/aces/pretrain.sbatch
# or, better, through slurm/aces/queue_run.sh, which sets the size, the limit and the job name.
# There is no `--dependency=singleton` here on purpose: the run folder's lock is what keeps two
# jobs from training at once, and a link's successor has to be able to start while the link still
# runs, to take the run over with a fresh time limit. (On this cluster singleton also makes a job
# wait for earlier jobs of its name that are still in the queue, not only for running ones.)
# Charge: 32 cores + 4 x 128 = 544 SU per hour. Memory counts as cores on ACES (488 GB = 96 cores),
# so keep --mem at or under 162G with 32 cores or the hourly charge goes up.
# Eight H100s on one node: add  --gres=gpu:h100:8 --cpus-per-task=64 --mem=320G  and MAXGPT_GPUS=8.
exec bash "${SLURM_SUBMIT_DIR:-$PWD}/slurm/pretrain_chain.sbatch"
