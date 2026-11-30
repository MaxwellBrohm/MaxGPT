#!/bin/bash
#SBATCH --job-name=maxgpt-proxy
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=60G
#SBATCH --gres=gpu:h100:1
#SBATCH --time=08:00:00
#SBATCH --array=0-9
#SBATCH --signal=B:USR1@600
#SBATCH --output=logs/%x-%A_%a.out
#
# TAMU ACES header for slurm/proxy_ab.sbatch: one H100 and 12 cores per run, 140 SU per hour each.
# Submit from maxgpt-ultra/:   sbatch -A <account> slurm/aces/proxy.sbatch          (arms 0 to 9)
#                              sbatch -A <account> --array=10 slurm/aces/proxy.sbatch   (the plain-mix data arm)
exec bash "${SLURM_SUBMIT_DIR:-$PWD}/slurm/proxy_ab.sbatch"
