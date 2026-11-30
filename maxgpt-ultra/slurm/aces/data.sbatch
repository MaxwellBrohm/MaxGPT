#!/bin/bash
#SBATCH --job-name=maxgpt-data
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=96
#SBATCH --mem=480G
#SBATCH --time=36:00:00
#SBATCH --dependency=singleton
#SBATCH --output=logs/%x-%j.out
#
# TAMU ACES header for slurm/data_build.sbatch: one whole CPU node, no GPU, 96 SU per hour.
# Compute nodes reach the internet only through the proxy that slurm/env.sh loads (module WebProxy).
# Submit from maxgpt-ultra/:   MAXGPT_MIX=pretrain-nemotron sbatch -A <account> slurm/aces/data.sbatch
exec bash "${SLURM_SUBMIT_DIR:-$PWD}/slurm/data_build.sbatch"
