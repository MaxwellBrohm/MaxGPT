#!/bin/bash
#SBATCH --job-name=maxgpt-data
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=36:00:00
#SBATCH --dependency=singleton
#SBATCH --output=logs/%x-%j.out
#
# TAMU ACES header for slurm/data_build.sbatch: 8 cores, no GPU, about 19 SU per hour (memory counts).
# Eight cores on purpose. The build is one Python thread that reads, mixes and packs, plus the
# tokenizer's thread pool: on 1 Dec 2026 it held a whole 96-core node and kept 6.7 cores busy
# (`sacct -o TotalCPU,CPUTimeRAW`), and the 1,223 core-hours billed for the two data jobs moved the
# account from the front of the GPU queue to the back (docs/aces_field_notes.md, section 5).
# It used 50 GB of memory. On 8 cores it will be slower than on the full node (how much is not
# measured yet) for a twelfth of the billed core-hours per hour.
# Compute nodes reach the internet only through the proxy that slurm/env.sh loads (module WebProxy).
# Submit from maxgpt-ultra/:   MAXGPT_MIX=pretrain-nemotron sbatch -A <account> slurm/aces/data.sbatch
exec bash "${SLURM_SUBMIT_DIR:-$PWD}/slurm/data_build.sbatch"
