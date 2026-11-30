#!/bin/bash
#SBATCH --job-name=maxgpt-sft
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=160G
#SBATCH --gres=gpu:h100:4
#SBATCH --time=12:00:00
#SBATCH --signal=B:USR1@600
#SBATCH --output=logs/%x-%j.out
#
# TAMU ACES header for slurm/sft.sbatch (chat fine-tuning). 544 SU per hour with 4 H100s.
# Several variants at once: give each its own -J name and MAXGPT_SFT_OUT.
exec bash "${SLURM_SUBMIT_DIR:-$PWD}/slurm/sft.sbatch"
