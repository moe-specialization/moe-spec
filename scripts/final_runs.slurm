#!/bin/bash
# Submit with:  sbatch scripts/final_runs.slurm          (all phases)
#          or:  sbatch scripts/final_runs.slurm 1 2      (only some phases)
# Fill in the account/partition lines the way your Oct 28 jobs did.
#SBATCH --job-name=moe-final
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=logs/slurm-%j.out
##SBATCH --account=YOUR_ACCOUNT
##SBATCH --partition=YOUR_GPU_PARTITION

# Activate the same environment the Oct 28 runs used, e.g.:
# module load anaconda3 && conda activate moe     (or: source .venv/bin/activate)

cd "$SLURM_SUBMIT_DIR"
nvidia-smi --query-gpu=name,memory.total --format=csv
bash scripts/final_runs.sh "$@"
