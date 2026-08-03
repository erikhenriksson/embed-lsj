#!/bin/bash -l
#SBATCH --account=project_462001491
#SBATCH --partition=standard-g
#SBATCH --gres=gpu:mi250:1
#SBATCH --mem=128G
#SBATCH --time=02:00:00
#SBATCH --job-name=embed-greek
#SBATCH --output=slurm-%j.out

# Compute nodes have no internet, so do this on a LOGIN node first:
#
#   export HF_HOME=/scratch/project_462001491/$USER/hf
#   git clone --depth 1 https://github.com/gcelano/LSJ_GreekUnicode.git \
#       data/raw/LSJ_GreekUnicode
#   python src/extract.py             # writes out/full.csv and out/split.csv
#   python src/embed.py --fetch-only  # caches the model
#
# Then: sbatch run_lumi.sh

set -euo pipefail

# Keep the HF cache off $HOME -- the home quota on LUMI is small.
export HF_HOME=/scratch/project_462001491/$USER/hf
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

# sbatch sets SLURM_SUBMIT_DIR; fall back to the script's own directory so this
# still works if you run it directly.
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"

# Check the available version with:
#   module use /appl/local/csc/modulefiles && module avail pytorch
module use /appl/local/csc/modulefiles
module load pytorch

srun python src/embed.py out/full.csv out/split.csv
