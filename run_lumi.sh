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
#   module use /appl/local/csc/modulefiles && module load pytorch
#   git clone --depth 1 https://github.com/gcelano/LSJ_GreekUnicode.git \
#       data/raw/LSJ_GreekUnicode
#   python src/extract.py          # writes out/full.csv and out/split.csv
#   python src/embed.py --download # puts the model in models/
#
# Then: sbatch run_lumi.sh

set -euo pipefail

export TOKENIZERS_PARALLELISM=false

# Ignore ~/.local/lib/python3.11/site-packages. Anything pip-installed there
# with --user is visible inside the container and can shadow or conflict with
# the container's own torch, which shows up as a very slow or hung import.
export PYTHONNOUSERSITE=1

# sbatch sets SLURM_SUBMIT_DIR; fall back to the script's own directory so this
# still works if you run it directly.
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"

# Check the available version with:
#   module use /appl/local/csc/modulefiles && module avail pytorch
module use /appl/local/csc/modulefiles
module load pytorch

srun python src/embed.py out/full.csv out/split.csv
