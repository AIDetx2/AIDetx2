#!/bin/bash
#SBATCH --job-name=feature_extract
#SBATCH --output="results-%j.out"
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --partition=cpu
#SBATCH --mem=32G
#SBATCH --account=tier2

echo "Starting job on $(hostname)"
echo "Job ID: $SLURM_JOB_ID"

# Activate your environment
source ~/virtual-venv/bin/activate
# OR if using venv:
# source ~/venv/bin/activate

# Move to project directory
cd $SLURM_SUBMIT_DIR

python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab'); nltk.download('averaged_perceptron_tagger');nltk.download('averaged_perceptron_tagger_eng')"

export PYTHONPATH=$PYTHONPATH:~/AIDext/Código/Machine_learning

echo "Running feature extraction script..."
# Run script
# python extract.py
python extract.py
#python grid_xgb.py
#python grid_mlp.py

echo "Job finished"