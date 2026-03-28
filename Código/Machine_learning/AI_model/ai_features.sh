#!/bin/bash
#SBATCH --job-name=feature_extract
#SBATCH --output="results-%j.out" 
#SBATCH --nodes=1   
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --partition=cpu
#SBATCH --gres=cpu:1
#SBATCH --mem=16G
#SBATCH --account=tier2

echo "Starting job on $(hostname)"
echo "Job ID: $SLURM_JOB_ID"

# Activate your environment
source virtual-venv/bin/activate
# OR if using venv:
# source ~/venv/bin/activate

# Move to project directory
cd $SLURM_SUBMIT_DIR


echo "Running feature extraction script..."
# Run script
python extract.py

echo "Job finished"