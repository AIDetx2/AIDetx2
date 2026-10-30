#!/bin/bash
#SBATCH --job-name=feature_extract
#SBATCH --output="results-%j.out"
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --partition=cpu
#SBATCH --mem=16G
#SBATCH --account=tier2

echo "Starting job on $(hostname)"
echo "Job ID: $SLURM_JOB_ID"

# Activate your environment
source ~/virtual-venv/bin/activate
# OR if using venv:
# source ~/venv/bin/activate

# Move to project directory
cd $SLURM_SUBMIT_DIR

export PYTHONPATH=$PYTHONPATH:~/AIDext/Código/Machine_learning

echo "Running feature extraction script..."
# Run script
python extract_ai_final_50.py
#python extract_ai_final.py
#python extract_ids_final_50.py
#python test_blocks.py
#python block_strides.py
#python stride_experiments_multiclass.py
#python benchmark_multiclass.py
#python estimate_stride_multiclass.py


echo "Job finished"