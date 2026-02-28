#!/bin/bash
#SBATCH --job-name=text_generation        # create a short name for your job
#SBATCH --output="results-%j.out"         # %j will be replaced by the slurm jobID
#SBATCH --nodes=1                         # node count
#SBATCH --ntasks=1                        # total number of tasks across all nodes
#SBATCH --cpus-per-task=1                 # cpu-cores per task (>1 if multi-threaded tasks)
#SBATCH --partition=gpu
#SBATCH --gres=gpu:nvidia-rtx-a6000        # number of gpus per node
#SBATCH --mem=40G # Total amount of RAM requested
#SBATCH --account=tier2


source virtual-venv/bin/activate
# If you have your venv activated when you submit the job, then you do not need to activate/deactivate

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

export HF_HOME=/data/home/diogo.manuel/model_cache
export TRANSFORMERS_CACHE=/data/home/diogo.manuel/model_cache

# Create cache directory if it doesn't exist
mkdir -p $HF_HOME

# Print GPU info (if using GPU)
if command -v nvidia-smi &> /dev/null; then
    echo "GPU Information:"
    nvidia-smi
    echo "=========================================="
fi

# Print Python and package versions
echo "Python version:"
python --version
echo ""
echo "PyTorch version:"
python -c "import torch; print(torch.__version__)"
echo "CUDA available: $(python -c 'import torch; print(torch.cuda.is_available())')"
echo "=========================================="

# Run the text generation script
echo "Starting text generation..."
python gen_mistral.py
EXIT_CODE=$?

echo "=========================================="
echo "Job finished at: $(date)"
echo "=========================================="

deactivate

exit $EXIT_CODE