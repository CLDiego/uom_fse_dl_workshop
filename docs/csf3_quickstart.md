# Running PyTorch on the University of Manchester CSF3 GPU Cluster

*FSE Deep Learning Workshop — Day 2 Wrap-Up Handout*

Google Colab is great for interactive prototyping, but real research runs (longer training, multi-seed repeats, larger datasets, embargoed/ethics-covered data that **cannot** be uploaded to Google) belong on the University's **Computational Shared Facility (CSF3)**.

Official documentation: [CSF3 PyTorch Guide](https://ri.itservices.manchester.ac.uk/csf3/software/applications/pytorch/) · [CSF3 GPU Jobs](https://ri.itservices.manchester.ac.uk/csf3/batch/gpu-jobs/)

---

## 1. Golden Rules on CSF3

1. **Never train on a login node.** Always submit a Slurm batch script (`sbatch`) or start an interactive GPU session (`srun`).
2. **Stage large datasets on `scratch`**, not your home directory (faster I/O and larger quota). Keep small code, configs, and final checkpoints backed up to RDS / Git.
3. **Convert your notebook to a clean Python script (`train.py`)** before submitting batch jobs:
   - Remove `fig.show()` / `plt.show()` — save figures (`fig.savefig(...)`) and log metrics with **TensorBoard** (`SummaryWriter("runs/exp01")`).
   - Pass hyperparameters via `argparse` (seed, learning rate, data path, checkpoint path) so every run is reproducible.
   - Save checkpoints periodically so a job can resume if it hits walltime.
4. **Use `bfloat16` mixed precision** on CSF3 Ampere/Ada/Hopper GPUs (A100, L40S, H200): same speed-up as `float16` without needing `GradScaler` or risking overflow (`amp="bf16"` in `utils.ml.train_model`).

---

## 2. Minimal Annotated Slurm GPU Job Script (`run_train.sh`)

```bash
#!/bin/bash --login
#SBATCH --job-name=fse-dl-exp01
#SBATCH --partition=gpuA              # Check `sinfo` / CSF3 docs for your School's GPU partition (e.g., gpuA, gpuL)
#SBATCH --gres=gpu:1                  # Request 1 GPU
#SBATCH --cpus-per-task=4             # Match DataLoader num_workers (typically 2–4 per GPU)
#SBATCH --mem=32G                     # Host RAM
#SBATCH --time=02:00:00               # Walltime (HH:MM:SS); start short to test
#SBATCH --output=logs/%x_%j.out       # Standard output & error log

set -euo pipefail
mkdir -p logs checkpoints

# 1. Load modules / activate your Python environment (check `module avail` on CSF3)
module purge
# Example: load your School's PyTorch/CUDA module or activate a conda/uv venv:
# module load apps/binapps/pytorch/2.4.0-311-gpu-cu121
source "$HOME/envs/dl-workshop/bin/activate"

# 2. Print hardware & software provenance into the job log (reproducibility!)
echo "Job $SLURM_JOB_ID on $(hostname) | $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -c "import torch; print('PyTorch', torch.__version__, 'CUDA:', torch.cuda.is_available())"

# 3. Run training (pass $SLURM_CPUS_PER_TASK for DataLoader workers)
python train.py \
    --data-dir "$HOME/scratch/my_dataset" \
    --out-dir "checkpoints/exp01_seed42" \
    --seed 42 \
    --num-workers "${SLURM_CPUS_PER_TASK:-4}" \
    --amp bf16
```

Submit and monitor:
```bash
sbatch run_train.sh          # submit job
squeue -u "$USER"            # check queue / running status
tail -f logs/fse-dl-exp01_*.out
```

---

## 3. Running Multi-Seed Repeats with a Slurm Job Array

For publication-grade **mean ± SD** results across 5 seeds, add one line to your script:
```bash
#SBATCH --array=0-4
SEEDS=(42 101 202 303 404)
SEED=${SEEDS[$SLURM_ARRAY_TASK_ID]}
python train.py --seed "$SEED" --out-dir "checkpoints/exp01_seed${SEED}"
```
All 5 runs execute in parallel across available GPUs, each writing its own checkpoint and test-set metrics.

---

## 4. Colab → CSF3 Checklist

- [ ] Export/refactor notebook logic into `train.py` + `requirements.txt` (or `pyproject.toml` + `uv.lock`).
- [ ] Verify a 2-epoch smoke test finishes cleanly before requesting a multi-hour walltime.
- [ ] Set `pin_memory=True`, `persistent_workers=True`, and `num_workers=$SLURM_CPUS_PER_TASK`.
- [ ] Log metrics to `runs/` and inspect locally via SSH port forwarding (`ssh -L 6006:localhost:6006 ...`).
- [ ] Save model weights + config + test metrics + git commit hash for every experiment.
