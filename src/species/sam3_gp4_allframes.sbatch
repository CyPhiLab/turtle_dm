#!/bin/bash
# SAM3 on every frame of the GoPro 4 chapters needed for the three-period
# controls (before / gap / after the robot sessions on 2024-11-15).
#   sbatch --array=0-9 src/species/sam3_gp4_allframes.sbatch
# Re-submitting is safe: each task resumes from its existing CSV, and frames
# already done for the transect windows are skipped.
#SBATCH --job-name=sam3_gp4_all
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=gpul40s
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --output=logs/sam3_gp4_all_%A_%a.out
#SBATCH --error=logs/sam3_gp4_all_%A_%a.err

VIDEOS=(GX070407 GX080407 GX090407 GX210407 GX100407
        GX140407 GX150407 GX160407 GX170407 GX200407)
VIDEO_ROOT=${VIDEO_ROOT:-$HOME/usvi_video}
PYTHON=${PYTHON:-$HOME/envs/sam3/bin/python}
V=${VIDEOS[$SLURM_ARRAY_TASK_ID]}

cd "${SLURM_SUBMIT_DIR:-$HOME/turtle_dm}"
echo "task $SLURM_ARRAY_TASK_ID  video $V  node $(hostname)  gpu $(nvidia-smi --query-gpu=name --format=csv,noheader)"
$PYTHON -m src.species.sam3_detect \
    --video-dir "$VIDEO_ROOT/2024-11-15/GoPro4" --out data/GP4 --video "$V" \
    --time-offset-file config/gp4_clock_lag.csv \
    --conditions turtle auv control --rename 534:407 \
    --all-frames --qc-dir species_work/gp4_sam3_qc
