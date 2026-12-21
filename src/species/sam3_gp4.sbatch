#!/bin/bash
# SAM3 fish detection on GoPro 4, one array task per video.
#   sbatch --array=0-12 src/species/sam3_gp4.sbatch
# Re-submitting is safe: each task resumes from its existing CSV.
#SBATCH --job-name=sam3_gp4
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --output=logs/sam3_gp4_%A_%a.out
#SBATCH --error=logs/sam3_gp4_%A_%a.err

VIDEOS=(GX010406 GX020406 GX100407 GX110407 GX120407 GX130407 GX140407
        GX150407 GX160407 GX170407 GX180407 GX190407 GX200407)
VIDEO_ROOT=${VIDEO_ROOT:-$HOME/usvi_video}
PYTHON=${PYTHON:-$HOME/envs/sam3/bin/python}

V=${VIDEOS[$SLURM_ARRAY_TASK_ID]}
case $V in
    *406) DIR=$VIDEO_ROOT/2024-11-14/GoPro4 ;;
    *)    DIR=$VIDEO_ROOT/2024-11-15/GoPro4 ;;
esac

cd "${SLURM_SUBMIT_DIR:-$HOME/turtle_dm}"
echo "task $SLURM_ARRAY_TASK_ID  video $V  node $(hostname)  gpu $(nvidia-smi --query-gpu=name --format=csv,noheader)"

$PYTHON -m src.species.sam3_detect \
    --video-dir "$DIR" --out data/GP4 --video "$V" \
    --time-offset-file config/gp4_clock_lag.csv \
    --conditions turtle auv control diver \
    --rename 534:407 --rename 533:406 \
    --qc-dir species_work/gp4_sam3_qc
