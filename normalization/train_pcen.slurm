#!/bin/bash
#SBATCH --job-name=norm_pcen
#SBATCH --account=cis260440-ai
#SBATCH --partition=ai
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=05:00:00
#SBATCH --output=logs/norm_pcen_%j.out
#SBATCH --error=logs/norm_pcen_%j.err
#SBATCH --mail-user=bpotdar@purdue.edu
#SBATCH --mail-type=END,FAIL

# Baseline 128x6. Log compression is replaced by per-channel energy
# normalization. This front-end is not CMSIS arm_mfcc, so the result is an
# accuracy experiment only until the firmware front-end is changed to match.
module load conda
source activate ~/envs/kws-nrf5340

cd ~/kws-v2

python src/train_tf.py \
  --arch dscnn \
  --width 128 \
  --depth 6 \
  --epochs 80 \
  --mixup 0.2 \
  --amplitude-norm pcen \
  --run-name norm_pcen \
  --rebuild-cache

echo "[job] norm_pcen done — exit $?"
