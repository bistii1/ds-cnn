#!/bin/bash
#SBATCH --job-name=norm_rms
#SBATCH --account=cis260440-ai
#SBATCH --partition=ai
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=05:00:00
#SBATCH --output=logs/norm_rms_%j.out
#SBATCH --error=logs/norm_rms_%j.err
#SBATCH --mail-user=bpotdar@purdue.edu
#SBATCH --mail-type=END,FAIL

# Baseline 128x6. Each clip is scaled so its average loudness is -20 dBFS.
module load conda
source activate ~/envs/kws-nrf5340

cd ~/kws-v2

python src/train_tf.py \
  --arch dscnn \
  --width 128 \
  --depth 6 \
  --epochs 80 \
  --mixup 0.2 \
  --amplitude-norm rms \
  --run-name norm_rms \
  --rebuild-cache

echo "[job] norm_rms done — exit $?"
