#!/bin/bash
#SBATCH --job-name=pat
#SBATCH --output=output_test_%j.txt
#SBATCH --error=error_%j.txt
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=12:00:00    # 12 hours

source ~/.bashrc
conda activate capvst

python Evaluate_UrbAM-ReID.py --track="./kaggle/track.txt" --path='/home/imase/ReID_challenge/datasets/UAM/'