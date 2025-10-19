#!/bin/bash
#SBATCH --job-name=pat
#SBATCH --output=output_update_%j.txt
#SBATCH --error=error_%j.txt
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=12:00:00    # 12 hours

source ~/.bashrc
conda activate capvst


python update.py --config_file "config/UrbanElementsReID_test.yml" --track "./kaggle/track.txt"
