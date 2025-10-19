#!/bin/bash
#SBATCH --job-name=pat
#SBATCH --output=output_%j.txt
#SBATCH --error=error_%j.txt
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=12:00:00    # 12 hours

source ~/.bashrc
conda activate capvst


python train.py --config_file "config/UrbanElementsReID_train.yml"
