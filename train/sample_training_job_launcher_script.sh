#!/bin/bash -l

#SBATCH --job-name=<job name>
#SBATCH --nodes=1
#SBATCH --time=48:00:00
#SBATCH --qos=default
#SBATCH --account=<account>
#SBATCH --partition=gpu
#SBATCH --gpus-per-node=<n>
#SBATCH --cpus-per-task=32
#SBATCH --chdir=<log dir>
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err

set -e
set -u
set -o pipefail

# Change to the project folder
cd <script dir>

export CUDA_VISIBLE_DEVICES=<0,1,2,3...>
export BASE=<base dir>

accelerate launch --config_file --mixed_precision="bf16" train_ctc_joint.py \
  --langs \
    som:$BASE/Somali/<features location> \
    swa:$BASE/Swahili/<features location> \
    luo:$BASE/Dholuo/<features location> \
    kln:$BASE/Kalenjin/<features location> \
    kik:$BASE/Kikuyu/<features location> \
    mas:$BASE/Maasai/<features location> \
  --union-vocab $BASE/<joint vocab location>/vocab.json \
  --out-dir $BASE/<target model location> \
  --alpha 0.3 --lr 5e-5 --epochs 12 --per-device-batch 16 --grad-accum 1 \
  --gradient-checkpointing \
  --mask-time-prob 0.05 \
  --save-total-limit 12 \
  --num-workers 16 \
  --wandb-project <AfriVoices project name> --run-name <Afrivoices run name> 2>&1 | tee -a Launch_w2v2-Bert_CTC_Finetuning-$(date +"%d-%m-%Y").log

