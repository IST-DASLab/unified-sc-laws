#!/bin/bash

set -e

# Set common environment variables
export VOCAB_SIZE=32000 # 50304
export BATCH_SIZE=64
export ACC_STEPS=8
export SEQUENCE_LENGTH=512
export DATASET="c4" # "slimpajama"

# 30M
export N_LAYER=6
export N_EMBD=640
export N_HEAD=5
export LR=0.0012
export TOKENS=3000000000 # 3B
export MODEL_SIZE_PREFIX="30M"

# # 50M
# export N_LAYER=7
# export N_EMBD=768
# export N_HEAD=6
# export LR=0.0012
# export TOKENS=5000000000 # 5B
# export MODEL_SIZE_PREFIX="50M"

# # 100M
# export N_LAYER=8
# export N_EMBD=1024
# export N_HEAD=8
# export LR=0.0006
# export TOKENS=10000000000 # 10B
# export MODEL_SIZE_PREFIX="100M"

# # 200M
# export N_LAYER=10
# export N_EMBD=1280
# export N_HEAD=10
# export LR=0.0003
# export TOKENS=20000000000 # 20B
# export MODEL_SIZE_PREFIX="200M"

# Quantization configuration
export W_QUANT="GroupHadamardTrustQuantizer"
export A_QUANT="NoQuantizer"
export A_QUANT_KWARGS="{\"bits\": 16}"

# Calculate the number of iterations based on tokens and batch settings
export ITERATIONS=$((TOKENS / (BATCH_SIZE * ACC_STEPS * SEQUENCE_LENGTH)))
export WARMUP_STEPS=$((ITERATIONS / 10))

GROUP_SIZES=(4 8 16 32 64 128)
BITS=(1 2 4 6)

NUM_GPUS=$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)

# Loop through trust values
for BITS in "${BITS[@]}"; do
    for GROUP_SIZE in "${GROUP_SIZES[@]}"; do
        echo "Running with BITS=${BITS} and GROUP_SIZE=${GROUP_SIZE}"

        # Update quantization kwargs with current trust value
        export W_QUANT_KWARGS="{\"bits\": ${BITS}, \"group_size\": ${GROUP_SIZE}}"

        WANDB_PREFIX="Group-${GROUP_SIZE}-${MODEL_SIZE_PREFIX}-${W_QUANT}@${BITS}:${A_QUANT}@${BITS}-${DATASET}"

        torchrun --nproc_per_node=${NUM_GPUS} ./src/main.py \
            --distributed-backend nccl \
            --dataset ${DATASET} \
            --model llama \
            --compile \
            --latest-ckpt-interval 10000 \
            --acc-steps ${ACC_STEPS} \
            --batch-size ${BATCH_SIZE} \
            --wandb \
            --wandb-project "unified-sc-laws" \
            --wandb-run-prefix "${WANDB_PREFIX}" \
            --n-layer ${N_LAYER} \
            --n-embd ${N_EMBD} \
            --n-head ${N_HEAD} \
            --warmup-steps ${WARMUP_STEPS} \
            --iterations ${ITERATIONS} \
            --lr ${LR} \
            --w-quant ${W_QUANT} \
            --w-quant-kwargs "${W_QUANT_KWARGS}" \
            --a-quant ${A_QUANT} \
            --a-quant-kwargs "${A_QUANT_KWARGS}" \
    done
done
