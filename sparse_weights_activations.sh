#!/bin/bash
set -e

export VOCAB_SIZE=32000
export BATCH_SIZE=64
export ACC_STEPS=8
export SEQUENCE_LENGTH=512
export DATASET="c4"

export TRITON_LOG_LEVEL=ERROR
export TORCHINDUCTOR_VERBOSE=0

# Model config
MODEL_SIZE_PREFIX_LIST=( "30M"  "50M"  "100M" "200M" "430M" "800M")
N_LAYER_LIST=(           6       7      8     10     13     16      )
N_EMBD_LIST=(            640     768    1024  1280   1664   2048    )
N_HEAD_LIST=(            5       6      8     10     13     16      )
LR_LIST=(                0.0012  0.0012 0.0006 0.0003 0.00015 0.000075)
TOKENS_LIST=(            3000000000 5000000000 10000000000 20000000000 43000000000 80000000000)

W_BITS_LIST=(16)

NUM_GPUS=$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)

W_SPARSITY_LIST=(0.0 0.2 0.4 0.6 0.8)
A_SPARSITY_LIST=(0.0 0.2 0.4 0.6 0.8)

export i=1 # model index

for W_SPARSITY in "${W_SPARSITY_LIST[@]}"; do
    for A_SPARSITY in "${A_SPARSITY_LIST[@]}"; do
        export MODEL_SIZE_PREFIX=${MODEL_SIZE_PREFIX_LIST[$i]}
        export N_LAYER=${N_LAYER_LIST[$i]}
        export N_EMBD=${N_EMBD_LIST[$i]}
        export N_HEAD=${N_HEAD_LIST[$i]}
        export LR=${LR_LIST[$i]}
        export TOKENS=${TOKENS_LIST[$i]}
        
        export W_QUANT="Sparsifier"
        export W_QUANT_KWARGS="{\"sparsity\": $W_SPARSITY}"
        export A_QUANT="Sparsifier"
        export A_QUANT_KWARGS="{\"sparsity\": $A_SPARSITY}"

        export ITERATIONS=$(( TOKENS / (BATCH_SIZE * ACC_STEPS * SEQUENCE_LENGTH) ))
        export WARMUP_STEPS=$(( ITERATIONS / 10 ))

        WANDB_PREFIX="Sparsity-${MODEL_SIZE_PREFIX}-${W_QUANT}@${W_SPARSITY}-${A_QUANT}@${A_SPARSITY}-${DATASET}-d=${DATA_FACTOR}"

        echo "⏩  Launching ${MODEL_SIZE_PREFIX} — layers=${N_LAYER}, embd=${N_EMBD}, lr=${LR}"
        echo "    iterations=${ITERATIONS}, warm-up=${WARMUP_STEPS}"

        torchrun \
            --nproc_per_node=${NUM_GPUS} \
            ./src/main.py \
                --distributed-backend nccl \
                --dataset ${DATASET} \
                --model llama \
                --compile \
                --latest-ckpt-interval 1000 \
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
                --a-quant-kwargs "${A_QUANT_KWARGS}" 
    done
done
