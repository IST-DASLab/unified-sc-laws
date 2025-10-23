#!/bin/bash
set -e

export VOCAB_SIZE=32000
export BATCH_SIZE=64
export ACC_STEPS=8
export SEQUENCE_LENGTH=512
export DATASET="c4"
export A_QUANT="NoQuantizer"

export TRITON_LOG_LEVEL=ERROR
export TORCHINDUCTOR_VERBOSE=0

# Model config
MODEL_SIZE_PREFIX_LIST=( "30M"  "50M"  "100M" )
N_LAYER_LIST=(           6       7      8      )
N_EMBD_LIST=(            640     768    1024   )
N_HEAD_LIST=(            5       6      8      )
LR_LIST=(                0.0012  0.0012 0.0006 )
TOKENS_LIST=(            3000000000 5000000000 10000000000 )

NUM_GPUS=$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)

W_SPARSITY_LIST=(0.25 0.5 0.75)
W_BITS=(2 4 6)
A_BITS=(2 4 6)

for (( i=0; i<1; i++ )); do
    for W_SPARSITY in "${W_SPARSITY_LIST[@]}"; do
        for W_BITS in "${W_BITS[@]}"; do
            for A_BITS in "${A_BITS[@]}"; do
    # ------- export size-specific vars -------
            export MODEL_SIZE_PREFIX=${MODEL_SIZE_PREFIX_LIST[$i]}
            export N_LAYER=${N_LAYER_LIST[$i]}
            export N_EMBD=${N_EMBD_LIST[$i]}
            export N_HEAD=${N_HEAD_LIST[$i]}
            export LR=${LR_LIST[$i]}
            export TOKENS=${TOKENS_LIST[$i]}

            export W_QUANT="QuestSparseQuantizer" # weights are sparse and quantized
            export W_QUANT_KWARGS="{\"sparsity\": $W_SPARSITY, \"bits\": $W_BITS}"
            export A_QUANT="HalfHadamardTrustQuantizer" # activations are quantized
            export A_QUANT_KWARGS="{\"bits\": $A_BITS}"

            export ITERATIONS=$(( TOKENS / (BATCH_SIZE * ACC_STEPS * SEQUENCE_LENGTH) ))
            export WARMUP_STEPS=$(( ITERATIONS / 10 ))

            WANDB_PREFIX="Sparse-Quant-WA-${MODEL_SIZE_PREFIX}-W@${W_BITS}-${W_SPARSITY}-A@${A_BITS}-${DATASET}"

            echo "⏩  Launching Tails-${MODEL_SIZE_PREFIX} — layers=${N_LAYER}, embd=${N_EMBD}, lr=${LR}"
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
    done
done
