#!/bin/bash

set -e

export VOCAB_SIZE=32000
export BATCH_SIZE=64
export ACC_STEPS=8
export SEQUENCE_LENGTH=512
export DATASET="c4"

MODEL_SIZE_PREFIX_LIST=( "30M"  "50M"  "100M" )
N_LAYER_LIST=(           6       7      8      )
N_EMBD_LIST=(            640     768    1024   )
N_HEAD_LIST=(            5       6      8      )
LR_LIST=(                0.0012  0.0012 0.0006 )
TOKENS_LIST=(            3000000000 5000000000 10000000000 )

echo "Starting..."

export TRITON_LOG_LEVEL=ERROR       # or OFF
export TORCHINDUCTOR_VERBOSE=0

BITS_LIST=(1 2 4 6)
OUTLIER_RATIO=0.02

# quantization
export A_QUANT="NoQuantizer"
export A_QUANT_KWARGS='{"bits": 16}'

for (( i=0; i<3; i++ )); do
    for W_BITS in "${BITS_LIST[@]}"; do
    # ------- export size-specific vars -------
        export MODEL_SIZE_PREFIX=${MODEL_SIZE_PREFIX_LIST[$i]}
        export N_LAYER=${N_LAYER_LIST[$i]}
        export N_EMBD=${N_EMBD_LIST[$i]}
        export N_HEAD=${N_HEAD_LIST[$i]}
        export LR=${LR_LIST[$i]}
        export TOKENS=${TOKENS_LIST[$i]}

        export W_QUANT="OutliersQuestQuantizer"
        export W_QUANT_KWARGS="{\"bits\": $W_BITS, \"outlier_ratio\": $OUTLIER_RATIO}"

        # compute iterations & warmup
        export ITERATIONS=$(( TOKENS / (BATCH_SIZE * ACC_STEPS * SEQUENCE_LENGTH) ))
        export WARMUP_STEPS=$(( ITERATIONS / 10 ))

        WANDB_PREFIX="Outliers-${MODEL_SIZE_PREFIX}-${W_QUANT}@${W_BITS}:${OUTLIER_RATIO}-${DATASET}"

        echo "⏩  Launching Outliers-${MODEL_SIZE_PREFIX} — layers=${N_LAYER}, embd=${N_EMBD}, lr=${LR}"
        echo "    iterations=${ITERATIONS}, warm-up=${WARMUP_STEPS}"

        NUM_GPUS=$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)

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
