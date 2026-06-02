#!/bin/bash

python train.py \
--base_config "./config/baseline.yaml" \
--data_config "./config/data/abalo_human_squamous_cell_carcinoma.yaml" \
--model_config "./config/model/HEXST.yaml" \
--loss_function_config "./config/loss/function/MSEPL.yaml" \
--loss_mode_config "./config/loss/mode/DIOR.yaml" \
--loss_type_config "./config/loss/type/IF.yaml"

NUM_GPUS=8
MAX_JOBS_PER_GPU=1

declare -a GPU_JOBS
declare -a GPU_PIDS

for ((i=0; i<NUM_GPUS; i++)); do
    GPU_JOBS[$i]=0
    GPU_PIDS[$i]=0
done

DATA_CONFIGS=($(ls $DATA_DIR/*.yaml))
LOSS_FUNCS=($(ls $LOSS_FUNC_DIR/*.yaml))
LOSS_MODES=($(ls $LOSS_MODE_DIR/*.yaml))
LOSS_TYPES=($(ls $LOSS_TYPE_DIR/*.yaml))
MODELS=($(ls $MODEL_DIR/*.yaml))

wait_for_free_gpu() {
    while true; do
        for ((g=0; g<NUM_GPUS; g++)); do
            if [ ${GPU_PIDS[$g]} -ne 0 ] && ! kill -0 ${GPU_PIDS[$g]} 2>/dev/null; then
                GPU_JOBS[$g]=0
                GPU_PIDS[$g]=0
            fi
            if [ ${GPU_JOBS[$g]} -lt $MAX_JOBS_PER_GPU ]; then
                echo $g
                return
            fi
        done

        sleep 1
    done
}

mkdir -p logs/train
for DATA_CFG in "${DATA_CONFIGS[@]}"; do
    PROJECT=$(basename $DATA_CFG .yaml)
    echo "==== PROJECT: $PROJECT ===="
    for MODEL in "${MODELS[@]}"; do
      for FUNC in "${LOSS_FUNCS[@]}"; do
          for MODE in "${LOSS_MODES[@]}"; do
              for TYPE in "${LOSS_TYPES[@]}"; do
                  GPU_ID=$(wait_for_free_gpu)
                  LOG_NAME=logs/train/${PROJECT}_$(basename $MODEL .yaml)_$(basename $FUNC .yaml)_$(basename $MODE .yaml)_$(basename $TYPE .yaml).log

                  echo "[RUN] GPU $GPU_ID → $LOG_NAME"

                  CUDA_VISIBLE_DEVICES=$GPU_ID \
                  python train.py \
                      --base_config "$BASE_CONFIG" \
                      --data_config "$DATA_CFG" \
                      --model_config "$MODEL" \
                      --loss_function_config "$FUNC" \
                      --loss_mode_config "$MODE" \
                      --loss_type_config "$TYPE" \
                      > $LOG_NAME 2>&1 &

                  PID=$!
                  GPU_JOBS[$GPU_ID]=1
                  GPU_PIDS[$GPU_ID]=$PID
              done
          done
      done
    done
done

echo "=== Waiting all remaining jobs ==="
wait
echo "=== All experiments finished ==="
