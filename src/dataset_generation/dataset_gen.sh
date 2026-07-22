#! /bin/bash
cd ~/erin/entangled_refusal/src/dataset_generation


# get args
STAGE=$1
SAVE_DIR=$2
BATCH_SIZE=$3
DEVICE=$4

LOG_FILE="dataset_$STAGE_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG_FILE") 2>&1

# if all args are provided, run the following command
if [ -n "$STAGE" ] && [ -n "$SAVE_DIR" ] && [ -n "$BATCH_SIZE" ]; then
    CUDA_VISIBLE_DEVICES=$DEVICE python curate_dataset.py $STAGE \
    --output-dir $SAVE_DIR \
    --batch-size $BATCH_SIZE
elif [ -n "$STAGE" ] && [ -n "$SAVE_DIR" ]; then
    CUDA_VISIBLE_DEVICES=$DEVICE python curate_dataset.py $STAGE \
    --output-dir $SAVE_DIR
elif [ -n "$STAGE" ]; then
    CUDA_VISIBLE_DEVICES=$DEVICE python curate_dataset.py $STAGE
else
    echo "Error: Not enough arguments provided"
    exit 1
fi
    