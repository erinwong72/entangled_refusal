#! /bin/bash
cd ~/erin


# get args
STAGE=$1
SAVE_DIR=$2
BATCH_SIZE=$3

LOG_FILE="dataset_$STAGE_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG_FILE") 2>&1

# if all args are provided, run the following command
if [ -n "$STAGE" ] && [ -n "$SAVE_DIR" ] && [ -n "$BATCH_SIZE" ]; then
    python curate_dataset.py $STAGE \
    --output-dir $SAVE_DIR \
    --batch-size $BATCH_SIZE
elif [ -n "$STAGE" ] && [ -n "$SAVE_DIR" ]; then
    python curate_dataset.py $STAGE \
    --output-dir $SAVE_DIR
fi