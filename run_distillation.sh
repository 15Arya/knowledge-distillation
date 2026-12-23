#!/bin/bash
# Runs everything: teacher data -> train both students -> evaluate.
set -e
cd "$(dirname "$0")"

TEACHER="${TEACHER:-Qwen/Qwen2.5-7B-Instruct}"
TEST_DATA="${TEST_DATA:-val.jsonl}"

python dataset_generation.py --teacher_model "$TEACHER" \
    --num_samples 2800,2200,2000,1600,1400 --output_file train.jsonl

for STUDENT in Qwen/Qwen2.5-1.5B-Instruct meta-llama/Llama-3.2-1B-Instruct; do
    NAME=$(basename "$STUDENT")
    python train_distill.py --teacher_model "$TEACHER" --student_model "$STUDENT" \
        --train_data train.jsonl --output_dir "models/$NAME"
    python inference_eval.py --base_model "models/$NAME" --test_data "$TEST_DATA" \
        --output_predictions "predictions_$NAME.jsonl" --report_file "metrics_$NAME.txt"
done

# Set BASELINES=1 to also score the teacher and the untrained students (for the report).
if [ "$BASELINES" = "1" ]; then
    for MODEL in "$TEACHER" Qwen/Qwen2.5-1.5B-Instruct meta-llama/Llama-3.2-1B-Instruct; do
        NAME=$(basename "$MODEL")
        python inference_eval.py --base_model "$MODEL" --test_data "$TEST_DATA" \
            --output_predictions "predictions_base_$NAME.jsonl" --report_file "metrics_base_$NAME.txt"
    done
fi
