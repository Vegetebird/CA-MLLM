set -e
export LMMS_EVAL_LAUNCHER="accelerate"
export CUDA_VISIBLE_DEVICES="0,1,2,3,4,5,6,7"

export NCCL_NVLS_ENABLE=0
model_path=./data/models/spatial_reasoning

benchmarks=(
    "vsibench"
    "cvbench"
    "blink_spatial"
    sparbench
)

for benchmark in "${benchmarks[@]}"; do
    accelerate launch --num_processes=8 -m lmms_eval \
        --model ca_mllm \
        --model_args pretrained=$model_path,use_flash_attention_2=true,max_num_frames=32,max_length=12800 \
        --tasks ${benchmark} \
        --batch_size 1 \
        --output_path $model_path \
        2>&1 | tee $model_path/test_${benchmark}.log
done




