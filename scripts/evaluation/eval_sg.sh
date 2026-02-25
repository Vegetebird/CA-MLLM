set -e
export LMMS_EVAL_LAUNCHER="accelerate"
export CUDA_VISIBLE_DEVICES="0,1,2,3,4,5,6,7"

export NCCL_NVLS_ENABLE=0
model_path=./data/models/spatial_grounded

benchmarks=(
    "scannet_4frames"
    "scannet_4frames_resize_0_5"
    "scannet_4frames_resize_0_6"
    "scannet_4frames_resize_0_7"
    "scannet_4frames_resize_0_8"
    "scannet_4frames_resize_0_9"
    "scannet_4frames_resize_1_1"
    "scannet_4frames_resize_1_2"
    "scannet_4frames_resize_1_3"
    "scannet_4frames_resize_1_4"
    "scannet_4frames_resize_1_5"
    "scannet_1frames"
    "scannet_resize_0_5"
    "scannet_resize_0_6"
    "scannet_resize_0_7"
    "scannet_resize_0_8"
    "scannet_resize_0_9"
    "scannet_resize_1_1"
    "scannet_resize_1_2"
    "scannet_resize_1_3"
    "scannet_resize_1_4"
    "scannet_resize_1_5"
    "scanrefer"
    "scanrefer_resize_0_5"
    "scanrefer_resize_0_6"
    "scanrefer_resize_0_7"
    "scanrefer_resize_0_8"
    "scanrefer_resize_0_9"
    "scanrefer_resize_1_1"
    "scanrefer_resize_1_2"
    "scanrefer_resize_1_3"
    "scanrefer_resize_1_4"
    "scanrefer_resize_1_5"
)

for benchmark in "${benchmarks[@]}"; do
    model_args_str="pretrained=$model_path,use_flash_attention_2=true,max_num_frames=32,max_length=12800"
    if [[ "$benchmark" == scanrefer* ]]; then
        model_args_str="${model_args_str},add_frame_index=true"
    fi
    accelerate launch --num_processes=8  --main_process_port 29581 -m lmms_eval \
        --model ca_mllm \
        --model_args "$model_args_str" \
        --tasks ${benchmark} \
        --batch_size 1 \
        --log_samples_suffix ca_mllm \
        --log_samples \
        --output_path $model_path \
        2>&1 | tee $model_path/test_$benchmark.log
done
