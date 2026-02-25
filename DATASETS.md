# 📂 Data Preparation

We provide the **training/evaluation annotation files** and **model checkpoints** on [here](https://huggingface.co/Vegetebird/CA-MLLM).

For the raw images and videos, please download them from their respective official sources listed below. Please download the **Training Datasets** to `./data/media`.

## 🗃️ Datasets

We use the following datasets for training and evaluation.

- **ScanNet**: [Download](https://huggingface.co/datasets/zd11024/Video-3D-LLM_data/tree/main)
- **ARKitScenes**: [Download](https://github.com/apple/ARKitScenes)
- **Matterport3D**: [Download](https://github.com/niessner/Matterport)
- **3RScan**: [Download](https://huggingface.co/Vegetebird/CA-MLLM)
- **SUN RGB-D**: [Download](https://github.com/facebookresearch/omni3d/blob/main/DATA.md)
- **Objectron**: [Download](https://github.com/facebookresearch/omni3d/blob/main/DATA.md)
- **LLaVA-Hound split of LLaVA-Video-178k**: [Download](https://huggingface.co/datasets/ShareGPTVideo/train_video_and_instruction/tree/main/train_300k)
- **SPAR**: [Download](https://huggingface.co/datasets/jasonzhango/SPAR-7M)

## ⚙️ Data Preprocessing

To generate resized ScanNet images for evaluation, please run:

```bash
python scripts/save_scannet_resize.py
```

This script will read images from `./data/media/scannet` and save the resized versions to `./data/media/scannet_resize_{scale}` with scales `[0.5, 0.6, 0.7, 0.8, 0.9, 1.1, 1.2, 1.3, 1.4, 1.5]`.

## 🧩 Pre-trained Weights

For the pre-trained weights, please download them from their official sources and place them under `./data/weights/`:

- **Qwen2.5-VL-3B-Instruct**: [Download](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct)
- **VGGT-1B**: [Download](https://huggingface.co/facebook/VGGT-1B)
- **unidepth-v2-vitb14**: [Download](https://huggingface.co/lpiccinelli/unidepth-v2-vitb14)

## 📁 Directory Structure

Please download the data and organize it as follows:

```text
CA-MLLM/
├── data/
│   ├── evaluation/
│   │   ├── scanrefer/
│   │   │   ├── README.md
│   │   │   └── scanrefer_val_32frames.json
│   │   ├── scanrefer_resize/
│   │   │   ├── README.md
│   │   │   ├── scanrefer_val_32frames_scale_0.5.json
│   │   │   ├── scanrefer_val_32frames_scale_0.6.json
│   │   │   ├── scanrefer_val_32frames_scale_0.7.json
│   │   │   ├── scanrefer_val_32frames_scale_0.8.json
│   │   │   ├── scanrefer_val_32frames_scale_0.9.json
│   │   │   ├── scanrefer_val_32frames_scale_1.1.json
│   │   │   ├── scanrefer_val_32frames_scale_1.2.json
│   │   │   ├── scanrefer_val_32frames_scale_1.3.json
│   │   │   ├── scanrefer_val_32frames_scale_1.4.json
│   │   │   └── scanrefer_val_32frames_scale_1.5.json
│   │   ├── sparbench_rgbd/
│   │   │   ├── test-00000-of-00004.parquet
│   │   │   ├── test-00001-of-00004.parquet
│   │   │   ├── test-00002-of-00004.parquet
│   │   │   └── test-00003-of-00004.parquet
│   │   └── threedod/
│   │       ├── README.md
│   │       ├── scannet/
│   │       │   ├── embodiedscan_video3dod_bycategory_scannet_1frames_5videosperscene_0interval_val_mini.json
│   │       │   └── embodiedscan_video3dod_bycategory_scannet_4frames_5videosperscene_0interval_val.json
│   │       ├── scannet_4frames_resize/
│   │       │   ├── embodiedscan_video3dod_bycategory_scannet_4frames_5videosperscene_0interval_val_scale_0.5.json
│   │       │   ├── embodiedscan_video3dod_bycategory_scannet_4frames_5videosperscene_0interval_val_scale_0.6.json
│   │       │   ├── embodiedscan_video3dod_bycategory_scannet_4frames_5videosperscene_0interval_val_scale_0.7.json
│   │       │   ├── embodiedscan_video3dod_bycategory_scannet_4frames_5videosperscene_0interval_val_scale_0.8.json
│   │       │   ├── embodiedscan_video3dod_bycategory_scannet_4frames_5videosperscene_0interval_val_scale_0.9.json
│   │       │   ├── embodiedscan_video3dod_bycategory_scannet_4frames_5videosperscene_0interval_val_scale_1.1.json
│   │       │   ├── embodiedscan_video3dod_bycategory_scannet_4frames_5videosperscene_0interval_val_scale_1.2.json
│   │       │   ├── embodiedscan_video3dod_bycategory_scannet_4frames_5videosperscene_0interval_val_scale_1.3.json
│   │       │   ├── embodiedscan_video3dod_bycategory_scannet_4frames_5videosperscene_0interval_val_scale_1.4.json
│   │       │   └── embodiedscan_video3dod_bycategory_scannet_4frames_5videosperscene_0interval_val_scale_1.5.json
│   │       └── scannet_resize/
│   │           ├── embodiedscan_video3dod_bycategory_scannet_1frames_5videosperscene_0interval_val_mini_scale_0.5.json
│   │           ├── embodiedscan_video3dod_bycategory_scannet_1frames_5videosperscene_0interval_val_mini_scale_0.6.json
│   │           ├── embodiedscan_video3dod_bycategory_scannet_1frames_5videosperscene_0interval_val_mini_scale_0.7.json
│   │           ├── embodiedscan_video3dod_bycategory_scannet_1frames_5videosperscene_0interval_val_mini_scale_0.8.json
│   │           ├── embodiedscan_video3dod_bycategory_scannet_1frames_5videosperscene_0interval_val_mini_scale_0.9.json
│   │           ├── embodiedscan_video3dod_bycategory_scannet_1frames_5videosperscene_0interval_val_mini_scale_1.1.json
│   │           ├── embodiedscan_video3dod_bycategory_scannet_1frames_5videosperscene_0interval_val_mini_scale_1.2.json
│   │           ├── embodiedscan_video3dod_bycategory_scannet_1frames_5videosperscene_0interval_val_mini_scale_1.3.json
│   │           ├── embodiedscan_video3dod_bycategory_scannet_1frames_5videosperscene_0interval_val_mini_scale_1.4.json
│   │           └── embodiedscan_video3dod_bycategory_scannet_1frames_5videosperscene_0interval_val_mini_scale_1.5.json
│   ├── media/
│   │   ├── 3rscan_rot90_images/
│   │   ├── arkitscenes/
│   │   ├── datasets/
│   │   │   ├── SUNRGBD/
│   │   │   └── objectron/
│   │   ├── llava_hound/
│   │   ├── matterport3d/
│   │   ├── scannet/
│   │   ├── scannet_resize_0.5/
│   │   ├── scannet_resize_0.6/
│   │   ├── scannet_resize_0.7/
│   │   ├── scannet_resize_0.8/
│   │   ├── scannet_resize_0.9/
│   │   ├── scannet_resize_1.1/
│   │   ├── scannet_resize_1.2/
│   │   ├── scannet_resize_1.3/
│   │   ├── scannet_resize_1.4/
│   │   ├── scannet_resize_1.5/
│   │   └── spar/
│   ├── models/
│   │   ├── spatial_grounding/
│   │   └── spatial_reasoning/
│   ├── train/
│   │   ├── Objectron_train_qa.json
│   │   ├── SUNRGBD_train_qa.json
│   │   ├── embodiedscan_video3dod_3rscan_rot90_4frames_100videosperscene_0interval.json
│   │   ├── embodiedscan_video3dod_bycategory_3rscan_rot90_1frames_100videosperscene_0interval.json
│   │   ├── embodiedscan_video3dod_bycategory_arkitscenes_1frames_100videosperscene_0interval.json
│   │   ├── embodiedscan_video3dod_bycategory_arkitscenes_4frames_100videosperscene_0interval.json
│   │   ├── embodiedscan_video3dod_bycategory_matterport3d_1frames_100videosperscene_0interval.json
│   │   ├── embodiedscan_video3dod_bycategory_matterport3d_4frames_100videosperscene_0interval.json
│   │   ├── embodiedscan_video3dod_bycategory_scannet_1frames_100videosperscene_0interval.json
│   │   ├── embodiedscan_video3dod_bycategory_scannet_4frames_100videosperscene_0interval.json
│   │   ├── llava_hound_255k.json
│   │   ├── rxr_11k_with3Dinfo.json
│   │   ├── scan2cap_train_32frames_with_intrinsics.json
│   │   ├── scannet_7799k_with3Dinfo.json
│   │   ├── scannetpp_5941k_with3Dinfo.json
│   │   ├── scanrefer_train_32frames.json
│   │   └── structured3d_2523k_with3Dinfo.json
│   └── weights/
│       ├── Qwen2.5-VL-3B-Instruct/
│       ├── VGGT-1B/
│       └── unidepth-v2-vitb14/
├── ...
```
