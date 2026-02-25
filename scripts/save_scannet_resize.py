import math
import torch
import torch.nn as nn
from IPython import embed
import torch.nn.functional as F
import copy
import os
import sys
import json
import copy
import torch
import base64
from PIL import Image
import numpy as np
from torchvision import transforms

def augment_image_and_intrinsics(
    img: torch.Tensor,
    scale: float,
    fill: float = 0.0
):
    C, H, W = img.shape

    new_h, new_w = int(round(H * scale)), int(round(W * scale))

    img_scaled = F.interpolate(
        img.unsqueeze(0), size=(new_h, new_w),
        mode="bilinear", align_corners=False
    )[0]

    if new_h >= H and new_w >= W:
        top, left = (new_h - H) // 2, (new_w - W) // 2
        img_processed = img_scaled[:, top:top+H, left:left+W]
    else:
        pad_top  = (H - new_h) // 2
        pad_bot  = H - new_h - pad_top
        pad_left = (W - new_w) // 2
        pad_right= W - new_w - pad_left

        img_processed = F.pad(
            img_scaled, (pad_left, pad_right, pad_top, pad_bot),
            value=fill
        )

    img_processed = img_processed.clamp_(0.0, 1.0)

    return img_processed

if __name__ == '__main__':        
    scannet_dir = './data/media/scannet/posed_images'
    save_dir = './data/media'

    os.makedirs(save_dir, exist_ok=True)
    to_tensor = transforms.ToTensor()
    to_pil = transforms.ToPILImage()

    scales = [0.5, 0.6, 0.7, 0.8, 0.9, 1.1, 1.2, 1.3, 1.4, 1.5]

    for root, _, files in os.walk(scannet_dir):
        for fname in files:
            if not fname.lower().endswith(('.jpg')):
                continue

            image_path = os.path.join(root, fname)
            img_rel_path = os.path.relpath(image_path, os.path.abspath(os.path.join(scannet_dir, "..")))
            print(img_rel_path)

            img_tensor = to_tensor(Image.open(image_path).convert("RGB"))

            for scale in scales:
                img_processed = augment_image_and_intrinsics(img_tensor, scale=scale, fill=0.0)

                out_img_path = os.path.join(save_dir, f"scannet_resize_{scale}", img_rel_path)
                os.makedirs(os.path.dirname(out_img_path), exist_ok=True)

                to_pil(img_processed).save(out_img_path)

