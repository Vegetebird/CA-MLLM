# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import torch
import torch.nn.functional as F
import random
from PIL import Image
from torchvision import transforms as TF
import numpy as np
import copy

def load_and_preprocess_images(image_path_list, mode="crop", target_size=518, cam_intrinsics=None):
    """
    A quick start function to load and preprocess images for model input.
    This assumes the images should have the same shape for easier batching, but our model can also work well with different shapes.

    Args:
        image_path_list (list): List of paths to image files
        mode (str, optional): Preprocessing mode, either "crop" or "pad".
                             - "crop" (default): Sets width to 518px and center crops height if needed.
                             - "pad": Preserves all pixels by making the largest dimension 518px
                               and padding the smaller dimension to reach a square shape.

    Returns:
        torch.Tensor: Batched tensor of preprocessed images with shape (N, 3, H, W)

    Raises:
        ValueError: If the input list is empty or if mode is invalid

    Notes:
        - Images with different dimensions will be padded with white (value=1.0)
        - A warning is printed when images have different shapes
        - When mode="crop": The function ensures width=518px while maintaining aspect ratio
          and height is center-cropped if larger than 518px
        - When mode="pad": The function ensures the largest dimension is 518px while maintaining aspect ratio
          and the smaller dimension is padded to reach a square shape (518x518)
        - Dimensions are adjusted to be divisible by 14 for compatibility with model requirements
    """
    # Check for empty list
    if len(image_path_list) == 0:
        raise ValueError("At least 1 image is required")

    # Validate mode
    if mode not in ["crop", "pad"]:
        raise ValueError("Mode must be either 'crop' or 'pad'")

    images = []
    shapes = set()
    to_tensor = TF.ToTensor()

    updated_intrinsics = []

    # First process all images and collect their shapes
    for idx, image_path in enumerate(image_path_list):

        # Open image
        if isinstance(image_path, str):
            img = Image.open(image_path)
        elif isinstance(image_path, Image.Image):
            img = image_path
        else:
            raise NotImplementedError(f"Unsupported image type: {type(image_path)}")

        # If there's an alpha channel, blend onto white background:
        if img.mode == "RGBA":
            # Create white background
            background = Image.new("RGBA", img.size, (255, 255, 255, 255))
            # Alpha composite onto the white background
            img = Image.alpha_composite(background, img)

        # Now convert to "RGB" (this step assigns white for transparent areas)
        img = img.convert("RGB")

        width, height = img.size

        if mode == "pad":
            # Make the largest dimension 518px while maintaining aspect ratio
            if width >= height:
                new_width = target_size
                new_height = round(height * (new_width / width) / 14) * 14  # Make divisible by 14
            else:
                new_height = target_size
                new_width = round(width * (new_height / height) / 14) * 14  # Make divisible by 14
        else:  # mode == "crop"
            # Original behavior: set width to 518px
            new_width = target_size
            # Calculate height maintaining aspect ratio, divisible by 14
            new_height = round(height * (new_width / width) / 14) * 14


        # ---------- Handle camera intrinsics ----------
        if cam_intrinsics is not None:
            K = copy.deepcopy(cam_intrinsics) if isinstance(cam_intrinsics, dict) else copy.deepcopy(cam_intrinsics[idx])
            K = {k: float(v) for k, v in K.items()}
            sx, sy = new_width / width, new_height / height
            K["fx"] *= sx
            K["fy"] *= sy
            K["cx"] *= sx
            K["cy"] *= sy
        else:
            K = None
        # ----------------------------------------------


        # Resize with new dimensions (width, height)
        img = img.resize((new_width, new_height), Image.Resampling.BICUBIC)
        img = to_tensor(img)  # Convert to tensor (0, 1)

        # Center crop height if it's larger than 518 (only in crop mode)
        if mode == "crop" and new_height > target_size:
            start_y = (new_height - target_size) // 2
            if cam_intrinsics is not None:
                K["cy"] -= start_y
            img = img[:, start_y : start_y + target_size, :]

        # For pad mode, pad to make a square of target_size x target_size
        if mode == "pad":
            h_padding = target_size - img.shape[1]
            w_padding = target_size - img.shape[2]

            if h_padding > 0 or w_padding > 0:
                pad_top = h_padding // 2
                pad_bottom = h_padding - pad_top
                pad_left = w_padding // 2
                pad_right = w_padding - pad_left

                if cam_intrinsics is not None:
                    K["cx"] += pad_left
                    K["cy"] += pad_top
                
                # Pad with white (value=1.0)
                img = torch.nn.functional.pad(
                    img, (pad_left, pad_right, pad_top, pad_bottom), mode="constant", value=1.0
                )
        
        if cam_intrinsics is not None:
            updated_intrinsics.append(K)
        
        shapes.add((img.shape[1], img.shape[2]))
        images.append(img)

    # Currently, this function only support one image as input.
    if len(shapes) > 1:
        raise NotImplementedError

    images = torch.stack(images)  # concatenate images

    # Ensure correct shape when single image
    if len(image_path_list) == 1:
        # Verify shape is (1, C, H, W)
        if images.dim() == 3:
            images = images.unsqueeze(0)

    if cam_intrinsics is not None:
        return images, updated_intrinsics   # (N, 3, H, W), list[dict]
    else:
        return images, None


def augment_image_and_intrinsics(
    img: torch.Tensor, 
    K: dict | None,
    scale: float,
    dx: int,
    dy: int,
    fill: float = 0.0
) -> tuple[torch.Tensor, dict | None]:
    if scale == 1.0  and  dx == 0  and  dy == 0:
        return img, K

    C, H, W = img.shape
    assert W == 518

    new_h, new_w = int(round(H * scale)), int(round(W * scale))
    img_scaled = F.interpolate(
        img.unsqueeze(0), size=(new_h, new_w),
        mode="bilinear", align_corners=False
    )[0]

    K_aug = copy.deepcopy(K) if K is not None else None
    if K_aug is not None:
        K_aug["fx"] *= scale
        K_aug["fy"] *= scale
        K_aug["cx"] *= scale
        K_aug["cy"] *= scale

    if new_h >= H and new_w >= W:
        top, left = (new_h - H) // 2, (new_w - W) // 2
        img_processed = img_scaled[:, top:top+H, left:left+W]
        if K_aug is not None:
            K_aug["cx"] -= left
            K_aug["cy"] -= top
    else:
        pad_top  = (H - new_h) // 2
        pad_bot  = H - new_h - pad_top
        pad_left = (W - new_w) // 2
        pad_right= W - new_w - pad_left
        img_processed = F.pad(
            img_scaled, (pad_left, pad_right, pad_top, pad_bot),
            value=fill
        )
        if K_aug is not None:
            K_aug["cx"] += pad_left
            K_aug["cy"] += pad_top

    if dx or dy:
        pad_left  = max(dx, 0)
        pad_right = max(-dx, 0)
        pad_top   = max(dy, 0)
        pad_bot   = max(-dy, 0)

        img_shift = F.pad(
            img_processed,
            (pad_left, pad_right, pad_top, pad_bot),
            value=fill
        )
        x0 = 0 if dx >= 0 else -dx
        y0 = 0 if dy >= 0 else -dy
        img_processed = img_shift[:, y0:y0+H, x0:x0+W]

        if K_aug is not None:
            K_aug["cx"] += dx
            K_aug["cy"] += dy

    img_processed = img_processed.clamp_(0.0, 1.0)
    return img_processed, K_aug


def prepare_image_inputs(image, image_processor, cam_intrinsics=None, scale=1.0, dx=0, dy=0):

    images, updated_cam_intrinsics = load_and_preprocess_images([image], cam_intrinsics=cam_intrinsics)
    
    if updated_cam_intrinsics:
        images, updated_cam_intrinsics = augment_image_and_intrinsics(images[0], updated_cam_intrinsics[0], scale=scale, dx=dx, dy=dy)
        images = images.unsqueeze(0)
        updated_cam_intrinsics = [updated_cam_intrinsics]

    geometry_encoder_inputs = copy.deepcopy(images[0])
    updated_cam_intrinsics = copy.deepcopy(updated_cam_intrinsics[0]) if updated_cam_intrinsics else None

    merge_size: int = getattr(image_processor, "merge_size")
    patch_size: int = getattr(image_processor, "patch_size")
    _, height, width = images[0].shape

    if width % (patch_size * merge_size) > 0:
        width = width - (width % (patch_size * merge_size))
    if height % (patch_size * merge_size) > 0:
        height = height - (height % (patch_size * merge_size))

    images = images[:,:, :height, :width]
    visual_processed = image_processor(images, return_tensors="pt", do_rescale=False)
    image_tensor = visual_processed["pixel_values"]
    grid_thw = visual_processed["image_grid_thw"]

    # ========================== Generate camera intrinsics ==========================
    if updated_cam_intrinsics is not None:
        K = torch.tensor([[updated_cam_intrinsics['fx'], 0, updated_cam_intrinsics['cx']],
                          [0, updated_cam_intrinsics['fy'], updated_cam_intrinsics['cy']],
                          [0, 0, 1]], dtype=torch.float32)
    else:
        K = torch.tensor([[torch.nan, 0, torch.nan],
                          [0, torch.nan, torch.nan],
                          [0, 0, 1]], dtype=torch.float32)
    # ================================================================================

    return {
        "pixel_values": image_tensor,
        "image_grid_thw": grid_thw[0],
        "geometry_encoder_inputs": geometry_encoder_inputs,
        "K": K,
    }