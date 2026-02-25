import os
import json
import torch
import numpy as np
from typing import Dict, Tuple, Optional


def load_camera_parameters(camera_params_path) -> Optional[Dict[str, float]]:
    if camera_params_path is None:
        return None

    if isinstance(camera_params_path, np.ndarray):
        return {"fx": camera_params_path[0][0], "fy": camera_params_path[1][1], "cx": camera_params_path[0][2], "cy": camera_params_path[1][2]}
    
    if not os.path.isfile(camera_params_path):
        return None

    _, ext = os.path.splitext(camera_params_path)
    ext = ext.lower()

    try:
        # ---------- JSON ----------
        if ext == ".json":
            with open(camera_params_path, "r") as f:
                params = json.load(f)

            intrinsics = np.asarray(params["intrinsics"], dtype=float)
            if intrinsics.shape == (4, 4):
                intrinsics = intrinsics[:3, :3]

        # ---------- TXT ----------
        elif ext == ".txt":
            with open(camera_params_path, "r") as f:
                rows = [
                    [float(x) for x in line.strip().split()]
                    for line in f if line.strip()
                ]

            intrinsics = np.asarray(rows, dtype=float)
            if intrinsics.shape == (4, 4):
                intrinsics = intrinsics[:3, :3]
            elif intrinsics.shape != (3, 3):
                return None

        else:
            raise ValueError(f"Unsupported camera parameters file extension: {ext}")

        fx = intrinsics[0, 0]
        fy = intrinsics[1, 1]
        cx = intrinsics[0, 2]
        cy = intrinsics[1, 2]

        return {"fx": fx, "fy": fy, "cx": cx, "cy": cy}

    except Exception:
        return None


def generate_camera_aware_position_encoding_grid(
    height: int,
    width: int,
    camera_params: Dict,
    device: str = "cpu",
) -> torch.Tensor:
    """Generate a grid of position embeddings based on camera parameters.

    Args:
        height: Image height.
        width: Image width.
        camera_params: Dictionary containing camera parameters
                       (expects keys: 'fx', 'fy', 'cx', 'cy').
        device: Device to place the tensor on.

    Returns:
        Tensor of shape (height, width, 4) containing camera-aware position
        encodings: [x, y, fx, fy] for every (v, u) pixel.
    """
    # If no camera parameters, return a default zero grid
    if camera_params is None:
        return torch.zeros((height, width, 4), device=device)

    # Create coordinate grids
    v, u = torch.meshgrid(
        torch.arange(height, device=device),
        torch.arange(width, device=device),
        indexing="ij",
    )

    # Convert to float for arithmetic
    u = u.float()
    v = v.float()

    # Calculate normalized ray directions
    x = (u - camera_params["cx"]) / 100
    y = (v - camera_params["cy"]) / 100

    # ---------------- New contiguous block: append fx, fy ---------------- #
    fx_grid = torch.full_like(x, camera_params["fx"] / 100)  # shape (H, W)
    fy_grid = torch.full_like(y, camera_params["fy"] / 100)  # shape (H, W)
    # --------------------------------------------------------------------- #

    # Stack into a single (H, W, 4) tensor
    grid = torch.stack([x, y, fx_grid, fy_grid], dim=-1)

    return grid