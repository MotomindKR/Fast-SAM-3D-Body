from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F

_PIXEL_GRID_CACHE: dict[tuple[str, int, int], tuple[torch.Tensor, torch.Tensor]] = {}
_STACKED_PIXEL_GRID_CACHE: dict[tuple[str, int, int], torch.Tensor] = {}


def _pixel_grid(
    device: torch.device, height: int, width: int
) -> tuple[torch.Tensor, torch.Tensor]:
    key = (str(device), height, width)
    cached = _PIXEL_GRID_CACHE.get(key)
    if cached is None:
        y = torch.arange(height, device=device, dtype=torch.float32)
        x = torch.arange(width, device=device, dtype=torch.float32)
        cached = torch.meshgrid(y, x, indexing="ij")[::-1]
        _PIXEL_GRID_CACHE[key] = cached
    return cached


def _stacked_pixel_grid(
    device: torch.device, height: int, width: int
) -> torch.Tensor:
    """Return a cached ``(H, W, 2)`` float32 grid in ``(x, y)`` order."""

    key = (str(device), height, width)
    cached = _STACKED_PIXEL_GRID_CACHE.get(key)
    if cached is None:
        grid_x, grid_y = _pixel_grid(device, height, width)
        cached = torch.stack((grid_x, grid_y), dim=-1)
        _STACKED_PIXEL_GRID_CACHE[key] = cached
    return cached


def prepare_batch_gpu(
    image: np.ndarray | torch.Tensor,
    boxes_xyxy: np.ndarray | torch.Tensor,
    camera_intrinsics: torch.Tensor,
    *,
    output_size: Sequence[int] = (512, 512),
    padding: float = 1.25,
    device: str | torch.device = "cuda",
) -> dict[str, torch.Tensor]:
    """Prepare all person crops in one GPU operation.

    This is the GPU equivalent of ``prepare_batch`` with GetBBoxCenterScale,
    TopdownAffine, and ToTensor for the no-mask inference path.
    """

    device = torch.device(device)
    out_h, out_w = int(output_size[0]), int(output_size[1])
    if isinstance(image, np.ndarray):
        image_tensor = torch.from_numpy(np.ascontiguousarray(image)).to(device)
    else:
        image_tensor = image.to(device)
    if image_tensor.ndim == 3:
        if image_tensor.shape[-1] == 3:
            image_tensor = image_tensor.permute(2, 0, 1)
        if image_tensor.shape[0] != 3:
            raise ValueError(f"Expected three image channels, got {image_tensor.shape}")
        full_image = image_tensor
        image_batch = image_tensor.unsqueeze(0)
    elif image_tensor.ndim == 4:
        if image_tensor.shape[-1] == 3:
            image_tensor = image_tensor.permute(0, 3, 1, 2)
        if image_tensor.shape[1] != 3:
            raise ValueError(f"Expected three image channels, got {image_tensor.shape}")
        full_image = image_tensor
        image_batch = image_tensor
    else:
        raise ValueError(
            f"Expected HWC, CHW, NHWC, or NCHW image input, got {image_tensor.shape}"
        )

    _, _, image_h, image_w = image_batch.shape
    boxes = torch.as_tensor(boxes_xyxy, dtype=torch.float32, device=device)
    if boxes.ndim != 2 or boxes.shape[1] != 4:
        raise ValueError(f"Expected boxes shaped (N,4), got {boxes.shape}")
    count = boxes.shape[0]
    if image_batch.shape[0] == 1:
        sampling_images = image_batch.expand(count, -1, -1, -1)
    elif image_batch.shape[0] == count:
        sampling_images = image_batch
    else:
        raise ValueError(
            f"Expected one image or one image per box; got {image_batch.shape[0]} "
            f"images and {count} boxes"
        )

    x1, y1, x2, y2 = boxes.unbind(dim=1)
    center_x = (x1 + x2) * 0.5
    center_y = (y1 + y2) * 0.5
    width = (x2 - x1) * padding
    height = (y2 - y1) * padding

    # TopdownAffine first expands to its 0.75 prior and then to the square
    # model input. For a square target this reduces to the larger dimension.
    prior_aspect = 0.75
    prior_width = torch.where(
        width > height * prior_aspect, width, height * prior_aspect
    )
    prior_height = torch.where(
        width > height * prior_aspect, width / prior_aspect, height
    )
    crop_size = torch.maximum(prior_width, prior_height)

    base_x, base_y = _pixel_grid(device, out_h, out_w)
    base_x = base_x.unsqueeze(0)
    base_y = base_y.unsqueeze(0)
    crop = crop_size[:, None, None]
    source_x = base_x * (crop / out_w) + center_x[:, None, None] - crop * 0.5
    source_y = base_y * (crop / out_h) + center_y[:, None, None] - crop * 0.5
    norm_x = 2.0 * (source_x + 0.5) / image_w - 1.0
    norm_y = 2.0 * (source_y + 0.5) / image_h - 1.0
    grid = torch.stack((norm_x, norm_y), dim=-1)

    image_batch_float = sampling_images.float()
    crops = F.grid_sample(
        image_batch_float,
        grid,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=False,
    )
    crops = (crops * (1.0 / 255.0)).clamp_(0.0, 1.0)

    affine = torch.zeros(count, 2, 3, dtype=torch.float32, device=device)
    affine[:, 0, 0] = out_w / crop_size
    affine[:, 1, 1] = out_h / crop_size
    affine[:, 0, 2] = -center_x * out_w / crop_size + out_w * 0.5
    affine[:, 1, 2] = -center_y * out_h / crop_size + out_h * 0.5
    centers = torch.stack((center_x, center_y), dim=-1)
    scales = torch.stack((crop_size, crop_size), dim=-1)

    image_size = torch.tensor(
        [out_w, out_h], dtype=torch.float32, device=device
    ).expand(count, -1)
    original_size = torch.tensor(
        [image_w, image_h], dtype=torch.float32, device=device
    ).expand(count, -1)
    return {
        "_full_image_gpu": full_image,
        "img": crops.unsqueeze(0),
        "img_size": image_size.unsqueeze(0),
        "ori_img_size": original_size.unsqueeze(0),
        "bbox_center": centers.unsqueeze(0),
        "bbox_scale": scales.unsqueeze(0),
        "bbox": boxes.unsqueeze(0),
        "affine_trans": affine.unsqueeze(0),
        "mask": torch.zeros(
            1, count, 1, out_h, out_w, dtype=torch.float32, device=device
        ),
        "mask_score": torch.zeros(1, count, dtype=torch.float32, device=device),
        "person_valid": torch.ones(1, count, dtype=torch.float32, device=device),
        "cam_int": camera_intrinsics.to(device=device, dtype=torch.float32),
    }
