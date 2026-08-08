# Copyright (c) Meta Platforms, Inc. and affiliates.
"""
TensorRT wrapper for DINOv3 Backbone.

Usage:
    from sam_3d_body.models.backbones.dinov3_tensorrt import TRTDinov3Backbone

    backbone = TRTDinov3Backbone(engine_path="path/to/backbone.engine")
    output = backbone(input_tensor)
"""

import os
import torch
from torch import nn

from sam_3d_body.utils.tensorrt_manifest import (
    load_engine_manifest,
    validate_backbone_manifest,
)


class TRTDinov3Backbone(nn.Module):
    """
    TensorRT inference wrapper for DINOv3 backbone.

    This class provides a drop-in replacement for the PyTorch DINOv3 backbone
    using a pre-built TensorRT engine for faster inference.
    """

    def __init__(
        self,
        engine_path: str,
        embed_dim: int = 1280,
        patch_size: int = 16,
        output_size: tuple = (32, 32),
    ):
        """
        Args:
            engine_path: Path to TensorRT engine file
            embed_dim: Feature embedding dimension (default: 1280 for dinov3_vith16plus)
            patch_size: Patch size of the ViT model
            output_size: Spatial size of output feature map (H', W')
        """
        super().__init__()

        if not os.path.exists(engine_path):
            raise FileNotFoundError(f"TensorRT engine not found: {engine_path}")

        self.engine_path = engine_path
        self.embed_dim = embed_dim
        self.embed_dims = embed_dim  # Alias for compatibility
        self.patch_size = patch_size
        self.output_size = output_size

        # Lazy initialization - engine loaded on first forward
        self._engine = None
        self._context = None
        self._initialized = False
        self._persistent_buffers = os.environ.get("TRT_PERSISTENT_BUFFERS", "0") == "1"
        self._dedicated_stream_enabled = os.environ.get("TRT_DEDICATED_STREAM", "0") == "1"
        self._buffer_cache = {}
        self._execution_stream = None
        self._active_profile_index = 0
        self._profile_shapes = []
        manifest = load_engine_manifest(engine_path)
        if manifest is not None:
            validate_backbone_manifest(
                engine_path,
                manifest,
                image_size=(output_size[0] * patch_size, output_size[1] * patch_size),
                embed_dim=embed_dim,
                output_size=output_size,
            )

    def _init_engine(self):
        """Initialize TensorRT engine (lazy loading)."""
        if self._initialized:
            return

        try:
            import tensorrt as trt
        except ImportError:
            raise ImportError(
                "TensorRT is required for TRTDinov3Backbone. "
                "Install with: pip install tensorrt"
            )

        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)

        print(f"[TRTDinov3Backbone] Loading engine from: {self.engine_path}")
        with open(self.engine_path, "rb") as f:
            self._engine = self.runtime.deserialize_cuda_engine(f.read())

        self._context = self._engine.create_execution_context()

        # Get binding names
        self.input_name = "input"
        self.output_name = "output"
        self._profile_shapes = [
            tuple(
                tuple(int(dimension) for dimension in shape)
                for shape in self._engine.get_tensor_profile_shape(
                    self.input_name, profile_index
                )
            )
            for profile_index in range(self._engine.num_optimization_profiles)
        ]
        expected_spatial_shape = (
            self.output_size[0] * self.patch_size,
            self.output_size[1] * self.patch_size,
        )
        for minimum, optimum, maximum in self._profile_shapes:
            for shape in (minimum, optimum, maximum):
                if tuple(shape[1:]) != (3, *expected_spatial_shape):
                    raise RuntimeError(
                        f"TensorRT engine input shape {shape} does not match "
                        f"configured shape {(3, *expected_spatial_shape)}"
                    )
        declared_output_shape = tuple(
            int(value) for value in self._engine.get_tensor_shape(self.output_name)
        )
        if declared_output_shape[1:] != (self.embed_dim, *self.output_size):
            raise RuntimeError(
                f"TensorRT engine output shape {declared_output_shape} does not "
                f"match {(-1, self.embed_dim, *self.output_size)}"
            )

        if self._dedicated_stream_enabled:
            self._execution_stream = torch.cuda.Stream()

        self._initialized = True
        print(f"[TRTDinov3Backbone] Engine loaded successfully")

    def _select_profile(self, input_shape: tuple[int, ...]) -> int:
        """Choose the closest optimization profile that accepts ``input_shape``."""

        candidates = []
        for profile_index, (minimum, optimum, maximum) in enumerate(
            self._profile_shapes
        ):
            if all(
                lower <= actual <= upper
                for actual, lower, upper in zip(input_shape, minimum, maximum)
            ):
                distance = sum(
                    abs(actual - preferred)
                    for actual, preferred in zip(input_shape, optimum)
                )
                candidates.append((distance, profile_index))
        if not candidates:
            descriptions = ", ".join(
                f"{index}: min={minimum}, opt={optimum}, max={maximum}"
                for index, (minimum, optimum, maximum) in enumerate(
                    self._profile_shapes
                )
            )
            raise RuntimeError(
                f"No TensorRT optimization profile accepts input {input_shape}; "
                f"available profiles: {descriptions}"
            )
        return min(candidates)[1]

    def forward(self, x, extra_embed=None):
        """
        Run TensorRT inference.

        Args:
            x: [B, 3, H, W] input tensor (any dtype, will be converted to FP16)
            extra_embed: Not supported in TensorRT mode (ignored)

        Returns:
            output: [B, C, H', W'] feature map (FP16, same as PyTorch backbone output)
        """
        if extra_embed is not None:
            raise NotImplementedError("extra_embed is not supported in TensorRT mode")

        # Lazy init
        if not self._initialized:
            self._init_engine()

        current_stream = torch.cuda.current_stream(x.device)
        execution_stream = self._execution_stream or current_stream
        if self._execution_stream is not None:
            execution_stream.wait_stream(current_stream)

        input_shape = tuple(x.shape)
        profile_index = self._select_profile(input_shape)
        if profile_index != self._active_profile_index:
            succeeded = self._context.set_optimization_profile_async(
                profile_index, execution_stream.cuda_stream
            )
            if not succeeded:
                raise RuntimeError(
                    f"TensorRT could not activate optimization profile {profile_index}"
                )
            self._active_profile_index = profile_index

        self._context.set_input_shape(self.input_name, input_shape)
        output_shape = tuple(self._context.get_tensor_shape(self.output_name))
        if any(dimension < 0 for dimension in output_shape):
            raise RuntimeError(f"TensorRT returned unresolved output shape: {output_shape}")

        with torch.cuda.stream(execution_stream):
            if self._persistent_buffers:
                cache_key = (tuple(x.shape), output_shape, x.device)
                buffers = self._buffer_cache.get(cache_key)
                if buffers is None:
                    buffers = (
                        torch.empty(tuple(x.shape), device=x.device, dtype=torch.float16),
                        torch.empty(output_shape, device=x.device, dtype=torch.float16),
                    )
                    self._buffer_cache[cache_key] = buffers
                x_fp16, output = buffers
                x_fp16.copy_(x, non_blocking=True)
            else:
                x_fp16 = x.to(dtype=torch.float16).contiguous()
                output = torch.empty(output_shape, device=x.device, dtype=torch.float16)

            self._context.set_tensor_address(self.input_name, x_fp16.data_ptr())
            self._context.set_tensor_address(self.output_name, output.data_ptr())
            succeeded = self._context.execute_async_v3(execution_stream.cuda_stream)
            if not succeeded:
                raise RuntimeError("TensorRT DINOv3 execution failed")

        if self._execution_stream is not None:
            current_stream.wait_stream(execution_stream)

        return output

    def get_layer_depth(self, param_name: str, prefix: str = "encoder."):
        """
        Get layer depth - returns a dummy value since TensorRT is opaque.

        This method exists for API compatibility with the PyTorch backbone.
        """
        # Return a reasonable default
        return 0, 1


def create_tensorrt_backbone(
    engine_path: str = None,
    checkpoint_dir: str = None,
    name: str = "dinov3_vith16plus",
    **kwargs
):
    """
    Factory function to create TensorRT backbone.

    Args:
        engine_path: Direct path to .engine file
        checkpoint_dir: Directory containing backbone_trt/backbone_dinov3_fp16.engine
        name: Backbone name (used to determine embed_dim and patch_size)

    Returns:
        TRTDinov3Backbone instance
    """
    # Determine engine path
    if engine_path is None:
        if checkpoint_dir is None:
            checkpoint_dir = "./checkpoints/sam-3d-body-dinov3"
        engine_path = os.path.join(checkpoint_dir, "backbone_trt", "backbone_dinov3_fp16.engine")

    # Determine model params based on name
    model_configs = {
        "dinov3_vith16plus": {"embed_dim": 1280, "patch_size": 16},
        "dinov3_vith16": {"embed_dim": 1280, "patch_size": 16},
        "dinov3_vitl16": {"embed_dim": 1024, "patch_size": 16},
        "dinov3_vitb16": {"embed_dim": 768, "patch_size": 16},
        "dinov3_vits16": {"embed_dim": 384, "patch_size": 16},
        "dinov3_vits16plus": {"embed_dim": 384, "patch_size": 16},
        "dinov3_vit7b": {"embed_dim": 1536, "patch_size": 16},
    }

    config = model_configs.get(name, {"embed_dim": 1280, "patch_size": 16})

    # Calculate output size based on default 512x512 input
    image_size = kwargs.get("image_size", (512, 512))
    output_size = (image_size[0] // config["patch_size"], image_size[1] // config["patch_size"])

    return TRTDinov3Backbone(
        engine_path=engine_path,
        embed_dim=config["embed_dim"],
        patch_size=config["patch_size"],
        output_size=output_size,
    )
