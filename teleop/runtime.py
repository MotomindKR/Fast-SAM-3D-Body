from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import logging
import math
import os
from pathlib import Path
import warnings

import numpy as np
import torch

from .pipeline import SkeletonTeleopPipeline
from .tracking import TargetSelection
from .types import SkeletonFrame

MODEL_IMAGE_SIZE_ALIGNMENT = 64
REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True, slots=True)
class TeleopConfig:
    """Configuration for the calibrated, skeletal-only runtime."""

    profile: str = "balanced"
    image_size: int = 512
    repository_root: str | Path | None = None
    model_checkpoint: str | Path = "checkpoints/sam-3d-body-dinov3/model.ckpt"
    mhr_model: str | Path = "checkpoints/sam-3d-body-dinov3/assets/mhr_model.pt"
    yolo_model: str | Path = "checkpoints/yolo/yolo11m-pose.engine"
    backbone_engine: str | Path | None = None
    inference_mode: str = "full"
    output_representation: str = "mhr"
    joint_set: str = "teleop"
    smpl_converter_model: str | Path = (
        "mhr2smpl/experiments/multiview_n30000_e500/best_model.pth"
    )
    smpl_mapping: str | Path = "mhr2smpl/data/mhr2smpl_mapping.npz"
    smpl_sample_indices: str | Path = (
        "mhr2smpl/experiments/multiview_n30000_e500/sample_idx.npy"
    )
    smplx_model: str | Path = "mhr2smpl/data/SMPLX_NEUTRAL.npz"
    smoothing_time_constant_ms: float = 35.0
    bbox_threshold: float = 0.5
    temporal_batch_size: int = 1
    prefetch_detections: bool = False
    person_selection: str = "strict"
    target_init_strategy: str = "center"
    target_max_gap_ms: float = 750.0
    target_max_association_cost: float = 0.65
    target_min_association_margin: float = 0.08

    def __post_init__(self) -> None:
        if self.profile not in ("quality", "balanced", "fast"):
            raise ValueError("profile must be quality, balanced, or fast")
        if self.image_size <= 0 or self.image_size % MODEL_IMAGE_SIZE_ALIGNMENT:
            raise ValueError(
                "image_size must be a positive multiple of "
                f"{MODEL_IMAGE_SIZE_ALIGNMENT}"
            )
        if self.temporal_batch_size not in (1, 2, 3, 4):
            raise ValueError("temporal_batch_size must be 1, 2, 3, or 4")
        if self.inference_mode not in ("full", "body"):
            raise ValueError("inference_mode must be full or body")
        if self.output_representation not in ("mhr", "smplx_body_22"):
            raise ValueError("output_representation must be mhr or smplx_body_22")
        if self.joint_set not in ("teleop", "all"):
            raise ValueError("joint_set must be teleop or all")
        if self.person_selection not in ("strict", "track"):
            raise ValueError("person_selection must be strict or track")
        if self.target_init_strategy not in ("center", "largest", "confidence"):
            raise ValueError("target_init_strategy is invalid")
        if not math.isfinite(self.smoothing_time_constant_ms) or (
            self.smoothing_time_constant_ms < 0
        ):
            raise ValueError("smoothing_time_constant_ms must be non-negative")
        if not math.isfinite(self.bbox_threshold) or not 0 <= self.bbox_threshold <= 1:
            raise ValueError("bbox_threshold must be in [0, 1]")
        if not math.isfinite(self.target_max_gap_ms) or self.target_max_gap_ms <= 0:
            raise ValueError("target_max_gap_ms must be positive")
        if not 0 < self.target_max_association_cost <= 1:
            raise ValueError("target_max_association_cost must be in (0, 1]")
        if not 0 <= self.target_min_association_margin <= 1:
            raise ValueError("target_min_association_margin must be in [0, 1]")


@dataclass(frozen=True, slots=True)
class RuntimePaths:
    repository_root: Path
    model_checkpoint: Path
    mhr_model: Path
    yolo_model: Path
    backbone_engine: Path
    smpl_converter_model: Path
    smpl_mapping: Path
    smpl_sample_indices: Path
    smplx_model: Path


def default_backbone_engine(image_size: int) -> str:
    suffix = "" if image_size == 512 else f"_{image_size}"
    return (
        "checkpoints/sam-3d-body-dinov3/backbone_trt/"
        f"backbone_dinov3{suffix}_fp16.engine"
    )


def default_batched_backbone_engine(image_size: int) -> str:
    suffix = "" if image_size == 512 else f"_{image_size}"
    return (
        "checkpoints/sam-3d-body-dinov3/backbone_trt/"
        f"backbone_dinov3{suffix}_batched_fp16.engine"
    )


def _resolve_path(value: str | Path, root: Path) -> Path:
    path = Path(value).expanduser()
    return (root / path).resolve() if not path.is_absolute() else path.resolve()


def resolve_runtime_paths(config: TeleopConfig) -> RuntimePaths:
    """Resolve runtime assets independently of the consumer's working directory."""

    root = (
        REPOSITORY_ROOT
        if config.repository_root is None
        else Path(config.repository_root).expanduser().resolve()
    )
    backbone = config.backbone_engine
    if backbone is None:
        backbone = (
            default_batched_backbone_engine(config.image_size)
            if config.temporal_batch_size > 1 and config.inference_mode == "full"
            else default_backbone_engine(config.image_size)
        )
    return RuntimePaths(
        repository_root=root,
        model_checkpoint=_resolve_path(config.model_checkpoint, root),
        mhr_model=_resolve_path(config.mhr_model, root),
        yolo_model=_resolve_path(config.yolo_model, root),
        backbone_engine=_resolve_path(backbone, root),
        smpl_converter_model=_resolve_path(config.smpl_converter_model, root),
        smpl_mapping=_resolve_path(config.smpl_mapping, root),
        smpl_sample_indices=_resolve_path(config.smpl_sample_indices, root),
        smplx_model=_resolve_path(config.smplx_model, root),
    )


def configure_profile(
    profile: str, image_size: int, backbone_engine: str | Path
) -> None:
    """Configure import-time model switches before constructing an estimator."""

    if profile not in ("quality", "balanced", "fast"):
        raise ValueError("profile must be quality, balanced, or fast")
    if image_size <= 0 or image_size % MODEL_IMAGE_SIZE_ALIGNMENT:
        raise ValueError(
            f"image_size must be a positive multiple of {MODEL_IMAGE_SIZE_ALIGNMENT}"
        )

    common = {
        "IMG_SIZE": str(image_size),
        "GPU_BODY_PREP": "1",
        "GPU_HAND_PREP": "1",
        "PARALLEL_DECODERS": "1",
        "DEBUG_NAN": "0",
        "DEBUG_HAND_PREP": "0",
        "DEBUG_BACKBONE_INPUT": "0",
        "INTERM_TIMING": "0",
        "SAM3D_SYNC_TIMING": "0",
        "SAM3D_VERBOSE": "0",
        "MHR_USE_CUDA_GRAPH": "0",
        "TRT_PERSISTENT_BUFFERS": "1",
        "TRT_DEDICATED_STREAM": "1",
        "TORCHINDUCTOR_CUDAGRAPH_TREES": "0",
        "COMPILE_WARMUP_BATCH_SIZES": "1",
        "USE_COMPILE": "0",
    }
    profiles = {
        "quality": {
            "DECODER_CUDA_GRAPH": "0",
            "MHR_NO_CORRECTIVES": "0",
            "SKIP_KEYPOINT_PROMPT": "0",
            "KEYPOINT_PROMPT_INTERM_INTERVAL": "1",
            "BODY_INTERM_PRED_LAYERS": "0,1,2,3",
            "HAND_INTERM_PRED_LAYERS": "0,1,2,3",
        },
        "balanced": {
            "DECODER_CUDA_GRAPH": "1",
            "MHR_NO_CORRECTIVES": "1",
            "SKIP_KEYPOINT_PROMPT": "0",
            "KEYPOINT_PROMPT_INTERM_INTERVAL": "1",
            "BODY_INTERM_PRED_LAYERS": "0,1,2",
            "HAND_INTERM_PRED_LAYERS": "0,1",
        },
        "fast": {
            "DECODER_CUDA_GRAPH": "1",
            "MHR_NO_CORRECTIVES": "1",
            "SKIP_KEYPOINT_PROMPT": "1",
            "KEYPOINT_PROMPT_INTERM_INTERVAL": "999",
            "BODY_INTERM_PRED_LAYERS": "0,1,2",
            "HAND_INTERM_PRED_LAYERS": "0,1",
        },
    }
    os.environ.update(common)
    os.environ.update(profiles[profile])
    engine_path = Path(backbone_engine)
    if engine_path.is_file():
        os.environ["USE_TRT_BACKBONE"] = "1"
        os.environ["TRT_BACKBONE_PATH"] = str(engine_path)
    else:
        os.environ["USE_TRT_BACKBONE"] = "0"
        os.environ.pop("TRT_BACKBONE_PATH", None)


def create_pipeline(
    camera_intrinsics: np.ndarray | torch.Tensor,
    *,
    config: TeleopConfig | None = None,
    on_skeleton: Callable[[SkeletonFrame], None] | None = None,
    on_tracking_state: Callable[[TargetSelection, int], None] | None = None,
) -> SkeletonTeleopPipeline:
    """Build the optimized estimator and its timestamped-matrix pipeline."""

    config = TeleopConfig() if config is None else config
    paths = resolve_runtime_paths(config)
    if config.temporal_batch_size > 1 and not paths.backbone_engine.is_file():
        raise FileNotFoundError(
            f"Temporal batching requires {paths.backbone_engine}. Build it with "
            "convert_backbone_tensorrt.py first."
        )
    for label, path in (
        ("model checkpoint", paths.model_checkpoint),
        ("MHR model", paths.mhr_model),
        ("YOLO model", paths.yolo_model),
    ):
        if not path.is_file():
            raise FileNotFoundError(f"Missing {label}: {path}")
    if config.output_representation == "smplx_body_22":
        for label, path in (
            ("MHR-to-SMPL converter", paths.smpl_converter_model),
            ("MHR-to-SMPL mapping", paths.smpl_mapping),
            ("SMPL vertex sample indices", paths.smpl_sample_indices),
            ("neutral SMPL-X model", paths.smplx_model),
        ):
            if not path.is_file():
                raise FileNotFoundError(f"Missing {label}: {path}")

    configure_profile(config.profile, config.image_size, paths.backbone_engine)
    logging.getLogger("sam_3d_body.utils.checkpoint").setLevel(logging.ERROR)
    warnings.filterwarnings("ignore", message="Momentum is not enabled")

    # Profile switches are read while model modules import, so keep this lazy.
    from mocap.core.setup_estimator import build_default_estimator

    estimator = build_default_estimator(
        image_size=config.image_size,
        checkpoint_path=str(paths.model_checkpoint),
        mhr_path=str(paths.mhr_model),
        yolo_model_path=str(paths.yolo_model),
        enable_fov_estimator=False,
    )
    skeleton_adapter = None
    if config.output_representation == "smplx_body_22":
        from .smpl import MHR2SMPLXBodyAdapter

        skeleton_adapter = MHR2SMPLXBodyAdapter(
            estimator.mhr_joint_names,
            converter_model_path=paths.smpl_converter_model,
            mapping_path=paths.smpl_mapping,
            sample_indices_path=paths.smpl_sample_indices,
            smplx_model_path=paths.smplx_model,
        )
    return SkeletonTeleopPipeline(
        estimator=estimator,
        camera_intrinsics=camera_intrinsics,
        on_skeleton=on_skeleton,
        on_tracking_state=on_tracking_state,
        joint_set=config.joint_set,
        skeleton_adapter=skeleton_adapter,
        smoothing_time_constant_ms=config.smoothing_time_constant_ms,
        bbox_threshold=config.bbox_threshold,
        inference_mode=config.inference_mode,
        temporal_batch_size=config.temporal_batch_size,
        prefetch_detections=config.prefetch_detections,
        person_selection=config.person_selection,
        target_init_strategy=config.target_init_strategy,
        target_max_gap_ms=config.target_max_gap_ms,
        target_max_association_cost=config.target_max_association_cost,
        target_min_association_margin=config.target_min_association_margin,
    )
