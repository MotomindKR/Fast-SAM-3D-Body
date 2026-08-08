#!/usr/bin/env python3
"""Stream native MHR body/hand joints for low-latency robot teleoperation.

This process is headless: it does not open an OpenCV or rendering window.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
from pathlib import Path
import signal
import sys
import time
import warnings

DEFAULT_YOLO_ENGINE = "checkpoints/yolo/yolo11m-pose.engine"
DEFAULT_BACKBONE_ENGINE = (
    "checkpoints/sam-3d-body-dinov3/backbone_trt/backbone_dinov3_fp16.engine"
)
MODEL_IMAGE_SIZE_ALIGNMENT = 64


def image_size_argument(value: str) -> int:
    try:
        image_size = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("image size must be an integer") from error
    if image_size <= 0 or image_size % MODEL_IMAGE_SIZE_ALIGNMENT:
        raise argparse.ArgumentTypeError(
            "image size must be a positive multiple of "
            f"{MODEL_IMAGE_SIZE_ALIGNMENT} for the full pose decoder"
        )
    return image_size


def positive_float_argument(value: str) -> float:
    try:
        result = float(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("value must be a number") from error
    if not math.isfinite(result) or result <= 0.0:
        raise argparse.ArgumentTypeError("value must be a positive finite number")
    return result


def association_cost_argument(value: str) -> float:
    result = positive_float_argument(value)
    if result > 1.0:
        raise argparse.ArgumentTypeError("value must be in (0, 1]")
    return result


def association_margin_argument(value: str) -> float:
    try:
        result = float(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("value must be a number") from error
    if not math.isfinite(result) or not 0.0 <= result <= 1.0:
        raise argparse.ArgumentTypeError("value must be in [0, 1]")
    return result


def default_backbone_engine(image_size: int) -> str:
    if image_size == 512:
        return DEFAULT_BACKBONE_ENGINE
    suffix = f"_{image_size}"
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


def configure_profile(
    profile: str, image_size: int, backbone_engine: str | None
) -> None:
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
        # On the RTX 5090/TensorRT path, decoder compilation measured slower
        # than eager execution and adds a large first-frame stall.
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
    backbone_engine = backbone_engine or default_backbone_engine(image_size)
    if Path(backbone_engine).is_file():
        os.environ["USE_TRT_BACKBONE"] = "1"
        os.environ["TRT_BACKBONE_PATH"] = backbone_engine
    else:
        os.environ["USE_TRT_BACKBONE"] = "0"
        os.environ.pop("TRT_BACKBONE_PATH", None)


def format_number(value: float) -> str:
    return "n/a" if not math.isfinite(value) else f"{value:.1f}"


def json_compatible(value):
    """Replace non-finite floats so persisted reports are strict JSON."""

    if isinstance(value, dict):
        return {key: json_compatible(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_compatible(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Publish a low-latency native MHR skeleton from a video stream"
    )
    parser.add_argument(
        "--source",
        default="0",
        help="OpenCV camera index, video path, RTSP URL, or GStreamer pipeline",
    )
    parser.add_argument("--backend", choices=("auto", "gstreamer"), default="auto")
    parser.add_argument("--camera-width", type=int)
    parser.add_argument("--camera-height", type=int)
    parser.add_argument("--camera-fps", type=float)
    parser.add_argument(
        "--camera-fourcc",
        help="Optional capture FourCC such as MJPG (mainly for USB cameras)",
    )
    parser.add_argument(
        "--intrinsics",
        required=True,
        help="JSON containing camera_matrix or fx/fy/cx/cy",
    )
    parser.add_argument(
        "--profile", choices=("quality", "balanced", "fast"), default="balanced"
    )
    parser.add_argument(
        "--image-size",
        type=image_size_argument,
        default=512,
        help="Square crop size; requires a matching engine and must be divisible by 64",
    )
    parser.add_argument("--yolo-engine", default=DEFAULT_YOLO_ENGINE)
    parser.add_argument(
        "--backbone-engine",
        help="Matching TensorRT engine (auto-selected from --image-size by default)",
    )
    parser.add_argument(
        "--temporal-batch-size",
        type=int,
        choices=(1, 2, 3, 4),
        default=1,
        help=(
            "Batch adjacent frames for throughput (opt-in; increases latency and "
            "requires a 3/6/9/12-profile backbone engine)"
        ),
    )
    parser.add_argument(
        "--nonblocking-detection",
        action="store_true",
        help=(
            "Prefetch YOLO detections while the preceding pose batch is running "
            "(helps tested batches 1-3; can hurt a saturated batch-4 path)"
        ),
    )
    parser.add_argument(
        "--person-selection",
        choices=("strict", "track"),
        default="strict",
        help=(
            "Reject multi-person frames (strict), or lock one detector target "
            "and conservatively associate it across frames (track)"
        ),
    )
    parser.add_argument(
        "--target-init",
        choices=("center", "largest", "confidence"),
        default="center",
        help="Rule for the first target acquisition in tracking mode",
    )
    parser.add_argument(
        "--target-max-gap-ms",
        type=positive_float_argument,
        default=750.0,
        help="Maximum unmatched interval before terminal target loss",
    )
    parser.add_argument(
        "--target-max-cost",
        type=association_cost_argument,
        default=0.65,
        help="Maximum composite target-association cost in (0,1]",
    )
    parser.add_argument(
        "--target-min-margin",
        type=association_margin_argument,
        default=0.08,
        help="Minimum best-versus-second association margin in [0,1]",
    )
    parser.add_argument("--joint-set", choices=("teleop", "all"), default="teleop")
    parser.add_argument("--bbox-threshold", type=float, default=0.5)
    parser.add_argument("--smoothing-ms", type=float, default=35.0)
    parser.add_argument("--warmup-iterations", type=int, default=4)
    parser.add_argument("--address", default="tcp://*:5557")
    parser.add_argument("--topic", default="skeleton")
    parser.add_argument(
        "--no-output",
        action="store_true",
        help="Run inference and metrics without opening a publisher socket",
    )
    parser.add_argument(
        "--no-realtime-playback",
        action="store_true",
        help="Do not pace file input according to its timestamps",
    )
    parser.add_argument("--stats-interval", type=float, default=2.0)
    parser.add_argument(
        "--metrics-json",
        help="Write configuration and final metrics as strict machine-readable JSON",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    backbone_engine = args.backbone_engine
    if args.temporal_batch_size > 1 and backbone_engine is None:
        backbone_engine = default_batched_backbone_engine(args.image_size)
    if args.temporal_batch_size > 1 and not Path(backbone_engine).is_file():
        raise FileNotFoundError(
            f"Temporal batching requires {backbone_engine}. Build it with: "
            f"python convert_backbone_tensorrt.py --convert_trt --image-size "
            f"{args.image_size} --fixed-batch-profiles 3,6,9,12"
        )
    configure_profile(args.profile, args.image_size, backbone_engine)
    logging.getLogger("sam_3d_body.utils.checkpoint").setLevel(logging.ERROR)
    warnings.filterwarnings("ignore", message="Momentum is not enabled")

    # Import model modules only after the profile environment has been fixed.
    from mocap.core.setup_estimator import build_default_estimator
    from sam_3d_body.utils.tensorrt_manifest import (
        load_engine_manifest,
        manifest_path,
        sha256_file,
    )
    from teleop.pipeline import SkeletonTeleopPipeline
    from teleop.publishers import CallbackPublisher, ZMQSkeletonPublisher
    from teleop.sources import OpenCVSource, load_camera_intrinsics

    intrinsics = load_camera_intrinsics(args.intrinsics)

    print(
        f"Loading profile={args.profile}, image={args.image_size}, "
        f"temporal_batch={args.temporal_batch_size}, source={args.source}, "
        f"detection={'prefetch' if args.nonblocking_detection else 'inline'}, "
        f"person_selection={args.person_selection}, "
        f"output={'disabled' if args.no_output else args.address}",
        flush=True,
    )
    estimator = build_default_estimator(
        image_size=args.image_size,
        yolo_model_path=args.yolo_engine,
        enable_fov_estimator=False,
    )
    # Open live inputs after model initialization so camera-side buffers cannot
    # accumulate stale frames during the relatively expensive model load.
    source = OpenCVSource(
        args.source,
        backend=args.backend,
        width=args.camera_width,
        height=args.camera_height,
        fps=args.camera_fps,
        fourcc=args.camera_fourcc,
    )
    source_fps = source.fps
    source_frame_size = source.frame_size
    publisher = (
        CallbackPublisher(lambda frame: None)
        if args.no_output
        else ZMQSkeletonPublisher(args.address, args.topic)
    )
    pipeline = SkeletonTeleopPipeline(
        estimator=estimator,
        source=source,
        camera_intrinsics=intrinsics,
        publisher=publisher,
        joint_set=args.joint_set,
        smoothing_time_constant_ms=args.smoothing_ms,
        bbox_threshold=args.bbox_threshold,
        realtime_playback=not args.no_realtime_playback,
        temporal_batch_size=args.temporal_batch_size,
        prefetch_detections=args.nonblocking_detection,
        person_selection=args.person_selection,
        target_init_strategy=args.target_init,
        target_max_gap_ms=args.target_max_gap_ms,
        target_max_association_cost=args.target_max_cost,
        target_min_association_margin=args.target_min_margin,
    )

    stop_requested = False
    target_reset_requested = False

    def request_stop(_signum, _frame):
        nonlocal stop_requested
        stop_requested = True

    def request_target_reset(_signum, _frame):
        nonlocal target_reset_requested
        target_reset_requested = True

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    if args.person_selection == "track" and hasattr(signal, "SIGUSR1"):
        signal.signal(signal.SIGUSR1, request_target_reset)
        print(
            f"Target lock enabled; reset/reacquire with: kill -USR1 {os.getpid()}",
            flush=True,
        )

    try:
        first_frame, _ = source.get_frame()
        if first_frame is None:
            raise RuntimeError("Video source ended before warmup")
        if args.warmup_iterations:
            print(f"Warming up with {args.warmup_iterations} live-shaped frame(s)...")
            if not pipeline.warmup(first_frame, args.warmup_iterations):
                print(
                    "WARNING: no person was detected in the warmup frame; "
                    "the first tracked frame may have a startup stall",
                    file=sys.stderr,
                )

        pipeline.start()
        last_log = time.monotonic()
        while pipeline.is_running and not stop_requested:
            if target_reset_requested:
                pipeline.reset_target()
                target_reset_requested = False
                print(
                    "Target lock reset; waiting for an unambiguous target", flush=True
                )
            time.sleep(0.05)
            now = time.monotonic()
            if now - last_log >= args.stats_interval:
                stats = pipeline.metrics.snapshot()
                print(
                    "capture={capture_fps:.1f}fps publish={publish_fps:.1f}fps "
                    "detect/pose_p50={detect}/{pose}ms "
                    "latency_p50/p95={p50}/{p95}ms "
                    "overwritten={overwritten} no_person={no_person} "
                    "multi_person={multi_person} target_ambiguous={target_ambiguous} "
                    "target_lost={target_lost}".format(
                        capture_fps=stats["capture_fps"],
                        publish_fps=stats["publish_fps"],
                        detect=format_number(stats["detection_p50_ms"]),
                        pose=format_number(stats["pose_p50_ms"]),
                        p50=format_number(stats["latency_p50_ms"]),
                        p95=format_number(stats["latency_p95_ms"]),
                        overwritten=stats["overwritten"],
                        no_person=stats["no_person"],
                        multi_person=stats["multi_person"],
                        target_ambiguous=stats["target_ambiguous"],
                        target_lost=stats["target_lost"],
                    ),
                    flush=True,
                )
                last_log = now
    finally:
        pipeline.stop()
    pipeline.raise_if_failed()

    stats = pipeline.metrics.snapshot()
    print(json.dumps(stats, indent=2, allow_nan=True))
    if args.metrics_json:
        active_backbone_engine = os.environ.get("TRT_BACKBONE_PATH")
        backbone_manifest = (
            load_engine_manifest(active_backbone_engine)
            if active_backbone_engine is not None
            else None
        )
        backbone_identity = None
        if backbone_manifest is not None:
            backbone_identity = {
                "manifest": str(manifest_path(active_backbone_engine)),
                "engine_size_bytes": Path(active_backbone_engine).stat().st_size,
                "engine_sha256": backbone_manifest.get("engine_sha256"),
                "tensorrt_version": backbone_manifest.get("tensorrt_version"),
                "num_optimization_profiles": backbone_manifest.get(
                    "num_optimization_profiles"
                ),
                "build": backbone_manifest.get("build"),
            }
        yolo_path = Path(args.yolo_engine)
        yolo_identity = (
            {
                "engine_size_bytes": yolo_path.stat().st_size,
                "engine_sha256": sha256_file(yolo_path),
            }
            if yolo_path.is_file()
            else None
        )
        report = json_compatible(
            {
                "schema_version": 1,
                "configuration": {
                    "source": args.source,
                    "profile": args.profile,
                    "image_size": args.image_size,
                    "temporal_batch_size": args.temporal_batch_size,
                    "detection_mode": (
                        "prefetch" if args.nonblocking_detection else "inline"
                    ),
                    "person_selection": args.person_selection,
                    "target_init": args.target_init,
                    "target_max_gap_ms": args.target_max_gap_ms,
                    "target_max_cost": args.target_max_cost,
                    "target_min_margin": args.target_min_margin,
                    "realtime_playback": not args.no_realtime_playback,
                    "yolo_engine": args.yolo_engine,
                    "yolo_identity": yolo_identity,
                    "backbone_engine": active_backbone_engine,
                    "backbone_identity": backbone_identity,
                    "source_fps": source_fps,
                    "source_frame_size": list(source_frame_size),
                },
                "metrics": stats,
            }
        )
        metrics_path = Path(args.metrics_json)
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        metrics_path.write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    if math.isfinite(float(stats["latency_p95_ms"])) and stats["latency_p95_ms"] > 300:
        print(
            "WARNING: measured p95 latency exceeded the 300 ms target", file=sys.stderr
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
