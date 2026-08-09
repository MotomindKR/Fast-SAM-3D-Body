#!/usr/bin/env python3
"""Run native MHR skeleton inference for low-latency robot teleoperation.

This process is headless: it does not open an OpenCV or rendering window.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import signal
import sys
import time

import cv2
import numpy as np

from teleop.calibration import load_camera_intrinsics
from teleop.runtime import (
    MODEL_IMAGE_SIZE_ALIGNMENT,
    TeleopConfig,
    create_pipeline,
    resolve_runtime_paths,
)

DEFAULT_YOLO_ENGINE = "checkpoints/yolo/yolo11m-pose.engine"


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


class OpenCVInputAdapter:
    """CLI-only decoder that submits RGB matrices to the transport-free core."""

    def __init__(
        self,
        source: str | int,
        backend: str = "auto",
        *,
        width: int | None = None,
        height: int | None = None,
        fps: float | None = None,
        fourcc: str | None = None,
        realtime_playback: bool = True,
    ):
        if isinstance(source, str) and source.isdecimal():
            source = int(source)
        self.source = source
        api = cv2.CAP_GSTREAMER if backend == "gstreamer" else cv2.CAP_ANY
        self.capture = cv2.VideoCapture(source, api)
        if not self.capture.isOpened():
            raise RuntimeError(f"Unable to open video source: {source}")
        self.capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if fourcc is not None:
            if len(fourcc) != 4:
                raise ValueError("fourcc must contain exactly four characters")
            self.capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
        if width is not None:
            self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        if height is not None:
            self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        if fps is not None:
            self.capture.set(cv2.CAP_PROP_FPS, fps)
        self.fps = float(self.capture.get(cv2.CAP_PROP_FPS))
        if not math.isfinite(self.fps) or self.fps <= 0:
            self.fps = 30.0
        self.frame_size = (
            int(self.capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(self.capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        )
        self.is_file = isinstance(source, str) and Path(source).is_file()
        self.realtime_playback = realtime_playback
        self._frame_index = 0
        self._source_base_ns: int | None = None
        self._playback_base_ns: int | None = None

    def read(self) -> tuple[np.ndarray | None, int | None]:
        ok, image_bgr = self.capture.read()
        if not ok:
            return None, None
        if self.is_file:
            timestamp_ns = int(self._frame_index * 1e9 / self.fps)
        else:
            timestamp_ns = time.perf_counter_ns()
        self._frame_index += 1
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        return image_rgb, timestamp_ns

    def pace(self, timestamp_ns: int) -> None:
        if not self.is_file or not self.realtime_playback:
            return
        now_ns = time.perf_counter_ns()
        if self._source_base_ns is None:
            self._source_base_ns = timestamp_ns
            self._playback_base_ns = now_ns
            return
        assert self._playback_base_ns is not None
        target_ns = self._playback_base_ns + (timestamp_ns - self._source_base_ns)
        delay_s = (target_ns - now_ns) / 1e9
        if 0.0 < delay_s < 1.0:
            time.sleep(delay_s)

    def close(self) -> None:
        self.capture.release()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run a low-latency native MHR skeleton pipeline"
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
    parser.add_argument(
        "--inference-mode",
        choices=("full", "body"),
        default="full",
        help=(
            "Run full body+hand refinement, or body-only inference that skips "
            "both hand crops, the hand decoder, fusion, and keypoint refinement"
        ),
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
            "uses 3/6/9/12 crop profiles in full mode and 1-4 in body mode)"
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
    intrinsics = load_camera_intrinsics(args.intrinsics)
    runtime_config = TeleopConfig(
        profile=args.profile,
        image_size=args.image_size,
        yolo_model=args.yolo_engine,
        backbone_engine=args.backbone_engine,
        inference_mode=args.inference_mode,
        joint_set=args.joint_set,
        smoothing_time_constant_ms=args.smoothing_ms,
        bbox_threshold=args.bbox_threshold,
        temporal_batch_size=args.temporal_batch_size,
        prefetch_detections=args.nonblocking_detection,
        person_selection=args.person_selection,
        target_init_strategy=args.target_init,
        target_max_gap_ms=args.target_max_gap_ms,
        target_max_association_cost=args.target_max_cost,
        target_min_association_margin=args.target_min_margin,
    )
    runtime_paths = resolve_runtime_paths(runtime_config)
    print(
        f"Loading profile={args.profile}, mode={args.inference_mode}, "
        f"image={args.image_size}, "
        f"temporal_batch={args.temporal_batch_size}, source={args.source}, "
        f"detection={'prefetch' if args.nonblocking_detection else 'inline'}, "
        f"person_selection={args.person_selection}",
        flush=True,
    )
    pipeline = create_pipeline(intrinsics, config=runtime_config)

    # Open live inputs after model initialization so camera-side buffers cannot
    # accumulate stale frames during the relatively expensive model load.
    source = OpenCVInputAdapter(
        args.source,
        backend=args.backend,
        width=args.camera_width,
        height=args.camera_height,
        fps=args.camera_fps,
        fourcc=args.camera_fourcc,
        realtime_playback=not args.no_realtime_playback,
    )
    source_fps = source.fps
    source_frame_size = source.frame_size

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

    pipeline_started = False
    try:
        first_frame, first_timestamp_ns = source.read()
        if first_frame is None or first_timestamp_ns is None:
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
        pipeline_started = True
        if not args.warmup_iterations:
            source.pace(first_timestamp_ns)
            pipeline.submit_frame(first_frame, first_timestamp_ns)
        last_log = time.monotonic()
        while pipeline.is_running and not stop_requested:
            if target_reset_requested:
                pipeline.reset_target()
                target_reset_requested = False
                print(
                    "Target lock reset; waiting for an unambiguous target", flush=True
                )
            image_rgb, timestamp_ns = source.read()
            if image_rgb is None or timestamp_ns is None:
                break
            source.pace(timestamp_ns)
            pipeline.submit_frame(image_rgb, timestamp_ns)
            now = time.monotonic()
            if now - last_log >= args.stats_interval:
                stats = pipeline.metrics.snapshot()
                print(
                    "submit={submission_fps:.1f}fps skeleton={skeleton_fps:.1f}fps "
                    "detect/pose_p50={detect}/{pose}ms "
                    "latency_p50/p95={p50}/{p95}ms "
                    "overwritten={overwritten} no_person={no_person} "
                    "multi_person={multi_person} target_ambiguous={target_ambiguous} "
                    "target_lost={target_lost}".format(
                        submission_fps=stats["submission_fps"],
                        skeleton_fps=stats["skeleton_fps"],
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
        pipeline.close_input()
        pipeline.wait()
    finally:
        if pipeline_started:
            pipeline.stop()
        source.close()
    pipeline.raise_if_failed()

    stats = pipeline.metrics.snapshot()
    print(json.dumps(stats, indent=2, allow_nan=True))
    if args.metrics_json:
        from sam_3d_body.utils.tensorrt_manifest import (
            load_engine_manifest,
            manifest_path,
            sha256_file,
        )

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
        yolo_path = runtime_paths.yolo_model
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
                "schema_version": 3,
                "configuration": {
                    "source": args.source,
                    "profile": args.profile,
                    "inference_mode": args.inference_mode,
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
                    "yolo_engine": str(yolo_path),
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
