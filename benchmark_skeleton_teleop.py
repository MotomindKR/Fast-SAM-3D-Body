#!/usr/bin/env python3
"""Run a reproducible matrix of skeletal teleoperation configurations."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import itertools
import json
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import time

from run_skeleton_teleop import (
    default_backbone_engine,
    default_batched_backbone_engine,
    image_size_argument,
)

ROOT = Path(__file__).resolve().parent
RUNNER = ROOT / "run_skeleton_teleop.py"


def _csv_values(value: str) -> list[str]:
    values = [item.strip() for item in value.split(",") if item.strip()]
    if not values:
        raise argparse.ArgumentTypeError("expected at least one comma-separated value")
    return values


def _csv_ints(value: str) -> list[int]:
    try:
        return [int(item) for item in _csv_values(value)]
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from error


def _csv_image_sizes(value: str) -> list[int]:
    return [image_size_argument(item) for item in _csv_values(value)]


def _command_output(command: list[str]) -> str | None:
    try:
        result = subprocess.run(
            command,
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip() or None


def _system_metadata() -> dict[str, object]:
    gpu = _command_output(
        [
            "nvidia-smi",
            "--query-gpu=name,driver_version,memory.total,power.limit",
            "--format=csv,noheader,nounits",
        ]
    )
    commit = _command_output(["git", "rev-parse", "HEAD"])
    dirty = bool(_command_output(["git", "status", "--porcelain"]))
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": commit,
        "git_dirty": dirty,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "gpu": gpu,
    }


def _engine_path(image_size: int, batch_size: int) -> Path:
    path = (
        default_backbone_engine(image_size)
        if batch_size == 1
        else default_batched_backbone_engine(image_size)
    )
    return ROOT / path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Benchmark a matrix of bounded skeleton pipeline configurations"
    )
    parser.add_argument("--source", required=True, help="Video/camera source")
    parser.add_argument("--intrinsics", required=True)
    parser.add_argument("--image-sizes", type=_csv_image_sizes, default=[512])
    parser.add_argument("--batch-sizes", type=_csv_ints, default=[1])
    parser.add_argument("--detection-modes", type=_csv_values, default=["inline"])
    parser.add_argument("--profiles", type=_csv_values, default=["balanced"])
    parser.add_argument("--repetitions", type=int, default=1)
    parser.add_argument("--warmup-iterations", type=int, default=4)
    parser.add_argument("--output", default="benchmark_results.json")
    parser.add_argument("--no-realtime-playback", action="store_true")
    parser.add_argument(
        "--allow-pytorch-fallback",
        action="store_true",
        help="Run missing single-frame TensorRT configurations with PyTorch",
    )
    parser.add_argument("--timeout", type=float, default=600.0)
    return parser


def _validate_args(args: argparse.Namespace) -> None:
    invalid_batches = sorted(set(args.batch_sizes) - {1, 2, 3, 4})
    invalid_modes = sorted(set(args.detection_modes) - {"inline", "prefetch"})
    invalid_profiles = sorted(set(args.profiles) - {"quality", "balanced", "fast"})
    if invalid_batches:
        raise ValueError(f"Unsupported batch sizes: {invalid_batches}")
    if invalid_modes:
        raise ValueError(f"Unsupported detection modes: {invalid_modes}")
    if invalid_profiles:
        raise ValueError(f"Unsupported profiles: {invalid_profiles}")
    if args.repetitions < 1:
        raise ValueError("repetitions must be positive")


def main() -> int:
    args = build_parser().parse_args()
    _validate_args(args)
    runs: list[dict[str, object]] = []
    report: dict[str, object] = {
        "schema_version": 1,
        "system": _system_metadata(),
        "matrix": {
            "source": args.source,
            "intrinsics": args.intrinsics,
            "image_sizes": args.image_sizes,
            "batch_sizes": args.batch_sizes,
            "detection_modes": args.detection_modes,
            "profiles": args.profiles,
            "repetitions": args.repetitions,
        },
        "runs": runs,
    }
    failed = False

    combinations = itertools.product(
        args.profiles,
        args.image_sizes,
        args.batch_sizes,
        args.detection_modes,
        range(args.repetitions),
    )
    with tempfile.TemporaryDirectory(prefix="skeleton-benchmark-") as temp_dir:
        for run_index, (profile, image_size, batch_size, mode, repetition) in enumerate(
            combinations
        ):
            configuration = {
                "profile": profile,
                "image_size": image_size,
                "temporal_batch_size": batch_size,
                "detection_mode": mode,
                "repetition": repetition,
            }
            engine = _engine_path(image_size, batch_size)
            if not engine.is_file() and (
                batch_size > 1 or not args.allow_pytorch_fallback
            ):
                runs.append(
                    {
                        "configuration": configuration,
                        "status": "skipped",
                        "reason": f"missing TensorRT engine: {engine}",
                    }
                )
                print(f"SKIP {configuration}: missing {engine}", flush=True)
                continue

            metrics_path = Path(temp_dir) / f"run-{run_index}.json"
            command = [
                sys.executable,
                str(RUNNER),
                "--source",
                args.source,
                "--intrinsics",
                args.intrinsics,
                "--profile",
                profile,
                "--image-size",
                str(image_size),
                "--temporal-batch-size",
                str(batch_size),
                "--warmup-iterations",
                str(args.warmup_iterations),
                "--stats-interval",
                "3600",
                "--no-output",
                "--metrics-json",
                str(metrics_path),
            ]
            if mode == "prefetch":
                command.append("--nonblocking-detection")
            if args.no_realtime_playback:
                command.append("--no-realtime-playback")

            print(f"RUN  {configuration}", flush=True)
            started = time.perf_counter()
            try:
                completed = subprocess.run(
                    command,
                    cwd=ROOT,
                    capture_output=True,
                    text=True,
                    timeout=args.timeout,
                    check=False,
                )
            except subprocess.TimeoutExpired as error:
                failed = True
                runs.append(
                    {
                        "configuration": configuration,
                        "status": "error",
                        "reason": f"timeout after {error.timeout} seconds",
                    }
                )
                continue

            elapsed_s = time.perf_counter() - started
            if completed.returncode != 0 or not metrics_path.is_file():
                failed = True
                runs.append(
                    {
                        "configuration": configuration,
                        "status": "error",
                        "returncode": completed.returncode,
                        "elapsed_s": elapsed_s,
                        "stdout_tail": completed.stdout[-2000:],
                        "stderr_tail": completed.stderr[-2000:],
                    }
                )
                print(
                    f"FAIL {configuration}: return code {completed.returncode}",
                    flush=True,
                )
                continue

            run_report = json.loads(metrics_path.read_text(encoding="utf-8"))
            run_report["status"] = "ok"
            run_report["wall_time_s"] = elapsed_s
            runs.append(run_report)
            metrics = run_report["metrics"]
            print(
                f"OK   {configuration}: {metrics['publish_fps']:.2f} FPS, "
                f"p95={metrics['latency_p95_ms']:.2f} ms",
                flush=True,
            )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(f"Wrote {output_path}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
