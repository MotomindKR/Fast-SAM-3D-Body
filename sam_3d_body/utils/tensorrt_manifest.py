"""Metadata and compatibility checks for generated TensorRT engines."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import warnings

MANIFEST_SCHEMA_VERSION = 1


def manifest_path(engine_path: str | Path) -> Path:
    return Path(f"{engine_path}.json")


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _shape_triplet(
    engine, tensor_name: str, profile_index: int
) -> dict[str, list[int]]:
    minimum, optimum, maximum = engine.get_tensor_profile_shape(
        tensor_name, profile_index
    )
    return {
        "min": [int(value) for value in minimum],
        "opt": [int(value) for value in optimum],
        "max": [int(value) for value in maximum],
    }


def create_engine_manifest(
    engine_path: str | Path,
    *,
    artifact_type: str = "dinov3_backbone_tensorrt",
    build: dict[str, object] | None = None,
) -> dict[str, object]:
    """Inspect a TensorRT engine and write an adjacent strict-JSON manifest."""

    import tensorrt as trt
    import torch

    engine_path = Path(engine_path)
    logger = trt.Logger(trt.Logger.WARNING)
    runtime = trt.Runtime(logger)
    with engine_path.open("rb") as handle:
        engine = runtime.deserialize_cuda_engine(handle.read())
    if engine is None:
        raise RuntimeError(f"Unable to deserialize TensorRT engine: {engine_path}")

    input_names = []
    output_names = []
    tensors = []
    for index in range(engine.num_io_tensors):
        name = engine.get_tensor_name(index)
        mode = engine.get_tensor_mode(name)
        mode_name = "input" if mode == trt.TensorIOMode.INPUT else "output"
        tensors.append(
            {
                "name": name,
                "mode": mode_name,
                "dtype": str(engine.get_tensor_dtype(name)),
                "shape": [int(value) for value in engine.get_tensor_shape(name)],
            }
        )
        (input_names if mode_name == "input" else output_names).append(name)

    profiles = []
    for profile_index in range(engine.num_optimization_profiles):
        profile = {"index": profile_index, "inputs": {}, "outputs": {}}
        for name in input_names:
            profile["inputs"][name] = _shape_triplet(engine, name, profile_index)
        for name in output_names:
            try:
                output_shapes = _shape_triplet(engine, name, profile_index)
            except RuntimeError:
                output_shapes = None

            # TensorRT 10 may return three empty tuples for an output even
            # though the output batch follows the input batch. Preserve useful
            # profile metadata by deriving that batch dimension from the first
            # input and keeping the engine-declared static output dimensions.
            if output_shapes is not None and not all(output_shapes.values()):
                declared = [int(value) for value in engine.get_tensor_shape(name)]
                input_shapes = next(iter(profile["inputs"].values()), None)
                if (
                    input_shapes is not None
                    and len(declared) > 1
                    and all(value >= 0 for value in declared[1:])
                ):
                    output_shapes = {
                        key: [input_shapes[key][0], *declared[1:]]
                        for key in ("min", "opt", "max")
                    }
                else:
                    output_shapes = None
            profile["outputs"][name] = output_shapes
        profiles.append(profile)

    gpu = None
    if torch.cuda.is_available():
        capability = torch.cuda.get_device_capability()
        gpu = {
            "name": torch.cuda.get_device_name(),
            "compute_capability": f"{capability[0]}.{capability[1]}",
        }

    manifest: dict[str, object] = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "artifact_type": artifact_type,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "engine_file": engine_path.name,
        "engine_size_bytes": engine_path.stat().st_size,
        "engine_sha256": sha256_file(engine_path),
        "tensorrt_version": trt.__version__,
        "torch_cuda_version": torch.version.cuda,
        "gpu": gpu,
        "num_optimization_profiles": engine.num_optimization_profiles,
        "tensors": tensors,
        "profiles": profiles,
        "build": build or {},
    }
    output_path = manifest_path(engine_path)
    temporary_path = output_path.with_suffix(output_path.suffix + ".tmp")
    temporary_path.write_text(
        json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    temporary_path.replace(output_path)
    return manifest


def load_engine_manifest(engine_path: str | Path) -> dict[str, object] | None:
    path = manifest_path(engine_path)
    if not path.is_file():
        return None
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != MANIFEST_SCHEMA_VERSION:
        raise RuntimeError(
            f"Unsupported TensorRT manifest schema in {path}: "
            f"{manifest.get('schema_version')}"
        )
    return manifest


def validate_backbone_manifest(
    engine_path: str | Path,
    manifest: dict[str, object],
    *,
    image_size: tuple[int, int],
    embed_dim: int,
    output_size: tuple[int, int],
) -> None:
    """Reject an engine manifest that cannot match the configured backbone."""

    engine_path = Path(engine_path)
    if manifest.get("artifact_type") != "dinov3_backbone_tensorrt":
        raise RuntimeError(f"Unexpected TensorRT artifact type for {engine_path}")
    if manifest.get("engine_size_bytes") != engine_path.stat().st_size:
        raise RuntimeError(
            f"TensorRT engine size does not match {manifest_path(engine_path)}"
        )

    profiles = manifest.get("profiles", [])
    if not profiles:
        raise RuntimeError(
            f"TensorRT manifest has no profiles: {manifest_path(engine_path)}"
        )
    for profile in profiles:
        input_shapes = profile.get("inputs", {}).get("input")
        if input_shapes is None:
            raise RuntimeError("TensorRT manifest does not describe the 'input' tensor")
        for shape in input_shapes.values():
            if tuple(shape[1:]) != (3, *image_size):
                raise RuntimeError(
                    f"TensorRT engine input {tuple(shape[1:])} does not match "
                    f"configured shape {(3, *image_size)}"
                )

        output_shapes = profile.get("outputs", {}).get("output")
        if output_shapes:
            for shape in output_shapes.values():
                if tuple(shape[1:]) != (embed_dim, *output_size):
                    raise RuntimeError(
                        f"TensorRT engine output {tuple(shape[1:])} does not "
                        f"match {(embed_dim, *output_size)}"
                    )

    if os.environ.get("TRT_VERIFY_ENGINE_SHA256", "0") == "1":
        if manifest.get("engine_sha256") != sha256_file(engine_path):
            raise RuntimeError(f"TensorRT engine checksum mismatch: {engine_path}")

    built_gpu = manifest.get("gpu")
    if isinstance(built_gpu, dict):
        try:
            import torch

            if torch.cuda.is_available():
                capability = torch.cuda.get_device_capability()
                current_capability = f"{capability[0]}.{capability[1]}"
                built_capability = str(built_gpu.get("compute_capability", ""))
                if built_capability and built_capability != current_capability:
                    raise RuntimeError(
                        f"TensorRT engine targets compute capability "
                        f"{built_capability}, but this GPU is {current_capability}"
                    )
                built_name = str(built_gpu.get("name", ""))
                current_name = torch.cuda.get_device_name()
                if built_name and built_name != current_name:
                    warnings.warn(
                        f"TensorRT engine was built on {built_name}, but the "
                        f"current GPU is {current_name}; rebuild it if results "
                        "or performance differ",
                        RuntimeWarning,
                    )
        except ImportError:
            pass

    try:
        import tensorrt as trt

        built_version = str(manifest.get("tensorrt_version", ""))
        if (
            built_version
            and built_version.split(".")[:2] != trt.__version__.split(".")[:2]
        ):
            warnings.warn(
                f"TensorRT engine was built with {built_version}, but runtime is "
                f"{trt.__version__}; deserialization may fail",
                RuntimeWarning,
            )
    except ImportError:
        pass
