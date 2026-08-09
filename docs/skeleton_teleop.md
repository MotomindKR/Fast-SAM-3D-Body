# Low-latency skeleton teleoperation

The core library accepts timestamped RGB NumPy matrices and produces the
model's native skeletal state directly in-process. It does not own a camera or
decoder, construct the final mesh, run the MHR-to-SMPL fitter, render, open a
window, or provide a network transport. The CLI below is an OpenCV example
adapter. The separate [GStreamer/gRPC service](gstreamer_grpc_service.md) is a
process wrapper around this same core. The default is a 65-joint body-and-hands
subset; `--joint-set all` returns all 127 native MHR joints.

## Start a camera

Enter the pinned Nix/uv environment from the repository root:

```bash
nix develop
```

Calibrate the camera at the resolution used for inference and create a JSON
file like [`camera_intrinsics.example.json`](camera_intrinsics.example.json).
The principal point and focal lengths must match the unrotated input frames;
do not reuse intrinsics after resizing, cropping, or rotating a stream unless
they are transformed accordingly.

For a typical USB camera:

```bash
python run_skeleton_teleop.py \
  --source 0 \
  --camera-width 1280 \
  --camera-height 720 \
  --camera-fps 30 \
  --camera-fourcc MJPG \
  --intrinsics docs/camera_intrinsics.example.json
```

The CLI is a headless runtime/metrics harness; it intentionally has no socket or
serialized skeleton output. Robot applications should instantiate
`SkeletonTeleopPipeline` and consume `SkeletonFrame` objects directly as shown
in [Embed in a robot actor](#embed-in-a-robot-actor).

The safe default rejects every frame that does not contain exactly one person.
To keep controlling the same person when other people enter the camera view,
enable detector-level target locking:

```bash
python run_skeleton_teleop.py \
  --source 0 \
  --intrinsics docs/camera_intrinsics.example.json \
  --person-selection track \
  --target-init center
```

At acquisition, `center` selects the person nearest the image center; `largest`
and `confidence` are also available. If the two best initial candidates are too
similar, no target is acquired. During tracking, a conservative association
score combines predicted motion, bounding-box overlap and scale, visible 2D
keypoints, and a small torso-color histogram. Only the selected one-person
detection is passed to the existing pose model, so pose/TensorRT tensor shapes
do not change.

Ambiguous and occluded frames produce no `SkeletonFrame`. After the target
has been unmatched for `--target-max-gap-ms` (750 ms by default), tracking
enters a terminal `LOST` state and will not silently acquire another person.
Explicitly reset and reacquire with `kill -USR1 PID`, or call
`pipeline.reset_target()` from an in-process integration. A reset also clears
the causal pose filter so states from two people cannot be blended. This is
short-term visual association, not a biometric re-identification system;
similar-looking people, long occlusions, or abrupt camera cuts should be
treated as unsafe by the robot controller.

The default `balanced` profile is the recommended teleoperation setting. It
keeps keypoint-prompt refinement enabled because disabling it caused a large
person/pose alignment regression in testing. Available profiles are:

| Profile | Keypoint refinement | Correctives | Intermediate predictions | Use |
| --- | --- | --- | --- | --- |
| `quality` | on | on | more | Highest-fidelity reference |
| `balanced` | on | off | pruned | Recommended live profile |
| `fast` | off | off | pruned | Experimental; alignment can fail |

Inference mode is an independent choice. `full` runs the body crop plus two
hand crops, the hand decoder, hand/body fusion, and hand-derived keypoint
refinement. `body` runs only the body crop and body decoder. The body decoder
still returns the native full skeleton, including its coarse wrist/finger
prediction, so `joint_set` remains an output-selection concern rather than a
compute switch.

On the RTX 5090 at 512 pixels with the balanced profile and inline YOLO-Pose,
20 alternating steady calls measured 56.41 ms / 17.73 FPS for `full` and
30.35 ms / 32.95 FPS for `body`: 46.2% less estimator time and 85.8% more
throughput. This is a fidelity tradeoff, not merely output pruning. On the
repository example, the body-only result differed from full refinement by
33.18 mm mean joint position and 25.37 degrees mean global joint rotation over
all native joints. Those are reference-output deltas, not ground-truth errors.
Use body-only mode when the robot does not require refined hands, and validate
the particular retargeting joints and motions before deployment.

Each DINOv3 TensorRT engine has a fixed spatial shape. The wrapper automatically
selects the matching engine when it exists and otherwise falls back to PyTorch
for a single-frame run. The tested sizes are 384, 448, and 512. Full-model input
sizes must be multiples of 64 so the `/16` feature grid remains divisible by
four; the CLI rejects other sizes before loading the model. Build an optional
lower-resolution engine without replacing the 512 engine:

```bash
python convert_backbone_tensorrt.py --all --image-size 448
# or: python convert_backbone_tensorrt.py --all --image-size 384
```

For higher throughput while generally targeting sub-300 ms wrapper latency,
build one engine with exact crop-batch profiles for 1, 2, 3, and 4 adjacent
frames:

```bash
python convert_backbone_tensorrt.py --convert_trt \
  --image-size 512 \
  --fixed-batch-profiles 3,6,9,12

python run_skeleton_teleop.py \
  --source 0 \
  --intrinsics docs/camera_intrinsics.example.json \
  --temporal-batch-size 3 \
  --nonblocking-detection
```

The generated `backbone_dinov3_batched_fp16.engine` shares weights across its
four TensorRT profiles; the runtime selects the exact profile automatically.
This 3/6/9/12 crop engine is for `full` mode. Body-only temporal batches use
the regular flexible engine because they contain only 1-4 body crops.
Batch 1 remains the low-latency default. Batches 2 and 3 can use detector
prefetch for additional completed-output throughput. Batch 4 is the fastest
tested inline setting, but detector prefetch hurts it because the GPU is already
saturated. The 300 ms value used below is a preferred operating target, not a
hard runtime limit.

Every new backbone engine also gets an adjacent `.engine.json` manifest with
its SHA-256, TensorRT/CUDA/GPU build identity, tensor shapes, and optimization
profiles. At startup the wrapper rejects spatial/profile and GPU-architecture
mismatches before inference. To add manifests to existing local engines:

```bash
python convert_backbone_tensorrt.py \
  --write-manifest checkpoints/sam-3d-body-dinov3/backbone_trt/backbone_dinov3_fp16.engine
```

Set `TRT_VERIFY_ENGINE_SHA256=1` when startup-time checksum verification is
worth reading the full 1.6--1.7 GB artifact. Size and shape checks are always
enabled.

Decoder `torch.compile` remains disabled: on this RTX 5090 test system it added
about 40 seconds of startup/first-shape compilation and then measured 118 ms
per frame versus about 89 ms without it. The fixed single-person path instead
uses explicit, shape-keyed CUDA Graphs for the initial body/hand decoders and
keypoint refinement, including temporal batches. Capture is absorbed by the
four default warmup calls; unsupported or changed shapes use eager execution.

The process reports submission rate, skeleton rate, detector and pose-stage
time, dropped stale frames, and submission-to-output latency every two
seconds. Metrics split work into `detection_ms`, bounded waiting `queue_ms`, and
`pose_ms`; `inference_ms` remains a compatibility alias for `pose_ms`. Crossing
300 ms p95 emits a warning but does not fail the process. `--metrics-json PATH`
writes the final configuration, metrics, input shape, and exact YOLO/backbone
identities as strict JSON.

For repeatable matrices, use the benchmark driver. It launches a fresh process
per configuration so CUDA Graph and model state cannot leak between runs:

```bash
python benchmark_skeleton_teleop.py \
  --source recording.avi \
  --intrinsics camera.json \
  --image-sizes 384,448,512 \
  --batch-sizes 1,2,3,4 \
  --detection-modes inline,prefetch \
  --profiles balanced \
  --output benchmark_results.json
```

Use paced playback for camera-like throughput and latency. Unpaced file input
intentionally exercises the latest-frame dropping policy and is not an
isolated per-frame latency benchmark.

For a file or RTSP URL, pass it as `--source`. File playback is paced using the
recorded frame rate by default; `--no-realtime-playback` processes it as fast as
possible. The uv OpenCV wheel in the supplied environment has FFmpeg but not
GStreamer support, so this legacy OpenCV CLI's `--backend gstreamer` would
require a different OpenCV build. The standalone service avoids that
requirement by using native GStreamer through prebuilt PyGObject and reserving
OpenCV for calibrated remapping. For low-latency network cameras, configure the
camera/decoder to drop old frames as well; either wrapper can eliminate its own
inference backlog but cannot remove buffering inside the camera, network, or
decoder.

## Embed in a robot actor

Reference this checkout as an editable path dependency from the consuming uv
project:

```toml
[project]
dependencies = ["fast-sam-3d-body"]

[tool.uv.sources]
fast-sam-3d-body = { path = "../Fast-SAM-3D-Body", editable = true }
```

The consumer's Nix shell must still provide the CUDA/native environment. The
Python package resolves default model and TensorRT paths from the referenced
checkout rather than from the consumer's working directory.

Call `create_pipeline()` before importing internal `sam_3d_body` model modules.
Model profile and image-size switches are process-global and read during those
imports, so use one model configuration per Python process.

The core has one input operation:

```python
frame_id = pipeline.submit_frame(image_rgb, timestamp_ns)
```

`image_rgb` must be `numpy.uint8[H,W,3]` in RGB order. One pipeline instance
requires a fixed matrix shape and fixed camera intrinsics. `timestamp_ns` must
be a non-negative integer nanosecond timestamp that strictly increases within
the stream; its clock origin is otherwise arbitrary. Submission makes a
defensive contiguous copy, does not wait for inference, and retains only the
newest pending frame or complete temporal batch. The caller may therefore reuse
its capture buffer as soon as `submit_frame()` returns.

Construct the optimized estimator through the public lazy factory, then run
the producer and output consumer concurrently:

```python
from threading import Thread

from teleop import TeleopConfig, create_pipeline, load_camera_intrinsics

intrinsics = load_camera_intrinsics("camera.json")
pipeline = create_pipeline(
    intrinsics,
    config=TeleopConfig(
        profile="balanced",
        inference_mode="body",
        temporal_batch_size=1,
        prefetch_detections=True,
        person_selection="track",
    ),
)
pipeline.warmup(warmup_image_rgb, iterations=4)

def submit_video():
    try:
        for image_rgb, timestamp_ns in timestamped_rgb_frames:
            pipeline.submit_frame(image_rgb, timestamp_ns)
    finally:
        pipeline.close_input()

pipeline.start()
producer = Thread(target=submit_video, daemon=True)
producer.start()
try:
    for skeleton in pipeline.iter_outputs():
        robot_actor.update(skeleton)
finally:
    pipeline.stop()
    producer.join()
```

Advanced callers that already own a compatible estimator may instantiate
`SkeletonTeleopPipeline` directly:

```python
from teleop import SkeletonTeleopPipeline

pipeline = SkeletonTeleopPipeline(
    estimator=estimator,
    camera_intrinsics=intrinsics,
    person_selection="track",
)
```

`iter_outputs()` always yields the newest available result. If the actor is
slower than inference, intermediate skeletons are skipped instead of queued.
For a control loop that owns its scheduling, call
`wait_for_output(after_frame_id, timeout_s)` directly. An optional
`on_skeleton` callback is also available, but it runs synchronously on the
inference thread and therefore must return immediately; use the pull interface
for blocking retargeting or control work.

Each `SkeletonFrame` exposes these read-only `float32` NumPy arrays directly:

| Field | Shape | Meaning |
| --- | ---: | --- |
| `root_translation` | `[3]` | Root position in metres |
| `joint_positions` | `[J,3]` | Camera-space joint positions |
| `local_joint_quaternions` | `[J,4]` | Rotation relative to the output parent |
| `global_joint_quaternions` | `[J,4]` | Joint orientation in camera coordinates |
| `joint_confidence` | `[J]` | Confidence for each joint |

Positions use OpenCV camera coordinates: +x right, +y down, +z forward.
Quaternions use `xyzw` order. The frame also includes joint names and parents,
the root index, source/submission/output timestamps, tracking confidence,
optional target `track_id`, association confidence, target age/state, stage
timings, and submission-to-output latency. Local rotations and the exact native
parent hierarchy are the normal inputs for robot retargeting; subtract the root
position if the controller needs root-relative positions. Call `.copy()` before
mutating an output array. Track IDs are unique only within one pipeline process
and change after every explicit target reset.

In the default `strict` mode, the wrapper deliberately rejects frames containing
zero or multiple people. In `track` mode it still gives the pose model exactly
one person, but can select the locked person from multiple detections. A robot
actor must implement a watchdog and enter a safe hold/stop state if no fresh
frame arrives for its chosen deadline (250 ms is a reasonable starting point).
It should also reject low `tracking_confidence`, low
`association_confidence`, or low confidence on joints required by the current
motion. This vision wrapper does not replace robot-side joint-limit, collision,
velocity, or emergency-stop checks.

## Latency design and measured result

The consumer owns capture and calls the non-blocking submission method. The
default uses a capacity-one slot: when inference is busy, a new matrix
overwrites the waiting matrix. An opt-in temporal batch uses a bounded
newest-frame deque of exactly the requested size and also overwrites stale
frames. `--nonblocking-detection` adds one bounded detector worker: it prepares
YOLO results for upcoming frames while the single pose worker processes the
preceding frame or batch. It never launches two concurrent pose-model calls.
Every stage remains bounded, so none of these modes creates an accumulating
backlog. Filtering is causal and source-timestamp-aware and adds no frame queue;
set `--smoothing-ms 0` to disable it.

Lazy decoder CUDA Graph creation is serialized against detector launches. This
matters when changing hand visibility introduces a decoder shape that warmup did
not cover; steady-state graph replay and detector prefetch remain concurrent.
Without this short CUDA Graph capture guard, a real two-person replay could
make TensorRT work invalidate graph capture.

The first occurrence of an unseen decoder shape still pays its one-time graph
warmup/capture cost and can be a latency outlier; robot-side freshness checks
remain required even after startup warmup.

Target association itself is small relative to inference. On a 1280x720
synthetic frame it measured 0.301 ms median / 0.356 ms p95 for one candidate and
0.866 / 1.017 ms for four candidates. In a six-second repeated-frame TensorRT
run with detector prefetch, strict mode and target locking produced 19.18 and
19.30 FPS respectively; p95 latency was 97.65 and 97.98 ms. The difference is
within normal run variance. A real-model two-person composite replay also
confirmed that one selected detection reached pose on every output frame.
After moving capture outside the library, the timestamped-matrix API submitted
89 frames and produced 87 at 29.40 FPS with 156.70 ms p95 latency at 384 pixels,
batch 3, and detector prefetch. The preceding source-owned pipeline measured
29.22 FPS and 163.01 ms on the same replay, so the new boundary introduced no
measurable regression. The final two frames could not form a complete batch.
These checks validate execution and overhead, not identity accuracy on a
tracking benchmark.

In an earlier controlled run on an RTX 5090 with driver 595.84 (the host reports
CUDA 13.2), PyTorch 2.7.1 cu128, TensorRT 10.16, the repository example person,
fixed supplied intrinsics, the direct in-process output interface, and the
default four warmup iterations, a controlled six-second, 179-frame/30-FPS run
measured:

| Metric | Result |
| --- | ---: |
| Capture rate | 29.56 FPS |
| Skeleton output rate | 15.69 FPS |
| Estimator (inline detection + pose) p50 / p95 | 61.09 / 64.21 ms |
| Capture-to-output p50 / p95 / p99 | 74.80 / 95.85 / 99.73 ms |
| Captured / inferred / overwritten | 179 / 95 / 84 frames |

These are host capture-to-output measurements, not camera exposure-to-robot
actuation measurements. Camera exposure, USB/network buffering, actor
scheduling, retargeting, and the robot control loop must be added to the total
budget.

The speedups used by the balanced path are additive and independently
fallback-safe:

- skip the 18,439-vertex corrective/blendshape/skinning path and evaluate the
  exact MHR kinematic skeleton directly;
- return only positions, rotations, and confidence instead of transferring the
  mesh to the CPU;
- batch body, left-hand, and right-hand crops within each frame;
- prepare crops on the GPU and reuse the uploaded full image;
- cache the invariant GPU ray-conditioning pixel lattice;
- reuse TensorRT input/output buffers with explicit CUDA stream dependencies;
- replay fixed-shape decoder CUDA Graphs to remove Python/kernel-launch gaps;
- remove unconditional cache flushes and synchronization that serialized the
  hot path;
- use calibrated intrinsics and skip the per-frame FOV network.

The direct skeletal shortcut was checked against MHR's public full forward and
produced the same 127-joint skeleton state. GPU crop preparation reduced the
measured path by about 31 ms; versus the original CPU transform, the example
frame changed joints by 0.214 mm mean / 1.13 mm maximum and rotations by 0.050
degrees mean / 0.236 degrees maximum.

The cached ray lattice reduced an isolated same-process inference comparison
from 126.56 to 100.80 ms and agreed with the original calculation to within
`9.6e-7` in position and `2.2e-6` in rotation-matrix elements. With that cache
in place, explicit decoder CUDA Graphs reduced the current 512-pixel balanced
path from 88.56 ms mean to 61.19 ms mean. Alternating an image and its mirrored
version confirmed that replay updates its inputs; graph/eager results differed
by at most `8.4e-7` m and `2.1e-6` per rotation-matrix element.

Extending those graphs to fixed temporal-batch shapes reduced an integrated
batch-3 call from 141.80 to 126.76 ms mean and increased frame-equivalent
throughput from 21.16 to 23.67 FPS (+11.9%). Graph/eager batch-3 results differed
by 0.00073 mm mean joint position and 0.0073 degrees mean joint rotation.

## Resolution speed/accuracy tradeoff

Each engine is built at its stated resolution; lower-resolution runs are not a
512 engine fed a differently sized tensor. Fifteen steady single-frame runs on
the repository example measured:

| Resolution | Mean / p95 estimator time | Single-frame rate | Speedup vs 512 |
| ---: | ---: | ---: | ---: |
| 512 | 60.80 / 63.17 ms | 16.45 FPS | reference |
| 448 | 55.74 / 58.10 ms | 17.94 FPS | 9.1% |
| 384 | 48.11 / 51.35 ms | 20.79 FPS | 26.4% |

At the same 448 resolution, TensorRT versus PyTorch differed by 0.287 mm mean
joint position and 0.104 degrees mean joint rotation, showing that engine
conversion itself is faithful. Resolution reduction is the material tradeoff.
For the 65-joint teleop subset, relative to 512 on this one image:

| Resolution | Mean camera-space position | Mean global rotation | Root translation |
| ---: | ---: | ---: | ---: |
| 448 | 19.77 mm | 7.27 degrees | 6.73 mm |
| 384 | 41.89 mm | 14.81 degrees | 16.15 mm |

At 448, root-relative body and finger positions differed by 9.50 and 27.68 mm;
at 384 they differed by 18.55 and 45.52 mm. Fingers and wrists, especially the
left pinky/ring chains on this image, drive most of the lower-resolution error.
These are reference-output deltas, not ground-truth accuracy measurements.
Consequently 512 remains the fidelity default, 448 is a moderate compromise,
and 384 is a throughput-oriented option.

A tested 416 engine was deliberately rejected. It was fast (49.57 ms median),
but both PyTorch and TensorRT shifted the root by about 1.04 m versus 512 because
416 produces a 26x26 feature grid. TensorRT still matched PyTorch within 0.279
mm position and 0.075 degrees rotation, proving this was a full-model spatial
compatibility issue rather than engine conversion. The multiple-of-64 guard
prevents this silent failure.

In a paced 20-second, 599-frame replay, useful operating points were:

| Configuration | Skeleton rate | p95 latency | Overwritten |
| --- | ---: | ---: | ---: |
| 512, batch 4, inline | 23.10 FPS | 297.86 ms | 133 |
| 448, batch 4, inline | 26.67 FPS | 272.56 ms | 61 |
| 384, batch 4, inline | 29.77 FPS | 228.60 ms | 0 |
| 384, batch 3, prefetch | 29.82 FPS | 166.68 ms | 0 |

Decoder FP16 and BF16 were also rejected. In a round-robin isolated test, FP32
averaged 98.56 ms, FP16 103.26 ms, and BF16 104.00 ms. FP16 introduced 1.00 mm
mean position drift, while BF16 introduced 10.16 mm. The default therefore
keeps decoder math in FP32 and obtains its speedup from CUDA Graph replay.

## Temporal batching tradeoff

The model already batches the body and both hand crops from one frame. Batching
several *time-adjacent frames* is a different optimization: it raises aggregate
throughput but waits for the batch to fill and delays the oldest frame. The
batched estimator runs YOLO once per input frame, then batches the separate RGB
images through GPU crop preparation, the DINOv3 backbone, body/hand decoders,
refinement, and skeletal output. In strict mode, every frame must contain
exactly one detected person. Target-locking mode first selects one consistent
detection per frame; if any frame in the batch is ambiguous or unmatched, that
batch is rejected.

On the same RTX 5090, a six-second, 179-frame, paced 30 FPS replay measured the
complete path with inline detection. These historical rows predate the split
stage fields, so `Estimator` includes both detection and pose:

| Temporal batch | Skeleton rate | Estimator p50 / p95 | Latency p50 / p95 | Result |
| ---: | ---: | ---: | ---: | --- |
| 1 | 15.69 FPS | 61.09 / 64.21 ms | 74.80 / 95.85 ms | Lowest latency; default |
| 2 | 19.83 FPS | 96.46 / 98.11 ms | 131.67 / 148.69 ms | Strong latency/throughput middle point |
| 3 | 21.24 FPS | 132.26 / 137.33 ms | 188.21 / 232.06 ms | Higher throughput |
| 4 | 22.77 FPS | 164.38 / 168.27 ms | 235.34 / 295.33 ms | Highest tested inline throughput |

Detector prefetch changes the scheduling tradeoff. It improves completed
throughput for batches 1-3 but adds queueing/contended-GPU latency. At batch 4,
where the GPU is already saturated, it is counterproductive:

| Batch | Inline FPS / p95 latency | Prefetch FPS / p95 latency | FPS change |
| ---: | ---: | ---: | ---: |
| 1 | 15.69 / 95.85 ms | 16.19 / 120.99 ms | +3.2% |
| 2 | 19.83 / 148.69 ms | 21.11 / 189.67 ms | +6.5% |
| 3 | 21.24 / 232.06 ms | 22.11 / 241.61 ms | +4.1% |
| 4 | 22.77 / 295.33 ms | 19.61 / 331.72 ms | -13.9% |

These results make batch 1 inline the low-latency choice, batch 2 with prefetch
a useful middle point, batch 3 with prefetch a higher-throughput choice, and
batch 4 inline the maximum-throughput choice measured here. Actual camera
content can change detector time and therefore the exact crossover. The
batch-3 output differed from batch 1 by 0.115 mm mean joint position and 0.038
degrees mean joint rotation on the repository example. Supplying prefetched
detections instead of detecting inline changed positions by at most 0.00054 mm
and rotation-matrix elements by at most `8.3e-6`.

The fixed single-frame profile improved the complete path by only about 1%, so
it is not deployed as a separate engine. The multi-profile engine is useful at
larger batches: its exact batch-12 profile made the backbone about 4.3% faster
than one flexible 3-to-12 profile, while storing all exact profiles in one
roughly 1.6 GB engine. Choose the point on the measured throughput/latency curve
that fits the robot controller, and leave headroom for actor scheduling,
retargeting, and robot-side control.

## Current performance profile

Synchronized stage timing for a steady 384, batch-3 balanced pose call measured
about 29.8 ms in the DINOv3 TensorRT backbone, 22.1 ms in the body/hand
decoders, and 15.0 ms in hand/body fusion. Roughly 10.8 ms of that fusion stage
is the established keypoint-prompt refinement; the `fast` profile skips it but
can lose person/pose alignment, so `balanced` keeps it.

GPU telemetry during a steady 512, batch-4 run showed about 80% coarse GPU
utilization but only 57.5% SM activity, 16.9% SM occupancy, 28.3% tensor-core
activity, and 18.8% DRAM activity. The workload is limited by small kernels and
stage boundaries rather than one fully saturated compute or memory kernel.
Running the body and hand decoders on separate CUDA streams was tested and
rejected: it removed the combined CUDA-Graph advantage and worsened pose p50
from 77.22 to 83.80 ms (+8.5%) with no throughput gain.
