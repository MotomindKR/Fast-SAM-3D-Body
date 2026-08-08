# Low-latency skeleton teleoperation

This wrapper accepts a camera, video file, or network stream and publishes only
the model's native skeletal state. It does not construct the final mesh, run the
MHR-to-SMPL fitter, render, or open a window. The default is a 65-joint
body-and-hands subset; `--joint-set all` publishes all 127 native MHR joints.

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

The default `balanced` profile is the recommended teleoperation setting. It
keeps keypoint-prompt refinement enabled because disabling it caused a large
person/pose alignment regression in testing. Available profiles are:

| Profile | Keypoint refinement | Correctives | Intermediate predictions | Use |
| --- | --- | --- | --- | --- |
| `quality` | on | on | more | Highest-fidelity reference |
| `balanced` | on | off | pruned | Recommended live profile |
| `fast` | off | off | pruned | Experimental; alignment can fail |

Each DINOv3 TensorRT engine has a fixed spatial shape. The wrapper automatically
selects the matching 512 or 448 engine when it exists and otherwise falls back
to PyTorch. Build the optional 448 engine without replacing the 512 engine:

```bash
python convert_backbone_tensorrt.py --all --image-size 448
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
Batch 1 remains the low-latency default. Batches 2 and 3 can use detector
prefetch for additional completed-output throughput. Batch 4 is the fastest
tested inline setting, but detector prefetch hurts it because the GPU is already
saturated. The 300 ms value used below is a preferred operating target, not a
hard runtime limit.

Decoder `torch.compile` remains disabled: on this RTX 5090 test system it added
about 40 seconds of startup/first-shape compilation and then measured 118 ms
per frame versus about 89 ms without it. The fixed single-person path instead
uses explicit, shape-keyed CUDA Graphs for the initial body/hand decoders and
keypoint refinement, including temporal batches. Capture is absorbed by the
four default warmup calls; unsupported or changed shapes use eager execution.

The process reports capture rate, publication rate, inference or pose-stage
time, dropped stale frames, and capture-to-publication latency every two
seconds. With detector prefetch, the final JSON also reports detector-stage
p50/p95. Crossing 300 ms p95 emits a warning but does not fail the process. To
benchmark without opening a publisher socket, add `--no-output`.

For a file or RTSP URL, pass it as `--source`. File playback is paced using the
recorded frame rate by default; `--no-realtime-playback` processes it as fast as
possible. The uv OpenCV wheel in the supplied environment has FFmpeg but not
GStreamer support. `--backend gstreamer` therefore requires replacing OpenCV
with a GStreamer-enabled build. For low-latency network cameras, configure the
camera/decoder to drop old frames as well; the wrapper can eliminate its own
inference backlog but cannot remove buffering inside the camera, network, or
decoder.

## Receive the stream

The publisher binds to `tcp://*:5557` with topic `skeleton` by default. In a
second terminal, run:

```bash
python receive_skeleton_teleop.py --address tcp://127.0.0.1:5557
```

For an in-process robot controller, use `CallbackPublisher` and consume each
`SkeletonFrame` directly. For another process or computer, use the ZMQ stream.
Each message has seven multipart frames:

1. UTF-8 topic
2. JSON metadata and versioned schema
3. root translation, `float32[3]`
4. joint positions, `float32[J,3]`
5. local joint quaternions, `float32[J,4]`
6. global joint quaternions, `float32[J,4]`
7. per-joint confidence, `float32[J]`

`teleop.publishers.decode_skeleton_message()` validates and decodes these
parts. Positions are meters in OpenCV camera coordinates: +x right, +y down,
+z forward. Quaternions use `xyzw` order. Global quaternions map each native
MHR joint frame into the OpenCV camera frame; local quaternions are relative to
the published parent. `joint_names`, `joint_parents`, the root index,
source/capture/publication timestamps, tracking confidence, and latency are in
the JSON metadata. Local rotations and the exact native parent hierarchy are
the normal inputs for robot retargeting; subtract the root position if the
controller needs root-relative positions.

The wrapper deliberately rejects frames containing zero or multiple people
instead of allowing identity switches. A robot consumer must implement a
watchdog and enter a safe hold/stop state if no fresh packet arrives for its
chosen deadline (250 ms is a reasonable starting point). It should also reject
low `tracking_confidence` or low confidence on joints required by the current
motion. This vision wrapper does not replace robot-side joint-limit, collision,
velocity, or emergency-stop checks.

## Latency design and measured result

Capture and inference run on separate threads. The default uses a capacity-one
slot: when inference is busy, a new frame overwrites the waiting frame. An
opt-in temporal batch uses a bounded newest-frame deque of exactly the requested
size and also overwrites stale frames. `--nonblocking-detection` adds one
bounded detector worker: it prepares YOLO results for upcoming frames while the
single pose worker processes the preceding frame or batch. It never launches
two concurrent pose-model calls. Every stage remains bounded, so none of these
modes creates an accumulating backlog. Filtering is causal and timestamp-aware
and adds no frame queue; set `--smoothing-ms 0` to disable it.

On an RTX 5090 with driver 595.84 (the host reports CUDA 13.2), PyTorch 2.7.1
cu128, TensorRT 10.16, the repository example person, fixed supplied
intrinsics, the in-process callback publisher, and the default four warmup
iterations, a controlled six-second, 179-frame/30-FPS run measured:

| Metric | Result |
| --- | ---: |
| Capture rate | 29.56 FPS |
| Published skeleton rate | 15.69 FPS |
| Inference p50 / p95 | 61.09 / 64.21 ms |
| Capture-to-publish p50 / p95 / p99 | 74.80 / 95.85 / 99.73 ms |
| Captured / published / overwritten | 179 / 95 / 84 frames |

These are host capture-to-publish measurements, not camera exposure-to-robot
actuation measurements. Camera exposure, USB/network buffering, transport,
retargeting, and the robot control loop must be added to the total budget.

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

## 448-pixel speed/accuracy tradeoff

The dedicated 448 TensorRT engine is a real 448x448 engine with a 28x28 feature
map, not a 512 engine fed resized data. Fifteen steady runs on the repository
example measured:

| Backbone path | End-to-end p50 / p95 |
| --- | ---: |
| 512 TensorRT | 61.05 / 64.56 ms |
| 448 TensorRT | 55.83 / 57.44 ms |
| 448 PyTorch | 73.90 / 76.57 ms |

At the same 448 resolution, TensorRT versus PyTorch differed by 0.287 mm mean
joint position and 0.104 degrees mean joint rotation, showing that engine
conversion itself is faithful. Resolution reduction was the material tradeoff:
448 versus 512 TensorRT differed by 19.88 mm mean joint position, 5.81 degrees
mean joint rotation, and 4.42 pixels mean after projection on this example.
Consequently 512 remains the default; 448 is an opt-in throughput compromise,
not a drop-in accuracy-equivalent profile.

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
refinement, and skeletal output. Every frame must contain exactly one detected
person; otherwise that batch is rejected for identity safety.

On the same RTX 5090, a six-second, 179-frame, paced 30 FPS replay measured the
complete capture/queue/inference/output path with inline detection:

| Temporal batch | Published rate | Inference p50 / p95 | Latency p50 / p95 | Result |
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
that fits the robot controller, and leave headroom for transport, retargeting,
and robot-side control.
