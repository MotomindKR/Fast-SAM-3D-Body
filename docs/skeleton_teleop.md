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

The supplied DINOv3 TensorRT engine has a fixed 512-pixel spatial shape, so
`--image-size 512` uses it. Choosing 384 or 448 falls back to the PyTorch
backbone and is not necessarily faster. Decoder `torch.compile` is disabled in
these profiles: on this RTX 5090 test system it added about 40 seconds of
startup/first-shape compilation and then measured 118 ms per frame versus
about 89 ms without it.

The process reports capture rate, publication rate, inference time, dropped
stale frames, and capture-to-publication latency every two seconds. It exits
with status 2 when a completed run has p95 latency above 300 ms. To benchmark
without opening a publisher socket, add `--no-output`.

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

Capture and inference run on separate threads around a capacity-one slot. When
inference is busy, a new frame overwrites the waiting frame. This bounds queue
delay: publication FPS can be lower than camera FPS without making the robot
act on an increasingly old pose. Filtering is a causal, timestamp-aware
exponential filter and adds no frame queue; set `--smoothing-ms 0` to disable
it.

On an RTX 5090 with driver 595.84 (the host reports CUDA 13.2), PyTorch 2.7.1
cu128, TensorRT 10.16, the repository example person, fixed supplied
intrinsics, the in-process callback publisher, and the default four warmup
iterations, a controlled 90-frame/30-FPS run measured:

| Metric | Result |
| --- | ---: |
| Capture rate | 29.12 FPS |
| Published skeleton rate | 10.68 FPS |
| Inference p50 / p95 | 88.90 / 95.89 ms |
| Capture-to-publish p50 / p95 / p99 | 107.98 / 124.12 / 163.62 ms |
| Captured / published / overwritten | 90 / 33 / 57 frames |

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
- reuse TensorRT input/output buffers with explicit CUDA stream dependencies;
- remove unconditional cache flushes and synchronization that serialized the
  hot path;
- use calibrated intrinsics and skip the per-frame FOV network.

The direct skeletal shortcut was checked against MHR's public full forward and
produced the same 127-joint skeleton state. GPU crop preparation reduced the
measured path by about 31 ms; versus the original CPU transform, the example
frame changed joints by 0.214 mm mean / 1.13 mm maximum and rotations by 0.050
degrees mean / 0.236 degrees maximum.

## Why temporal batches are not the live default

The model already batches the body and both hand crops from one frame. Batching
several *time-adjacent frames* is a different optimization: it raises aggregate
throughput but waits for the batch to fill and delays the oldest frame. A
controlled temporal-batch benchmark made that tradeoff explicit:

| Temporal batch | Batch compute | Throughput | Capture-to-result at 30 FPS |
| ---: | ---: | ---: | ---: |
| 1 | about 156 ms | 6.4 FPS | about 156 ms |
| 2 | about 244 ms | 8.2 FPS | about 277 ms for the oldest frame |
| 4 | about 397 ms | 10.1 FPS | about 447 ms for the oldest frame |

Those measurements predate the skeletal-only and GPU-preparation shortcuts,
but they show the scheduling cost: batch 4 violates the 300 ms requirement,
and batch 2 leaves little budget for capture, transport, retargeting, and robot
control. The optimized single-frame wrapper now exceeds the old batch-4
throughput while keeping p95 latency near 124 ms, so temporal batch size 1 is
intentional. Offline processing can still use larger batches when throughput,
not response time, is the objective.
