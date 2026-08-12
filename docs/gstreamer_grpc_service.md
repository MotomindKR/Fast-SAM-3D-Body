# GStreamer to gRPC skeletal service

`fastsam3dbody-serve` is the process-oriented deployment wrapper. It accepts
one raw video stream through a user-supplied GStreamer graph, rectifies every
frame with the supplied calibration, runs body inference, converts the result
to the standard 22-joint SMPL-X body hierarchy, and serves the latest joints to
gRPC subscribers. It does not transmit a mesh, SMPL/SMPL-X parameters, video,
or ZMQ messages.

The existing `teleop` package remains the transport-free API for applications
that want to supply timestamped NumPy matrices directly.

For a ready-made remote camera sender and side-by-side Qt/OpenGL viewer, see
[`camera_client.md`](camera_client.md). Its matching RTP/H.264 receiver examples
are `examples/service.udp.pinhole.yaml` and
`examples/service.udp.fisheye.yaml`.

## Run it

Enter the repository environment and copy the appropriate example:

```bash
nix develop
cp examples/service.pinhole.yaml service.yaml
fastsam3dbody-serve --config service.yaml --check-config
fastsam3dbody-serve --config service.yaml
```

The check command validates the strict YAML schema, model/TensorRT artifacts,
camera maps, GStreamer syntax, named appsink, and TLS files without opening the
source or allocating the model on the GPU. Unknown YAML keys are errors. Print
the machine-readable configuration contract with:

```bash
fastsam3dbody-serve --print-config-schema
```

Default checkpoint paths resolve from this source checkout, matching the core
path-dependency behavior. A wheel installed without the checkout's local model
assets must set `inference.repository_root` or explicit absolute artifact paths.

The learned MHR-to-SMPL weights and public surface map are included. The
licensed neutral SMPL-X model is not. Put your downloaded model at the default
location (a symlink is fine):

```bash
ln -s /absolute/path/to/SMPLX_NEUTRAL.npz \
  mhr2smpl/data/SMPLX_NEUTRAL.npz
```

Alternatively set `inference.smplx_model` to an absolute path in YAML. Only its
template and shape-dependent joint regressor are loaded; no SMPL-X mesh is
created from that model at runtime.

The complete GStreamer graph is configured as a YAML block scalar. It must
finish at the configured named `appsink` and negotiate
`video/x-raw,format=RGB` at exactly `camera.input_width` by
`camera.input_height`. The service overrides the sink to keep one newest
buffer, drop older buffers, disable clock synchronization, and avoid signal or
last-sample overhead. CPU `avdec_h264` from `gst-libav` is available in the Nix
shell. Other installed decoders can be selected in YAML, but their availability
and performance are deployment-specific.

This path uses GStreamer directly through prebuilt PyGObject introspection. It
does not use `cv2.VideoCapture` and does not require compiling OpenCV with
GStreamer. The ordinary prebuilt OpenCV wheel is used only for the calibrated
CPU remap.

Set `inference.inference_mode` to `full` for body plus refined hands, or `body`
to skip both hand crops, the hand decoder, hand/body fusion, and hand-derived
refinement. The default `output_representation: smplx_body_22` then runs the
repository's learned MHR-to-SMPL converter and lightweight SMPL-X forward
kinematics. It emits pelvis, spine, legs, neck/head, shoulders, elbows, and
wrists; fingers and mesh vertices are not sent. The learned network was trained
for SMPL pose and shape, while the compatible 22-joint body chain is evaluated
on SMPL-X. The active mode and exact representation are reported by
`GetStreamInfo`.

String values support `${ENVIRONMENT_VARIABLE}` expansion after safe YAML
parsing. Missing variables fail startup. Declared artifact and TLS paths are
resolved relative to the YAML file. The service never prints the configured
pipeline; URI user information is redacted from top-level errors. Prefer a
protected secret source and avoid placing credentials directly in a tracked
YAML file. File locations embedded inside the GStreamer pipeline are interpreted
by GStreamer, so make them absolute (environment expansion is useful here) or
run the process from a known working directory.

## Calibration and timestamps

The camera section describes the raw image before any service-side
rectification:

- `pinhole` uses OpenCV Brown-Conrady distortion with 4, 5, or 8 coefficients.
- `opencv_fisheye` uses OpenCV's four-coefficient fisheye/Kannala-Brandt model.
- `rectification.output_width`, `output_height`, and `balance` are mandatory.
  A balance of zero keeps more valid pixels/crops more aggressively; one
  retains more field of view and may expose black borders.

Maps are precomputed once as OpenCV fixed-point `CV_16SC2` maps. Frames use a
linear CPU remap with a black constant border. The model receives the computed
rectified camera matrix K-prime, never the raw distorted K. Camera calibration
must match the exact raw dimensions and orientation negotiated by GStreamer.

Every GStreamer buffer must have a non-negative, strictly increasing PTS. The
clock origin is arbitrary. A missing/repeated/backward PTS, a discontinuity
flag after the first frame, EOS, or a GStreamer bus error terminates the process
with a nonzero exit so a supervisor can restart the complete stream/model
instance. Configure live sources to produce timestamps, for example with
`do-timestamp=true` when appropriate.

## gRPC contract

The versioned protobuf source is
[`fastsam_service/proto/skeleton.proto`](../fastsam_service/proto/skeleton.proto).
The service exposes:

- `GetStreamInfo`: invariant joint names/parents, `body_representation`,
  converter identity, conventions, raw calibration, rectified K-prime, profile,
  inference mode, config hash, and process instance ID.
- `SubscribeEvents`: the recommended stream. Its `StreamEvent` oneof carries
  either a skeleton or an explicit tracking transition with state, reason,
  track ID, candidate count, and source timestamp. No fabricated pose is sent
  while a target is occluded, ambiguous, or lost.
- `Subscribe`: the original skeleton-only stream, retained for compatibility.
  Each stream has a capacity-one latest-result queue, so a slow consumer skips
  intermediate results rather than creating an application backlog.
- `GetStatus`: readiness, current tracking state/reason/track ID,
  source/inference rates, drops, and p95 stage timings.
- `ResetTarget`: explicitly releases the tracked person and clears the causal
  filter plus every application-level cached output. It is unavailable when
  `person_selection: strict` is configured. Its response contains an output
  monotonic cutoff; after a reset, discard any already-in-flight frame at or
  below that cutoff.

On `OCCLUDED`, `AMBIGUOUS`, `LOST`, or `UNLOCKED`, the service clears all
cached and queued skeletons and rejects an older in-flight result. A new
subscriber therefore cannot receive a pose from before the transition.
`LOST` is terminal for the current target lock; call `ResetTarget` to return to
`UNLOCKED` and permit a new acquisition.

Run the small synchronous example client in another shell:

```bash
python examples/grpc_skeleton_client.py --target 127.0.0.1:50051
```

Joint positions and root translation are metres in OpenCV camera coordinates
(+x right, +y down, +z forward). Quaternions are `xyzw`. Fetch `GetStreamInfo`
once per `stream_instance_id` before reshaping frame arrays. The published
`pipeline_latency_ms` starts when the rectified matrix is submitted; the
separate `rectification_ms` field reports the CPU remap. The optional
`conversion_ms` field reports learned conversion plus body-joint FK. Protobuf
serialization, gRPC transport, and client scheduling are additional
client-observed latency.

The default listener is loopback and plaintext. Binding plaintext gRPC beyond
loopback logs a warning and is intended only for a trusted LAN. To enable
one-way server TLS:

```yaml
grpc:
  listen: 0.0.0.0:50051
  tls:
    certificate: secrets/server.crt
    private_key: secrets/server.key
```

This service is not a robot safety controller. Consumers still need a freshness
watchdog, confidence gates, joint/velocity/collision limits, and a hardware
emergency stop.

To regenerate the checked-in Python bindings after an intentional protobuf
change, enter `nix develop` and run:

```bash
python -m grpc_tools.protoc -I. \
  -I"$(python -c 'import grpc_tools, pathlib; print(pathlib.Path(grpc_tools.__file__).parent / "_proto")')" \
  --python_out=. --grpc_python_out=. \
  fastsam_service/proto/skeleton.proto
```
