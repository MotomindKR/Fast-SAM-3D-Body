# Camera sender and 3D skeleton client

`fastsam3dbody-client` is a separate desktop process for a camera operator. It
shows the local camera on the left, sends the same unrectified camera frames to
an inference machine as RTP/H.264 over UDP, subscribes to that machine's
skeletal gRPC service, and renders the result in an interactive OpenGL view on
the right. It does not run a model or construct a mesh.

The two paths are deliberately independent and latest-only:

```text
camera -> GStreamer tee -> bounded RGB appsink -> Qt video pane
                      `-> H.264/RTP -> UDP -> inference service

inference service -> gRPC skeleton stream -> latest snapshot -> OpenGL pane
```

PySide6 owns the GUI event loop. `pyqtgraph.opengl` draws only points and bone
segments. Camera pulling and the synchronous gRPC subscription run in worker
threads, and the GUI polls one immutable newest snapshot at its configured
refresh rate. A slow redraw therefore cannot build a video or skeleton backlog.

## Run both processes

First prepare the receiver on the inference machine. Copy the file matching
the camera lens model and replace all example calibration values:

```bash
nix develop
cp examples/service.udp.pinhole.yaml service.yaml
# Or start with examples/service.udp.fisheye.yaml.
fastsam3dbody-serve --config service.yaml --check-config
```

Prepare the client on the camera/display machine. Edit both `host=` in the
GStreamer pipeline and `grpc.target` to name the inference machine:

```bash
nix develop .#client
cp examples/client.camera.yaml client.yaml
fastsam3dbody-client --config client.yaml --check-config
fastsam3dbody-client --config client.yaml
```

On macOS, the client-only shell is also the default and contains no inference
dependencies, so either `nix develop` or `nix develop .#client` works. Start
from the AVFoundation example instead of the Linux V4L2 example:

```bash
nix develop .#client
cp examples/client.macos.yaml client.yaml
# Edit videosink host=... and grpc.target, then:
fastsam3dbody-client --config client.yaml --check-config
fastsam3dbody-client --config client.yaml
```

The first camera launch should cause macOS to request Camera access for the
terminal application. If access was denied, enable it under System Settings →
Privacy & Security → Camera. List the camera devices visible to GStreamer with
`gst-device-monitor-1.0 Video/Source` and set `device-index` in the pipeline.
The macOS shell targets Apple Silicon (`aarch64-darwin`). Nix supplies Python
3.11 and native GStreamer/PyGObject, while uv installs only the pinned client
wheels into `.client-venv`. It does not use the inference `.venv` or install
CUDA, Torch, TensorRT, OpenCV, model dependencies, or checkpoints.

Starting the client first is convenient: it can send UDP continuously and its
gRPC worker will reconnect until inference becomes ready. Then launch the
receiver/model process on the inference machine:

```bash
fastsam3dbody-serve --config service.yaml
```

Starting the service first also works if camera packets arrive within its
configured GStreamer startup timeout. The UDP examples allow 30 seconds.

`--check-config` parses the strict YAML and GStreamer topology and checks that
the configured elements are a real named `appsink` and `udpsink`. It does not
open the camera, send packets, connect to gRPC, or create a window. Unknown YAML
keys are errors. The JSON contract is available with:

```bash
fastsam3dbody-client --print-config-schema
```

Use `examples/client.test.yaml` to replace the physical camera with a moving
GStreamer test pattern. It still sends UDP and attempts the configured gRPC
connection, and its 1280x720 encoded branch matches both UDP receiver examples.
The GUI also remains useful while the inference service is offline.

The camera example expects `/dev/video0` to offer 1280x720 MJPEG at 30 Hz.
Discover actual modes with `v4l2-ctl --list-formats-ext` and change the source
caps and decoder accordingly. The transmitted dimensions must exactly match
the inference service's `camera.input_width` and `camera.input_height`.

## Configuration boundaries

The full sender graph is supplied as a YAML block scalar. It must contain:

- one named preview `appsink` negotiating fixed-size `video/x-raw,format=RGB`;
- one named `udpsink`; and
- bounded, downstream-leaky queues after the tee.

The client enforces a capacity-one, unsynchronized preview sink and makes the
UDP sink asynchronous. The provided graph uses CPU `x264enc` with zerolatency
and ultrafast settings. This avoids competing for GPU time when client and
inference happen to share a machine. An available hardware encoder such as
`nvh264enc` can be substituted entirely in YAML when client CPU use matters;
the matching receiver still sees H.264 RTP.

The transported image is the raw, optically distorted camera view, although it
is H.264-compressed for viable network bandwidth. The inference service alone
decodes and rectifies it from the supplied pinhole or OpenCV-fisheye
calibration, and gives the model the resulting rectified camera matrix. Do not
undistort or resize the sender's encoded branch unless the server calibration
is changed to match that exact image.

The preview branch may be downscaled independently because it never enters the
model. Its size is declared by `preview_width` and `preview_height`.

## GUI behavior

The OpenGL view maps OpenCV camera coordinates `(right, down, forward)` to the
display's `(right, forward, up)` axes. By default it subtracts the root joint
for a stable teleoperation view. Joint and bone colors reflect confidence, and
elements below `confidence_threshold` are hidden.

- Left drag rotates the skeleton.
- Middle drag pans.
- The mouse wheel zooms.
- `R` restores the initial camera view.
- `T` or the **Reset lost target** button calls `ResetTarget` after a terminal
  `LOST` event. The control stays disabled in other tracking states.
- `Q`, Escape, or closing the window shuts down all workers and GStreamer.

The client reconnects to gRPC with capped exponential backoff. It obtains and
validates `GetStreamInfo` after each reconnection, clears stale geometry when a
new `stream_instance_id` appears, and refuses malformed hierarchy or packed
array shapes. It also requires `body_representation: smplx_body_22`, preventing
an older MHR stream from being rendered under the wrong joint semantics. A
camera/GStreamer failure closes the client because the process
can no longer fulfill its sending role; an unavailable inference service is
nonfatal and remains visible as reconnecting status.

The client prefers the combined `SubscribeEvents` stream. An `OCCLUDED`,
`AMBIGUOUS`, `LOST`, or `UNLOCKED` event immediately clears the 3D pose and
shows the tracking state, reason, track ID, and candidate count in the right
pane. It falls back to the legacy skeleton-only `Subscribe` RPC when connected
to an older service, in which case only the prior stale-pose timeout is
available.

The left and right panes show their independently newest values. The current
protocol does not embed a shared sender frame ID in both RTP and gRPC, so this
is low-backlog monitoring rather than frame-locked visualization. A future
overlay or measurement tool requiring exact correspondence should add a
capture timestamp/ID transport contract rather than infer synchronization from
arrival time.

## Network and TLS

The examples use UDP port 5000 and TCP port 50051. Permit only the necessary
source/destination through the host firewall. RTP/UDP is neither encrypted nor
authenticated. Plaintext gRPC is appropriate only on a trusted private LAN.

For a TLS-enabled server, configure the client with the issuing certificate:

```yaml
grpc:
  target: inference.example.test:50051
  tls:
    root_certificate: secrets/ca.crt
```

TLS paths resolve relative to the client YAML. `server_name_override` is also
available for controlled deployments connecting by IP to a certificate issued
for a DNS name. Environment variables in string values use `${NAME}` syntax;
missing variables fail configuration loading.

This viewer is diagnostic software, not a robot safety controller. Any actor
using its corresponding skeletal stream still needs freshness and confidence
gates, velocity/joint/collision limits, and an independent hardware emergency
stop.
