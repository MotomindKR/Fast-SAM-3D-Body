# Fast SAM 3D Body

### [ECCV 2026] Accelerating SAM 3D Body for Real-Time Full-Body Human Mesh Recovery

[Timing Yang](http://yangtiming.github.io)<sup>1</sup>, [Sicheng He](https://hesicheng.net)<sup>1</sup>, [Hongyi Jing](https://hongyijing.me)<sup>1</sup>, [Jiawei Yang](https://jiawei-yang.github.io)<sup>1</sup>, [Zhijian Liu](https://zhijianliu.com)<sup>2,3</sup>, [Chuhang Zou](https://zouchuhang.github.io)<sup>4</sup><sup>†</sup>, [Yue Wang](https://yuewang.xyz)<sup>1,3</sup><sup>†</sup>

<sup>1</sup>USC Physical Superintelligence (PSI) Lab &nbsp; <sup>2</sup>University of California, San Diego &nbsp; <sup>3</sup>NVIDIA &nbsp; <sup>4</sup>Meta Reality Labs

<sup>†</sup> Joint corresponding authors

<p align="center">
  <a href="https://arxiv.org/abs/2603.15603">
    <img src="https://img.shields.io/badge/arXiv-Paper-b31b1b?style=for-the-badge&logo=arxiv&logoColor=white" alt="Paper">
  </a>
  &nbsp;
  <a href="https://yangtiming.github.io/Fast-SAM-3D-Body-Page/">
    <img src="https://img.shields.io/badge/🌐_Project-Page-4285F4?style=for-the-badge" alt="Project Page">
  </a>
</p>

<p align="center">
  <img src="assets/teaser.png" width="900">
</p>

> **Speed-accuracy overview of Fast SAM 3D Body.** Top left: Qualitative results on in-the-wild images show our framework preserves high-fidelity reconstruction. Top right: Our method achieves up to a **10.25x** end-to-end speedup over SAM 3D Body and replaces the iterative MHR-to-SMPL bottleneck with a **10,000x** faster neural mapping. Bottom: Our system enables real-time humanoid robot control from a single RGB stream at **~65 ms** per frame on an NVIDIA RTX 5090.

## Abstract

SAM 3D Body (3DB) achieves state-of-the-art accuracy in monocular 3D human mesh recovery, yet its inference latency of several seconds per image precludes real-time application. We present **Fast SAM 3D Body**, a training-free acceleration framework that reformulates the 3DB inference pathway to achieve interactive rates. By decoupling serial spatial dependencies and applying architecture-aware pruning, we enable parallelized multi-crop feature extraction and streamlined transformer decoding. Moreover, to extract the joint-level kinematics (SMPL) compatible with existing humanoid control and policy learning frameworks, we replace the iterative mesh fitting with a direct feedforward mapping, accelerating this specific conversion by over 10,000x. Overall, our framework delivers up to a **10.9x** end-to-end speedup while maintaining on-par reconstruction fidelity, even surpassing 3DB on benchmarks such as LSPET. We demonstrate its utility by deploying Fast SAM 3D Body in a vision-only teleoperation system that enables **real-time humanoid control** and the direct collection of manipulation policies from a single RGB stream.

<p align="center">
  <img src="assets/comparison.png" width="900">
</p>

> **Qualitative comparison.** The original SAM 3D Body (left) and our Fast variant (right) yield visually comparable mesh reconstructions across diverse poses and multi-person scenes on 3DPW and EMDB.

## Getting Started

### Environment

Please refer to [SAM 3D Body](https://github.com/facebookresearch/sam-3d-body) for environment setup, or use our setup script:

```bash
bash setup_env.sh
conda activate fast_sam_3d_body
```

#### Nix + uv

On x86_64 Linux, the repository also includes a Nix shell and a uv lockfile.
Nix provides CUDA 12.8, the compiler, and native graphics libraries; uv manages
the Python 3.11 environment. Entering the shell installs the pinned Python and
synchronizes `.venv` automatically:

```bash
nix develop
```

The first entry can take a while because PyTorch and TensorRT download large
CUDA-enabled wheels. They are cached, so later shell entries are fast.
Detectron2 is only built when the optional `legacy-vitdet` extra is requested.

With direnv installed, `direnv allow` provides the same environment whenever
you enter the repository. Run Python commands directly after entering the
shell, or use `uv run`, for example:

```bash
uv run python -c "import torch; print(torch.cuda.is_available())"
```

The host still needs an NVIDIA driver compatible with CUDA 12.8. A newer driver
that reports CUDA 13.x in `nvidia-smi` is backward-compatible and does not need
to be downgraded: the Nix shell supplies the CUDA 12.8 compiler expected by the
`torch` cu128 wheels. This is also new enough to support the RTX 5090's `sm_120`
architecture. Do not compile extensions with a system CUDA 13.x toolkit. Model
weights and TensorRT engines are deliberately excluded from the environment
and must be downloaded or generated as described below.

TensorRT is pinned to 10.16.1.11. TensorRT 11's FP16 exporter requires NVIDIA
ModelOpt and PyTorch 2.8, while this environment uses the verified PyTorch
2.7.1 cu128 stack.

### Checkpoints

```
checkpoints/
├── sam-3d-body-dinov3/       # Auto-downloaded from HuggingFace on first run
│   ├── model.ckpt
│   └── assets/
│       └── mhr_model.pt
├── yolo/                     # Place YOLO-Pose weights here
│   ├── yolo11m-pose.pt
│   └── yolo11m-pose.engine   # Generated by convert_yolo_pose_trt.py (optional)
└── moge_trt/                 # Generated by build_tensorrt.sh (optional)
    └── moge_dinov2_encoder_fp16.engine
```

### Run

```bash
# Optimized (torch.compile + TensorRT)
bash run_demo.sh
```

For a headless, skeletal-only camera stream intended for robot retargeting, use
[`run_skeleton_teleop.py`](run_skeleton_teleop.py). It uses a latest-frame
pipeline and does not render a mesh or open a window. Setup, output schema,
benchmarks, and in-process actor examples are in
[`docs/skeleton_teleop.md`](docs/skeleton_teleop.md).
The core is an installable uv path dependency whose only live input is a
timestamped `uint8[H,W,3]` RGB NumPy matrix; camera and decoder ownership remain
with the consuming application.
Legacy SMPL conversion, RealSense, and ViTDet dependencies are optional extras
and are not installed by this skeletal runtime path.
The wrapper defaults to strict single-person input and also offers an opt-in
multi-person target lock (`--person-selection track`) that rejects ambiguous
identity changes and requires an explicit reset after target loss.
Use `--inference-mode body` to skip hand-crop inference and refinement when a
robot only needs the coarse body-decoder skeleton; `full` remains the fidelity
default.

For a standalone deployment process, `fastsam3dbody-serve` instead owns one
user-configured GStreamer source, rectifies raw pinhole or fisheye frames using
the supplied calibration, converts MHR output into a 22-joint SMPL-X body
hierarchy, and streams only those joints over gRPC. It uses
prebuilt GStreamer/PyGObject packages from Nix and does not require an OpenCV
rebuild. See [the GStreamer/gRPC service guide](docs/gstreamer_grpc_service.md)
and [`examples/service.pinhole.yaml`](examples/service.pinhole.yaml).

The companion `fastsam3dbody-client` process previews a camera, tees its raw
view into a low-latency RTP/H.264 UDP sender, reconnects to the skeletal gRPC
stream, and displays a mouse-rotatable 3D skeleton beside the video using
PySide6 and OpenGL. See [the camera client guide](docs/camera_client.md),
[`examples/client.camera.yaml`](examples/client.camera.yaml), and the matching
[`examples/service.udp.pinhole.yaml`](examples/service.udp.pinhole.yaml).
It also has a macOS-compatible, inference-free Nix shell: enter it with
`nix develop .#client` and start from
[`examples/client.macos.yaml`](examples/client.macos.yaml). On macOS this
client shell is also the default selected by plain `nix develop`.

### TensorRT Acceleration (Optional)

```bash
# Convert all models (YOLO-Pose + MoGe encoder + DINOv3 backbone)
bash build_tensorrt.sh

# Or convert individually
python convert_yolo_pose_trt.py --model yolo11m-pose.pt --imgsz 640 --half
python convert_moge_encoder_trt.py --all
python convert_backbone_tensorrt.py --all

# Optional lower-latency 448x448 backbone (keeps the 512 engine intact)
python convert_backbone_tensorrt.py --all --image-size 448

# Optional temporal batching: one engine with exact 1/2/3/4-frame profiles
python convert_backbone_tensorrt.py --convert_trt \
  --fixed-batch-profiles 3,6,9,12
```

All generated engines are stored under `./checkpoints/` with adjacent JSON
manifests. Full-model image sizes must be multiples of 64; 384, 448, and 512
are tested. See the teleop guide for the benchmark matrix runner and measured
speed/accuracy tradeoffs.

## Real-World Deployment

For instructions on running the optional legacy ZMQ publisher, see
[docs/realworld_deployment.md](docs/realworld_deployment.md). Its dependencies
are not installed by the default transport-free environment.

We demonstrate a real-time, vision-only teleoperation system for the Unitree G1 humanoid robot using a single RGB camera, operating at ~65 ms end-to-end latency on an NVIDIA RTX 5090.

<p align="center">
  <img src="assets/teleop_qual.png" width="900">
</p>

> **Humanoid teleoperation.** The system tracks diverse whole-body motions including upper-body gestures (a), body rotations (b-e), walking (f), wide stance (g), single-leg standing (h), squatting (i), and kneeling (j).

<p align="center">
  <img src="assets/teleop_policy.png" width="900">
</p>

> **Humanoid policy rollout.** The robot grasps a box on the table with both hands, squats down, and steps to the right. Achieving 80% task success rate with 40 demonstrations collected via our system.

<p align="center">
  <img src="assets/supp_multiview_v1.png" width="900">
</p>

> **Single-View vs Multi-View.** Multi-view fusion resolves depth ambiguities inherent in single-view reconstruction, producing more accurate SMPL body estimates.

## AI Assistance Disclaimer

Parts of this repository, including code, documentation, tests, and performance
optimizations, may have been created or modified with generative AI assistance.
AI-assisted output can be incomplete or incorrect even when automated tests
pass. Independently review and validate all behavior before use, especially for
robot hardware, safety-critical systems, or deployments that could affect
people or property. AI assistance does not change the applicable licenses or
transfer responsibility for the use of this software.

## Citation

```bibtex
@article{yang2026fastsam3dbody,
  title={Fast SAM 3D Body: Accelerating SAM 3D Body for Real-Time Full-Body Human Mesh Recovery},
  author={Yang, Timing and He, Sicheng and Jing, Hongyi and Yang, Jiawei and Liu, Zhijian and Zou, Chuhang and Wang, Yue},
  journal={arXiv preprint arXiv:2603.15603},
  year={2026}
}
```

## Acknowledgements

This project builds upon [SAM 3D Body](https://github.com/facebookresearch/sam-3d-body) (3DB) and [Multi-HMR (MHR)](https://github.com/facebookresearch/MHR). We thank the original authors for releasing their models and codebases, which served as the foundation for our acceleration framework.
