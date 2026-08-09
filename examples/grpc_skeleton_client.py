from __future__ import annotations

import argparse

from google.protobuf import empty_pb2
import grpc
import numpy as np

from fastsam_service.proto import skeleton_pb2, skeleton_pb2_grpc


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", default="127.0.0.1:50051")
    args = parser.parse_args()

    with grpc.insecure_channel(args.target) as channel:
        stub = skeleton_pb2_grpc.SkeletonServiceStub(channel)
        info = stub.GetStreamInfo(empty_pb2.Empty())
        joint_count = len(info.joint_names)
        print(
            f"instance={info.stream_instance_id} joints={joint_count} "
            f"camera={info.camera.output_width}x{info.camera.output_height}"
        )
        for frame in stub.Subscribe(skeleton_pb2.SubscribeRequest()):
            positions = np.asarray(frame.joint_positions, dtype=np.float32).reshape(
                joint_count, 3
            )
            local_quaternions = np.asarray(
                frame.local_joint_quaternions, dtype=np.float32
            ).reshape(joint_count, 4)
            print(
                f"frame={frame.frame_id} root={positions[info.root_index]} "
                f"latency={frame.pipeline_latency_ms:.1f} ms"
            )
            # Feed positions/local_quaternions into robot retargeting here.
            del local_quaternions


if __name__ == "__main__":
    main()
