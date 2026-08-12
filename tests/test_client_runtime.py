from __future__ import annotations

from concurrent import futures
import socket
import threading
import time

from google.protobuf import empty_pb2
import grpc
import numpy as np
import pytest

from fastsam_client.config import ClientGrpcConfig, ClientGStreamerConfig
from fastsam_client.grpc_subscriber import SkeletonSubscriber
from fastsam_client.protocol import (
    parse_skeleton_frame,
    parse_stream_event,
    parse_stream_info,
    parse_tracking_event,
)
from fastsam_client.state import ClientState
from fastsam_client.video import CameraUdpPipeline
from fastsam_service.config import CameraConfig, GStreamerConfig
from fastsam_service.gstreamer import GStreamerSource, load_gstreamer
from fastsam_service.proto import skeleton_pb2, skeleton_pb2_grpc


def _info(instance_id: str = "test-stream") -> skeleton_pb2.StreamInfo:
    return skeleton_pb2.StreamInfo(
        schema_version=1,
        stream_instance_id=instance_id,
        joint_names=["root", "hip", "knee"],
        joint_parents=[-1, 0, 1],
        root_index=0,
        coordinate_frame="camera_opencv",
        quaternion_order="xyzw",
        position_units="meters",
        inference_profile="balanced",
        inference_mode="body",
        joint_set="body",
        body_representation="smplx_body_22",
        converter="learned_mhr2smpl_multiview_single_view",
    )


def _frame(frame_id: int = 7) -> skeleton_pb2.SkeletonFrame:
    return skeleton_pb2.SkeletonFrame(
        frame_id=frame_id,
        source_timestamp_ns=100,
        output_monotonic_ns=200,
        root_translation=[0.0, 0.0, 2.0],
        joint_positions=[0.0, 0.0, 2.0, 0.1, 0.2, 2.0, 0.1, 0.8, 2.1],
        local_joint_quaternions=[0.0, 0.0, 0.0, 1.0] * 3,
        global_joint_quaternions=[0.0, 0.0, 0.0, 1.0] * 3,
        joint_confidence=[0.9, 0.8, 0.7],
        tracking_confidence=0.85,
        tracking_state="TRACKING",
        track_id=2,
        pipeline_latency_ms=42.0,
        rectification_ms=1.5,
    )


def test_client_protocol_validates_and_reshapes_stream() -> None:
    info = parse_stream_info(_info())
    frame = parse_skeleton_frame(_frame(), info)

    assert info.joint_count == 3
    assert info.inference_mode == "body"
    assert info.body_representation == "smplx_body_22"
    assert info.joint_parents.tolist() == [-1, 0, 1]
    assert frame.joint_positions.shape == (3, 3)
    assert frame.local_joint_quaternions.shape == (3, 4)
    assert frame.global_joint_quaternions.shape == (3, 4)
    assert frame.joint_confidence.tolist() == pytest.approx([0.9, 0.8, 0.7])
    assert frame.track_id == 2
    assert not frame.joint_positions.flags.writeable


def test_client_treats_legacy_missing_inference_mode_as_full() -> None:
    message = _info()
    message.ClearField("inference_mode")

    assert parse_stream_info(message).inference_mode == "full"


def test_client_protocol_rejects_cycle_and_malformed_frame() -> None:
    cyclic = _info()
    cyclic.joint_parents[:] = [1, 0, -1]
    cyclic.root_index = 2
    with pytest.raises(ValueError, match="cycle"):
        parse_stream_info(cyclic)

    info = parse_stream_info(_info())
    malformed = _frame()
    del malformed.joint_positions[-1]
    with pytest.raises(ValueError, match="expected 9"):
        parse_skeleton_frame(malformed, info)


def test_tracking_event_clears_client_pose_and_preserves_reason() -> None:
    info = parse_stream_info(_info())
    state = ClientState()
    state.begin_stream(info)
    state.publish_skeleton(parse_skeleton_frame(_frame(), info))
    event = skeleton_pb2.TrackingStateEvent(
        stream_instance_id=info.stream_instance_id,
        source_timestamp_ns=200,
        state="LOST",
        track_id=2,
        target_age_frames=12,
        candidate_count=1,
        reason="lost_timeout",
    )

    tracking = parse_tracking_event(event, info)
    state.publish_tracking(tracking)
    stale_frame = _frame(frame_id=8)
    state.publish_skeleton(parse_skeleton_frame(stale_frame, info))
    snapshot = state.snapshot()

    assert snapshot.skeleton is None
    assert snapshot.tracking is not None
    assert snapshot.tracking.state == "LOST"
    assert snapshot.tracking.reason == "lost_timeout"
    parsed = parse_stream_event(skeleton_pb2.StreamEvent(tracking=event), info)
    assert parsed.state == tracking.state
    assert parsed.reason == tracking.reason


def test_tracking_event_rejects_wrong_stream_instance() -> None:
    with pytest.raises(ValueError, match="different stream"):
        parse_tracking_event(
            skeleton_pb2.TrackingStateEvent(
                stream_instance_id="wrong",
                state="LOST",
                reason="lost_timeout",
            ),
            parse_stream_info(_info()),
        )


def test_client_state_prevents_concurrent_target_resets() -> None:
    state = ClientState()

    assert state.begin_target_reset()
    assert not state.begin_target_reset()
    state.finish_target_reset(succeeded=False, detail="reset failed")

    snapshot = state.snapshot()
    assert snapshot.target_reset_state == "failed"
    assert snapshot.target_reset_detail == "reset failed"
    assert state.begin_target_reset()


class _OneFrameServicer(skeleton_pb2_grpc.SkeletonServiceServicer):
    def GetStreamInfo(self, request, context):  # noqa: N802
        del request, context
        return _info()

    def Subscribe(self, request, context):  # noqa: N802
        del request
        yield _frame()
        while context.is_active():
            time.sleep(0.01)

    def GetStatus(self, request, context):  # noqa: N802
        del request, context
        return skeleton_pb2.ServiceStatus(ready=True)

    def ResetTarget(self, request, context):  # noqa: N802
        del request, context
        return skeleton_pb2.ResetTargetResponse(
            reset=True,
            message="Target lock and causal filter reset",
        )


class _TrackingEventServicer(_OneFrameServicer):
    def SubscribeEvents(self, request, context):  # noqa: N802
        del request
        yield skeleton_pb2.StreamEvent(skeleton=_frame())
        time.sleep(0.05)
        yield skeleton_pb2.StreamEvent(
            tracking=skeleton_pb2.TrackingStateEvent(
                stream_instance_id="test-stream",
                source_timestamp_ns=200,
                state="LOST",
                track_id=2,
                target_age_frames=5,
                reason="lost_timeout",
            )
        )
        while context.is_active():
            time.sleep(0.01)


def test_synchronous_subscriber_receives_and_stops_cleanly() -> None:
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=2))
    skeleton_pb2_grpc.add_SkeletonServiceServicer_to_server(_OneFrameServicer(), server)
    port = server.add_insecure_port("127.0.0.1:0")
    server.start()
    stop_requested = threading.Event()
    state = ClientState()
    subscriber = SkeletonSubscriber(
        ClientGrpcConfig(
            target=f"127.0.0.1:{port}",
            connect_timeout_s=2,
            reconnect_initial_s=0.05,
            reconnect_max_s=0.1,
        ),
        state,
        stop_requested,
    )
    thread = threading.Thread(target=subscriber.run)
    thread.start()
    try:
        deadline = time.monotonic() + 3.0
        while state.snapshot().skeleton is None and time.monotonic() < deadline:
            time.sleep(0.01)
        snapshot = state.snapshot()
        assert snapshot.grpc_state == "connected"
        assert snapshot.skeleton is not None
        assert snapshot.skeleton.frame_id == 7
    finally:
        subscriber.stop()
        thread.join(2.0)
        server.stop(0).wait(2.0)
    assert not thread.is_alive()


def test_synchronous_client_can_reset_target() -> None:
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=2))
    skeleton_pb2_grpc.add_SkeletonServiceServicer_to_server(_OneFrameServicer(), server)
    port = server.add_insecure_port("127.0.0.1:0")
    server.start()
    stop_requested = threading.Event()
    subscriber = SkeletonSubscriber(
        ClientGrpcConfig(
            target=f"127.0.0.1:{port}",
            connect_timeout_s=2,
            rpc_timeout_s=2,
        ),
        ClientState(),
        stop_requested,
    )
    try:
        assert subscriber.reset_target() == "Target lock and causal filter reset"
    finally:
        subscriber.stop()
        server.stop(0).wait(2.0)


def test_synchronous_subscriber_reports_lost_and_clears_pose() -> None:
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=2))
    skeleton_pb2_grpc.add_SkeletonServiceServicer_to_server(
        _TrackingEventServicer(), server
    )
    port = server.add_insecure_port("127.0.0.1:0")
    server.start()
    stop_requested = threading.Event()
    state = ClientState()
    subscriber = SkeletonSubscriber(
        ClientGrpcConfig(
            target=f"127.0.0.1:{port}",
            connect_timeout_s=2,
            reconnect_initial_s=0.05,
            reconnect_max_s=0.1,
        ),
        state,
        stop_requested,
    )
    thread = threading.Thread(target=subscriber.run)
    thread.start()
    try:
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            snapshot = state.snapshot()
            if snapshot.tracking is not None and snapshot.tracking.state == "LOST":
                break
            time.sleep(0.01)
        snapshot = state.snapshot()
        assert snapshot.grpc_state == "connected"
        assert snapshot.skeleton is None
        assert snapshot.tracking is not None
        assert snapshot.tracking.reason == "lost_timeout"
    finally:
        subscriber.stop()
        thread.join(2.0)
        server.stop(0).wait(2.0)
    assert not thread.is_alive()


def _free_udp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


def _camera() -> CameraConfig:
    return CameraConfig.model_validate(
        {
            "model": "pinhole",
            "input_width": 320,
            "input_height": 180,
            "intrinsics": {"fx": 250, "fy": 250, "cx": 160, "cy": 90},
            "distortion": [0, 0, 0, 0, 0],
            "rectification": {
                "output_width": 320,
                "output_height": 180,
                "balance": 0,
            },
        }
    )


def _sender_config(port: int) -> ClientGStreamerConfig:
    return ClientGStreamerConfig(
        pipeline=(
            "videotestsrc is-live=true do-timestamp=true pattern=ball ! "
            "video/x-raw,format=I420,width=320,height=180,framerate=30/1 ! "
            "tee name=t "
            "t. ! queue leaky=downstream max-size-buffers=1 "
            "max-size-bytes=0 max-size-time=0 ! videoscale ! videoconvert ! "
            "video/x-raw,format=RGB,width=160,height=90 ! "
            "appsink name=previewsink "
            "t. ! queue leaky=downstream max-size-buffers=1 "
            "max-size-bytes=0 max-size-time=0 ! "
            "x264enc tune=zerolatency speed-preset=ultrafast bitrate=1000 "
            "key-int-max=15 bframes=0 ! h264parse ! "
            "rtph264pay pt=96 config-interval=1 mtu=1200 ! "
            f"udpsink name=videosink host=127.0.0.1 port={port} "
            "sync=false async=false"
        ),
        preview_width=160,
        preview_height=90,
        pull_timeout_ms=2000,
    )


def test_native_sender_previews_and_transmits_h264_rtp() -> None:
    pytest.importorskip("gi")
    modules = load_gstreamer()
    if modules.Gst.ElementFactory.find("x264enc") is None:
        pytest.skip("x264enc is unavailable")
    port = _free_udp_port()
    sender = CameraUdpPipeline(_sender_config(port))
    receiver = GStreamerSource(
        GStreamerConfig(
            pipeline=(
                f"udpsrc port={port} "
                'caps="application/x-rtp,media=(string)video,'
                "encoding-name=(string)H264,payload=(int)96,"
                'clock-rate=(int)90000" ! '
                "rtpjitterbuffer latency=20 drop-on-latency=true ! "
                "rtph264depay ! h264parse ! avdec_h264 max-threads=2 ! "
                "videoconvert ! "
                "video/x-raw,format=RGB,width=320,height=180 ! "
                "appsink name=framesink"
            ),
            startup_timeout_s=3,
            pull_timeout_ms=3000,
        ),
        _camera(),
    )
    try:
        # Starting the live sender first prevents the receiver's state wait from
        # consuming its full timeout before the first RTP packet arrives.
        sender.start()
        preview = sender.pull()
        assert preview is not None
        assert preview.image_rgb.shape == (90, 160, 3)
        assert not preview.image_rgb.flags.writeable

        receiver.start()
        remote = receiver.pull()
        assert remote is not None
        with remote:
            assert remote.image_rgb.shape == (180, 320, 3)
            assert remote.pts_ns >= 0
    finally:
        sender.stop()
        receiver.stop()


def test_native_sender_rejects_named_non_udp_sink() -> None:
    pytest.importorskip("gi")
    config = ClientGStreamerConfig(
        pipeline=(
            "videotestsrc ! tee name=t "
            "t. ! video/x-raw,format=RGB,width=64,height=48 ! "
            "appsink name=previewsink "
            "t. ! fakesink name=videosink"
        ),
        preview_width=64,
        preview_height=48,
    )
    with pytest.raises(RuntimeError, match="not udpsink"):
        CameraUdpPipeline(config)
