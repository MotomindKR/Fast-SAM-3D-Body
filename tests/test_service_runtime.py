from __future__ import annotations

import asyncio
import socket

from google.protobuf import empty_pb2
import grpc
import numpy as np
import pytest

from fastsam_service.broadcaster import LatestBroadcaster, TooManySubscribersError
from fastsam_service.config import CameraConfig, GrpcConfig, GStreamerConfig
from fastsam_service.grpc_server import SkeletonGrpcServicer, create_grpc_server
from fastsam_service.gstreamer import GStreamerSource
from fastsam_service.protocol import skeleton_frame_message
from fastsam_service.proto import skeleton_pb2, skeleton_pb2_grpc
from fastsam_service.rectification import CameraRectifier
from fastsam_service.secrets import redact_secrets
from fastsam_service.service import _publish_tracking
from fastsam_service.state import ServiceState
from teleop import SkeletonFrame


def _camera(model: str = "pinhole") -> CameraConfig:
    return CameraConfig.model_validate(
        {
            "model": model,
            "input_width": 64,
            "input_height": 48,
            "intrinsics": {"fx": 50, "fy": 51, "cx": 32, "cy": 24},
            "distortion": [0, 0, 0, 0, 0] if model == "pinhole" else [0, 0, 0, 0],
            "rectification": {
                "output_width": 80,
                "output_height": 60,
                "balance": 0.2,
            },
        }
    )


@pytest.mark.parametrize("model", ["pinhole", "opencv_fisheye"])
def test_rectifier_precomputes_output_intrinsics_and_fixed_shape(model: str) -> None:
    rectifier = CameraRectifier(_camera(model))
    image = np.arange(48 * 64 * 3, dtype=np.uint8).reshape(48, 64, 3)

    result = rectifier.rectify(image)

    assert result.shape == (60, 80, 3)
    assert result.dtype == np.uint8
    assert result.flags.c_contiguous
    assert rectifier.camera_intrinsics.shape == (1, 3, 3)
    assert rectifier.camera_intrinsics.dtype == np.float32
    assert np.isfinite(rectifier.camera_intrinsics).all()
    assert rectifier._map_x.dtype == np.int16


def test_rectifier_rejects_raw_shape_mismatch() -> None:
    rectifier = CameraRectifier(_camera())
    with pytest.raises(ValueError, match="raw RGB shape"):
        rectifier.rectify(np.zeros((60, 80, 3), dtype=np.uint8))


def test_fisheye_rectifier_falls_back_from_off_canvas_projection(
    caplog: pytest.LogCaptureFixture,
) -> None:
    camera = CameraConfig.model_validate(
        {
            "model": "opencv_fisheye",
            "input_width": 1280,
            "input_height": 720,
            "intrinsics": {
                "fx": 605.587185313908,
                "fy": 605.449475149597,
                "cx": 600.141962667653,
                "cy": 385.291914212951,
            },
            "distortion": [
                -0.185157374031975,
                0.0216610758499397,
                -0.00589858171461719,
                0.00155063969926106,
            ],
            "rectification": {
                "output_width": 1280,
                "output_height": 720,
                "balance": 0.0,
            },
        }
    )

    with caplog.at_level("WARNING"):
        rectifier = CameraRectifier(camera)

    np.testing.assert_allclose(
        rectifier.camera_matrix,
        rectifier.raw_camera_matrix,
        rtol=1e-6,
    )
    assert "unusable fisheye rectification matrix" in caplog.text


def test_latest_broadcaster_drops_per_client_backlog() -> None:
    broadcaster: LatestBroadcaster[int] = LatestBroadcaster(max_subscribers=1)
    subscription = broadcaster.subscribe()
    with pytest.raises(TooManySubscribersError):
        broadcaster.subscribe()

    broadcaster.publish_nowait(1)
    broadcaster.publish_nowait(2)

    assert subscription.queue.get_nowait() == 2
    assert broadcaster.delivery_drops == 1
    broadcaster.publish_nowait(3)
    broadcaster.clear()
    assert subscription.queue.empty()
    broadcaster.unsubscribe(subscription)
    subscription = broadcaster.subscribe()
    assert subscription.queue.empty()
    broadcaster.close()
    assert broadcaster.is_closed_item(subscription.queue.get_nowait())


def test_skeleton_proto_flattens_arrays_and_preserves_optional_fields() -> None:
    joint_count = 2
    frame = SkeletonFrame(
        frame_id=7,
        source_timestamp_ns=11,
        submit_monotonic_ns=20,
        output_monotonic_ns=30,
        joint_names=("root", "child"),
        joint_parents=np.array([-1, 0], dtype=np.int32),
        root_index=0,
        root_translation=np.array([1, 2, 3], dtype=np.float32),
        joint_positions=np.arange(joint_count * 3, dtype=np.float32).reshape(-1, 3),
        local_joint_quaternions=np.arange(joint_count * 4, dtype=np.float32).reshape(
            -1, 4
        ),
        global_joint_quaternions=np.arange(joint_count * 4, dtype=np.float32).reshape(
            -1, 4
        ),
        joint_confidence=np.array([0.8, 0.9], dtype=np.float32),
        tracking_confidence=0.75,
        inference_ms=8.0,
        detection_ms=2.0,
        queue_ms=None,
        pose_ms=6.0,
        conversion_ms=1.2,
        track_id=3,
        association_confidence=0.9,
        target_age_frames=4,
    )

    message = skeleton_frame_message(frame, rectification_ms=1.25)

    assert list(message.root_translation) == pytest.approx([1, 2, 3])
    assert len(message.joint_positions) == joint_count * 3
    assert message.conversion_ms == pytest.approx(1.2)
    assert len(message.local_joint_quaternions) == joint_count * 4
    assert message.HasField("track_id")
    assert not message.HasField("queue_ms")
    assert message.rectification_ms == pytest.approx(1.25)


def test_tracking_reset_rejects_already_computed_stale_output() -> None:
    state = ServiceState(tracking_enabled=True)
    assert state.accept_output(
        skeleton_pb2.SkeletonFrame(frame_id=1, output_monotonic_ns=10)
    )
    state.reset_tracking(20)
    assert not state.accept_output(
        skeleton_pb2.SkeletonFrame(frame_id=2, output_monotonic_ns=19)
    )
    assert state.accept_output(
        skeleton_pb2.SkeletonFrame(frame_id=3, output_monotonic_ns=21)
    )


def test_lost_transition_clears_cached_pose_and_rejects_older_output() -> None:
    state = ServiceState(tracking_enabled=True)
    poses: LatestBroadcaster[skeleton_pb2.SkeletonFrame] = LatestBroadcaster(2)
    events: LatestBroadcaster[skeleton_pb2.StreamEvent] = LatestBroadcaster(2)
    pose_subscription = poses.subscribe()
    event_subscription = events.subscribe()
    pose = skeleton_pb2.SkeletonFrame(
        frame_id=1,
        source_timestamp_ns=100,
        output_monotonic_ns=10,
        tracking_state="TRACKING",
        track_id=1,
    )
    poses.publish_nowait(pose)
    events.publish_nowait(skeleton_pb2.StreamEvent(skeleton=pose))

    _publish_tracking(
        state,
        poses,
        events,
        skeleton_pb2.TrackingStateEvent(
            stream_instance_id="test",
            source_timestamp_ns=200,
            event_monotonic_ns=20,
            state="LOST",
            track_id=1,
            reason="lost_timeout",
        ),
    )

    assert pose_subscription.queue.empty()
    tracking_event = event_subscription.queue.get_nowait()
    assert tracking_event.tracking.state == "LOST"
    assert not state.accept_output(
        skeleton_pb2.SkeletonFrame(
            frame_id=2,
            source_timestamp_ns=199,
            output_monotonic_ns=30,
        )
    )
    assert poses.subscribe().queue.empty()
    assert events.subscribe().queue.get_nowait().tracking.reason == "lost_timeout"


def test_pipeline_credentials_are_redacted_from_errors() -> None:
    message = redact_secrets(
        "rtsp://camera-user:camera-pass@example.test/live?token=abc password=hunter2"
    )
    assert "camera-pass" not in message
    assert "abc" not in message
    assert "hunter2" not in message


def test_grpc_server_exposes_info_status_and_latest_stream() -> None:
    async def scenario() -> None:
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        broadcaster: LatestBroadcaster[skeleton_pb2.SkeletonFrame] = LatestBroadcaster(
            max_subscribers=2
        )
        event_broadcaster: LatestBroadcaster[skeleton_pb2.StreamEvent] = (
            LatestBroadcaster(max_subscribers=2)
        )
        reset_calls: list[bool] = []
        info = skeleton_pb2.StreamInfo(schema_version=1, stream_instance_id="test")
        servicer = SkeletonGrpcServicer(
            stream_info=info,
            status=lambda: skeleton_pb2.ServiceStatus(ready=True),
            broadcaster=broadcaster,
            event_broadcaster=event_broadcaster,
            reset_target=lambda: (reset_calls.append(True) or 123),
            tracking_enabled=True,
        )
        server = await create_grpc_server(
            GrpcConfig(listen=f"127.0.0.1:{port}"), servicer
        )
        await server.start()
        channel = grpc.aio.insecure_channel(f"127.0.0.1:{port}")
        try:
            stub = skeleton_pb2_grpc.SkeletonServiceStub(channel)
            received_info = await stub.GetStreamInfo(empty_pb2.Empty())
            status = await stub.GetStatus(empty_pb2.Empty())
            broadcaster.publish_nowait(skeleton_pb2.SkeletonFrame(frame_id=9))
            event_broadcaster.publish_nowait(
                skeleton_pb2.StreamEvent(
                    tracking=skeleton_pb2.TrackingStateEvent(
                        stream_instance_id="test",
                        state="LOST",
                        reason="lost_timeout",
                    )
                )
            )
            stream = stub.Subscribe(skeleton_pb2.SubscribeRequest())
            frame = await stream.read()
            event_stream = stub.SubscribeEvents(skeleton_pb2.SubscribeRequest())
            event = await event_stream.read()
            reset = await stub.ResetTarget(empty_pb2.Empty())
            assert received_info.stream_instance_id == "test"
            assert status.ready
            assert frame.frame_id == 9
            assert event.tracking.state == "LOST"
            assert event.tracking.reason == "lost_timeout"
            assert reset.reset
            assert reset.output_cutoff_ns == 123
            assert reset_calls == [True]
            stream.cancel()
            event_stream.cancel()
        finally:
            broadcaster.close()
            event_broadcaster.close()
            await channel.close()
            await server.stop(0)

    asyncio.run(scenario())


def test_native_gstreamer_pulls_strided_rgb_frame() -> None:
    pytest.importorskip("gi")
    camera = _camera().model_copy(
        update={
            "rectification": _camera().rectification.model_copy(
                update={"output_width": 64, "output_height": 48}
            )
        }
    )
    config = GStreamerConfig(
        pipeline=(
            "videotestsrc is-live=true do-timestamp=true ! "
            "video/x-raw,width=64,height=48,framerate=30/1 ! "
            "videoconvert ! video/x-raw,format=RGB ! "
            "appsink name=framesink"
        ),
        pull_timeout_ms=2000,
    )
    source = GStreamerSource(config, camera)
    try:
        source.start()
        frame = source.pull()
        assert frame is not None
        with frame:
            assert frame.image_rgb.shape == (48, 64, 3)
            assert frame.image_rgb.dtype == np.uint8
            assert frame.pts_ns >= 0
        assert source.dropped_buffers >= 0
    finally:
        source.stop()
