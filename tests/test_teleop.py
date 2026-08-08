from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from teleop.filtering import CausalSkeletonFilter
from teleop.metrics import PipelineMetrics
from teleop.pipeline import (
    SkeletonTeleopPipeline,
    _LatestFrameBatchSlot,
    _LatestFrameSlot,
    _timestamp_ns,
)
from teleop.skeleton import MHRSkeletonAdapter
from teleop.tracking import PersonTargetTracker
from teleop.types import VideoFrame


def _person_keypoints(box):
    center_x = (box[0] + box[2]) * 0.5
    center_y = (box[1] + box[3]) * 0.5
    keypoints = np.zeros((17, 3), dtype=np.float32)
    keypoints[:, 0] = center_x + np.linspace(-4.0, 4.0, 17)
    keypoints[:, 1] = center_y + np.linspace(-8.0, 8.0, 17)
    keypoints[:, 2] = 1.0
    return keypoints


def _detections(boxes, scores=None):
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    return {
        "boxes": boxes,
        "keypoints": np.asarray(
            [_person_keypoints(box) for box in boxes], dtype=np.float32
        ).reshape(len(boxes), 17, 3),
        "scores": (
            np.ones(len(boxes), dtype=np.float32)
            if scores is None
            else np.asarray(scores, dtype=np.float32)
        ),
    }


def _colored_people_image(boxes_and_colors, shape=(120, 240, 3)):
    image = np.zeros(shape, dtype=np.uint8)
    for box, color in boxes_and_colors:
        x1, y1, x2, y2 = np.asarray(box, dtype=np.int32)
        image[y1:y2, x1:x2] = color
    return image


def test_target_tracker_keeps_identity_through_a_crossing():
    tracker = PersonTargetTracker(initial_strategy="center")
    red = (255, 0, 0)
    blue = (0, 0, 255)

    first_boxes = [[80, 10, 120, 110], [160, 10, 200, 110]]
    first = tracker.update(
        _detections(first_boxes),
        _colored_people_image(zip(first_boxes, (red, blue))),
        0,
    )
    assert first.state == "ACQUIRED"
    assert first.candidate_index == 0

    second_boxes = [[100, 10, 140, 110], [160, 10, 200, 110]]
    second = tracker.update(
        _detections(second_boxes),
        _colored_people_image(zip(second_boxes, (red, blue))),
        100_000_000,
    )
    assert second.candidate_index == 0

    # Detection order changes while geometry becomes similar. Appearance and
    # motion must keep the red target instead of taking the first candidate.
    crossing_boxes = [[90, 10, 130, 110], [120, 10, 160, 110]]
    crossing = tracker.update(
        _detections(crossing_boxes),
        _colored_people_image(zip(crossing_boxes, (blue, red))),
        200_000_000,
    )
    assert crossing.state == "TRACKING"
    assert crossing.candidate_index == 1
    assert crossing.track_id == first.track_id
    assert crossing.detection_result["boxes"].shape == (1, 4)


def test_target_tracker_rejects_ambiguity_and_never_switches_after_loss():
    tracker = PersonTargetTracker(max_gap_ms=750.0)
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    initial = tracker.update(_detections([[30, 10, 70, 90]]), image, 0)
    assert initial.track_id == 1

    ambiguous = tracker.update(
        _detections([[30, 10, 70, 90], [30, 10, 70, 90]]),
        image,
        100_000_000,
    )
    assert ambiguous.state == "AMBIGUOUS"
    assert ambiguous.detection_result is None

    occluded = tracker.update(_detections([]), image, 500_000_000)
    assert occluded.state == "OCCLUDED"
    lost = tracker.update(_detections([]), image, 800_000_000)
    assert lost.state == "LOST"
    assert lost.reason == "lost_timeout"

    replacement = tracker.update(_detections([[10, 10, 40, 90]]), image, 900_000_000)
    assert replacement.state == "LOST"
    assert replacement.detection_result is None
    assert replacement.track_id == initial.track_id

    tracker.reset()
    reacquired = tracker.update(_detections([[10, 10, 40, 90]]), image, 1_000_000_000)
    assert reacquired.state == "ACQUIRED"
    assert reacquired.track_id == 2


def test_adapter_selects_joints_and_builds_local_rotations():
    names = ("body_world", "root", "c_spine0", "c_spine1")
    parents = np.array([-1, 0, 1, 2], dtype=np.int32)
    adapter = MHRSkeletonAdapter(
        names, parents, joint_set=("root", "c_spine0", "c_spine1")
    )
    positions = np.array([[0, 0, 0], [1, 2, 3], [1, 3, 3], [1, 4, 3]], dtype=np.float32)
    rotations = np.broadcast_to(np.eye(3, dtype=np.float32), (4, 3, 3)).copy()
    frame = adapter.convert(
        {
            "joint_positions": positions,
            "joint_global_rotations": rotations,
            "person_confidence": 0.9,
            "detector_keypoint_confidence": None,
        },
        frame_id=7,
        source_timestamp_ns=10,
        capture_monotonic_ns=20,
        output_monotonic_ns=30,
        inference_ms=4.0,
    )

    assert frame.joint_names == ("root", "c_spine0", "c_spine1")
    np.testing.assert_array_equal(frame.joint_parents, [-1, 0, 1])
    np.testing.assert_allclose(frame.root_translation, [1, 2, 3])
    np.testing.assert_allclose(
        np.abs(frame.local_joint_quaternions[0]), [1, 0, 0, 0], atol=1e-6
    )
    np.testing.assert_allclose(frame.local_joint_quaternions[1:, :3], 0, atol=1e-6)
    np.testing.assert_allclose(
        np.abs(frame.local_joint_quaternions[1:, 3]), 1, atol=1e-6
    )


def test_causal_filter_handles_quaternion_sign_and_timestamp():
    names = ("body_world", "root")
    parents = (-1, 0)
    adapter = MHRSkeletonAdapter(names, parents, joint_set="all")
    positions = np.zeros((2, 3), dtype=np.float32)
    rotations = np.broadcast_to(np.eye(3, dtype=np.float32), (2, 3, 3)).copy()
    first = adapter.convert(
        {
            "joint_positions": positions,
            "joint_global_rotations": rotations,
            "person_confidence": 1.0,
        },
        frame_id=0,
        source_timestamp_ns=0,
        capture_monotonic_ns=0,
        output_monotonic_ns=1,
        inference_ms=1.0,
    )
    second = replace(
        first,
        frame_id=1,
        source_timestamp_ns=100_000_000,
        joint_positions=np.ones((2, 3), dtype=np.float32),
        local_joint_quaternions=-first.local_joint_quaternions,
        global_joint_quaternions=-first.global_joint_quaternions,
    )
    filtered = CausalSkeletonFilter(time_constant_ms=100)
    assert filtered.update(first) is first
    output = filtered.update(second)

    expected_alpha = 1.0 - np.exp(-1.0)
    np.testing.assert_allclose(output.joint_positions, expected_alpha, rtol=1e-6)
    np.testing.assert_allclose(
        output.local_joint_quaternions, first.local_joint_quaternions, atol=1e-6
    )


def test_latest_frame_slot_overwrites_stale_frame():
    slot = _LatestFrameSlot()
    image = np.zeros((2, 2, 3), dtype=np.uint8)
    first = VideoFrame(image, 1, 1, 1)
    second = VideoFrame(image, 2, 2, 2)
    assert slot.put(first) is False
    assert slot.put(second) is True
    assert slot.get().frame_id == 2


def test_latest_frame_batch_slot_keeps_newest_complete_batch():
    slot = _LatestFrameBatchSlot(2)
    image = np.zeros((2, 2, 3), dtype=np.uint8)
    frames = [VideoFrame(image, index, index, index) for index in range(3)]

    assert slot.put(frames[0]) is False
    assert slot.put(frames[1]) is False
    assert slot.put(frames[2]) is True
    assert [frame.frame_id for frame in slot.get()] == [1, 2]


def test_timestamp_normalization():
    assert _timestamp_ns(2.5) == 2_500_000_000
    assert _timestamp_ns(2) == 2_000_000_000
    assert _timestamp_ns(2_000_000_000_000) == 2_000_000_000_000


def test_metrics_keep_detector_queue_and_pose_stages_separate():
    metrics = PipelineMetrics()
    metrics.record_detection(4.0)
    metrics.record(pose_ms=10.0, queue_ms=5.0, latency_ms=20.0)

    stats = metrics.snapshot()
    assert stats["detection_p50_ms"] == 4.0
    assert stats["queue_p50_ms"] == 5.0
    assert stats["pose_p50_ms"] == 10.0
    assert stats["inference_p50_ms"] == stats["pose_p50_ms"]
    assert stats["latency_p50_ms"] == 20.0


def test_skeleton_metadata_describes_direct_output():
    names = ("body_world", "root")
    adapter = MHRSkeletonAdapter(names, (-1, 0), joint_set="all")
    positions = np.arange(6, dtype=np.float32).reshape(2, 3)
    rotations = np.broadcast_to(np.eye(3, dtype=np.float32), (2, 3, 3)).copy()
    frame = adapter.convert(
        {
            "joint_positions": positions,
            "joint_global_rotations": rotations,
            "person_confidence": 0.75,
        },
        frame_id=3,
        source_timestamp_ns=10,
        capture_monotonic_ns=20,
        output_monotonic_ns=30,
        inference_ms=4.0,
    )
    metadata = frame.metadata()

    assert metadata["schema_version"] == 1
    assert metadata["frame_id"] == 3
    assert metadata["output_monotonic_ns"] == 30
    assert metadata["inference_ms"] == 4.0
    assert metadata["pose_ms"] == 4.0
    assert metadata["detection_ms"] is None
    assert metadata["track_id"] is None
    assert metadata["association_confidence"] is None
    assert metadata["joint_count"] == 2
    assert "payloads" not in metadata
    np.testing.assert_array_equal(frame.joint_positions, positions)
    np.testing.assert_array_equal(frame.joint_confidence, [0.75, 0.75])


class _FakeSource:
    fps = 30.0

    def __init__(self, frame_count: int):
        self.frame_count = frame_count
        self.index = 0
        self.released = False

    def get_frame(self):
        if self.index >= self.frame_count:
            return None, None
        image = np.zeros((4, 4, 3), dtype=np.uint8)
        timestamp = 1_000_000_000_000 + self.index * 33_333_333
        self.index += 1
        return image, timestamp

    def release(self):
        self.released = True


class _FakeEstimator:
    mhr_joint_names = ("body_world", "root")
    mhr_joint_parents = np.array([-1, 0], dtype=np.int32)

    def process_one_image(self, *_args, **_kwargs):
        self.last_frame_detection_ms = (0.01,)
        return [
            {
                "joint_positions": np.zeros((2, 3), dtype=np.float32),
                "joint_global_rotations": np.broadcast_to(
                    np.eye(3, dtype=np.float32), (2, 3, 3)
                ).copy(),
                "person_confidence": 1.0,
            }
        ]


class _FakeBatchEstimator(_FakeEstimator):
    def process_image_batch(self, images, **_kwargs):
        return [self.process_one_image()[0] for _ in images]


class _FakePrefetchEstimator(_FakeBatchEstimator):
    def __init__(self):
        self.detected = 0
        self.used_detections = 0

    def detect_one_image(self, _image, **_kwargs):
        self.detected += 1
        return {
            "boxes": np.ones((1, 4), dtype=np.float32),
            "keypoints": np.ones((1, 17, 3), dtype=np.float32),
            "scores": np.ones(1, dtype=np.float32),
        }

    def process_image_batch(self, images, detection_results=None, **_kwargs):
        assert detection_results is not None
        self.used_detections += len(detection_results)
        return [self.process_one_image()[0] for _ in images]


class _FakeMultiPersonEstimator(_FakePrefetchEstimator):
    def detect_one_image(self, _image, **_kwargs):
        self.detected += 1
        return _detections([[0, 0, 3, 4], [3, 0, 4, 4]], scores=[0.95, 0.20])


def test_pipeline_drains_latest_frame_and_closes_source():
    source = _FakeSource(5)
    received = []
    pipeline = SkeletonTeleopPipeline(
        estimator=_FakeEstimator(),
        source=source,
        camera_intrinsics=np.eye(3, dtype=np.float32),
        on_skeleton=received.append,
        joint_set="all",
        realtime_playback=False,
    )
    pipeline.run()

    assert source.released
    assert received[-1].frame_id == 4
    assert received[-1].pose_ms is not None
    assert received[-1].queue_ms is not None
    stats = pipeline.metrics.snapshot()
    assert stats["captured"] == 5
    assert stats["inferred"] == len(received)
    assert stats["skeleton_fps"] > 0.0
    assert stats["detection_p50_ms"] == pytest.approx(0.01)
    assert stats["pose_p50_ms"] == stats["inference_p50_ms"]


def test_pipeline_outputs_can_be_consumed_without_a_callback():
    source = _FakeSource(5)
    pipeline = SkeletonTeleopPipeline(
        estimator=_FakeEstimator(),
        source=source,
        camera_intrinsics=np.eye(3, dtype=np.float32),
        joint_set="all",
        realtime_playback=False,
    )

    pipeline.start()
    try:
        outputs = list(pipeline.iter_outputs(timeout_s=0.1))
    finally:
        pipeline.stop()

    assert source.released
    assert outputs
    assert outputs[-1].frame_id == 4
    assert pipeline.wait_for_output(after_frame_id=-1, timeout_s=0).frame_id == 4


def test_pipeline_surfaces_inference_failure():
    class FailingEstimator(_FakeEstimator):
        def process_one_image(self, *_args, **_kwargs):
            raise RuntimeError("inference failed")

    pipeline = SkeletonTeleopPipeline(
        estimator=FailingEstimator(),
        source=_FakeSource(1),
        camera_intrinsics=np.eye(3, dtype=np.float32),
        joint_set="all",
        realtime_playback=False,
    )
    with pytest.raises(RuntimeError, match="inference failed"):
        pipeline.run()


def test_pipeline_processes_a_bounded_temporal_batch():
    source = _FakeSource(4)
    received = []
    pipeline = SkeletonTeleopPipeline(
        estimator=_FakeBatchEstimator(),
        source=source,
        camera_intrinsics=np.eye(3, dtype=np.float32),
        on_skeleton=received.append,
        joint_set="all",
        realtime_playback=False,
        temporal_batch_size=2,
    )
    pipeline.run()

    assert source.released
    assert len(received) in (2, 4)
    assert len(received) % 2 == 0
    assert [frame.frame_id for frame in received] == sorted(
        frame.frame_id for frame in received
    )
    assert received[-1].frame_id == 3


def test_pipeline_prefetches_detections_without_losing_frame_order():
    source = _FakeSource(4)
    received = []
    estimator = _FakePrefetchEstimator()
    pipeline = SkeletonTeleopPipeline(
        estimator=estimator,
        source=source,
        camera_intrinsics=np.eye(3, dtype=np.float32),
        on_skeleton=received.append,
        joint_set="all",
        realtime_playback=True,
        temporal_batch_size=2,
        prefetch_detections=True,
    )
    pipeline.run()

    assert source.released
    assert len(received) in (2, 4)
    assert len(received) % 2 == 0
    assert [frame.frame_id for frame in received] == sorted(
        frame.frame_id for frame in received
    )
    assert received[-1].frame_id == 3
    assert estimator.detected >= len(received)
    assert estimator.used_detections == len(received)
    assert received[-1].detection_ms is not None
    assert received[-1].pose_ms is not None
    assert received[-1].queue_ms is not None


def test_detection_prefetch_requires_single_person_safety():
    with pytest.raises(ValueError, match="strict single-person"):
        SkeletonTeleopPipeline(
            estimator=_FakePrefetchEstimator(),
            source=_FakeSource(1),
            camera_intrinsics=np.eye(3, dtype=np.float32),
            joint_set="all",
            strict_single_person=False,
            prefetch_detections=True,
        )


@pytest.mark.parametrize("prefetch_detections", (False, True))
@pytest.mark.parametrize("temporal_batch_size", (1, 2))
def test_pipeline_tracks_one_consistent_target_in_multi_person_frames(
    prefetch_detections, temporal_batch_size
):
    source = _FakeSource(4)
    received = []
    estimator = _FakeMultiPersonEstimator()
    pipeline = SkeletonTeleopPipeline(
        estimator=estimator,
        source=source,
        camera_intrinsics=np.eye(3, dtype=np.float32),
        on_skeleton=received.append,
        joint_set="all",
        realtime_playback=True,
        prefetch_detections=prefetch_detections,
        temporal_batch_size=temporal_batch_size,
        person_selection="track",
        target_init_strategy="confidence",
    )
    pipeline.run()

    assert received
    assert all(frame.track_id == 1 for frame in received)
    assert all(frame.association_confidence is not None for frame in received)
    assert all(frame.tracking_state in ("ACQUIRED", "TRACKING") for frame in received)
    assert estimator.used_detections == len(received)
    stats = pipeline.metrics.snapshot()
    assert stats["multi_person"] >= len(received)
