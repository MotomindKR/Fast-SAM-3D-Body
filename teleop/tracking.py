from __future__ import annotations

from dataclasses import dataclass
import threading
from typing import Mapping

import cv2
import numpy as np


@dataclass(frozen=True, slots=True)
class TargetSelection:
    """Result of selecting one detector candidate for the pose model."""

    detection_result: dict[str, object] | None
    candidate_index: int | None
    candidate_count: int
    track_id: int | None
    state: str
    association_confidence: float | None
    target_age_frames: int
    reason: str


def _box_area(box: np.ndarray) -> float:
    return float(max(box[2] - box[0], 0.0) * max(box[3] - box[1], 0.0))


def _box_center(box: np.ndarray) -> np.ndarray:
    return np.asarray(
        ((box[0] + box[2]) * 0.5, (box[1] + box[3]) * 0.5),
        dtype=np.float32,
    )


def _box_iou(first: np.ndarray, second: np.ndarray) -> float:
    intersection_width = max(min(first[2], second[2]) - max(first[0], second[0]), 0.0)
    intersection_height = max(min(first[3], second[3]) - max(first[1], second[1]), 0.0)
    intersection = intersection_width * intersection_height
    union = _box_area(first) + _box_area(second) - intersection
    return float(intersection / union) if union > 0.0 else 0.0


def _appearance_descriptor(image_rgb: np.ndarray, box: np.ndarray) -> np.ndarray | None:
    """Return a small torso-color descriptor used only for association."""

    height, width = image_rgb.shape[:2]
    box_width = max(float(box[2] - box[0]), 0.0)
    box_height = max(float(box[3] - box[1]), 0.0)
    x1 = int(np.clip(box[0] + 0.20 * box_width, 0, width))
    x2 = int(np.clip(box[2] - 0.20 * box_width, 0, width))
    y1 = int(np.clip(box[1] + 0.12 * box_height, 0, height))
    y2 = int(np.clip(box[1] + 0.65 * box_height, 0, height))
    if x2 - x1 < 2 or y2 - y1 < 2:
        return None

    crop = image_rgb[y1:y2, x1:x2]
    hsv = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV)
    histogram = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256])
    total = float(histogram.sum())
    if total <= 0.0 or not np.isfinite(total):
        return None
    return np.asarray(histogram.reshape(-1) / total, dtype=np.float32)


def _appearance_distance(
    first: np.ndarray | None, second: np.ndarray | None
) -> float | None:
    if first is None or second is None:
        return None
    return float(
        np.clip(
            cv2.compareHist(first, second, cv2.HISTCMP_BHATTACHARYYA),
            0.0,
            1.0,
        )
    )


def _slice_detection(
    detection_result: Mapping[str, object], candidate_index: int, candidate_count: int
) -> dict[str, object]:
    selected = dict(detection_result)
    # These are the aligned fields emitted by run_yolo_pose(). Keeping the
    # leading dimension preserves the estimator's existing one-person shape.
    for key in ("boxes", "keypoints", "scores", "class_ids", "masks"):
        value = selected.get(key)
        shape = getattr(value, "shape", ())
        if shape and int(shape[0]) == candidate_count:
            selected[key] = value[candidate_index : candidate_index + 1]
    return selected


class PersonTargetTracker:
    """Conservative detector-level identity lock for multi-person video.

    This is an association layer, not person re-identification. It combines
    motion, box overlap, keypoint geometry, and a cheap torso-color descriptor.
    Ambiguous frames are rejected. Once a target is considered lost, the
    tracker cannot acquire another person until reset() is called explicitly.
    """

    def __init__(
        self,
        *,
        initial_strategy: str = "center",
        max_gap_ms: float = 750.0,
        max_association_cost: float = 0.65,
        min_association_margin: float = 0.08,
        keypoint_confidence_threshold: float = 0.25,
    ):
        if initial_strategy not in ("center", "largest", "confidence"):
            raise ValueError("initial_strategy must be center, largest, or confidence")
        if max_gap_ms <= 0.0:
            raise ValueError("max_gap_ms must be positive")
        if not 0.0 < max_association_cost <= 1.0:
            raise ValueError("max_association_cost must be in (0, 1]")
        if not 0.0 <= min_association_margin <= 1.0:
            raise ValueError("min_association_margin must be in [0, 1]")

        self.initial_strategy = initial_strategy
        self.max_gap_ms = float(max_gap_ms)
        self.max_association_cost = float(max_association_cost)
        self.min_association_margin = float(min_association_margin)
        self.keypoint_confidence_threshold = float(keypoint_confidence_threshold)
        self._lock = threading.RLock()
        self._next_track_id = 1
        self._clear_target()

    def _clear_target(self) -> None:
        self._track_id: int | None = None
        self._state = "UNLOCKED"
        self._terminal_lost = False
        self._last_box: np.ndarray | None = None
        self._last_keypoints: np.ndarray | None = None
        self._last_descriptor: np.ndarray | None = None
        self._last_match_timestamp_ns: int | None = None
        self._velocity = np.zeros(2, dtype=np.float32)
        self._age_frames = 0
        self._missed_frames = 0

    @property
    def active_track_id(self) -> int | None:
        with self._lock:
            return self._track_id

    @property
    def state(self) -> str:
        with self._lock:
            return self._state

    def reset(self) -> None:
        """Release the current identity lock and allow a new acquisition."""

        with self._lock:
            self._clear_target()

    @staticmethod
    def _arrays(
        detection_result: Mapping[str, object],
    ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
        boxes = np.asarray(
            detection_result.get("boxes", np.empty((0, 4))), dtype=np.float32
        )
        if boxes.ndim != 2 or boxes.shape[1:] != (4,):
            raise ValueError(f"Detector boxes must have shape (N,4), got {boxes.shape}")
        candidate_count = len(boxes)

        keypoints_raw = detection_result.get("keypoints")
        keypoints = (
            None
            if keypoints_raw is None
            else np.asarray(keypoints_raw, dtype=np.float32)
        )
        if keypoints is not None and (
            keypoints.ndim != 3
            or keypoints.shape[0] != candidate_count
            or keypoints.shape[2] < 3
        ):
            raise ValueError(
                "Detector keypoints must have shape (N,K,>=3) aligned with boxes, "
                f"got {keypoints.shape}"
            )

        scores_raw = detection_result.get("scores")
        scores = (
            np.ones(candidate_count, dtype=np.float32)
            if scores_raw is None
            else np.asarray(scores_raw, dtype=np.float32).reshape(-1)
        )
        if len(scores) != candidate_count:
            raise ValueError("Detector scores must be aligned with boxes")
        return boxes, keypoints, scores

    def _result(
        self,
        detection_result: Mapping[str, object],
        candidate_count: int,
        *,
        candidate_index: int | None,
        state: str,
        association_confidence: float | None,
        reason: str,
    ) -> TargetSelection:
        selected = (
            None
            if candidate_index is None
            else _slice_detection(detection_result, candidate_index, candidate_count)
        )
        return TargetSelection(
            detection_result=selected,
            candidate_index=candidate_index,
            candidate_count=candidate_count,
            track_id=self._track_id,
            state=state,
            association_confidence=association_confidence,
            target_age_frames=self._age_frames,
            reason=reason,
        )

    def _initial_candidate(
        self, boxes: np.ndarray, scores: np.ndarray, image_rgb: np.ndarray
    ) -> tuple[int | None, float | None, str]:
        areas = np.asarray([_box_area(box) for box in boxes], dtype=np.float32)
        valid = np.isfinite(boxes).all(axis=1) & (areas > 0.0)
        qualities = np.full(len(boxes), -np.inf, dtype=np.float32)

        if self.initial_strategy == "center":
            height, width = image_rgb.shape[:2]
            image_center = np.asarray((width * 0.5, height * 0.5), dtype=np.float32)
            half_diagonal = max(float(np.hypot(width, height)) * 0.5, 1.0)
            distances = np.asarray(
                [np.linalg.norm(_box_center(box) - image_center) for box in boxes]
            )
            qualities[valid] = (
                1.0 - np.clip(distances[valid] / half_diagonal, 0.0, 1.0)
            ) + 0.05 * np.clip(scores[valid], 0.0, 1.0)
        elif self.initial_strategy == "largest":
            largest = max(float(areas[valid].max()) if valid.any() else 0.0, 1.0)
            qualities[valid] = areas[valid] / largest + 0.05 * np.clip(
                scores[valid], 0.0, 1.0
            )
        else:
            qualities[valid] = np.clip(scores[valid], 0.0, 1.0)

        ordered = np.argsort(qualities)[::-1]
        ordered = ordered[np.isfinite(qualities[ordered])]
        if not len(ordered):
            return None, None, "no_valid_candidate"
        best = int(ordered[0])
        if len(ordered) > 1:
            margin = float(qualities[best] - qualities[int(ordered[1])])
            if margin < self.min_association_margin:
                return None, None, "ambiguous_initial_target"
        confidence = float(np.clip(qualities[best], 0.0, 1.0))
        return best, confidence, "initial_target"

    def _association_cost(
        self,
        candidate_box: np.ndarray,
        candidate_keypoints: np.ndarray | None,
        candidate_descriptor: np.ndarray | None,
        predicted_box: np.ndarray,
        predicted_keypoints: np.ndarray | None,
    ) -> float:
        scale = max(float(np.sqrt(_box_area(predicted_box))), 1.0)
        center_cost = float(
            np.clip(
                np.linalg.norm(_box_center(candidate_box) - _box_center(predicted_box))
                / scale,
                0.0,
                1.0,
            )
        )
        iou_cost = 1.0 - _box_iou(candidate_box, predicted_box)
        predicted_area = max(_box_area(predicted_box), 1.0)
        candidate_area = max(_box_area(candidate_box), 1.0)
        scale_cost = float(
            np.clip(
                abs(np.log(candidate_area / predicted_area)) / np.log(2.0), 0.0, 1.0
            )
        )

        components: list[tuple[float, float]] = [
            (0.25, iou_cost),
            (0.20, center_cost),
            (0.05, scale_cost),
        ]
        if candidate_keypoints is not None and predicted_keypoints is not None:
            visible = (
                np.isfinite(candidate_keypoints[:, :2]).all(axis=1)
                & np.isfinite(predicted_keypoints[:, :2]).all(axis=1)
                & (candidate_keypoints[:, 2] >= self.keypoint_confidence_threshold)
                & (predicted_keypoints[:, 2] >= self.keypoint_confidence_threshold)
            )
            if int(visible.sum()) >= 4:
                distances = np.linalg.norm(
                    candidate_keypoints[visible, :2] - predicted_keypoints[visible, :2],
                    axis=1,
                )
                keypoint_cost = float(np.clip(np.median(distances) / scale, 0.0, 1.0))
                components.append((0.25, keypoint_cost))

        appearance_cost = _appearance_distance(
            self._last_descriptor, candidate_descriptor
        )
        if appearance_cost is not None:
            components.append((0.25, appearance_cost))

        total_weight = sum(weight for weight, _ in components)
        return float(sum(weight * value for weight, value in components) / total_weight)

    def _missed_result(
        self,
        detection_result: Mapping[str, object],
        candidate_count: int,
        timestamp_ns: int,
        *,
        transient_state: str,
        reason: str,
    ) -> TargetSelection:
        self._missed_frames += 1
        assert self._last_match_timestamp_ns is not None
        elapsed_ms = max(timestamp_ns - self._last_match_timestamp_ns, 0) / 1e6
        if elapsed_ms > self.max_gap_ms:
            first_lost_frame = not self._terminal_lost
            self._terminal_lost = True
            self._state = "LOST"
            return self._result(
                detection_result,
                candidate_count,
                candidate_index=None,
                state="LOST",
                association_confidence=None,
                reason="lost_timeout" if first_lost_frame else "terminal_lost",
            )

        self._state = transient_state
        return self._result(
            detection_result,
            candidate_count,
            candidate_index=None,
            state=transient_state,
            association_confidence=None,
            reason=reason,
        )

    def update(
        self,
        detection_result: Mapping[str, object],
        image_rgb: np.ndarray,
        timestamp_ns: int,
    ) -> TargetSelection:
        """Select one person, or return a non-publishing tracking state."""

        with self._lock:
            boxes, keypoints, scores = self._arrays(detection_result)
            candidate_count = len(boxes)
            timestamp_ns = int(timestamp_ns)

            if self._terminal_lost:
                self._state = "LOST"
                return self._result(
                    detection_result,
                    candidate_count,
                    candidate_index=None,
                    state="LOST",
                    association_confidence=None,
                    reason="terminal_lost",
                )

            if self._track_id is None:
                if candidate_count == 0:
                    self._state = "UNLOCKED"
                    return self._result(
                        detection_result,
                        candidate_count,
                        candidate_index=None,
                        state="UNLOCKED",
                        association_confidence=None,
                        reason="no_candidates",
                    )
                candidate_index, confidence, reason = self._initial_candidate(
                    boxes, scores, image_rgb
                )
                if candidate_index is None:
                    self._state = "AMBIGUOUS"
                    return self._result(
                        detection_result,
                        candidate_count,
                        candidate_index=None,
                        state="AMBIGUOUS",
                        association_confidence=None,
                        reason=reason,
                    )

                self._track_id = self._next_track_id
                self._next_track_id += 1
                self._last_box = boxes[candidate_index].copy()
                self._last_keypoints = (
                    None if keypoints is None else keypoints[candidate_index].copy()
                )
                self._last_descriptor = _appearance_descriptor(
                    image_rgb, self._last_box
                )
                self._last_match_timestamp_ns = timestamp_ns
                self._age_frames = 1
                self._missed_frames = 0
                self._state = "ACQUIRED"
                return self._result(
                    detection_result,
                    candidate_count,
                    candidate_index=candidate_index,
                    state="ACQUIRED",
                    association_confidence=confidence,
                    reason=reason,
                )

            if candidate_count == 0:
                return self._missed_result(
                    detection_result,
                    candidate_count,
                    timestamp_ns,
                    transient_state="OCCLUDED",
                    reason="no_candidates",
                )

            assert self._last_box is not None
            assert self._last_match_timestamp_ns is not None
            delta_seconds = max(
                (timestamp_ns - self._last_match_timestamp_ns) / 1e9, 0.0
            )
            displacement = self._velocity * delta_seconds
            predicted_box = self._last_box.copy()
            predicted_box[[0, 2]] += displacement[0]
            predicted_box[[1, 3]] += displacement[1]
            predicted_keypoints = (
                None if self._last_keypoints is None else self._last_keypoints.copy()
            )
            if predicted_keypoints is not None:
                predicted_keypoints[:, :2] += displacement

            descriptors = [_appearance_descriptor(image_rgb, box) for box in boxes]
            costs = np.asarray(
                [
                    self._association_cost(
                        box,
                        None if keypoints is None else keypoints[index],
                        descriptors[index],
                        predicted_box,
                        predicted_keypoints,
                    )
                    for index, box in enumerate(boxes)
                ],
                dtype=np.float32,
            )
            eligible = np.flatnonzero(
                np.isfinite(costs) & (costs <= self.max_association_cost)
            )
            if not len(eligible):
                return self._missed_result(
                    detection_result,
                    candidate_count,
                    timestamp_ns,
                    transient_state="OCCLUDED",
                    reason="no_association_match",
                )
            ordered = eligible[np.argsort(costs[eligible])]
            candidate_index = int(ordered[0])
            if len(ordered) > 1:
                margin = float(costs[int(ordered[1])] - costs[candidate_index])
                if margin < self.min_association_margin:
                    return self._missed_result(
                        detection_result,
                        candidate_count,
                        timestamp_ns,
                        transient_state="AMBIGUOUS",
                        reason="ambiguous_association",
                    )

            previous_center = _box_center(self._last_box)
            current_center = _box_center(boxes[candidate_index])
            if delta_seconds > 1e-6:
                observed_velocity = (current_center - previous_center) / delta_seconds
                self._velocity = (
                    0.5 * self._velocity + 0.5 * observed_velocity
                ).astype(np.float32)
            self._last_box = boxes[candidate_index].copy()
            self._last_keypoints = (
                None if keypoints is None else keypoints[candidate_index].copy()
            )
            descriptor = descriptors[candidate_index]
            if descriptor is not None:
                if self._last_descriptor is None:
                    self._last_descriptor = descriptor
                else:
                    self._last_descriptor = (
                        0.9 * self._last_descriptor + 0.1 * descriptor
                    ).astype(np.float32)
                    self._last_descriptor /= max(
                        float(self._last_descriptor.sum()), 1e-12
                    )
            self._last_match_timestamp_ns = timestamp_ns
            was_missing = self._missed_frames > 0
            self._missed_frames = 0
            self._age_frames += 1
            self._state = "REACQUIRED" if was_missing else "TRACKING"
            association_confidence = float(
                np.clip(1.0 - costs[candidate_index], 0.0, 1.0)
            )
            return self._result(
                detection_result,
                candidate_count,
                candidate_index=candidate_index,
                state=self._state,
                association_confidence=association_confidence,
                reason="matched_target",
            )
