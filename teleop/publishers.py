from __future__ import annotations

import json
from typing import Any, Protocol, Sequence

import numpy as np
import zmq

from .types import SkeletonFrame


def encode_skeleton_message(
    topic: str | bytes, frame: SkeletonFrame
) -> list[bytes | memoryview]:
    """Encode one versioned ZMQ multipart skeleton packet."""

    topic_bytes = topic.encode("utf-8") if isinstance(topic, str) else topic
    metadata = json.dumps(frame.metadata(), separators=(",", ":")).encode("utf-8")
    arrays = (
        np.ascontiguousarray(frame.root_translation, dtype=np.float32),
        np.ascontiguousarray(frame.joint_positions, dtype=np.float32),
        np.ascontiguousarray(frame.local_joint_quaternions, dtype=np.float32),
        np.ascontiguousarray(frame.global_joint_quaternions, dtype=np.float32),
        np.ascontiguousarray(frame.joint_confidence, dtype=np.float32),
    )
    return [topic_bytes, metadata, *(memoryview(array) for array in arrays)]


def decode_skeleton_message(parts: Sequence[bytes]) -> dict[str, Any]:
    """Decode a packet received with ``socket.recv_multipart()``."""

    if len(parts) != 7:
        raise ValueError(f"Expected 7 multipart frames, received {len(parts)}")
    metadata = json.loads(parts[1])
    if metadata.get("version") != 1:
        raise ValueError(f"Unsupported skeleton protocol: {metadata.get('version')}")
    payloads = metadata.get("payloads", ())
    if len(payloads) != 5 or metadata.get("payload_dtype") != "float32":
        raise ValueError("Unsupported skeleton payload schema")

    decoded: dict[str, Any] = {
        "topic": parts[0].decode("utf-8"),
        "metadata": metadata,
    }
    for description, payload in zip(payloads, parts[2:]):
        shape = tuple(int(value) for value in description["shape"])
        array = np.frombuffer(payload, dtype=np.float32)
        expected_size = int(np.prod(shape, dtype=np.int64))
        if array.size != expected_size:
            raise ValueError(
                f"Payload {description['name']} has {array.size} values; "
                f"expected {expected_size}"
            )
        decoded[description["name"]] = array.reshape(shape)
    return decoded


class SkeletonPublisher(Protocol):
    def publish(self, frame: SkeletonFrame) -> bool: ...

    def close(self) -> None: ...


class CallbackPublisher:
    def __init__(self, callback):
        self.callback = callback

    def publish(self, frame: SkeletonFrame) -> bool:
        self.callback(frame)
        return True

    def close(self) -> None:
        pass


class ZMQSkeletonPublisher:
    """Latest-value, nonblocking PUB transport with binary NumPy payloads."""

    def __init__(self, address: str = "tcp://*:5557", topic: str = "skeleton"):
        self.context = zmq.Context()
        self.socket = self.context.socket(zmq.PUB)
        self.socket.setsockopt(zmq.LINGER, 0)
        self.socket.setsockopt(zmq.SNDHWM, 1)
        self.socket.bind(address)
        self.topic = topic.encode("utf-8")

    def publish(self, frame: SkeletonFrame) -> bool:
        try:
            self.socket.send_multipart(
                encode_skeleton_message(self.topic, frame),
                flags=zmq.NOBLOCK,
                copy=False,
            )
            return True
        except zmq.Again:
            return False

    def close(self) -> None:
        self.socket.close(0)
        self.context.term()
