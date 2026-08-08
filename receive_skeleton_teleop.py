#!/usr/bin/env python3
"""Minimal receiver example for the skeleton teleoperation stream."""

from __future__ import annotations

import argparse
import json

import zmq

from teleop.publishers import decode_skeleton_message


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--address", default="tcp://127.0.0.1:5557")
    parser.add_argument("--topic", default="skeleton")
    args = parser.parse_args()

    context = zmq.Context()
    socket = context.socket(zmq.SUB)
    socket.setsockopt(zmq.LINGER, 0)
    socket.setsockopt(zmq.RCVHWM, 1)
    socket.setsockopt_string(zmq.SUBSCRIBE, args.topic)
    socket.connect(args.address)
    try:
        while True:
            packet = decode_skeleton_message(socket.recv_multipart())
            metadata = packet["metadata"]
            print(
                json.dumps(
                    {
                        "frame_id": metadata["frame_id"],
                        "track_id": metadata.get("track_id"),
                        "tracking_state": metadata.get("tracking_state"),
                        "tracking_confidence": metadata["tracking_confidence"],
                        "association_confidence": metadata.get(
                            "association_confidence"
                        ),
                        "latency_ms": metadata["latency_ms"],
                        "root_translation": packet["root_translation"].tolist(),
                    },
                    separators=(",", ":"),
                ),
                flush=True,
            )
    except KeyboardInterrupt:
        pass
    finally:
        socket.close(0)
        context.term()


if __name__ == "__main__":
    main()
