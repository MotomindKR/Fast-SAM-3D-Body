from __future__ import annotations

import socket
import threading
import time

from fastsam_client.config import ClientGrpcConfig
from fastsam_client.grpc_subscriber import SkeletonSubscriber
from fastsam_client.state import ClientState


def _unused_tcp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


def test_disconnected_grpc_subscriber_stops_without_waiting_for_timeout() -> None:
    stop_requested = threading.Event()
    subscriber = SkeletonSubscriber(
        ClientGrpcConfig(
            target=f"127.0.0.1:{_unused_tcp_port()}",
            connect_timeout_s=5,
        ),
        ClientState(),
        stop_requested,
    )
    thread = threading.Thread(target=subscriber.run)
    thread.start()
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline:
        with subscriber._transport_lock:
            if subscriber._ready_future is not None:
                break
        time.sleep(0.01)
    else:
        raise AssertionError("subscriber did not begin its connection wait")

    started = time.monotonic()
    subscriber.stop()
    thread.join(1)

    assert not thread.is_alive()
    assert time.monotonic() - started < 1
