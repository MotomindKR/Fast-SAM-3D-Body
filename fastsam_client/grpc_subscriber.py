from __future__ import annotations

import logging
from pathlib import Path
import threading
from typing import Any

from google.protobuf import empty_pb2
import grpc

from fastsam_service.proto import skeleton_pb2, skeleton_pb2_grpc
from fastsam_service.secrets import redact_secrets

from .config import ClientGrpcConfig
from .protocol import parse_skeleton_frame, parse_stream_info
from .state import ClientState


class SkeletonSubscriber:
    """Reconnect a synchronous latest-only gRPC subscription in one worker."""

    def __init__(
        self,
        config: ClientGrpcConfig,
        state: ClientState,
        stop_requested: threading.Event,
    ):
        self.config = config
        self.state = state
        self.stop_requested = stop_requested
        self._transport_lock = threading.Lock()
        self._channel: grpc.Channel | None = None
        self._ready_future: Any | None = None
        self._call: Any | None = None

    def _create_channel(self) -> grpc.Channel:
        options: list[tuple[str, int | str]] = [
            ("grpc.max_receive_message_length", 8 * 1024 * 1024),
            ("grpc.max_send_message_length", 1024 * 1024),
            ("grpc.keepalive_time_ms", 10_000),
            ("grpc.keepalive_timeout_ms", 3_000),
            ("grpc.keepalive_permit_without_calls", 1),
        ]
        if self.config.tls is None:
            return grpc.insecure_channel(self.config.target, options=options)
        root_certificates = Path(self.config.tls.root_certificate).read_bytes()
        credentials = grpc.ssl_channel_credentials(root_certificates=root_certificates)
        if self.config.tls.server_name_override is not None:
            options.append(
                (
                    "grpc.ssl_target_name_override",
                    self.config.tls.server_name_override,
                )
            )
        return grpc.secure_channel(
            self.config.target,
            credentials,
            options=options,
        )

    def run(self) -> None:
        delay_s = self.config.reconnect_initial_s
        first_attempt = True
        while not self.stop_requested.is_set():
            state_name = "connecting" if first_attempt else "reconnecting"
            self.state.set_grpc_state(state_name, self.config.target)
            first_attempt = False
            channel: grpc.Channel | None = None
            try:
                channel = self._create_channel()
                ready_future = grpc.channel_ready_future(channel)
                with self._transport_lock:
                    self._channel = channel
                    self._ready_future = ready_future
                ready_future.result(timeout=self.config.connect_timeout_s)
                if self.stop_requested.is_set():
                    break
                stub = skeleton_pb2_grpc.SkeletonServiceStub(channel)
                message = stub.GetStreamInfo(
                    empty_pb2.Empty(), timeout=self.config.rpc_timeout_s
                )
                info = parse_stream_info(message)
                self.state.begin_stream(info)
                self.state.set_grpc_state(
                    "connected",
                    f"{self.config.target} · {info.inference_profile}",
                )
                logging.info(
                    "Connected to skeleton stream %s (%d joints)",
                    info.stream_instance_id,
                    info.joint_count,
                )
                delay_s = self.config.reconnect_initial_s
                call = stub.Subscribe(skeleton_pb2.SubscribeRequest())
                with self._transport_lock:
                    self._call = call
                for frame_message in call:
                    if self.stop_requested.is_set():
                        break
                    skeleton = parse_skeleton_frame(frame_message, info)
                    self.state.publish_skeleton(skeleton)
                if not self.stop_requested.is_set():
                    raise RuntimeError("gRPC skeleton stream ended")
            except (grpc.FutureCancelledError, grpc.FutureTimeoutError):
                self._record_retry("connection timed out", delay_s)
            except grpc.RpcError as error:
                code = error.code().name if error.code() is not None else "UNKNOWN"
                detail = redact_secrets(error.details() or "RPC failed")
                self._record_retry(f"{code}: {detail}", delay_s)
            except (OSError, RuntimeError, ValueError) as error:
                self._record_retry(redact_secrets(str(error)), delay_s)
            finally:
                with self._transport_lock:
                    self._call = None
                    self._ready_future = None
                    self._channel = None
                if channel is not None:
                    channel.close()
            if self.stop_requested.wait(delay_s):
                break
            delay_s = min(delay_s * 2.0, self.config.reconnect_max_s)
        self.state.set_grpc_state("stopped", "")

    def _record_retry(self, detail: str, delay_s: float) -> None:
        if self.stop_requested.is_set():
            return
        self.state.set_grpc_state(
            "reconnecting", f"{detail}; retrying in {delay_s:.2f}s"
        )
        logging.warning("Skeleton gRPC connection lost: %s", detail)

    def stop(self) -> None:
        self.stop_requested.set()
        with self._transport_lock:
            call = self._call
            ready_future = self._ready_future
            channel = self._channel
        if call is not None:
            call.cancel()
        if ready_future is not None:
            ready_future.cancel()
        if channel is not None:
            channel.close()
