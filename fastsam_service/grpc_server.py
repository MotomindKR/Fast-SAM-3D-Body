from __future__ import annotations

import asyncio
import ipaddress
import logging
from typing import Callable

import grpc

from .broadcaster import LatestBroadcaster, TooManySubscribersError
from .config import GrpcConfig
from .proto import skeleton_pb2, skeleton_pb2_grpc


class SkeletonGrpcServicer(skeleton_pb2_grpc.SkeletonServiceServicer):
    def __init__(
        self,
        *,
        stream_info: skeleton_pb2.StreamInfo,
        status: Callable[[], skeleton_pb2.ServiceStatus],
        broadcaster: LatestBroadcaster[skeleton_pb2.SkeletonFrame],
        event_broadcaster: LatestBroadcaster[skeleton_pb2.StreamEvent],
        reset_target: Callable[[], int],
        tracking_enabled: bool,
    ):
        self._stream_info = stream_info
        self._status = status
        self._broadcaster = broadcaster
        self._event_broadcaster = event_broadcaster
        self._reset_target = reset_target
        self._tracking_enabled = tracking_enabled

    async def GetStreamInfo(self, request, context):  # noqa: N802
        del request, context
        return self._stream_info

    async def GetStatus(self, request, context):  # noqa: N802
        del request, context
        return self._status()

    async def Subscribe(self, request, context):  # noqa: N802
        del request
        subscription = None
        try:
            subscription = self._broadcaster.subscribe()
        except TooManySubscribersError:
            await context.abort(
                grpc.StatusCode.RESOURCE_EXHAUSTED,
                "Maximum subscriber count reached",
            )
            return
        except RuntimeError:
            await context.abort(grpc.StatusCode.UNAVAILABLE, "Stream is shutting down")
            return

        try:
            while True:
                item = await subscription.queue.get()
                if self._broadcaster.is_closed_item(item):
                    return
                yield item
        except asyncio.CancelledError:
            raise
        finally:
            if subscription is not None:
                self._broadcaster.unsubscribe(subscription)

    async def SubscribeEvents(self, request, context):  # noqa: N802
        del request
        subscription = None
        try:
            subscription = self._event_broadcaster.subscribe()
        except TooManySubscribersError:
            await context.abort(
                grpc.StatusCode.RESOURCE_EXHAUSTED,
                "Maximum subscriber count reached",
            )
            return
        except RuntimeError:
            await context.abort(grpc.StatusCode.UNAVAILABLE, "Stream is shutting down")
            return

        try:
            while True:
                item = await subscription.queue.get()
                if self._event_broadcaster.is_closed_item(item):
                    return
                yield item
        except asyncio.CancelledError:
            raise
        finally:
            if subscription is not None:
                self._event_broadcaster.unsubscribe(subscription)

    async def ResetTarget(self, request, context):  # noqa: N802
        del request
        if not self._tracking_enabled:
            await context.abort(
                grpc.StatusCode.FAILED_PRECONDITION,
                "person_selection is not set to track",
            )
            return skeleton_pb2.ResetTargetResponse()
        try:
            output_cutoff_ns = self._reset_target()
        except RuntimeError as error:
            await context.abort(grpc.StatusCode.FAILED_PRECONDITION, str(error))
            return skeleton_pb2.ResetTargetResponse()
        return skeleton_pb2.ResetTargetResponse(
            reset=True,
            message="Target lock and causal filter reset",
            output_cutoff_ns=output_cutoff_ns,
        )


def _listen_host(listen: str) -> str:
    if listen.startswith("["):
        return listen[1 : listen.rfind("]")]
    return listen.rpartition(":")[0]


def is_loopback_listen(listen: str) -> bool:
    host = _listen_host(listen)
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


async def create_grpc_server(
    config: GrpcConfig,
    servicer: SkeletonGrpcServicer,
) -> grpc.aio.Server:
    server = grpc.aio.server(
        options=(
            ("grpc.max_send_message_length", 8 * 1024 * 1024),
            ("grpc.max_receive_message_length", 1024 * 1024),
        )
    )
    skeleton_pb2_grpc.add_SkeletonServiceServicer_to_server(servicer, server)
    if config.tls is None:
        if not is_loopback_listen(config.listen):
            logging.warning(
                "gRPC is listening beyond loopback without TLS; use only on a trusted LAN"
            )
        bound_port = server.add_insecure_port(config.listen)
    else:
        certificate = config.tls.certificate.read_bytes()
        private_key = config.tls.private_key.read_bytes()
        credentials = grpc.ssl_server_credentials(((private_key, certificate),))
        bound_port = server.add_secure_port(config.listen, credentials)
    if bound_port == 0:
        await server.stop(0)
        raise RuntimeError(f"gRPC could not bind {config.listen}")
    return server
