from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Generic, TypeVar

_T = TypeVar("_T")
_CLOSED = object()


class TooManySubscribersError(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class Subscription(Generic[_T]):
    identifier: int
    queue: asyncio.Queue[_T | object]


class LatestBroadcaster(Generic[_T]):
    """One capacity-one queue per subscriber, owned by one asyncio loop."""

    def __init__(self, max_subscribers: int):
        if max_subscribers <= 0:
            raise ValueError("max_subscribers must be positive")
        self.max_subscribers = max_subscribers
        self._subscriptions: dict[int, asyncio.Queue[_T | object]] = {}
        self._next_identifier = 0
        self._latest: _T | None = None
        self._closed = False
        self.delivery_drops = 0

    def subscribe(self) -> Subscription[_T]:
        if self._closed:
            raise RuntimeError("Broadcaster is closed")
        if len(self._subscriptions) >= self.max_subscribers:
            raise TooManySubscribersError("Maximum subscriber count reached")
        identifier = self._next_identifier
        self._next_identifier += 1
        queue: asyncio.Queue[_T | object] = asyncio.Queue(maxsize=1)
        if self._latest is not None:
            queue.put_nowait(self._latest)
        self._subscriptions[identifier] = queue
        return Subscription(identifier, queue)

    def unsubscribe(self, subscription: Subscription[_T]) -> None:
        self._subscriptions.pop(subscription.identifier, None)

    def publish_nowait(self, item: _T) -> None:
        if self._closed:
            return
        self._latest = item
        for queue in self._subscriptions.values():
            if queue.full():
                queue.get_nowait()
                self.delivery_drops += 1
            queue.put_nowait(item)

    def clear(self) -> None:
        """Forget the cached item and remove queued items from all clients."""

        if self._closed:
            return
        self._latest = None
        for queue in self._subscriptions.values():
            if queue.full():
                queue.get_nowait()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for queue in self._subscriptions.values():
            if queue.full():
                queue.get_nowait()
            queue.put_nowait(_CLOSED)

    @staticmethod
    def is_closed_item(item: object) -> bool:
        return item is _CLOSED

    @property
    def subscriber_count(self) -> int:
        return len(self._subscriptions)
