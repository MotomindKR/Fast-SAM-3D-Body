"""Small fixed-shape CUDA Graph runner used by the teleoperation path."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

import torch

from teleop.gpu_coordination import CUDA_GRAPH_CAPTURE_LOCK

TensorInputs = Sequence[torch.Tensor]
GraphCallable = Callable[[TensorInputs, Mapping[str, torch.Tensor]], Any]


def _signature(tensor: torch.Tensor) -> tuple[torch.Size, torch.dtype, torch.device]:
    return tensor.shape, tensor.dtype, tensor.device


class FixedShapeCudaGraph:
    """Capture and replay a CUDA-only callable with tensor inputs.

    CUDA Graph outputs intentionally retain fixed storage. Callers must consume
    them before the next replay. This is a natural fit for the serial per-frame
    teleoperation pipeline.
    """

    def __init__(
        self,
        function: GraphCallable,
        inputs: TensorInputs,
        batch: Mapping[str, torch.Tensor],
        *,
        batch_keys: Iterable[str],
        constant_batch_keys: Iterable[str] = (),
        warmup_iterations: int = 3,
    ) -> None:
        if not inputs or any(not tensor.is_cuda for tensor in inputs):
            raise ValueError("FixedShapeCudaGraph inputs must be CUDA tensors")

        self._batch_keys = tuple(batch_keys)
        self._constant_batch_keys = frozenset(constant_batch_keys)
        self._static_inputs = tuple(tensor.detach().clone() for tensor in inputs)
        self._static_batch = {
            key: batch[key].detach().clone() for key in self._batch_keys
        }
        self._input_signatures = tuple(_signature(tensor) for tensor in inputs)
        self._batch_signatures = {
            key: _signature(batch[key]) for key in self._batch_keys
        }

        with CUDA_GRAPH_CAPTURE_LOCK:
            current_stream = torch.cuda.current_stream(inputs[0].device)
            warmup_stream = torch.cuda.Stream(device=inputs[0].device)
            warmup_stream.wait_stream(current_stream)
            with torch.cuda.stream(warmup_stream), torch.no_grad():
                for _ in range(warmup_iterations):
                    function(self._static_inputs, self._static_batch)
            current_stream.wait_stream(warmup_stream)
            torch.cuda.synchronize(inputs[0].device)

            self._graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._graph), torch.no_grad():
                self._outputs = function(self._static_inputs, self._static_batch)

    def matches(self, inputs: TensorInputs, batch: Mapping[str, torch.Tensor]) -> bool:
        if len(inputs) != len(self._static_inputs):
            return False
        if any(
            _signature(tensor) != expected
            for tensor, expected in zip(inputs, self._input_signatures)
        ):
            return False
        return all(
            key in batch and _signature(batch[key]) == self._batch_signatures[key]
            for key in self._batch_keys
        )

    def replay(self, inputs: TensorInputs, batch: Mapping[str, torch.Tensor]) -> Any:
        if not self.matches(inputs, batch):
            raise ValueError("CUDA Graph input shape, dtype, or device changed")

        for target, source in zip(self._static_inputs, inputs):
            target.copy_(source)
        for key in self._batch_keys:
            if key not in self._constant_batch_keys:
                self._static_batch[key].copy_(batch[key])

        self._graph.replay()
        return self._outputs
