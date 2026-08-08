"""Shared synchronization for rare GPU initialization events."""

import threading

# CUDA Graph capture cannot safely overlap unrelated TensorRT/cuBLAS launches
# from the detector-prefetch thread. Regular replay remains fully concurrent.
CUDA_GRAPH_CAPTURE_LOCK = threading.RLock()
