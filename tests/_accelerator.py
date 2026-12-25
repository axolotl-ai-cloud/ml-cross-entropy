"""The GPU the tests run on: CUDA, or an Intel GPU (XPU)."""

import torch
import torch.distributed as dist


def _device_type() -> str | None:
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return "xpu"
    return None


GPU_AVAILABLE = _device_type() is not None
# "cuda" on hosts without a GPU keeps module-level device names valid; those tests skip.
DEVICE = _device_type() or "cuda"
DEVICE_MODULE = getattr(torch, DEVICE)
DIST_BACKEND = "xccl" if DEVICE == "xpu" else "nccl"


def dist_backend_available() -> bool:
    if DEVICE == "xpu":
        return hasattr(dist, "is_xccl_available") and dist.is_xccl_available()
    return dist.is_nccl_available()
