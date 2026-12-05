"""Memory lifecycle utilities and hardware telemetry for local vs. cloud GPU runs."""

from __future__ import annotations

import gc
import platform
from importlib.metadata import PackageNotFoundError, version
from typing import Any

import psutil


def _safe_pkg_version(package: str) -> str:
    """Return installed package version or 'unavailable' without raising."""
    try:
        return version(package)
    except PackageNotFoundError:
        return "unavailable"


def release_torch_memory() -> None:
    """Force garbage collection and clear PyTorch CUDA caches between pipeline stages.

    Why: On 4 GB VRAM / 8 GB RAM hosts, keeping Whisper and Qwen2.5 resident at
    the same time causes OOM errors; releasing cached CUDA blocks ensures the
    next stage sees full available GPU memory.
    """
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            if hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()
    except Exception:
        # Memory release must never turn a cleanup path into an unhandled crash.
        pass


def get_process_rss_mb() -> float:
    """Return current process Resident Set Size (RSS) in megabytes."""
    rss_bytes = psutil.Process().memory_info().rss
    return float(rss_bytes) / (1024.0 * 1024.0)


def reset_peak_gpu_memory() -> None:
    """Reset CUDA peak allocated memory counters when CUDA is active."""
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except Exception:
        pass


def get_peak_gpu_memory_mb() -> float:
    """Return peak CUDA allocated memory in megabytes, or 0.0 on CPU hosts."""
    try:
        import torch

        if torch.cuda.is_available():
            return float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0)
    except Exception:
        pass
    return 0.0


def get_hardware_metadata() -> dict[str, Any]:
    """Collect reproducible hardware and library versions for benchmark logs."""
    gpu_name = None
    gpu_vram_gb = None
    cuda_version = None
    try:
        import torch

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            gpu_name = props.name
            gpu_vram_gb = round(props.total_memory / (1024.0**3), 2)
            cuda_version = torch.version.cuda
    except Exception:
        pass

    return {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "cpu": platform.processor() or platform.machine(),
        "ram_gb": round(psutil.virtual_memory().total / (1024.0**3), 2),
        "gpu_name": gpu_name,
        "gpu_vram_gb": gpu_vram_gb,
        "cuda_version": cuda_version,
        "packages": {
            "torch": _safe_pkg_version("torch"),
            "faster-whisper": _safe_pkg_version("faster-whisper"),
            "ctranslate2": _safe_pkg_version("ctranslate2"),
            "transformers": _safe_pkg_version("transformers"),
            "outlines": _safe_pkg_version("outlines"),
            "bitsandbytes": _safe_pkg_version("bitsandbytes"),
        },
    }
