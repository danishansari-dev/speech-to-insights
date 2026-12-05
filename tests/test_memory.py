"""Unit tests for memory lifecycle helpers and hardware metadata collection."""

from __future__ import annotations

from app.memory import (
    get_hardware_metadata,
    get_peak_gpu_memory_mb,
    get_process_rss_mb,
    release_torch_memory,
    reset_peak_gpu_memory,
)


def test_memory_helpers_execute_cleanly() -> None:
    """Memory telemetry and cleanup helpers return valid metrics without errors."""
    reset_peak_gpu_memory()
    rss = get_process_rss_mb()
    vram = get_peak_gpu_memory_mb()
    release_torch_memory()

    assert rss > 0.0
    assert vram >= 0.0


def test_hardware_metadata_contains_expected_fields() -> None:
    """Benchmark hardware metadata captures Python, RAM, CPU, and package versions."""
    meta = get_hardware_metadata()
    assert "python" in meta
    assert meta["ram_gb"] > 0.0
    assert "packages" in meta
    assert "torch" in meta["packages"]
    assert "faster-whisper" in meta["packages"]
