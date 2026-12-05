"""Unit tests for hardware-aware runtime configuration (app/config.py)."""

from __future__ import annotations

import pytest

from app.config import Settings, detect_low_memory_environment, resolve_device


def test_resolve_device_explicit_values() -> None:
    """Explicit cpu/cuda values resolve directly and invalid values raise ValueError."""
    assert resolve_device("cpu") == "cpu"
    assert resolve_device("CUDA") == "cuda"
    with pytest.raises(ValueError, match="Unsupported DEVICE"):
        resolve_device("tpu")


def test_settings_from_env_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    """Cloud GPU environment flags override local low-memory defaults."""
    monkeypatch.setenv("DEVICE", "cuda")
    monkeypatch.setenv("KEEP_MODELS_LOADED", "true")
    monkeypatch.setenv("EXTRACTOR_QUANTIZATION", "none")
    monkeypatch.setenv("ASR_COMPUTE_TYPE", "float16")
    monkeypatch.setenv("EXTRACTOR_MODEL", "Qwen/Qwen2.5-3B-Instruct")

    settings = Settings.from_env()
    assert settings.device == "cuda"
    assert settings.keep_models_loaded is True
    assert settings.extractor_quantization == "none"
    assert settings.asr_compute_type == "float16"
    assert settings.extractor_model == "Qwen/Qwen2.5-3B-Instruct"


def test_settings_from_env_invalid_bool_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    """Malformed boolean env flags fail fast with a clear ValueError."""
    monkeypatch.setenv("KEEP_MODELS_LOADED", "maybe")
    with pytest.raises(ValueError, match="Invalid boolean value"):
        Settings.from_env()


def test_detect_low_memory_environment_on_low_ram(monkeypatch: pytest.MonkeyPatch) -> None:
    """Hosts under 12 GB RAM are classified as low-memory environments."""

    class _FakeMem:
        total = 8 * (1024**3)

    monkeypatch.setattr("psutil.virtual_memory", lambda: _FakeMem())
    assert detect_low_memory_environment("cpu") is True
