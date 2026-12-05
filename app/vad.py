"""Voice Activity Detection (VAD) wrapper around PyTorch Silero VAD."""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Any

import torch

from app.audio import TARGET_SAMPLE_RATE

_VAD_LOCK = threading.Lock()
_VAD_MODEL: Any | None = None


@dataclass(frozen=True)
class SpeechSegment:
    """Contiguous speech region isolated by VAD.

    Attributes:
        start_s: Segment start offset in seconds within the source recording.
        end_s: Segment end offset in seconds within the source recording.
        tensor: 1D float32 waveform slice for this speech interval.
    """

    start_s: float
    end_s: float
    tensor: torch.Tensor

    @property
    def duration_s(self) -> float:
        """Return segment duration in seconds."""
        return max(0.0, self.end_s - self.start_s)


def get_vad_model() -> Any:
    """Load and cache the Silero VAD PyTorch JIT model as a thread-safe singleton.

    Why a singleton: Silero VAD is ~2 MB and runs in milliseconds on CPU, so
    keeping it loaded avoids repeated JIT deserialization per request without
    pressuring GPU VRAM.
    """
    global _VAD_MODEL
    if _VAD_MODEL is not None:
        return _VAD_MODEL

    with _VAD_LOCK:
        if _VAD_MODEL is None:
            from silero_vad import load_silero_vad

            _VAD_MODEL = load_silero_vad(onnx=False)
    return _VAD_MODEL


def unload_vad_model() -> None:
    """Release cached Silero VAD singleton (primarily for test isolation)."""
    global _VAD_MODEL
    with _VAD_LOCK:
        _VAD_MODEL = None


def extract_speech_segments(
    waveform: torch.Tensor,
    sample_rate: int = TARGET_SAMPLE_RATE,
    *,
    threshold: float = 0.5,
    min_speech_duration_ms: int = 250,
    min_silence_duration_ms: int = 500,
    speech_pad_ms: int = 200,
    model: Any | None = None,
) -> list[SpeechSegment]:
    """Run Silero VAD on a 1D waveform and return timestamped speech segments.

    Args:
        waveform: 1D float32 audio tensor normalized to TARGET_SAMPLE_RATE.
        sample_rate: Sample rate in Hz (Silero supports 8000 or 16000).
        threshold: Speech probability threshold in [0, 1].
        min_speech_duration_ms: Minimum duration to keep a speech region.
        min_silence_duration_ms: Silence duration required to split segments.
        speech_pad_ms: Padding added to each side of detected speech.
        model: Optional pre-loaded VAD model override (useful in unit tests).

    Returns:
        Ordered list of SpeechSegment objects; empty list if no speech detected.
    """
    if sample_rate not in (8000, 16000):
        raise ValueError(f"Silero VAD supports 8000 Hz or 16000 Hz, got {sample_rate} Hz.")

    # Normalize shape and device because Silero VAD expects a 1D float32 CPU tensor.
    mono = waveform.detach().to(device="cpu", dtype=torch.float32).flatten()
    if mono.numel() == 0:
        return []

    from silero_vad import get_speech_timestamps

    vad_model = model if model is not None else get_vad_model()
    timestamps = get_speech_timestamps(
        mono,
        vad_model,
        threshold=threshold,
        sampling_rate=sample_rate,
        min_speech_duration_ms=min_speech_duration_ms,
        min_silence_duration_ms=min_silence_duration_ms,
        speech_pad_ms=speech_pad_ms,
        return_seconds=False,
    )

    if not timestamps:
        return []

    total_samples = mono.numel()
    segments: list[SpeechSegment] = []
    for ts in timestamps:
        start_idx = max(0, int(ts["start"]))
        end_idx = min(total_samples, int(ts["end"]))
        if end_idx <= start_idx:
            continue
        segments.append(
            SpeechSegment(
                start_s=float(start_idx) / float(sample_rate),
                end_s=float(end_idx) / float(sample_rate),
                tensor=mono[start_idx:end_idx].clone(),
            )
        )
    return segments
