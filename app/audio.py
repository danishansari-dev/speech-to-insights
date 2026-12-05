"""Audio ingestion, validation, and 16 kHz mono PCM normalization via ffmpeg."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import torch

TARGET_SAMPLE_RATE = 16_000
ALLOWED_AUDIO_EXTENSIONS: frozenset[str] = frozenset({".wav", ".mp3", ".m4a", ".flac"})


def validate_audio_extension(path: str | Path) -> Path:
    """Validate that the audio path exists in allowed extensions and return a Path object."""
    audio_path = Path(path)
    ext = audio_path.suffix.lower()
    if ext not in ALLOWED_AUDIO_EXTENSIONS:
        allowed = ", ".join(sorted(ALLOWED_AUDIO_EXTENSIONS))
        raise ValueError(f"Unsupported audio format {ext!r}. Allowed formats: {allowed}.")
    return audio_path


def load_audio_16k_mono(
    path: str | Path,
    sample_rate: int = TARGET_SAMPLE_RATE,
) -> tuple[torch.Tensor, float]:
    """Decode an audio file into a 1D float32 tensor at 16 kHz mono PCM.

    Why ffmpeg subprocess instead of torchaudio.load: recent torchaudio builds
    require optional torchcodec backends for compressed formats like .m4a/.mp3,
    whereas ffmpeg handles all target containers uniformly across Windows and Linux.

    Args:
        path: Path to an audio file (.wav, .mp3, .m4a, or .flac).
        sample_rate: Target sample rate in Hz (default 16000).

    Returns:
        Tuple of (1D float32 waveform tensor in [-1, 1], duration in seconds).

    Raises:
        FileNotFoundError: If the audio file does not exist.
        RuntimeError: If ffmpeg is not installed on PATH.
        ValueError: If the extension is unsupported, file is empty, or decoding fails.
    """
    audio_path = validate_audio_extension(path)
    if not audio_path.is_file():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")
    if audio_path.stat().st_size == 0:
        raise ValueError(f"Audio file is empty (0 bytes): {audio_path}")

    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is None:
        raise RuntimeError("ffmpeg binary not found on PATH. Install ffmpeg to decode audio.")

    cmd = [
        ffmpeg_bin,
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(audio_path),
        "-f",
        "f32le",
        "-acodec",
        "pcm_f32le",
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "pipe:1",
    ]
    result = subprocess.run(cmd, capture_output=True, check=False)
    if result.returncode != 0:
        stderr = result.stderr.decode("utf-8", errors="replace").strip()
        msg = f"Failed to decode audio file {audio_path.name}: {stderr or 'ffmpeg error'}"
        raise ValueError(msg)

    if not result.stdout:
        raise ValueError(f"Decoded audio is empty (0 samples): {audio_path.name}")

    # Copy buffer so the NumPy array is writable and owns its memory before Torch wraps it.
    samples = np.frombuffer(result.stdout, dtype=np.float32).copy()
    if samples.size == 0:
        raise ValueError(f"Decoded audio is empty (0 samples): {audio_path.name}")

    waveform = torch.from_numpy(samples)
    duration_s = float(waveform.numel()) / float(sample_rate)
    return waveform, duration_s
