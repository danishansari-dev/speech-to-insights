"""Unit tests for audio normalization (app/audio.py) and Silero VAD (app/vad.py)."""

from __future__ import annotations

import shutil
import subprocess
import wave
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch

from app.audio import TARGET_SAMPLE_RATE, load_audio_16k_mono
from app.vad import SpeechSegment, extract_speech_segments, unload_vad_model


def _write_stereo_wav(path: Path, duration_s: float = 1.0, sample_rate: int = 44_100) -> None:
    """Create a deterministic stereo 16-bit PCM WAV file for audio loading tests."""
    num_frames = int(duration_s * sample_rate)
    t = np.linspace(0.0, duration_s, num_frames, endpoint=False)
    tone = 0.5 * np.sin(2.0 * np.pi * 440.0 * t)
    pcm_mono = np.clip(tone * 32767.0, -32768, 32767).astype(np.int16)
    pcm_stereo = np.column_stack([pcm_mono, pcm_mono]).ravel()

    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_stereo.tobytes())


def test_load_audio_16k_mono_resamples_stereo_wav(tmp_path: Path) -> None:
    """Stereo 44.1 kHz WAV is downmixed and resampled to 16 kHz mono float32."""
    wav_path = tmp_path / "stereo_tone.wav"
    _write_stereo_wav(wav_path, duration_s=1.0, sample_rate=44_100)

    waveform, duration_s = load_audio_16k_mono(wav_path)

    assert waveform.dtype == torch.float32
    assert waveform.ndim == 1
    assert abs(waveform.numel() - TARGET_SAMPLE_RATE) <= 32
    assert abs(duration_s - 1.0) < 0.01
    assert float(waveform.abs().max()) <= 1.0
    assert float(waveform.abs().max()) > 0.2


@pytest.mark.parametrize("ext", ["mp3", "flac"])
def test_load_audio_16k_mono_compressed_formats(tmp_path: Path, ext: str) -> None:
    """Compressed formats (.mp3, .flac) decode cleanly to 16 kHz mono tensors."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is None:
        pytest.skip("ffmpeg not available")

    src_wav = tmp_path / "src.wav"
    encoded = tmp_path / f"sample.{ext}"
    _write_stereo_wav(src_wav, duration_s=0.5, sample_rate=16_000)

    subprocess.run(
        [ffmpeg_bin, "-y", "-loglevel", "error", "-i", str(src_wav), str(encoded)],
        check=True,
    )

    waveform, duration_s = load_audio_16k_mono(encoded)
    assert waveform.ndim == 1
    assert waveform.dtype == torch.float32
    assert duration_s > 0.4


def test_load_audio_16k_mono_validation_errors(tmp_path: Path) -> None:
    """Unsupported extensions, missing files, empty files, and corrupt audio raise clear errors."""
    bad_ext = tmp_path / "notes.txt"
    bad_ext.write_text("not audio", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported audio format"):
        load_audio_16k_mono(bad_ext)

    with pytest.raises(FileNotFoundError):
        load_audio_16k_mono(tmp_path / "missing.wav")

    empty_wav = tmp_path / "empty.wav"
    empty_wav.write_bytes(b"")
    with pytest.raises(ValueError, match="empty"):
        load_audio_16k_mono(empty_wav)

    corrupt_wav = tmp_path / "corrupt.wav"
    corrupt_wav.write_bytes(b"NOT_A_REAL_RIFF_WAVE_HEADER")
    with pytest.raises(ValueError, match="Failed to decode"):
        load_audio_16k_mono(corrupt_wav)


def test_extract_speech_segments_handles_empty_and_bad_sr() -> None:
    """Empty waveform returns [] and invalid sample rates raise ValueError."""
    assert extract_speech_segments(torch.empty(0), sample_rate=16_000) == []

    with pytest.raises(ValueError, match="8000 Hz or 16000 Hz"):
        extract_speech_segments(torch.zeros(1000), sample_rate=22_050)


def test_extract_speech_segments_silence_returns_empty_with_silero() -> None:
    """Pure silence produces zero segments cleanly without crashing."""
    unload_vad_model()
    silence = torch.zeros(TARGET_SAMPLE_RATE * 2, dtype=torch.float32)
    segments = extract_speech_segments(silence, sample_rate=TARGET_SAMPLE_RATE)
    assert segments == []


def test_extract_speech_segments_slices_sine_and_silence_accurately() -> None:
    """Detected speech windows strip flanking silence and compute exact timestamps."""
    sr = TARGET_SAMPLE_RATE
    silence_lead = torch.zeros(sr, dtype=torch.float32)
    t = torch.linspace(0.0, 1.0, sr, dtype=torch.float32)
    active = 0.5 * torch.sin(2.0 * torch.pi * 300.0 * t)
    silence_tail = torch.zeros(sr, dtype=torch.float32)
    waveform = torch.cat([silence_lead, active, silence_tail])

    # Include an out-of-range end sample to verify boundary clamping logic.
    fake_timestamps = [{"start": sr, "end": (2 * sr) + 50000}]
    with patch("silero_vad.get_speech_timestamps", return_value=fake_timestamps):
        segments = extract_speech_segments(
            waveform,
            sample_rate=sr,
            model=object(),
        )

    assert len(segments) == 1
    seg = segments[0]
    assert isinstance(seg, SpeechSegment)
    assert seg.start_s == pytest.approx(1.0)
    assert seg.end_s == pytest.approx(3.0)
    assert seg.duration_s == pytest.approx(2.0)
    assert seg.tensor.shape == (2 * sr,)
    assert float(seg.tensor[:sr].abs().max()) > 0.4
    assert float(seg.tensor[sr:].abs().max()) == 0.0
