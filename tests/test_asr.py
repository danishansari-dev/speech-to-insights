"""Unit tests for dual-backend ASR and benchmark evaluation logic (mocked weights)."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from app.asr import FasterWhisperASR, PyTorchWhisperASR, create_asr_backend
from app.config import Settings
from app.vad import SpeechSegment
from benchmarks.eval_asr import (
    BenchmarkClip,
    MatrixConfig,
    evaluate_configuration,
    format_markdown_table,
)


def test_faster_whisper_empty_vad_segments_returns_empty_cleanly() -> None:
    """When VAD detects zero speech, FasterWhisperASR skips inference cleanly."""
    asr = FasterWhisperASR(model_size="small", device="cpu", compute_type="int8")
    with patch.object(asr, "_ensure_loaded") as mock_load:
        result = asr.transcribe(torch.zeros(16_000), segments=[])

    mock_load.assert_not_called()
    assert result.text == ""
    assert result.segments == []
    assert result.asr_time_s == 0.0


def test_faster_whisper_offsets_timestamps_from_vad_segments() -> None:
    """VAD segment start offsets are added to CTranslate2 relative timestamps."""
    asr = FasterWhisperASR(model_size="small", device="cpu", compute_type="int8")
    fake_model = MagicMock()
    fake_model.transcribe.return_value = (
        [
            SimpleNamespace(start=0.2, end=1.1, text=" Ship it today. "),
            SimpleNamespace(start=1.2, end=1.8, text="  "),
        ],
        SimpleNamespace(language="en"),
    )
    asr._model = fake_model

    vad_seg = SpeechSegment(start_s=5.0, end_s=7.0, tensor=torch.ones(32_000))
    result = asr.transcribe(torch.ones(16_000 * 10), segments=[vad_seg], language="en")

    assert result.text == "Ship it today."
    assert len(result.segments) == 1
    assert result.segments[0].start_s == pytest.approx(5.2)
    assert result.segments[0].end_s == pytest.approx(6.1)

    asr.unload()
    assert asr.is_loaded is False


def test_pytorch_whisper_handles_chunks_and_none_end_timestamp() -> None:
    """PyTorchWhisperASR handles pipeline chunks including open trailing timestamps."""
    asr = PyTorchWhisperASR(model_name="openai/whisper-small", device="cpu")
    fake_pipe = MagicMock(
        return_value={
            "text": "Action item confirmed.",
            "chunks": [
                {"timestamp": (0.1, None), "text": " Action item confirmed. "},
            ],
        }
    )
    asr._pipe = fake_pipe

    vad_seg = SpeechSegment(start_s=2.5, end_s=4.5, tensor=torch.ones(32_000))
    result = asr.transcribe(torch.ones(16_000 * 6), segments=[vad_seg])

    assert result.text == "Action item confirmed."
    assert len(result.segments) == 1
    assert result.segments[0].start_s == pytest.approx(2.6)
    assert result.segments[0].end_s == pytest.approx(4.5)

    asr.unload()
    assert asr.is_loaded is False


def test_create_asr_backend_validation() -> None:
    """Factory creates valid backends and rejects unknown identifiers."""
    settings = Settings(device="cpu")
    assert isinstance(create_asr_backend("faster_whisper", settings), FasterWhisperASR)
    assert isinstance(create_asr_backend("pytorch", settings), PyTorchWhisperASR)
    with pytest.raises(ValueError, match="Unsupported ASR backend"):
        create_asr_backend("deepspeech", settings)


def test_evaluate_configuration_and_markdown_table() -> None:
    """eval_asr aggregates WER, CER, RTF, and formats Markdown tables cleanly."""
    clips = [
        BenchmarkClip(
            clip_id="clip_01",
            waveform=torch.zeros(16_000 * 2),
            duration_s=2.0,
            reference_text="Hello world.",
        ),
        BenchmarkClip(
            clip_id="clip_02",
            waveform=torch.zeros(16_000 * 2),
            duration_s=2.0,
            reference_text="Deploy the index migration.",
        ),
    ]
    fake_backend = MagicMock()
    fake_backend.compute_type = "int8"
    fake_backend.transcribe.side_effect = [
        SimpleNamespace(text="hello world", asr_time_s=0.2),
        SimpleNamespace(text="deploy the index migration", asr_time_s=0.3),
    ]

    metrics = evaluate_configuration(
        MatrixConfig(run_id="O1", backend="faster_whisper", use_vad=False),
        clips,
        fake_backend,
        Settings(device="cpu"),
    )
    assert metrics["wer_pct"] == 0.0
    assert metrics["cer_pct"] == 0.0
    assert metrics["rtf"] == pytest.approx(0.125)

    table = format_markdown_table([metrics])
    assert "| `O1` | `faster_whisper` | INT8 | Off |" in table
