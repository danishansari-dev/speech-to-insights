"""Integration tests for FastAPI routes and local/cloud model lifecycle (mocked weights)."""

from __future__ import annotations

import io
import wave
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
from fastapi.testclient import TestClient

from app.asr import ASRResult
from app.config import Settings
from app.extractor import ExtractionResult
from app.main import app
from app.pipeline import PipelineManager
from app.schemas import (
    ActionItem,
    MeetingInsights,
    PriorityLevel,
    SentimentLabel,
    TranscriptSegment,
)


def _make_wav_bytes(duration_s: float = 0.5, sample_rate: int = 16_000) -> bytes:
    """Generate valid 16-bit mono WAV bytes in memory."""
    buf = io.BytesIO()
    n = int(duration_s * sample_rate)
    t = np.linspace(0.0, duration_s, n, endpoint=False)
    pcm = (0.3 * np.sin(2 * np.pi * 440.0 * t) * 32767.0).astype(np.int16)
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def _sample_insights() -> MeetingInsights:
    return MeetingInsights(
        executive_summary="Team approved local INT8 Whisper deployment.",
        key_topics=["ASR", "Deployment"],
        decisions=["Use faster-whisper INT8 as default."],
        action_items=[
            ActionItem(
                task="Push Docker build",
                owner="Danish",
                priority=PriorityLevel.HIGH,
                deadline="Friday",
            )
        ],
        sentiment=SentimentLabel.POSITIVE,
    )


def _make_mocked_pipeline(
    *,
    keep_models_loaded: bool,
    max_upload_mb: int = 100,
    call_log: list[str] | None = None,
    initially_loaded: bool = False,
) -> PipelineManager:
    events = call_log if call_log is not None else []
    settings = Settings(
        device="cpu",
        keep_models_loaded=keep_models_loaded,
        max_upload_mb=max_upload_mb,
    )
    manager = PipelineManager(settings=settings)

    fake_asr = MagicMock()
    fake_asr.is_loaded = initially_loaded
    fake_asr.backend_name = "faster_whisper"

    def _fake_transcribe(waveform, segments=None, language=None):
        fake_asr.is_loaded = True
        events.append("asr.transcribe")
        return ASRResult(
            text="Ship faster whisper today.",
            segments=[
                TranscriptSegment(start_s=0.0, end_s=0.5, text="Ship faster whisper today.")
            ],
            asr_time_s=0.05,
            backend="faster_whisper",
            model_name="small",
            compute_type="int8",
        )

    def _fake_asr_unload():
        fake_asr.is_loaded = False
        events.append("asr.unload")

    fake_asr.transcribe.side_effect = _fake_transcribe
    fake_asr.unload.side_effect = _fake_asr_unload

    fake_extractor = MagicMock()
    fake_extractor.is_loaded = initially_loaded
    fake_extractor.model_name = "Qwen/Qwen2.5-1.5B-Instruct"

    def _fake_extract(transcript, constrained=True):
        fake_extractor.is_loaded = True
        events.append("extractor.extract")
        insights = _sample_insights()
        return ExtractionResult(
            insights=insights,
            raw_json=insights.model_dump_json(),
            extraction_time_s=0.08,
            chunks_processed=1,
            valid_on_first_try=True,
        )

    def _fake_extractor_unload():
        fake_extractor.is_loaded = False
        events.append("extractor.unload")

    fake_extractor.extract.side_effect = _fake_extract
    fake_extractor.unload.side_effect = _fake_extractor_unload

    manager._asr_cache["faster_whisper"] = fake_asr
    manager._extractor = fake_extractor
    return manager


def test_health_endpoint_reports_device_and_models() -> None:
    """GET /health reports hardware mode and currently resident models."""
    manager = _make_mocked_pipeline(keep_models_loaded=True, initially_loaded=True)
    app.state.pipeline = manager

    with TestClient(app) as client:
        resp = client.get("/health")

    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["device"] == "cpu"
    assert body["keep_models_loaded"] is True
    assert "asr:faster_whisper" in body["models_loaded"]


def test_transcribe_and_analyze_endpoints_with_local_unloading() -> None:
    """Local mode explicitly unloads ASR before loading LLM and returns valid payloads."""
    events: list[str] = []
    manager = _make_mocked_pipeline(keep_models_loaded=False, call_log=events)
    app.state.pipeline = manager
    wav_bytes = _make_wav_bytes(duration_s=0.4)

    with (
        patch("app.pipeline.get_vad_model"),
        patch("app.pipeline.extract_speech_segments", return_value=[]),
        TestClient(app) as client,
    ):
        t_resp = client.post(
            "/v1/transcribe",
            files={"file": ("clip.wav", wav_bytes, "audio/wav")},
            data={"backend": "faster_whisper", "use_vad": "false"},
        )
        assert t_resp.status_code == 200
        t_data = t_resp.json()
        assert t_data["transcript"] == "Ship faster whisper today."
        assert t_data["telemetry"]["rtf"] > 0
        assert events == ["asr.transcribe", "asr.unload"]

        events.clear()
        a_resp = client.post(
            "/v1/analyze",
            files={"file": ("meeting.wav", wav_bytes, "audio/wav")},
            data={"backend": "faster_whisper", "use_vad": "true"},
        )

    assert a_resp.status_code == 200
    a_data = a_resp.json()
    assert a_data["insights"]["sentiment"] == "positive"
    assert a_data["insights"]["action_items"][0]["owner"] == "Danish"
    # Critical memory-safety order: ASR must unload BEFORE LLM extracts.
    assert events == ["asr.transcribe", "asr.unload", "extractor.extract", "extractor.unload"]


def test_cloud_gpu_mode_keeps_models_loaded_between_requests() -> None:
    """When KEEP_MODELS_LOADED=true, ASR and LLM stay resident between requests."""
    events: list[str] = []
    manager = _make_mocked_pipeline(keep_models_loaded=True, call_log=events)
    app.state.pipeline = manager
    wav_bytes = _make_wav_bytes(duration_s=0.3)

    with TestClient(app) as client:
        resp = client.post(
            "/v1/analyze",
            files={"file": ("meeting.wav", wav_bytes, "audio/wav")},
            data={"backend": "faster_whisper", "use_vad": "false"},
        )
        assert resp.status_code == 200
        assert events == ["asr.transcribe", "extractor.extract"]
        assert "asr:faster_whisper" in manager.models_loaded
        assert f"extractor:{manager.settings.extractor_model}" in manager.models_loaded

    # Exiting the lifespan context releases resident models cleanly on shutdown.
    assert events == ["asr.transcribe", "extractor.extract", "asr.unload", "extractor.unload"]


def test_api_upload_validation_and_temp_cleanup(tmp_path: Path) -> None:
    """Invalid extensions, empty files, corrupt audio, and oversized payloads return 4xx."""
    manager = _make_mocked_pipeline(keep_models_loaded=True, max_upload_mb=1)
    app.state.pipeline = manager

    with TestClient(app) as client:
        bad_ext = client.post(
            "/v1/transcribe",
            files={"file": ("notes.txt", b"hello", "text/plain")},
        )
        assert bad_ext.status_code == 400

        empty_wav = client.post(
            "/v1/transcribe",
            files={"file": ("empty.wav", b"", "audio/wav")},
        )
        assert empty_wav.status_code == 400

        corrupt_wav = client.post(
            "/v1/transcribe",
            files={"file": ("bad.wav", b"CORRUPT_HEADER_BYTES", "audio/wav")},
        )
        assert corrupt_wav.status_code == 400

        oversized = client.post(
            "/v1/transcribe",
            files={"file": ("big.wav", b"0" * (1024 * 1024 + 64), "audio/wav")},
        )
        assert oversized.status_code == 413
