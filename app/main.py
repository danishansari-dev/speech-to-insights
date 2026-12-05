"""FastAPI REST service exposing Speech-to-Insights endpoints."""

from __future__ import annotations

import os
import tempfile
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile, status
from starlette.concurrency import run_in_threadpool

from app.config import Settings
from app.pipeline import PipelineManager
from app.schemas import AnalyzeResponse, HealthResponse, TranscribeResponse


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Initialize PipelineManager on startup and release model weights on shutdown."""
    if not hasattr(app.state, "pipeline"):
        app.state.pipeline = PipelineManager(Settings.from_env())
    try:
        yield
    finally:
        pipeline: PipelineManager | None = getattr(app.state, "pipeline", None)
        if pipeline is not None:
            pipeline.shutdown()


app = FastAPI(
    title="Speech-to-Insights API",
    version="1.0.0",
    description=(
        "Local-first multimodal ML pipeline converting audio into validated structured JSON."
    ),
    lifespan=lifespan,
)


def _get_pipeline(request: Request) -> PipelineManager:
    pipeline = getattr(request.app.state, "pipeline", None)
    if pipeline is None:
        pipeline = PipelineManager(Settings.from_env())
        request.app.state.pipeline = pipeline
    return pipeline


async def _save_upload_to_tempfile(upload: UploadFile, settings: Settings) -> Path:
    """Validate uploaded extension/size and stream contents into a secure temp file."""
    filename = upload.filename or "audio.wav"
    ext = Path(filename).suffix.lower()
    if ext not in settings.allowed_extensions:
        allowed = ", ".join(sorted(settings.allowed_extensions))
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported audio format {ext!r}. Allowed: {allowed}.",
        )

    max_bytes = settings.max_upload_mb * 1024 * 1024
    written_bytes = 0
    fd, tmp_name = tempfile.mkstemp(suffix=ext)
    tmp_path = Path(tmp_name)

    try:
        with os.fdopen(fd, "wb") as f:
            while chunk := await upload.read(1024 * 1024):
                written_bytes += len(chunk)
                if written_bytes > max_bytes:
                    raise HTTPException(
                        status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                        detail=f"Uploaded file exceeds {settings.max_upload_mb} MB limit.",
                    )
                f.write(chunk)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise

    if written_bytes == 0:
        tmp_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded audio file is empty (0 bytes).",
        )
    return tmp_path


@app.get("/health", response_model=HealthResponse)
async def health(request: Request) -> HealthResponse:
    """Return service status, active device, and resident model telemetry."""
    pipeline = _get_pipeline(request)
    return HealthResponse(
        status="ok",
        device=pipeline.settings.device,
        keep_models_loaded=pipeline.settings.keep_models_loaded,
        models_loaded=pipeline.models_loaded,
    )


@app.post("/v1/transcribe", response_model=TranscribeResponse)
async def transcribe_audio(
    request: Request,
    file: UploadFile = File(...),
    backend: Literal["faster_whisper", "pytorch"] = Form(default="faster_whisper"),
    use_vad: bool = Form(default=True),
    language: str | None = Form(default=None),
) -> TranscribeResponse:
    """Normalize uploaded audio, run optional Silero VAD, and transcribe speech."""
    pipeline = _get_pipeline(request)
    tmp_path = await _save_upload_to_tempfile(file, pipeline.settings)
    try:
        return await run_in_threadpool(
            pipeline.transcribe_file,
            tmp_path,
            backend=backend,
            use_vad=use_vad,
            language=language or None,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    finally:
        tmp_path.unlink(missing_ok=True)


@app.post("/v1/analyze", response_model=AnalyzeResponse)
async def analyze_audio(
    request: Request,
    file: UploadFile = File(...),
    backend: Literal["faster_whisper", "pytorch"] = Form(default="faster_whisper"),
    use_vad: bool = Form(default=True),
    language: str | None = Form(default=None),
) -> AnalyzeResponse:
    """Run full transcription + schema-constrained MeetingInsights extraction."""
    pipeline = _get_pipeline(request)
    tmp_path = await _save_upload_to_tempfile(file, pipeline.settings)
    try:
        return await run_in_threadpool(
            pipeline.analyze_file,
            tmp_path,
            backend=backend,
            use_vad=use_vad,
            language=language or None,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    finally:
        tmp_path.unlink(missing_ok=True)
