"""Dual-backend Automatic Speech Recognition (ASR) engine.

Provides a unified BaseASR interface over:
1. FasterWhisperASR (CTranslate2 INT8/INT8_FLOAT16/FP16 optimized production backend)
2. PyTorchWhisperASR (Hugging Face Transformers Whisper baseline for fair ablation)
"""

from __future__ import annotations

import os
import sys
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from app.audio import TARGET_SAMPLE_RATE
from app.config import Settings
from app.memory import release_torch_memory
from app.schemas import TranscriptSegment
from app.vad import SpeechSegment


@dataclass(frozen=True)
class ASRResult:
    """Normalized output returned by any ASR backend."""

    text: str
    segments: list[TranscriptSegment]
    asr_time_s: float
    backend: str
    model_name: str
    compute_type: str


def _iter_transcription_units(
    waveform: torch.Tensor,
    segments: list[SpeechSegment] | None,
) -> list[tuple[torch.Tensor, float]]:
    """Resolve input waveform or VAD segments into (tensor, offset_seconds) pairs.

    Why: When VAD runs and finds zero speech (`segments == []`), we must return an
    empty list immediately rather than falling back to the raw silent waveform.
    When VAD is disabled (`segments is None`), we transcribe the full waveform.
    """
    if segments is not None:
        if not segments:
            return []
        return [(seg.tensor, seg.start_s) for seg in segments if seg.tensor.numel() > 0]

    mono = waveform.detach().flatten()
    if mono.numel() == 0:
        return []
    return [(mono, 0.0)]


def _register_windows_cuda_dlls() -> None:
    """Expose PyTorch's bundled CUDA DLLs to CTranslate2 on Windows when present."""
    if sys.platform != "win32":
        return
    try:
        torch_lib = Path(torch.__file__).resolve().parent / "lib"
        if torch_lib.is_dir() and hasattr(os, "add_dll_directory"):
            os.add_dll_directory(str(torch_lib))
    except Exception:
        pass


class BaseASR(ABC):
    """Abstract interface implemented by all ASR backends."""

    backend_name: str

    @abstractmethod
    def transcribe(
        self,
        waveform: torch.Tensor,
        segments: list[SpeechSegment] | None = None,
        *,
        language: str | None = None,
    ) -> ASRResult:
        """Transcribe normalized 16 kHz mono audio or VAD-isolated speech segments."""

    @abstractmethod
    def unload(self) -> None:
        """Release model weights from RAM/VRAM so subsequent stages can load safely."""

    @property
    @abstractmethod
    def is_loaded(self) -> bool:
        """Return True if underlying ASR weights are currently resident in memory."""


class FasterWhisperASR(BaseASR):
    """Production ASR backend powered by CTranslate2 (`faster-whisper`)."""

    backend_name = "faster_whisper"

    def __init__(
        self,
        model_size: str = "small",
        device: str = "cpu",
        compute_type: str = "auto",
        beam_size: int = 5,
    ) -> None:
        self.model_size = model_size
        self.device = device
        self.compute_type = self._resolve_compute_type(device, compute_type)
        self.beam_size = beam_size
        self._model: Any | None = None
        self._lock = threading.Lock()

    @staticmethod
    def _resolve_compute_type(device: str, requested: str) -> str:
        """Pick an optimal CTranslate2 precision for local 4 GB GPUs, cloud T4s, or CPU."""
        req = requested.strip().lower()
        if req != "auto":
            return req
        if device == "cpu":
            return "int8"
        try:
            if torch.cuda.is_available():
                vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
                # Use mixed INT8/FP16 on 4 GB cards and FP16 on 16 GB+ cloud GPUs.
                return "int8_float16" if vram_gb < 8.0 else "float16"
        except Exception:
            pass
        return "int8_float16"

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def _ensure_loaded(self) -> Any:
        if self._model is not None:
            return self._model

        with self._lock:
            if self._model is None:
                _register_windows_cuda_dlls()
                from faster_whisper import WhisperModel

                try:
                    self._model = WhisperModel(
                        self.model_size,
                        device=self.device,
                        compute_type=self.compute_type,
                    )
                except RuntimeError as exc:
                    # Fall back to CPU INT8 if a Windows host lacks CUDA cuDNN DLLs for CT2.
                    if self.device == "cuda" and "cudnn" in str(exc).lower():
                        self.device = "cpu"
                        self.compute_type = "int8"
                        self._model = WhisperModel(
                            self.model_size,
                            device="cpu",
                            compute_type="int8",
                        )
                    else:
                        raise
        return self._model

    def transcribe(
        self,
        waveform: torch.Tensor,
        segments: list[SpeechSegment] | None = None,
        *,
        language: str | None = None,
    ) -> ASRResult:
        """Transcribe audio using CTranslate2 Whisper."""
        units = _iter_transcription_units(waveform, segments)
        if not units:
            return ASRResult(
                text="",
                segments=[],
                asr_time_s=0.0,
                backend=self.backend_name,
                model_name=self.model_size,
                compute_type=self.compute_type,
            )

        model = self._ensure_loaded()
        start_time = time.perf_counter()
        out_segments: list[TranscriptSegment] = []
        text_parts: list[str] = []

        with self._lock:
            for chunk_tensor, offset_s in units:
                audio_np = chunk_tensor.detach().cpu().to(torch.float32).numpy()
                raw_segments, _info = model.transcribe(
                    audio_np,
                    language=language,
                    beam_size=self.beam_size,
                    # Stage 2 Silero VAD already handles silence removal when enabled.
                    vad_filter=False,
                )
                for seg in raw_segments:
                    cleaned = seg.text.strip()
                    if not cleaned:
                        continue
                    out_segments.append(
                        TranscriptSegment(
                            start_s=round(offset_s + float(seg.start), 3),
                            end_s=round(offset_s + float(seg.end), 3),
                            text=cleaned,
                        )
                    )
                    text_parts.append(cleaned)

        elapsed = time.perf_counter() - start_time
        return ASRResult(
            text=" ".join(text_parts).strip(),
            segments=out_segments,
            asr_time_s=elapsed,
            backend=self.backend_name,
            model_name=self.model_size,
            compute_type=self.compute_type,
        )

    def unload(self) -> None:
        """Delete the CTranslate2 model and reclaim CPU/GPU memory."""
        with self._lock:
            if self._model is not None:
                del self._model
                self._model = None
        release_torch_memory()


class PyTorchWhisperASR(BaseASR):
    """Baseline ASR backend using Hugging Face Transformers PyTorch Whisper."""

    backend_name = "pytorch"

    def __init__(
        self,
        model_name: str = "openai/whisper-small",
        device: str = "cpu",
        dtype: str = "auto",
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.torch_dtype = self._resolve_torch_dtype(device, dtype)
        self.compute_type = "fp16" if self.torch_dtype == torch.float16 else "fp32"
        self._pipe: Any | None = None
        self._model: Any | None = None
        self._processor: Any | None = None
        self._lock = threading.Lock()

    @staticmethod
    def _resolve_torch_dtype(device: str, requested: str) -> torch.dtype:
        """Select FP16 on CUDA (except GTX 16xx TU117 cards) and FP32 on CPU."""
        req = requested.strip().lower()
        if req == "fp16" or req == "float16":
            return torch.float16 if device == "cuda" else torch.float32
        if req == "fp32" or req == "float32":
            return torch.float32
        if device == "cuda":
            try:
                if torch.cuda.is_available():
                    gpu_name = torch.cuda.get_device_name(0).upper()
                    # GTX 16xx (TU117) overflows FP16 attention/softmax in PyTorch Whisper.
                    if "GTX 16" in gpu_name:
                        return torch.float32
            except Exception:
                pass
            return torch.float16
        return torch.float32

    @property
    def is_loaded(self) -> bool:
        return self._pipe is not None

    def _ensure_loaded(self) -> Any:
        if self._pipe is not None:
            return self._pipe

        with self._lock:
            if self._pipe is None:
                from transformers import (
                    AutoModelForSpeechSeq2Seq,
                    AutoProcessor,
                    PreTrainedModel,
                    pipeline,
                )

                self._processor = AutoProcessor.from_pretrained(self.model_name)
                load_kwargs: dict[str, Any] = {
                    "dtype": self.torch_dtype,
                    "low_cpu_mem_usage": True,
                }
                # Disable HF Hub kernel injection when Triton is absent (e.g., Windows).
                if hasattr(PreTrainedModel, "set_use_kernels"):
                    load_kwargs["use_kernels"] = False
                self._model = AutoModelForSpeechSeq2Seq.from_pretrained(
                    self.model_name,
                    **load_kwargs,
                )
                self._model.to(self.device)
                self._model.eval()
                self._pipe = pipeline(
                    task="automatic-speech-recognition",
                    model=self._model,
                    tokenizer=self._processor.tokenizer,
                    feature_extractor=self._processor.feature_extractor,
                    dtype=self.torch_dtype,
                    device=0 if self.device == "cuda" else -1,
                )
        return self._pipe

    def transcribe(
        self,
        waveform: torch.Tensor,
        segments: list[SpeechSegment] | None = None,
        *,
        language: str | None = None,
    ) -> ASRResult:
        """Transcribe audio using the Hugging Face PyTorch Whisper baseline."""
        units = _iter_transcription_units(waveform, segments)
        if not units:
            return ASRResult(
                text="",
                segments=[],
                asr_time_s=0.0,
                backend=self.backend_name,
                model_name=self.model_name,
                compute_type=self.compute_type,
            )

        pipe = self._ensure_loaded()
        start_time = time.perf_counter()
        out_segments: list[TranscriptSegment] = []
        text_parts: list[str] = []

        generate_kwargs: dict[str, Any] = {"task": "transcribe"}
        if language:
            generate_kwargs["language"] = language

        # Slice inputs exceeding Whisper's 30s receptive window without experimental
        # pipeline chunk_length_s, which drops outputs in newer transformers builds.
        max_window_samples = 30 * TARGET_SAMPLE_RATE
        windowed_units: list[tuple[torch.Tensor, float]] = []
        for chunk_tensor, offset_s in units:
            total = chunk_tensor.numel()
            if total <= max_window_samples:
                windowed_units.append((chunk_tensor, offset_s))
            else:
                for start_idx in range(0, total, max_window_samples):
                    sub = chunk_tensor[start_idx : start_idx + max_window_samples]
                    if sub.numel() > 0:
                        sub_offset = offset_s + (float(start_idx) / float(TARGET_SAMPLE_RATE))
                        windowed_units.append((sub, sub_offset))

        with self._lock, torch.inference_mode():
            for chunk_tensor, offset_s in windowed_units:
                audio_np = chunk_tensor.detach().cpu().to(torch.float32).numpy()
                chunk_duration_s = float(audio_np.shape[0]) / float(TARGET_SAMPLE_RATE)
                result = pipe(
                    {"raw": audio_np, "sampling_rate": TARGET_SAMPLE_RATE},
                    return_timestamps=True,
                    generate_kwargs=generate_kwargs,
                )
                chunks = result.get("chunks") or []
                if chunks:
                    for ch in chunks:
                        cleaned = (ch.get("text") or "").strip()
                        if not cleaned:
                            continue
                        ts = ch.get("timestamp") or (0.0, chunk_duration_s)
                        rel_start = float(ts[0]) if ts[0] is not None else 0.0
                        rel_end = (
                            float(ts[1]) if ts[1] is not None else max(rel_start, chunk_duration_s)
                        )
                        out_segments.append(
                            TranscriptSegment(
                                start_s=round(offset_s + rel_start, 3),
                                end_s=round(offset_s + max(rel_start, rel_end), 3),
                                text=cleaned,
                            )
                        )
                        text_parts.append(cleaned)
                else:
                    cleaned = (result.get("text") or "").strip()
                    if cleaned:
                        out_segments.append(
                            TranscriptSegment(
                                start_s=round(offset_s, 3),
                                end_s=round(offset_s + chunk_duration_s, 3),
                                text=cleaned,
                            )
                        )
                        text_parts.append(cleaned)

        elapsed = time.perf_counter() - start_time
        return ASRResult(
            text=" ".join(text_parts).strip(),
            segments=out_segments,
            asr_time_s=elapsed,
            backend=self.backend_name,
            model_name=self.model_name,
            compute_type=self.compute_type,
        )

    def unload(self) -> None:
        """Delete PyTorch Whisper model references and empty CUDA cache."""
        with self._lock:
            if self._pipe is not None:
                del self._pipe
                self._pipe = None
            if self._model is not None:
                del self._model
                self._model = None
            if self._processor is not None:
                del self._processor
                self._processor = None
        release_torch_memory()


def create_asr_backend(
    backend: str,
    settings: Settings,
    *,
    compute_type: str | None = None,
) -> BaseASR:
    """Factory that builds the requested ASR backend from runtime settings."""
    normalized = backend.strip().lower()
    if normalized == "faster_whisper":
        return FasterWhisperASR(
            model_size=settings.faster_whisper_model,
            device=settings.device,
            compute_type=compute_type or settings.asr_compute_type,
        )
    if normalized == "pytorch":
        return PyTorchWhisperASR(
            model_name=settings.pytorch_whisper_model,
            device=settings.device,
        )
    raise ValueError(
        f"Unsupported ASR backend: {backend!r}. Expected 'faster_whisper' or 'pytorch'."
    )


def ensure_numpy_audio(tensor: torch.Tensor) -> np.ndarray:
    """Convert a 1D waveform tensor to contiguous float32 NumPy array on CPU."""
    return np.ascontiguousarray(tensor.detach().cpu().to(torch.float32).numpy())
