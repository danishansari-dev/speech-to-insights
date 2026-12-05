"""End-to-end multimodal pipeline orchestrator with hardware-aware model lifecycle."""

from __future__ import annotations

import threading
import time
from pathlib import Path

from app.asr import ASRResult, BaseASR, create_asr_backend
from app.audio import TARGET_SAMPLE_RATE, load_audio_16k_mono
from app.config import Settings
from app.extractor import InsightsExtractor
from app.memory import release_torch_memory
from app.schemas import AnalyzeResponse, LatencyTelemetry, TranscribeResponse
from app.vad import SpeechSegment, extract_speech_segments, get_vad_model


class PipelineManager:
    """Coordinates audio preprocessing, Silero VAD, ASR, and Qwen2.5 extraction.

    Why lifecycle management lives here:
    - Local mode (KEEP_MODELS_LOADED=false): explicitly unloads ASR weights before
      loading Qwen2.5-1.5B so a 4 GB GPU / 8 GB RAM PC never hits OOM.
    - Cloud GPU mode (KEEP_MODELS_LOADED=true): keeps both models warm in VRAM
      across requests on 16 GB+ GPUs like T4/L4.
    """

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or Settings.from_env()
        self._asr_cache: dict[str, BaseASR] = {}
        self._extractor: InsightsExtractor | None = None
        self._vad_loaded: bool = False
        self._lock = threading.Lock()

    @property
    def models_loaded(self) -> list[str]:
        """Return identifiers for currently resident models."""
        loaded: list[str] = []
        if self._vad_loaded:
            loaded.append("silero_vad")
        for backend_name, asr in self._asr_cache.items():
            if asr.is_loaded:
                loaded.append(f"asr:{backend_name}")
        if self._extractor is not None and self._extractor.is_loaded:
            loaded.append(f"extractor:{self._extractor.model_name}")
        return loaded

    def _get_or_create_asr(self, backend: str) -> BaseASR:
        key = backend.strip().lower()
        if key not in self._asr_cache:
            self._asr_cache[key] = create_asr_backend(key, self.settings)
        return self._asr_cache[key]

    def _get_or_create_extractor(self) -> InsightsExtractor:
        if self._extractor is None:
            self._extractor = InsightsExtractor(
                model_name=self.settings.extractor_model,
                device=self.settings.device,
                quantization=self.settings.extractor_quantization,
                max_tokens_per_chunk=self.settings.extractor_max_tokens_per_chunk,
                chunk_overlap_tokens=self.settings.extractor_chunk_overlap_tokens,
            )
        return self._extractor

    def unload_asr_models(self, *, clear_cache: bool = False) -> None:
        """Unload all resident ASR backend weights and clear CUDA/CPU caches."""
        unloaded_any = False
        for asr in self._asr_cache.values():
            if asr.is_loaded:
                asr.unload()
                unloaded_any = True
        if clear_cache:
            self._asr_cache.clear()
        if unloaded_any or clear_cache:
            release_torch_memory()

    def unload_extractor(self, *, clear_instance: bool = False) -> None:
        """Unload resident LLM weights and clear CUDA/CPU caches."""
        unloaded = False
        if self._extractor is not None and self._extractor.is_loaded:
            self._extractor.unload()
            unloaded = True
        if clear_instance:
            self._extractor = None
        if unloaded or clear_instance:
            release_torch_memory()

    def shutdown(self) -> None:
        """Release all loaded models during application shutdown."""
        with self._lock:
            self.unload_asr_models(clear_cache=True)
            self.unload_extractor(clear_instance=True)

    def _run_asr_stage(
        self,
        audio_path: str | Path,
        *,
        backend: str,
        use_vad: bool,
        language: str | None,
    ) -> tuple[ASRResult, float, float]:
        """Execute Stage 1 (audio), Stage 2 (VAD), and Stage 3 (ASR)."""
        if not self.settings.keep_models_loaded:
            # Ensure no prior LLM weights occupy VRAM before ASR loads.
            self.unload_extractor()

        waveform, audio_duration_s = load_audio_16k_mono(audio_path)

        vad_time_s = 0.0
        speech_segments: list[SpeechSegment] | None = None
        if use_vad:
            vad_t0 = time.perf_counter()
            get_vad_model()
            self._vad_loaded = True
            speech_segments = extract_speech_segments(
                waveform,
                sample_rate=TARGET_SAMPLE_RATE,
                threshold=self.settings.vad_threshold,
                min_speech_duration_ms=self.settings.vad_min_speech_duration_ms,
                min_silence_duration_ms=self.settings.vad_min_silence_duration_ms,
                speech_pad_ms=self.settings.vad_speech_pad_ms,
            )
            vad_time_s = time.perf_counter() - vad_t0

        asr = self._get_or_create_asr(backend)
        asr_result = asr.transcribe(waveform, segments=speech_segments, language=language)
        return asr_result, audio_duration_s, vad_time_s

    @staticmethod
    def _build_telemetry(
        *,
        audio_duration_s: float,
        vad_time_s: float,
        asr_time_s: float,
        extraction_time_s: float,
        total_time_s: float,
    ) -> LatencyTelemetry:
        rtf = (vad_time_s + asr_time_s) / audio_duration_s if audio_duration_s > 0 else 0.0
        return LatencyTelemetry(
            audio_duration_s=round(audio_duration_s, 4),
            vad_time_s=round(vad_time_s, 4),
            asr_time_s=round(asr_time_s, 4),
            extraction_time_s=round(extraction_time_s, 4),
            total_time_s=round(total_time_s, 4),
            rtf=round(rtf, 4),
        )

    def transcribe_file(
        self,
        audio_path: str | Path,
        *,
        backend: str | None = None,
        use_vad: bool = True,
        language: str | None = None,
    ) -> TranscribeResponse:
        """Run audio normalization, optional Silero VAD, and ASR on an audio file."""
        selected_backend = (backend or self.settings.asr_backend).strip().lower()
        t0 = time.perf_counter()

        with self._lock:
            asr_result, duration_s, vad_time_s = self._run_asr_stage(
                audio_path,
                backend=selected_backend,
                use_vad=use_vad,
                language=language,
            )
            if not self.settings.keep_models_loaded:
                self.unload_asr_models()

        total_time_s = time.perf_counter() - t0
        return TranscribeResponse(
            transcript=asr_result.text,
            segments=asr_result.segments,
            telemetry=self._build_telemetry(
                audio_duration_s=duration_s,
                vad_time_s=vad_time_s,
                asr_time_s=asr_result.asr_time_s,
                extraction_time_s=0.0,
                total_time_s=total_time_s,
            ),
            backend=asr_result.backend,
            vad_enabled=use_vad,
        )

    def analyze_file(
        self,
        audio_path: str | Path,
        *,
        backend: str | None = None,
        use_vad: bool = True,
        language: str | None = None,
    ) -> AnalyzeResponse:
        """Run full 4-stage audio-to-JSON pipeline with memory-safe stage handoff."""
        selected_backend = (backend or self.settings.asr_backend).strip().lower()
        t0 = time.perf_counter()

        with self._lock:
            asr_result, duration_s, vad_time_s = self._run_asr_stage(
                audio_path,
                backend=selected_backend,
                use_vad=use_vad,
                language=language,
            )

            # Unload ASR explicitly before loading LLM on constrained local GPUs/RAM.
            if not self.settings.keep_models_loaded:
                self.unload_asr_models()

            extractor = self._get_or_create_extractor()
            extraction = extractor.extract(asr_result.text, constrained=True)

            if not self.settings.keep_models_loaded:
                self.unload_extractor()

        total_time_s = time.perf_counter() - t0
        return AnalyzeResponse(
            transcript=asr_result.text,
            segments=asr_result.segments,
            insights=extraction.insights,
            telemetry=self._build_telemetry(
                audio_duration_s=duration_s,
                vad_time_s=vad_time_s,
                asr_time_s=asr_result.asr_time_s,
                extraction_time_s=extraction.extraction_time_s,
                total_time_s=total_time_s,
            ),
            backend=asr_result.backend,
            vad_enabled=use_vad,
        )
