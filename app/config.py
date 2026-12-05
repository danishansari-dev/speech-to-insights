"""Runtime configuration and hardware-aware defaults for Speech-to-Insights."""

from __future__ import annotations

import os
from dataclasses import dataclass, field


def _parse_bool_env(name: str) -> bool | None:
    """Parse an optional boolean environment variable safely."""
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return None
    normalized = raw.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"Invalid boolean value for {name}: {raw!r}")


def resolve_device(requested: str = "auto") -> str:
    """Resolve 'auto' into 'cuda' or 'cpu' without crashing if torch is absent."""
    req = requested.strip().lower()
    if req in {"cuda", "cpu"}:
        return req
    if req != "auto":
        raise ValueError(f"Unsupported DEVICE value: {requested!r}. Use 'auto', 'cuda', or 'cpu'.")
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def detect_low_memory_environment(device: str) -> bool:
    """Detect whether the host has constrained RAM/VRAM requiring sequential unloading.

    Why: A 4 GB GPU + ~8 GB RAM laptop cannot hold both Whisper and Qwen2.5-1.5B
    loaded simultaneously, whereas a 16 GB T4 cloud instance can keep both resident.
    """
    if device == "cuda":
        try:
            import torch

            if torch.cuda.is_available():
                vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
                if vram_gb < 8.0:
                    return True
        except Exception:
            return True

    try:
        import psutil

        ram_gb = psutil.virtual_memory().total / (1024**3)
        if ram_gb < 12.0:
            return True
    except ImportError:
        pass

    return False


@dataclass(frozen=True)
class Settings:
    """Centralized configuration loaded from environment variables.

    Attributes:
        device: Resolved compute device ('cuda' or 'cpu').
        keep_models_loaded: Keep ASR and LLM resident across stages when True;
            explicitly unload ASR before loading LLM when False.
        asr_backend: Default ASR backend ('faster_whisper' or 'pytorch').
        faster_whisper_model: Model size or repo ID for faster-whisper.
        pytorch_whisper_model: Hugging Face model ID for PyTorch Whisper baseline.
        asr_compute_type: CTranslate2 compute type ('auto', 'int8', 'int8_float16', 'float16').
        vad_threshold: Silero VAD speech probability threshold.
        vad_min_speech_duration_ms: Minimum speech chunk length in milliseconds.
        vad_min_silence_duration_ms: Minimum silence gap to split speech chunks.
        vad_speech_pad_ms: Padding around detected speech boundaries in milliseconds.
        extractor_model: Hugging Face model ID for structured insights extraction.
        extractor_quantization: Quantization mode ('auto', '4bit', or 'none').
        extractor_max_tokens_per_chunk: Token budget per map chunk for long transcripts.
        extractor_chunk_overlap_tokens: Token overlap between consecutive map chunks.
        max_upload_mb: Maximum accepted audio upload size in megabytes.
        allowed_extensions: Supported audio file extensions.
    """

    device: str = "cpu"
    keep_models_loaded: bool = False
    asr_backend: str = "faster_whisper"
    faster_whisper_model: str = "small"
    pytorch_whisper_model: str = "openai/whisper-small"
    asr_compute_type: str = "auto"
    vad_threshold: float = 0.5
    vad_min_speech_duration_ms: int = 250
    vad_min_silence_duration_ms: int = 500
    vad_speech_pad_ms: int = 200
    extractor_model: str = "Qwen/Qwen2.5-1.5B-Instruct"
    extractor_quantization: str = "auto"
    extractor_max_tokens_per_chunk: int = 3000
    extractor_chunk_overlap_tokens: int = 250
    max_upload_mb: int = 100
    allowed_extensions: frozenset[str] = field(
        default_factory=lambda: frozenset({".wav", ".mp3", ".m4a", ".flac"})
    )

    @classmethod
    def from_env(cls) -> Settings:
        """Build a Settings instance from environment variables with safe hardware defaults."""
        device = resolve_device(os.getenv("DEVICE", "auto"))
        keep_env = _parse_bool_env("KEEP_MODELS_LOADED")
        keep_models_loaded = (
            keep_env if keep_env is not None else not detect_low_memory_environment(device)
        )

        return cls(
            device=device,
            keep_models_loaded=keep_models_loaded,
            asr_backend=os.getenv("ASR_BACKEND", "faster_whisper"),
            faster_whisper_model=os.getenv("FASTER_WHISPER_MODEL", "small"),
            pytorch_whisper_model=os.getenv("PYTORCH_WHISPER_MODEL", "openai/whisper-small"),
            asr_compute_type=os.getenv("ASR_COMPUTE_TYPE", "auto"),
            vad_threshold=float(os.getenv("VAD_THRESHOLD", "0.5")),
            vad_min_speech_duration_ms=int(os.getenv("VAD_MIN_SPEECH_DURATION_MS", "250")),
            vad_min_silence_duration_ms=int(os.getenv("VAD_MIN_SILENCE_DURATION_MS", "500")),
            vad_speech_pad_ms=int(os.getenv("VAD_SPEECH_PAD_MS", "200")),
            extractor_model=os.getenv("EXTRACTOR_MODEL", "Qwen/Qwen2.5-1.5B-Instruct"),
            extractor_quantization=os.getenv("EXTRACTOR_QUANTIZATION", "auto").strip().lower(),
            extractor_max_tokens_per_chunk=int(
                os.getenv("EXTRACTOR_MAX_TOKENS_PER_CHUNK", "3000")
            ),
            extractor_chunk_overlap_tokens=int(
                os.getenv("EXTRACTOR_CHUNK_OVERLAP_TOKENS", "250")
            ),
            max_upload_mb=int(os.getenv("MAX_UPLOAD_MB", "100")),
        )
