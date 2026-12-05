# Architecture & Technical Design: Speech-to-Insights Pipeline

## 1. High-Level Data Flow

```text
┌──────────────────────┐
│   Client / UI / CLI  │
│ (.wav/.mp3/.m4a/.flac)│
└──────────┬───────────┘
           │ HTTP POST /v1/analyze (multipart/form-data)
           ▼
┌──────────────────────────────────────────────────────────┐
│                  FastAPI Service (app/main.py)           │
│  • File validation (type, size <= 100 MB)                │
│  • Temp file lifecycle + async worker execution          │
└──────────┬───────────────────────────────────────────────┘
           │
           ▼
┌──────────────────────────────────────────────────────────┐
│        Stage 1: Audio Preprocessing (app/audio.py)       │
│  • Decode via ffmpeg / torchaudio                        │
│  • Downmix to mono, resample to 16,000 Hz float32 PCM    │
└──────────┬───────────────────────────────────────────────┘
           │
           ▼
┌──────────────────────────────────────────────────────────┐
│        Stage 2: Voice Activity Detection (app/vad.py)    │
│  • PyTorch Silero VAD (snakers4/silero-vad)              │
│  • Merge short speech segments (min_silence_ms=500)      │
│  • Output: List[SpeechSegment(start_s, end_s, tensor)]   │
└──────────┬───────────────────────────────────────────────┘
           │
           ▼
┌──────────────────────────────────────────────────────────┐
│        Stage 3: Dual-Backend ASR (app/asr.py)            │
│  • Backend A (Baseline): Hugging Face PyTorch Whisper    │
│  • Backend B (Optimized): faster-whisper (CTranslate2)   │
│  • Output: Transcript + timestamped segments + ASR stats │
└──────────┬───────────────────────────────────────────────┘
           │
           ▼
┌──────────────────────────────────────────────────────────┐
│   Stage 4: Structured Insights Extractor (app/extractor.py)│
│  • Model: Qwen2.5-1.5B-Instruct (or 3B) via Hugging Face │
│  • Constrained JSON generation (Outlines / Pydantic)     │
│  • Chunked map-reduce for long transcripts (>4k tokens)  │
└──────────┬───────────────────────────────────────────────┘
           │
           ▼
┌──────────────────────────────────────────────────────────┐
│      Validated JSON Response (app/schemas.py)            │
│  • MeetingInsights + LatencyTelemetry + ModelMetadata    │
└──────────────────────────────────────────────────────────┘
```

---

## 2. Core Modules & Design Decisions

### 2.1 Audio Preprocessing (`app/audio.py`)
- **Why:** Whisper and Silero VAD both require **16 kHz mono float32** audio. Normalizing upfront prevents subtle resampling bugs and ensures fair benchmarking between backends.
- **Implementation:** Use `torchaudio` / `ffmpeg-python` to decode arbitrary formats into a normalized 1D `torch.Tensor` and return `duration_seconds` for Real-Time Factor (RTF) calculation.

### 2.2 Voice Activity Detection (`app/vad.py`)
- **Model:** `silero-vad` (PyTorch JIT/ONNX, ~2 MB, runs on CPU in milliseconds).
- **Why:** Raw Whisper hallucinates repetitive text ("Thank you for watching...") on long silences or background noise. Stripping non-speech segments before ASR reduces both **hallucinations** and **inference time**.
- **Configurable Parameters:** `threshold=0.5`, `min_speech_duration_ms=250`, `min_silence_duration_ms=500`, `speech_pad_ms=200`.

### 2.3 Dual-Backend ASR (`app/asr.py`)
- **Unified Interface (`BaseASR`):** Both backends implement `transcribe(audio_path_or_tensor, segments) -> ASRResult`.
  - **`PyTorchWhisperASR`:** Uses `transformers.AutoModelForSpeechSeq2Seq` + `AutoProcessor` (`openai/whisper-small` in FP32 on CPU / FP16 on GPU). Serves as the accuracy/latency baseline.
  - **`FasterWhisperASR`:** Uses `faster_whisper.WhisperModel` (`small`, `compute_type="int8"` on CPU or `"float16"`/`"int8_float16"` on GPU). Serves as the optimized production backend.
- **Why Both?** Having both behind one interface makes `benchmarks/eval_asr.py` completely fair and reproducible.

### 2.4 Structured Insights Extractor (`app/extractor.py`)
- **Model:** `Qwen/Qwen2.5-1.5B-Instruct` (fits easily in 4–6 GB VRAM or CPU with 4-bit quantization; optionally `Qwen2.5-3B-Instruct` on T4 GPU).
- **Constrained Decoding:** Use `outlines` (`outlines.generate.json(model, MeetingInsights)`) or `transformers` + strict Pydantic retry fallback so the model **cannot** emit malformed JSON.
- **Long-Transcript Handling:** If transcript length exceeds `3,000` tokens, split into overlapping chunks, extract partial insights per chunk, and merge/deduplicate `action_items` and `decisions` in a final reduce pass.

---

## 3. Data Schemas (`app/schemas.py`)

```python
from enum import Enum
from pydantic import BaseModel, Field

class SentimentLabel(str, Enum):
    POSITIVE = "positive"
    NEUTRAL = "neutral"
    NEGATIVE = "negative"
    MIXED = "mixed"

class PriorityLevel(str, Enum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"

class ActionItem(BaseModel):
    task: str = Field(..., description="Concrete next step or deliverable")
    owner: str = Field(default="Unassigned", description="Person or role responsible")
    priority: PriorityLevel = PriorityLevel.MEDIUM
    deadline: str | None = Field(default=None, description="Mentioned due date or timeframe")

class MeetingInsights(BaseModel):
    executive_summary: str = Field(..., description="2-4 sentence summary of the audio")
    key_topics: list[str] = Field(..., min_length=1, max_length=8)
    decisions: list[str] = Field(default_factory=list)
    action_items: list[ActionItem] = Field(default_factory=list)
    sentiment: SentimentLabel = SentimentLabel.NEUTRAL

class LatencyTelemetry(BaseModel):
    audio_duration_s: float
    vad_time_s: float
    asr_time_s: float
    extraction_time_s: float
    total_time_s: float
    rtf: float  # (vad_time_s + asr_time_s) / audio_duration_s

class AnalyzeResponse(BaseModel):
    transcript: str
    insights: MeetingInsights
    telemetry: LatencyTelemetry
    backend: str
    vad_enabled: bool
```

---

## 4. API Contract (`app/main.py`)

| Endpoint | Method | Request | Response |
| :--- | :---: | :--- | :--- |
| `/health` | `GET` | — | `{"status": "ok", "device": "cuda\|cpu", "models_loaded": [...]}` |
| `/v1/transcribe` | `POST` | `file`, `backend` (`faster_whisper` \| `pytorch`), `use_vad` (`bool`) | `transcript`, `segments[]`, `telemetry` |
| `/v1/analyze` | `POST` | `file`, `backend`, `use_vad` | `AnalyzeResponse` (transcript + `MeetingInsights` + `LatencyTelemetry`) |

- **Concurrency Note:** Model inference is CPU/GPU-bound; FastAPI routes offload synchronous PyTorch/CTranslate2 calls via `starlette.concurrency.run_in_threadpool` so the event loop stays responsive.

---

## 5. Deployment & Environment Topology

- **Local / Dev:** Python 3.11+, `venv`, `ffmpeg` installed on host.
- **Containerized:** `Dockerfile` based on `python:3.11-slim` with `ffmpeg` and `libsndfile1`, exposing port `8000`.
- **Cloud Demo (Free Tier):** Hugging Face Spaces (Docker SDK, CPU Basic or T4 Small) or Railway for the API + Streamlit UI.
- **CI/CD (`.github/workflows/ci.yml`):** Runs `ruff check` and `pytest tests/` (with mocked model weights so CI finishes in <60s without downloading multi-GB checkpoints).
