# Step-by-Step Implementation Plan

Follow these 6 phases in order. Each phase ends with a concrete verification check before moving on.

---

## Phase 1: Environment & Project Scaffolding (Day 1)
1. **Create Python virtual environment & install core dependencies:**
   - Core: `torch`, `torchaudio`, `transformers`, `faster-whisper`, `silero-vad`, `pydantic>=2.0`, `fastapi`, `uvicorn[standard]`, `python-multipart`
   - Extraction & Eval: `outlines`, `accelerate`, `jiwer`, `rouge-score`, `datasets`, `psutil`
   - Dev/Test: `pytest`, `httpx`, `ruff`
2. **Verify system dependency:** Confirm `ffmpeg -version` works on PATH.
3. **Create package layout:**
   - `app/__init__.py`, `app/schemas.py`, `app/audio.py`, `app/vad.py`, `app/asr.py`, `app/extractor.py`, `app/main.py`
   - `benchmarks/eval_asr.py`, `benchmarks/eval_extraction.py`
   - `tests/test_schemas.py`, `tests/test_audio_vad.py`, `tests/test_api.py`
4. **Verification:** `python -c "import torch, faster_whisper, fastapi, pydantic; print('OK')"` exits 0.

---

## Phase 2: Audio Preprocessing & Silero VAD (Day 2)
1. **Implement `app/audio.py`:**
   - `load_audio_16k_mono(path: str) -> tuple[torch.Tensor, float]` (returns waveform tensor + duration in seconds).
   - Handle `.wav`, `.mp3`, `.m4a`, `.flac` and raise clear `ValueError` on corrupt/empty files.
2. **Implement `app/vad.py`:**
   - Load `silero-vad` once (lazy singleton) and expose `extract_speech_segments(waveform: torch.Tensor, sample_rate: int = 16000) -> list[SpeechSegment]`.
   - Include fallback: if VAD detects 0 speech segments, return empty transcript cleanly instead of crashing.
3. **Write `tests/test_audio_vad.py`:**
   - Test with synthetic sine-wave + silence tensor (`torch.zeros`) to verify silence is stripped and speech timestamps are accurate.
4. **Verification:** `pytest tests/test_audio_vad.py -v` passes.

---

## Phase 3: Dual-Backend ASR & Benchmark A (Day 3)
1. **Implement `app/asr.py`:**
   - Define `BaseASR` protocol/ABC and `ASRResult` dataclass (`text`, `segments`, `asr_time_s`).
   - Implement `PyTorchWhisperASR` (`openai/whisper-small` via `transformers`).
   - Implement `FasterWhisperASR` (`small`, `int8` on CPU / `float16` on CUDA).
2. **Implement `benchmarks/eval_asr.py`:**
   - Download `openslr/librispeech_asr` (`test.clean`, 50 clips) or `edinburghcstr/ami` (30 clips).
   - Run the 2x2 matrix (`B1`, `B2`, `O1`, `O2`) from `docs/BENCHMARK_PLAN.md`.
   - Save `benchmarks/results/asr_benchmark.json` and print the Markdown table.
3. **Verification:** Run `python benchmarks/eval_asr.py --limit 10` locally to confirm pipeline works, then run `--limit 50` on Colab T4/CPU for final numbers.

---

## Phase 4: Schema-Constrained Extractor & Benchmark B (Day 4–5)
1. **Implement `app/schemas.py`:**
   - Define `ActionItem`, `MeetingInsights`, `LatencyTelemetry`, and `AnalyzeResponse`.
2. **Implement `app/extractor.py`:**
   - Load `Qwen/Qwen2.5-1.5B-Instruct` (or configurable via env var `EXTRACTOR_MODEL`).
   - Implement constrained JSON generation with `outlines` (plus a Pydantic validation/retry guard).
   - Implement token-aware chunking + merge pass for transcripts > 3,000 tokens.
3. **Implement `benchmarks/eval_extraction.py`:**
   - Run unconstrained vs. constrained decoding on 50 `dialogsum` samples + `meeting_eval_set.jsonl`.
   - Log JSON schema validity %, ROUGE-L, and latency.
4. **Write `tests/test_schemas.py`:**
   - Validate edge cases (empty `decisions`, missing `deadline`, invalid enum rejection).
5. **Verification:** `pytest tests/test_schemas.py -v` passes; `eval_extraction.py` outputs `extraction_benchmark.json`.

---

## Phase 5: FastAPI Service, Integration Tests & Streamlit UI (Day 6)
1. **Implement `app/main.py`:**
   - `GET /health`
   - `POST /v1/transcribe`
   - `POST /v1/analyze`
   - Use `run_in_threadpool` for inference and `try/finally` cleanup for uploaded temp files.
2. **Write `tests/test_api.py`:**
   - Use FastAPI `TestClient` with mocked ASR/Extractor dependencies so API tests run in <2 seconds in CI.
3. **Build `ui/streamlit_app.py` (Optional P1):**
   - Upload audio → select backend (`faster_whisper` vs. `pytorch`) + VAD toggle → render transcript, action-item table, and latency breakdown.
4. **Verification:** `pytest tests/ -v` passes 100%.

---

## Phase 6: Docker, CI/CD & Portfolio Polish (Day 7)
1. **Create `Dockerfile` & `.dockerignore`:**
   - Multi-stage or slim Python 3.11 image with `ffmpeg` installed; verify `docker build -t speech-to-insights .` succeeds.
2. **Create `.github/workflows/ci.yml`:**
   - Run `ruff check .` and `pytest tests/` on every push/PR.
3. **Update `README.md`:**
   - Add real benchmark tables from `asr_benchmark.json` and `extraction_benchmark.json`, architecture diagram, API `curl` examples, and setup instructions.
4. **Final Verification:** Fresh clone/venv test + `ruff check .` + `pytest` all green.
