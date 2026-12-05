# Product Requirements Document (PRD): Speech-to-Insights Pipeline

**Project Name:** `speech-to-insights`  
**Author:** Mohammad Danish Ansari  
**Target Release:** v1.0 (MVP + Benchmark Suite)  
**Status:** Planning / Ready for Implementation  

---

## 1. Executive Summary & Problem Statement

Teams, developers, and researchers generate hours of unstructured audio (meetings, interviews, lectures, voice memos), yet extracting actionable, structured knowledge—such as **action items, key decisions, topic tags, and sentiment**—remains slow and error-prone.

Existing open-source tools typically fall into one of two traps:
1. **Pure API wrappers** that send raw audio to cloud APIs without Voice Activity Detection (VAD), quantization, or cost/latency control.
2. **Unbenchmarked demos** that claim "AI summarization" without measuring Word Error Rate (WER), Real-Time Factor (RTF), or JSON schema compliance.

**`speech-to-insights`** solves this by delivering a **local-first, benchmarked, production-grade multimodal ML pipeline** that converts raw audio into validated JSON insights, backed by automated evaluation scripts and a FastAPI + Docker service.

---

## 2. Goals & Non-Goals

### 2.1 Primary Goals
- **Accurate & Fast Speech-to-Text:** Combine PyTorch **Silero VAD** with **`faster-whisper` (CTranslate2 INT8/FP16)** and compare it directly against a **PyTorch `openai/whisper` baseline**.
- **Strict Structured Extraction:** Use a local open-weights LLM (`Qwen2.5-1.5B-Instruct` or `3B-Instruct`) with schema-constrained decoding (`outlines` / Pydantic validation) to guarantee **100% valid JSON** output.
- **Reproducible ML Benchmarks:** Ship automated evaluation scripts (`eval_asr.py`, `eval_extraction.py`) using public datasets (AMI Meeting Corpus, LibriSpeech, DialogSum) to prove WER, RTF, memory usage, and extraction quality.
- **Production Readiness:** Expose an async **FastAPI** service, **Docker** containerization, `pytest` unit/integration tests, and GitHub Actions CI.

### 2.2 Non-Goals (Out of Scope for v1.0)
- Real-time WebRTC live call bot / browser extension audio capture (v1.0 focuses on uploaded audio files `.wav`, `.mp3`, `.m4a`, `.flac`).
- Multi-tenant SaaS authentication, billing, or user management.
- Full speaker diarization (`pyannote-audio`) in v1.0—kept as a v1.1 optional extension to avoid heavy Hugging Face gated-token friction during initial setup.

---

## 3. Target Users & Use Cases

1. **AI/ML Hiring Managers & Technical Reviewers (Portfolio Audience):** Looking for verifiable PyTorch, Hugging Face, quantization, and evaluation rigor rather than a thin API wrapper.
2. **Developers & Engineering Teams:** Wanting a self-hosted, privacy-preserving API to convert recorded standups or technical syncs into structured JSON action items.
3. **Researchers / Students:** Wanting a reproducible baseline comparing PyTorch Whisper vs. CTranslate2 INT8 + Silero VAD.

---

## 4. Functional Requirements

| ID | Requirement | Priority | Acceptance Criteria |
| :--- | :--- | :---: | :--- |
| **FR-1** | **Audio Ingestion & Normalization** | P0 | Accept `.wav`, `.mp3`, `.m4a`, `.flac` up to 100 MB; resample to 16 kHz mono PCM via `ffmpeg`/`torchaudio`. |
| **FR-2** | **Voice Activity Detection (VAD)** | P0 | Run PyTorch **Silero VAD** to strip silence/non-speech and output speech timestamps before ASR. |
| **FR-3** | **Dual-Backend ASR Engine** | P0 | Support both `pytorch` (`transformers` / `openai-whisper`) and `faster_whisper` (`CTranslate2` INT8/FP16) behind a unified interface. |
| **FR-4** | **Structured Insights Extraction** | P0 | Extract `executive_summary`, `key_topics[]`, `decisions[]`, `action_items[]` (task, owner, priority, deadline), and `sentiment` into a strict Pydantic schema. |
| **FR-5** | **REST API (`FastAPI`)** | P0 | Provide `GET /health`, `POST /v1/transcribe`, and `POST /v1/analyze` returning transcript, segments, structured JSON, and latency telemetry. |
| **FR-6** | **Automated Benchmark Suite** | P0 | CLI scripts computing WER (`jiwer`), RTF, peak memory, JSON schema validity rate, and ROUGE-L / F1 on public datasets. |
| **FR-7** | **Lightweight Demo UI** | P1 | Minimal Streamlit UI to upload audio, toggle VAD/backend, view transcript + structured JSON insights, and inspect latency breakdown. |

---

## 5. Non-Functional Requirements

- **Performance:** `faster-whisper` (INT8) + Silero VAD must achieve **RTF < 0.35** on CPU (or **< 0.10** on T4 GPU) for `whisper-small`, with **< 1.5% absolute WER degradation** vs. PyTorch FP32/FP16 baseline.
- **Reliability:** **100% JSON schema compliance** on `/v1/analyze` responses (enforced via constrained decoding + Pydantic validation).
- **Hardware Accessibility:** Entire pipeline and benchmark suite must run within **16 GB RAM (CPU)** or **15 GB VRAM (free Google Colab / Kaggle T4 GPU)**.
- **Testability:** Minimum **80% unit test coverage** on audio preprocessing, VAD chunking, schema validation, and API routes via `pytest` (mocking heavy model weights in CI).
- **Portability:** Single `Dockerfile` that builds cleanly and runs `uvicorn` on port `8000`.

---

## 6. Success Metrics (KPIs)

| Metric | Target | Measurement Method |
| :--- | :--- | :--- |
| **Word Error Rate (WER)** | Baseline ± ≤1.5% (INT8 vs. FP16) | `eval_asr.py` on 50+ clips from AMI / LibriSpeech `test-clean` |
| **Real-Time Factor (RTF)** | ≥ 2.5x speedup over PyTorch baseline | `processing_seconds / audio_seconds` |
| **JSON Schema Validity** | 100% | `eval_extraction.py` across 50+ meeting transcripts |
| **Action-Item Extraction F1 / ROUGE-L** | ≥ 0.70 ROUGE-L / documented baseline | `eval_extraction.py` on DialogSum / labeled test set |
| **CI Test Pass Rate** | 100% on every push | GitHub Actions (`pytest` + `ruff` lint) |
