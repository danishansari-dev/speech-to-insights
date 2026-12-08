# Speech-to-Insights: Multimodal Audio-to-JSON ML Pipeline

[![CI](https://github.com/danishansari-dev/speech-to-insights/actions/workflows/ci.yml/badge.svg)](https://github.com/danishansari-dev/speech-to-insights/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)
![Docker](https://img.shields.io/badge/docker-ready-2496ED.svg)

A local-first, benchmarked AI/ML pipeline that transforms raw audio (meetings, interviews, voice memos) into **validated structured JSON insights** (`executive_summary`, `key_topics`, `decisions`, `action_items`, `sentiment`).

Unlike typical Whisper + API wrappers, this project pairs **PyTorch Silero VAD**, **CTranslate2 INT8 quantization (`faster-whisper`)**, and **schema-constrained open-weights LLM extraction (`Qwen2.5-1.5B-Instruct` + `Outlines` + Pydantic)**—complete with reproducible **WER, Real-Time Factor (RTF), ROUGE-L, Action-Item F1, and JSON schema validity benchmarks**.

---

## Architecture

```text
Audio (.wav/.mp3/.m4a/.flac)
  ├──► [1] Audio Normalization (app/audio.py)        — 16 kHz mono float32 PCM via ffmpeg
  ├──► [2] Silero VAD (app/vad.py)                   — strips silence & prevents hallucinations
  ├──► [3] Dual-Backend ASR (app/asr.py)             — PyTorch Whisper vs. faster-whisper (INT8)
  │        └─ Local mode (KEEP_MODELS_LOADED=false): unloads ASR + clears CUDA cache before LLM
  └──► [4] Schema-Constrained Extractor (app/extractor.py)
           └─ Qwen2.5-1.5B-Instruct + Outlines + Pydantic (with >3k-token chunked map-reduce)
```

---

## Hardware Modes (Local Low-VRAM vs. Cloud GPU)

| Mode | Target Hardware | `DEVICE` | `KEEP_MODELS_LOADED` | `EXTRACTOR_QUANTIZATION` | Behavior |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Local PC** *(auto-detected)* | 4 GB VRAM (e.g., GTX 1650) / 8 GB RAM | `auto` (`cuda`) | `false` | `4bit` | `faster-whisper` (`small`, `int8`/`int8_float16`) unloads (`del` + `gc.collect()` + `torch.cuda.empty_cache()`) before loading 4-bit NF4 `Qwen2.5-1.5B-Instruct`. |
| **Cloud GPU** | Lightning AI / Kaggle / Colab T4 (16 GB VRAM) | `cuda` | `true` | `none` | Keeps ASR and FP16 `Qwen2.5-1.5B-Instruct` resident in VRAM across requests. |

See [`.env.example`](.env.example) for all tunable environment variables.

---

## Project Documentation

- [Product Requirements Document (PRD)](docs/PRD.md)
- [Architecture & Technical Design](docs/ARCHITECTURE.md)
- [ML Evaluation & Benchmarking Plan](docs/BENCHMARK_PLAN.md)
- [Step-by-Step Implementation Plan](docs/IMPLEMENTATION_PLAN.md)

---

## Benchmarks

### 1. Cloud GPU Benchmarks (Google Colab Tesla T4, 15,360 MiB VRAM)
*Measured on Google Colab (`Python 3.13.16`, `CUDA 13.0` + `nvidia-cublas-cu12`, `DEVICE=cuda`, `KEEP_MODELS_LOADED=true`). Reproduce via [`benchmarks/run_benchmarks.ipynb`](benchmarks/run_benchmarks.ipynb).*

#### ASR Benchmark — LibriSpeech `test.clean` (50 clips)
| Configuration | Backend | Precision | Silero VAD | WER (%) | CER (%) | RTF | p95 Latency (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline (`B1`) | PyTorch `whisper-small` | FP16 | Off | 4.08 | 1.74 | 0.087 | 1.100 |
| Baseline + VAD (`B2`) | PyTorch `whisper-small` | FP16 | On | 4.08 | 1.72 | 0.105 | 1.369 |
| Quantized (`O1`) | `faster-whisper` | INT8 | Off | 4.73 | 1.94 | **0.042** | **0.469** |
| Production (`O2`) | `faster-whisper` | INT8 | On | **4.19** | **1.66** | 0.071 | 1.045 |

#### ASR Benchmark — AMI Meeting Corpus `ihm` (30 clips)
| Configuration | Backend | Precision | Silero VAD | WER (%) | CER (%) | RTF | p95 Latency (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline (`B1`) | PyTorch `whisper-small` | FP16 | Off | 400.80 | 349.36 | 0.460 | 2.192 |
| Baseline + VAD (`B2`) | PyTorch `whisper-small` | FP16 | On | 344.00 | 285.56 | 0.376 | 0.684 |
| Quantized (`O1`) | `faster-whisper` | INT8 | Off | 32.80 | 26.87 | **0.143** | **0.309** |
| Production (`O2`) | `faster-whisper` | INT8 | On | **30.40** | **24.13** | 0.173 | 0.661 |

#### Structured Extraction Benchmark (`Qwen2.5-1.5B-Instruct`, FP16 on Tesla T4)
| Mode | Dataset | First-Try JSON Validity (%) | ROUGE-1 | ROUGE-L | Action-Item F1 | Mean Latency (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Unconstrained Prompting | `meeting_eval` (30) | 13.3% | 0.378 | 0.265 | 0.319 | 8.69 |
| Schema-Constrained (`Outlines` + Pydantic) | `meeting_eval` (30) | **100.0%** | 0.350 | 0.249 | 0.224 | **6.21** |
| Unconstrained Prompting | `dialogsum` (50) | 0.0% | 0.222 | 0.169 | N/A | 7.78 |
| Schema-Constrained (`Outlines` + Pydantic) | `dialogsum` (50) | **100.0%** | 0.186 | 0.156 | N/A | **5.29** |

### 2. Local Verification Smoke Benchmarks (`--limit 5`, GTX 1650 4 GB VRAM / 7.68 GB RAM)
Measured directly on Windows 10 (`Python 3.11.9`, `torch 2.14.1+cu126`, `faster-whisper 1.2.1`, `outlines 1.3.3`, `bitsandbytes 0.50.2`):

#### ASR 5-Clip Smoke Test (`openslr/librispeech_asr` `test.clean`, 57.14s total audio)
| Run ID | Backend | Precision | Silero VAD | WER (%) | CER (%) | RTF | Peak VRAM (MB) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `B1` | `pytorch` | FP32* | Off | 1.27 | 1.02 | 1.455 | 1555.6 |
| `B2` | `pytorch` | FP32* | On | 1.27 | 1.02 | 1.451 | 1555.6 |
| `O1` | `faster_whisper` | INT8 | Off | 0.64 | 0.34 | 0.410 | 8.8** |
| `O2` | `faster_whisper` | INT8 | On | 0.64 | 0.34 | 1.477 | 8.8** |

*\*GTX 16xx (TU117) automatically uses FP32 for PyTorch Whisper to prevent FP16 attention overflow.*  
*\*\*`torch.cuda.max_memory_allocated()` tracks PyTorch allocations; CTranslate2 manages its own CUDA workspace.*

#### Structured Extraction 5-Sample Smoke Test (`benchmarks/data/meeting_eval_set.jsonl`, 4-bit NF4)
| Mode | First-Try JSON Validity (%) | ROUGE-1 | ROUGE-L | Action-Item F1 (Token) | Mean Latency (s) | Peak VRAM (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Unconstrained Prompting | 0.0% | 0.387 | 0.281 | 0.100 | 47.20 | 1236.3 |
| Schema-Constrained (`Outlines` + Pydantic) | **100.0%** | 0.357 | 0.250 | 0.100 | **35.72** | 1236.3 |

---

## Quickstart

### 1. Install with `uv` (Recommended, Python 3.11.9)
Requires [`ffmpeg`](https://ffmpeg.org/) installed on `PATH`.

```bash
# Install runtime, evaluation, UI, and dev extras (routes Windows torch/torchaudio to CUDA 12.6)
uv sync --all-extras

# Or using standard pip / virtualenv (Colab / Linux / Docker)
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Run the FastAPI Service & Streamlit UI

```bash
# Start REST API on port 8000
uv run uvicorn app.main:app --reload --port 8000

# Optional interactive UI (in a second terminal)
uv run streamlit run ui/streamlit_app.py
```

Example `curl` requests:

```bash
curl http://localhost:8000/health

curl -X POST http://localhost:8000/v1/analyze \
  -F "file=@meeting.wav" \
  -F "backend=faster_whisper" \
  -F "use_vad=true"
```

### 3. Run Linting & Fast Mocked CI Tests

```bash
uv run ruff check app benchmarks tests ui
uv run pytest --cov=app --cov-report=term-missing -v
```

### 4. Run Local Smoke Benchmarks (`--limit 5`)

```bash
uv run python -m benchmarks.eval_asr --dataset librispeech --limit 5 --output benchmarks/results/asr_smoke.json
uv run python -m benchmarks.eval_extraction --dataset meeting_eval --limit 5 --quantization 4bit --no-embedder --output benchmarks/results/extraction_smoke.json
```

### 5. Docker Deployment

```bash
docker build -t speech-to-insights .
docker run -p 8000:8000 speech-to-insights
```
