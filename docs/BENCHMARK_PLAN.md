# ML Evaluation & Benchmarking Plan

This document defines the exact experiments, datasets, and metrics used to validate `speech-to-insights`. Every number placed on the `README.md` and resume **must** come directly from running these scripts.

---

## 1. Benchmark A: ASR Accuracy, Speed & VAD Ablation (`benchmarks/eval_asr.py`)

### 1.1 Datasets
1. **Clean Speech Baseline:** `openslr/librispeech_asr` (`test.clean`, first 50 utterances) — tests pure phonetic transcription accuracy.
2. **Real Meeting Audio:** `edinburghcstr/ami` (`ihm` or `sdm` test split, 20–30 clips) — tests noisy, conversational speech with pauses and filler words.

### 1.2 Configurations to Compare (2x2 Matrix)
| Run ID | Backend | Precision | Silero VAD | Purpose |
| :---: | :--- | :--- | :---: | :--- |
| **B1** | PyTorch `openai/whisper-small` | FP32 (CPU) / FP16 (GPU) | Off | Raw PyTorch baseline |
| **B2** | PyTorch `openai/whisper-small` | FP32 (CPU) / FP16 (GPU) | **On** | Isolates Silero VAD speedup + hallucination drop |
| **O1** | `faster-whisper` (`small`) | **INT8** | Off | Isolates CTranslate2 INT8 quantization impact |
| **O2** | `faster-whisper` (`small`) | **INT8** | **On** | Full production configuration |

### 1.3 Metrics Recorded
- **Word Error Rate (WER %):** Computed via `jiwer.wer(reference, hypothesis)` after Whisper text normalization (lowercasing, removing punctuation/fillers).
- **Character Error Rate (CER %):** Computed via `jiwer.cer(...)`.
- **Real-Time Factor (RTF):**
  $$\text{RTF} = \frac{\text{VAD Time} + \text{ASR Inference Time}}{\text{Audio Duration (s)}}$$
  *(Lower is faster; `RTF < 1.0` means faster than real time.)*
- **p95 Latency (s):** 95th-percentile per-clip latency.
- **Peak Memory (MB):** Measured via `tracemalloc` / `psutil` (CPU RSS) and `torch.cuda.max_memory_allocated()` (GPU VRAM).

### 1.4 Output Artifact
`benchmarks/results/asr_benchmark.json` and a formatted Markdown table printed to stdout for direct inclusion in `README.md`.

---

## 2. Benchmark B: Structured Extraction Reliability & Quality (`benchmarks/eval_extraction.py`)

### 2.1 Dataset
- **Summarization Quality:** 50 samples from `knkarthick/dialogsum` (or `huuuyeah/meetingbank` test split) comparing `executive_summary` against reference summaries.
- **Action-Item & Decision Extraction:** A curated `benchmarks/data/meeting_eval_set.jsonl` (30–50 transcripts with human-verified `decisions[]` and `action_items[]`).

### 2.2 Configurations to Compare
1. **Unconstrained Prompting:** Standard `transformers` chat generation asking for JSON without grammar constraints.
2. **Schema-Constrained Decoding (Production):** `outlines` / Pydantic-enforced JSON generation with `Qwen/Qwen2.5-1.5B-Instruct`.

### 2.3 Metrics Recorded
- **JSON Schema Validity Rate (%):** Percentage of outputs that pass `MeetingInsights.model_validate_json(...)` on the first try.
- **ROUGE-1 / ROUGE-L:** Computed via `rouge-score` on `executive_summary` vs. reference summary.
- **Action-Item Extraction F1:** Token-level or semantic-similarity matching (cosine similarity ≥ 0.75 using `all-MiniLM-L6-v2`) between predicted and ground-truth `action_items`.
- **Extraction Latency (s/transcript):** Mean and p95 inference time.

### 2.4 Output Artifact
`benchmarks/results/extraction_benchmark.json` + Markdown summary table.

---

## 3. Reproducibility Rules
- Pin random seeds (`torch.manual_seed(42)`).
- Log hardware specs (`CPU model`, `RAM`, `GPU model`, `CUDA version`, `torch`, `faster-whisper`, `ctranslate2` versions) inside every benchmark JSON file.
- Never cherry-pick clips: evaluate sequentially on the fixed slice (`[:50]`) of each dataset.
