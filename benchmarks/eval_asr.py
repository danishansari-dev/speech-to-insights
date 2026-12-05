"""Automated ASR benchmark comparing PyTorch Whisper vs. faster-whisper + Silero VAD.

Implements Benchmark A from docs/BENCHMARK_PLAN.md (2x2 matrix: B1, B2, O1, O2).
"""

from __future__ import annotations

import argparse
import io
import itertools
import json
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jiwer
import numpy as np
import soundfile as sf
import torch
import torchaudio

from app.asr import BaseASR, FasterWhisperASR, PyTorchWhisperASR
from app.audio import TARGET_SAMPLE_RATE, load_audio_16k_mono
from app.config import Settings, resolve_device
from app.memory import (
    get_hardware_metadata,
    get_peak_gpu_memory_mb,
    get_process_rss_mb,
    release_torch_memory,
    reset_peak_gpu_memory,
)
from app.vad import extract_speech_segments


@dataclass(frozen=True)
class BenchmarkClip:
    """Single ground-truth evaluation audio sample."""

    clip_id: str
    waveform: torch.Tensor
    duration_s: float
    reference_text: str


@dataclass(frozen=True)
class MatrixConfig:
    """One cell in the 2x2 ASR benchmark matrix."""

    run_id: str
    backend: str
    use_vad: bool
    compute_type: str | None = None


DEFAULT_MATRIX: dict[str, MatrixConfig] = {
    "B1": MatrixConfig(run_id="B1", backend="pytorch", use_vad=False),
    "B2": MatrixConfig(run_id="B2", backend="pytorch", use_vad=True),
    "O1": MatrixConfig(run_id="O1", backend="faster_whisper", use_vad=False, compute_type="int8"),
    "O2": MatrixConfig(run_id="O2", backend="faster_whisper", use_vad=True, compute_type="int8"),
}


def _normalize_text(text: str, normalizer: Any) -> str:
    """Apply shared Whisper English text normalization before WER/CER scoring."""
    normalized = str(normalizer(text)).strip()
    return " ".join(normalized.split())


def _decode_audio_entry(audio_entry: dict[str, Any]) -> tuple[torch.Tensor, float]:
    """Decode a Hugging Face Audio(decode=False) record into 16 kHz mono tensor."""
    raw_bytes = audio_entry.get("bytes")
    raw_path = audio_entry.get("path")

    if raw_bytes:
        try:
            data, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=True)
            mono = torch.from_numpy(data.mean(axis=1))
            if sr != TARGET_SAMPLE_RATE:
                mono = torchaudio.functional.resample(mono, sr, TARGET_SAMPLE_RATE)
            return mono.contiguous(), float(mono.numel()) / float(TARGET_SAMPLE_RATE)
        except Exception:
            suffix = Path(raw_path).suffix if raw_path else ".wav"
            with tempfile.NamedTemporaryFile(suffix=suffix or ".wav", delete=True) as tmp:
                tmp.write(raw_bytes)
                tmp.flush()
                return load_audio_16k_mono(tmp.name)

    if raw_path:
        return load_audio_16k_mono(raw_path)

    raise ValueError("Dataset audio record contains neither 'bytes' nor 'path'.")


def load_benchmark_clips(dataset_key: str, limit: int) -> list[BenchmarkClip]:
    """Stream the first `limit` clips sequentially without downloading full datasets."""
    import datasets

    specs: dict[str, tuple[str, str, str]] = {
        "librispeech": ("openslr/librispeech_asr", "clean", "test"),
        "ami": ("edinburghcstr/ami", "ihm", "test"),
    }
    if dataset_key not in specs:
        raise ValueError(f"Unsupported dataset {dataset_key!r}. Choose from {list(specs)}.")

    repo_id, config_name, split = specs[dataset_key]
    stream = datasets.load_dataset(repo_id, config_name, split=split, streaming=True)
    stream = stream.cast_column("audio", datasets.Audio(decode=False))

    clips: list[BenchmarkClip] = []
    for idx, row in enumerate(itertools.islice(stream, limit)):
        waveform, duration_s = _decode_audio_entry(row["audio"])
        ref_text = str(row.get("text") or "").strip()
        if not ref_text:
            continue
        clip_id = str(row.get("id") or f"{dataset_key}_{idx:04d}")
        clips.append(
            BenchmarkClip(
                clip_id=clip_id,
                waveform=waveform,
                duration_s=duration_s,
                reference_text=ref_text,
            )
        )
    return clips


def _build_backend(config: MatrixConfig, device: str, settings: Settings) -> BaseASR:
    if config.backend == "pytorch":
        return PyTorchWhisperASR(model_name=settings.pytorch_whisper_model, device=device)
    if config.backend == "faster_whisper":
        return FasterWhisperASR(
            model_size=settings.faster_whisper_model,
            device=device,
            compute_type=config.compute_type or "int8",
        )
    raise ValueError(f"Unknown backend: {config.backend}")


def evaluate_configuration(
    config: MatrixConfig,
    clips: list[BenchmarkClip],
    backend: BaseASR,
    settings: Settings,
    *,
    language: str | None = "en",
) -> dict[str, Any]:
    """Evaluate one 2x2 ASR configuration across the provided clips."""
    from transformers.models.whisper.english_normalizer import BasicTextNormalizer

    normalizer = BasicTextNormalizer()
    reset_peak_gpu_memory()
    peak_ram_mb = get_process_rss_mb()

    references: list[str] = []
    hypotheses: list[str] = []
    clip_latencies: list[float] = []
    total_audio_s = 0.0
    total_vad_s = 0.0
    total_asr_s = 0.0

    for clip in clips:
        vad_time_s = 0.0
        speech_segments = None
        if config.use_vad:
            vad_t0 = time.perf_counter()
            speech_segments = extract_speech_segments(
                clip.waveform,
                sample_rate=TARGET_SAMPLE_RATE,
                threshold=settings.vad_threshold,
                min_speech_duration_ms=settings.vad_min_speech_duration_ms,
                min_silence_duration_ms=settings.vad_min_silence_duration_ms,
                speech_pad_ms=settings.vad_speech_pad_ms,
            )
            vad_time_s = time.perf_counter() - vad_t0

        asr_result = backend.transcribe(
            clip.waveform,
            segments=speech_segments,
            language=language,
        )

        ref_norm = _normalize_text(clip.reference_text, normalizer)
        hyp_norm = _normalize_text(asr_result.text, normalizer)
        if ref_norm:
            references.append(ref_norm)
            hypotheses.append(hyp_norm)

        total_audio_s += clip.duration_s
        total_vad_s += vad_time_s
        total_asr_s += asr_result.asr_time_s
        clip_latencies.append(vad_time_s + asr_result.asr_time_s)
        peak_ram_mb = max(peak_ram_mb, get_process_rss_mb())

    wer_pct = float(jiwer.wer(references, hypotheses) * 100.0) if references else 0.0
    cer_pct = float(jiwer.cer(references, hypotheses) * 100.0) if references else 0.0
    rtf = (total_vad_s + total_asr_s) / total_audio_s if total_audio_s > 0 else 0.0
    p95_latency_s = float(np.percentile(clip_latencies, 95)) if clip_latencies else 0.0
    mean_latency_s = float(np.mean(clip_latencies)) if clip_latencies else 0.0
    peak_vram_mb = get_peak_gpu_memory_mb()

    return {
        "run_id": config.run_id,
        "backend": config.backend,
        "precision": backend.compute_type.upper(),
        "vad_enabled": config.use_vad,
        "num_clips": len(clips),
        "total_audio_s": round(total_audio_s, 3),
        "total_vad_s": round(total_vad_s, 3),
        "total_asr_s": round(total_asr_s, 3),
        "wer_pct": round(wer_pct, 2),
        "cer_pct": round(cer_pct, 2),
        "rtf": round(rtf, 4),
        "mean_latency_s": round(mean_latency_s, 4),
        "p95_latency_s": round(p95_latency_s, 4),
        "peak_ram_mb": round(peak_ram_mb, 1),
        "peak_vram_mb": round(peak_vram_mb, 1),
    }


def format_markdown_table(results: list[dict[str, Any]]) -> str:
    """Render benchmark metrics as a Markdown table for README.md."""
    header = (
        "| Run ID | Backend | Precision | Silero VAD | WER (%) | CER (%) | "
        "RTF | p95 Latency (s) | Peak RAM (MB) | Peak VRAM (MB) |\n"
        "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"
    )
    rows = []
    for r in results:
        vad_str = "On" if r["vad_enabled"] else "Off"
        rows.append(
            f"| `{r['run_id']}` | `{r['backend']}` | {r['precision']} | {vad_str} | "
            f"{r['wer_pct']:.2f} | {r['cer_pct']:.2f} | {r['rtf']:.3f} | "
            f"{r['p95_latency_s']:.3f} | {r['peak_ram_mb']:.1f} | {r['peak_vram_mb']:.1f} |"
        )
    return "\n".join([header, *rows])


def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    """Execute the full ASR benchmark and persist structured JSON + Markdown."""
    torch.manual_seed(42)
    settings = Settings.from_env()
    device = resolve_device(args.device)

    dataset_names = ["librispeech", "ami"] if args.dataset == "both" else [args.dataset]
    all_dataset_results: dict[str, Any] = {}

    for dataset_name in dataset_names:
        print(f"Loading {args.limit} clips from {dataset_name}...")
        clips = load_benchmark_clips(dataset_name, limit=args.limit)
        print(f"Loaded {len(clips)} clips.")

        # Reuse one backend instance per backend type and unload before switching
        # so low-VRAM GPUs never hold PyTorch Whisper and CT2 Whisper simultaneously.
        selected_configs = [DEFAULT_MATRIX[cid] for cid in args.configs]
        if args.ct2_compute_type:
            selected_configs = [
                MatrixConfig(
                    run_id=c.run_id,
                    backend=c.backend,
                    use_vad=c.use_vad,
                    compute_type=(
                        args.ct2_compute_type if c.backend == "faster_whisper" else c.compute_type
                    ),
                )
                for c in selected_configs
            ]

        dataset_runs: list[dict[str, Any]] = []
        active_backend_key: str | None = None
        active_backend: BaseASR | None = None

        try:
            for cfg in selected_configs:
                backend_key = f"{cfg.backend}:{cfg.compute_type}"
                if backend_key != active_backend_key:
                    if active_backend is not None:
                        active_backend.unload()
                        del active_backend
                        active_backend = None
                        release_torch_memory()
                    active_backend = _build_backend(cfg, device=device, settings=settings)
                    active_backend_key = backend_key

                print(f"Running {cfg.run_id} ({cfg.backend}, vad={cfg.use_vad}) on {device}...")
                metrics = evaluate_configuration(
                    cfg,
                    clips,
                    active_backend,
                    settings,
                    language=args.language,
                )
                dataset_runs.append(metrics)
        finally:
            if active_backend is not None:
                active_backend.unload()
                del active_backend
                release_torch_memory()

        print(f"\n### ASR Benchmark ({dataset_name})\n")
        print(format_markdown_table(dataset_runs))
        all_dataset_results[dataset_name] = dataset_runs

    payload = {
        "benchmark": "asr",
        "seed": 42,
        "device": device,
        "limit": args.limit,
        "hardware": get_hardware_metadata(),
        "datasets": all_dataset_results,
    }
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved ASR benchmark results to {output_path}")
    return payload


def build_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for ASR benchmarking."""
    parser = argparse.ArgumentParser(description="Run 2x2 ASR + Silero VAD benchmark.")
    parser.add_argument(
        "--dataset",
        choices=["librispeech", "ami", "both"],
        default="librispeech",
        help="Public dataset slice to evaluate.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=50,
        help="Maximum clips to evaluate sequentially from the split.",
    )
    parser.add_argument(
        "--configs",
        nargs="+",
        choices=["B1", "B2", "O1", "O2"],
        default=["B1", "B2", "O1", "O2"],
        help="Subset of 2x2 matrix configurations to execute.",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cuda", "cpu"],
        default="auto",
        help="Compute device override.",
    )
    parser.add_argument(
        "--ct2-compute-type",
        default=None,
        help="Optional CTranslate2 compute type override (e.g., int8, int8_float16, float16).",
    )
    parser.add_argument(
        "--language",
        default="en",
        help="Language code passed to Whisper (default: en).",
    )
    parser.add_argument(
        "--output",
        default="benchmarks/results/asr_benchmark.json",
        help="Output JSON artifact path.",
    )
    return parser


def main() -> None:
    """CLI entrypoint."""
    parser = build_parser()
    args = parser.parse_args()
    run_benchmark(args)


if __name__ == "__main__":
    main()
