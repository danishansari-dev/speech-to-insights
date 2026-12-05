"""Automated benchmark comparing unconstrained vs. Outlines-constrained extraction.

Implements Benchmark B from docs/BENCHMARK_PLAN.md across:
1. knkarthick/dialogsum (summarization ROUGE-1 / ROUGE-L + schema compliance)
2. benchmarks/data/meeting_eval_set.jsonl (ROUGE-L + Action-Item F1 + schema compliance)
"""

from __future__ import annotations

import argparse
import itertools
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from rouge_score import rouge_scorer

from app.config import Settings, resolve_device
from app.extractor import InsightsExtractor, extract_json_candidate
from app.memory import (
    get_hardware_metadata,
    get_peak_gpu_memory_mb,
    get_process_rss_mb,
    release_torch_memory,
    reset_peak_gpu_memory,
)
from app.schemas import MeetingInsights


@dataclass(frozen=True)
class ExtractionSample:
    """Single evaluation sample with transcript, reference summary, and action items."""

    sample_id: str
    transcript: str
    reference_summary: str
    reference_action_items: list[str]


def load_dialogsum_samples(limit: int) -> list[ExtractionSample]:
    """Stream the first `limit` samples from knkarthick/dialogsum test split."""
    import datasets

    stream = datasets.load_dataset("knkarthick/dialogsum", split="test", streaming=True)
    samples: list[ExtractionSample] = []
    for idx, row in enumerate(itertools.islice(stream, limit)):
        dialogue = str(row.get("dialogue") or "").strip()
        summary = str(row.get("summary") or "").strip()
        if not dialogue or not summary:
            continue
        samples.append(
            ExtractionSample(
                sample_id=str(row.get("id") or f"dialogsum_{idx:04d}"),
                transcript=dialogue,
                reference_summary=summary,
                reference_action_items=[],
            )
        )
    return samples


def load_meeting_eval_samples(path: str | Path, limit: int | None = None) -> list[ExtractionSample]:
    """Load human-verified meeting transcripts from benchmarks/data/meeting_eval_set.jsonl."""
    eval_path = Path(path)
    samples: list[ExtractionSample] = []
    with eval_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            ref = row["reference"]
            action_tasks = [item["task"] for item in ref.get("action_items", [])]
            samples.append(
                ExtractionSample(
                    sample_id=str(row["id"]),
                    transcript=str(row["transcript"]),
                    reference_summary=str(ref["executive_summary"]),
                    reference_action_items=action_tasks,
                )
            )
            if limit is not None and len(samples) >= limit:
                break
    return samples


class ActionItemMatcher:
    """Computes Action-Item F1 via MiniLM cosine similarity with token-overlap fallback."""

    def __init__(self, use_embeddings: bool = True, threshold: float = 0.75) -> None:
        self.threshold = threshold
        self._embedder: Any | None = None
        if use_embeddings:
            try:
                from sentence_transformers import SentenceTransformer

                self._embedder = SentenceTransformer("all-MiniLM-L6-v2", device="cpu")
            except Exception:
                self._embedder = None

    def _similarity_matrix(self, preds: list[str], refs: list[str]) -> np.ndarray:
        if self._embedder is not None:
            pred_emb = self._embedder.encode(preds, normalize_embeddings=True)
            ref_emb = self._embedder.encode(refs, normalize_embeddings=True)
            return np.matmul(pred_emb, ref_emb.T)

        # Offline deterministic token-Jaccard fallback when embedding model cannot load.
        mat = np.zeros((len(preds), len(refs)), dtype=np.float32)
        for i, p in enumerate(preds):
            p_tokens = set(p.lower().split())
            for j, r in enumerate(refs):
                r_tokens = set(r.lower().split())
                union = len(p_tokens | r_tokens)
                mat[i, j] = (len(p_tokens & r_tokens) / union) if union else 0.0
        return mat

    def score_f1(self, predicted_tasks: list[str], reference_tasks: list[str]) -> float:
        """Compute 1-to-1 greedy matched F1 score between predicted and reference tasks."""
        if not predicted_tasks and not reference_tasks:
            return 1.0
        if not predicted_tasks or not reference_tasks:
            return 0.0

        sim_threshold = self.threshold if self._embedder is not None else 0.45
        sim = self._similarity_matrix(predicted_tasks, reference_tasks)
        matched_refs: set[int] = set()
        tp = 0

        for i in range(len(predicted_tasks)):
            best_j = -1
            best_score = -1.0
            for j in range(len(reference_tasks)):
                if j in matched_refs:
                    continue
                if float(sim[i, j]) > best_score:
                    best_score = float(sim[i, j])
                    best_j = j
            if best_j != -1 and best_score >= sim_threshold:
                matched_refs.add(best_j)
                tp += 1

        precision = tp / len(predicted_tasks)
        recall = tp / len(reference_tasks)
        if precision + recall == 0.0:
            return 0.0
        return 2.0 * precision * recall / (precision + recall)


def evaluate_extraction_mode(
    extractor: InsightsExtractor,
    samples: list[ExtractionSample],
    *,
    constrained: bool,
    matcher: ActionItemMatcher,
    score_action_items: bool,
) -> dict[str, Any]:
    """Evaluate constrained or unconstrained extraction across samples."""
    scorer = rouge_scorer.RougeScorer(["rouge1", "rougeL"], use_stemmer=True)
    reset_peak_gpu_memory()
    peak_ram_mb = get_process_rss_mb()

    first_try_valid_count = 0
    rouge1_scores: list[float] = []
    rougel_scores: list[float] = []
    action_f1_scores: list[float] = []
    latencies: list[float] = []

    for sample in samples:
        raw_text, latency_s = extractor.extract_raw(sample.transcript, constrained=constrained)
        latencies.append(latency_s)
        peak_ram_mb = max(peak_ram_mb, get_process_rss_mb())

        parsed: MeetingInsights | None = None
        try:
            # Measure strict first-try schema validity on the untouched raw output.
            parsed = MeetingInsights.model_validate_json(raw_text)
            first_try_valid_count += 1
        except Exception:
            candidate = extract_json_candidate(raw_text)
            try:
                parsed = MeetingInsights.model_validate_json(candidate)
            except Exception:
                parsed = None

        if parsed is not None:
            scores = scorer.score(sample.reference_summary, parsed.executive_summary)
            rouge1_scores.append(float(scores["rouge1"].fmeasure))
            rougel_scores.append(float(scores["rougeL"].fmeasure))
            if score_action_items:
                pred_tasks = [item.task for item in parsed.action_items]
                action_f1_scores.append(
                    matcher.score_f1(pred_tasks, sample.reference_action_items)
                )
        else:
            rouge1_scores.append(0.0)
            rougel_scores.append(0.0)
            if score_action_items:
                action_f1_scores.append(0.0)

    n = len(samples)
    validity_pct = (first_try_valid_count / n * 100.0) if n else 0.0
    return {
        "mode": "constrained" if constrained else "unconstrained",
        "num_samples": n,
        "json_schema_validity_pct": round(validity_pct, 2),
        "rouge1": round(float(np.mean(rouge1_scores)) if rouge1_scores else 0.0, 4),
        "rougeL": round(float(np.mean(rougel_scores)) if rougel_scores else 0.0, 4),
        "action_item_f1": (
            round(float(np.mean(action_f1_scores)), 4) if action_f1_scores else None
        ),
        "mean_latency_s": round(float(np.mean(latencies)) if latencies else 0.0, 3),
        "p95_latency_s": round(float(np.percentile(latencies, 95)) if latencies else 0.0, 3),
        "peak_ram_mb": round(peak_ram_mb, 1),
        "peak_vram_mb": round(get_peak_gpu_memory_mb(), 1),
    }


def format_markdown_table(results: list[dict[str, Any]]) -> str:
    """Format extraction benchmark results as a Markdown table."""
    header = (
        "| Mode | Dataset | JSON Validity (%) | ROUGE-1 | ROUGE-L | "
        "Action-Item F1 | Mean Latency (s) |\n"
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |"
    )
    rows = []
    for r in results:
        label = (
            "Schema-Constrained (`Outlines` + Pydantic)"
            if r["mode"] == "constrained"
            else "Unconstrained Prompting"
        )
        f1_str = f"{r['action_item_f1']:.3f}" if r["action_item_f1"] is not None else "N/A"
        rows.append(
            f"| {label} | `{r['dataset']}` | {r['json_schema_validity_pct']:.1f}% | "
            f"{r['rouge1']:.3f} | {r['rougeL']:.3f} | {f1_str} | {r['mean_latency_s']:.2f} |"
        )
    return "\n".join([header, *rows])


def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    """Execute extraction benchmark on DialogSum and/or meeting_eval_set.jsonl."""
    torch.manual_seed(42)
    settings = Settings.from_env()
    device = resolve_device(args.device)

    dataset_runs: list[dict[str, Any]] = []
    matcher = ActionItemMatcher(use_embeddings=not args.no_embedder)
    extractor = InsightsExtractor(
        model_name=args.model or settings.extractor_model,
        device=device,
        quantization=args.quantization or settings.extractor_quantization,
    )

    try:
        datasets_to_run: list[tuple[str, list[ExtractionSample], bool]] = []
        if args.dataset in {"dialogsum", "both"}:
            datasets_to_run.append(("dialogsum", load_dialogsum_samples(args.limit), False))
        if args.dataset in {"meeting_eval", "both"}:
            datasets_to_run.append(
                (
                    "meeting_eval",
                    load_meeting_eval_samples(args.meeting_eval_path, limit=args.limit),
                    True,
                )
            )

        for dataset_name, samples, score_f1 in datasets_to_run:
            print(f"Loaded {len(samples)} samples for {dataset_name}.")
            for constrained in (False, True):
                mode_name = "constrained" if constrained else "unconstrained"
                print(f"Evaluating {mode_name} extraction on {dataset_name}...")
                metrics = evaluate_extraction_mode(
                    extractor,
                    samples,
                    constrained=constrained,
                    matcher=matcher,
                    score_action_items=score_f1,
                )
                metrics["dataset"] = dataset_name
                dataset_runs.append(metrics)
    finally:
        extractor.unload()
        del extractor
        release_torch_memory()

    print("\n### Structured Extraction Benchmark\n")
    print(format_markdown_table(dataset_runs))

    payload = {
        "benchmark": "extraction",
        "seed": 42,
        "model": args.model or settings.extractor_model,
        "device": device,
        "quantization": args.quantization or settings.extractor_quantization,
        "limit": args.limit,
        "hardware": get_hardware_metadata(),
        "results": dataset_runs,
    }
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved extraction benchmark results to {output_path}")
    return payload


def build_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for structured extraction benchmarking."""
    parser = argparse.ArgumentParser(
        description="Benchmark unconstrained vs. Outlines-constrained extraction."
    )
    parser.add_argument(
        "--dataset",
        choices=["dialogsum", "meeting_eval", "both"],
        default="meeting_eval",
        help="Evaluation dataset selection.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=50,
        help="Maximum samples to evaluate per dataset.",
    )
    parser.add_argument(
        "--meeting-eval-path",
        default="benchmarks/data/meeting_eval_set.jsonl",
        help="Path to human-verified meeting evaluation JSONL.",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Hugging Face extractor model ID override.",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cuda", "cpu"],
        default="auto",
        help="Compute device override.",
    )
    parser.add_argument(
        "--quantization",
        choices=["auto", "4bit", "none"],
        default=None,
        help="Quantization override.",
    )
    parser.add_argument(
        "--no-embedder",
        action="store_true",
        help="Disable sentence-transformers and use token-overlap Action-Item F1 fallback.",
    )
    parser.add_argument(
        "--output",
        default="benchmarks/results/extraction_benchmark.json",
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
