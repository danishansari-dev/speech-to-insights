"""Unit tests for schema-constrained extraction, chunking, and evaluation (mocked LLM)."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from app.extractor import (
    InsightsExtractor,
    chunk_transcript,
    extract_json_candidate,
    merge_partial_insights,
)
from app.schemas import ActionItem, MeetingInsights, PriorityLevel, SentimentLabel
from benchmarks.eval_extraction import (
    ActionItemMatcher,
    evaluate_extraction_mode,
    format_markdown_table,
    load_meeting_eval_samples,
)


def test_chunk_transcript_word_fallback_respects_overlap() -> None:
    """Long transcripts split into overlapping chunks without losing boundary words."""
    words = [f"w{i}" for i in range(40)]
    chunks = chunk_transcript(" ".join(words), tokenizer=None, max_tokens=20, overlap_tokens=6)

    assert len(chunks) >= 3
    first_tail = chunks[0].split()[-3:]
    assert all(w in chunks[1].split() for w in first_tail)


def test_chunk_transcript_with_mock_tokenizer() -> None:
    """Token-aware chunker uses tokenizer.encode/decode when length exceeds budget."""

    class _MockTokenizer:
        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return list(range(len(text.split())))

        def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
            return " ".join(f"tok{i}" for i in ids)

    text = " ".join(f"tok{i}" for i in range(12))
    chunks = chunk_transcript(text, _MockTokenizer(), max_tokens=5, overlap_tokens=2)
    assert len(chunks) == 4
    assert chunks[0] == "tok0 tok1 tok2 tok3 tok4"
    assert chunks[1].startswith("tok3 tok4")


def test_extract_json_candidate_strips_markdown_fences() -> None:
    """Markdown JSON fences and surrounding prose are stripped cleanly."""
    raw = 'Here is the JSON:\n```json\n{"executive_summary": "Ok", "key_topics": ["A"]}\n```'
    assert extract_json_candidate(raw) == '{"executive_summary": "Ok", "key_topics": ["A"]}'


def test_merge_partial_insights_deduplicates_decisions_and_tasks() -> None:
    """Deterministic reducer deduplicates overlapping topics, decisions, and tasks."""
    p1 = MeetingInsights(
        executive_summary="Part one summary.",
        key_topics=["ASR", "VAD"],
        decisions=["Use INT8."],
        action_items=[ActionItem(task="Ship API", owner="Dev", priority=PriorityLevel.HIGH)],
        sentiment=SentimentLabel.POSITIVE,
    )
    p2 = MeetingInsights(
        executive_summary="Part two summary.",
        key_topics=["vad", "CI"],
        decisions=["use int8.", "Add ruff."],
        action_items=[
            ActionItem(task="ship api", owner="dev", priority=PriorityLevel.HIGH),
            ActionItem(task="Run T4 bench", owner="Maya", priority=PriorityLevel.MEDIUM),
        ],
        sentiment=SentimentLabel.NEGATIVE,
    )

    merged = merge_partial_insights([p1, p2])
    assert merged.key_topics == ["ASR", "VAD", "CI"]
    assert merged.decisions == ["Use INT8.", "Add ruff."]
    assert len(merged.action_items) == 2
    assert merged.sentiment == SentimentLabel.MIXED


def test_extractor_empty_transcript_skips_model_load() -> None:
    """Empty transcripts return valid default insights without loading LLM weights."""
    extractor = InsightsExtractor(device="cpu")
    with patch.object(extractor, "_ensure_loaded") as mock_load:
        result = extractor.extract("   ")

    mock_load.assert_not_called()
    assert result.chunks_processed == 0
    assert result.insights.key_topics == ["No speech detected"]


def test_extractor_single_and_map_reduce_paths_mocked() -> None:
    """Extractor validates constrained JSON and runs map-reduce on multi-chunk inputs."""
    extractor = InsightsExtractor(device="cpu", max_tokens_per_chunk=10, chunk_overlap_tokens=2)
    sample_json = json.dumps(
        {
            "executive_summary": "Team agreed to ship INT8.",
            "key_topics": ["ASR", "CI"],
            "decisions": ["Use faster-whisper."],
            "action_items": [
                {"task": "Open PR", "owner": "Dev", "priority": "high", "deadline": "Today"}
            ],
            "sentiment": "positive",
        }
    )

    with (
        patch.object(extractor, "_ensure_loaded"),
        patch.object(extractor, "_run_generator", return_value=sample_json) as mock_gen,
    ):
        short_res = extractor.extract("Short meeting.")
        assert short_res.chunks_processed == 1
        assert short_res.valid_on_first_try is True
        assert mock_gen.call_count == 1

        long_res = extractor.extract(" ".join(f"word{i}" for i in range(30)))
        assert long_res.chunks_processed > 1
        assert mock_gen.call_count > 2


def test_meeting_eval_jsonl_dataset_and_benchmark_evaluator() -> None:
    """Curated meeting_eval_set.jsonl loads cleanly and evaluates constrained vs unconstrained."""
    eval_path = Path("benchmarks/data/meeting_eval_set.jsonl")
    samples = load_meeting_eval_samples(eval_path, limit=3)
    assert len(samples) == 3

    extractor = InsightsExtractor(device="cpu")
    valid_json = json.dumps(
        {
            "executive_summary": samples[0].reference_summary,
            "key_topics": ["Latency", "Database"],
            "decisions": ["Apply migration"],
            "action_items": [
                {
                    "task": samples[0].reference_action_items[0],
                    "owner": "Dev",
                    "priority": "high",
                    "deadline": "2 PM",
                }
            ],
            "sentiment": "mixed",
        }
    )
    unconstrained_outputs = [
        ("Not valid json at all", 0.5),
        (f"```json\n{valid_json}\n```", 0.4),
        (valid_json, 0.3),
    ]
    constrained_outputs = [(valid_json, 0.4), (valid_json, 0.4), (valid_json, 0.4)]

    matcher = ActionItemMatcher(use_embeddings=False)
    with patch.object(extractor, "extract_raw", side_effect=unconstrained_outputs):
        unconstrained = evaluate_extraction_mode(
            extractor, samples, constrained=False, matcher=matcher, score_action_items=True
        )
    with patch.object(extractor, "extract_raw", side_effect=constrained_outputs):
        constrained = evaluate_extraction_mode(
            extractor, samples, constrained=True, matcher=matcher, score_action_items=True
        )

    assert unconstrained["json_schema_validity_pct"] == pytest.approx(33.33, abs=0.1)
    assert constrained["json_schema_validity_pct"] == 100.0
    assert constrained["rougeL"] > 0.0
    assert constrained["action_item_f1"] is not None

    unconstrained["dataset"] = "meeting_eval"
    constrained["dataset"] = "meeting_eval"
    md = format_markdown_table([unconstrained, constrained])
    assert "Unconstrained Prompting" in md
    assert "Schema-Constrained" in md


def test_extractor_quantization_resolution_and_retry_guard() -> None:
    """Extractor selects safe quantization modes and retries once on schema error."""
    assert InsightsExtractor._resolve_quantization("cpu", "4bit") == "none"
    assert InsightsExtractor._resolve_quantization("cuda", "none") == "none"
    with pytest.raises(ValueError, match="Unsupported quantization mode"):
        InsightsExtractor._resolve_quantization("cpu", "int2")

    extractor = InsightsExtractor(device="cpu")
    valid_json = json.dumps(
        {
            "executive_summary": "Recovered on retry.",
            "key_topics": ["Retry"],
            "decisions": [],
            "action_items": [],
            "sentiment": "neutral",
        }
    )
    with (
        patch.object(extractor, "_ensure_loaded"),
        patch.object(
            extractor,
            "_run_generator",
            side_effect=["{bad json", valid_json],
        ) as mock_gen,
    ):
        insights, _raw, first_try = extractor._generate_validated(
            "sys", "user", constrained=True, max_retries=1
        )
        assert insights.executive_summary == "Recovered on retry."
        assert first_try is False
        assert mock_gen.call_count == 2

    extractor._model = object()
    extractor.unload()
    assert extractor.is_loaded is False

