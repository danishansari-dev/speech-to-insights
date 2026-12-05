"""Unit tests for Pydantic schemas and edge-case validation."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.schemas import (
    ActionItem,
    AnalyzeResponse,
    LatencyTelemetry,
    MeetingInsights,
    PriorityLevel,
    SentimentLabel,
    TranscribeResponse,
    TranscriptSegment,
)


def test_meeting_insights_valid_full_payload() -> None:
    """Valid complete JSON parses cleanly into MeetingInsights."""
    payload = {
        "executive_summary": "The team aligned on deploying INT8 Whisper for Q3.",
        "key_topics": ["ASR quantization", "VAD tuning", "CI setup"],
        "decisions": ["Adopt faster-whisper small INT8 as default backend."],
        "action_items": [
            {
                "task": "Run 50-clip benchmark on T4 GPU",
                "owner": "Danish",
                "priority": "high",
                "deadline": "Friday",
            }
        ],
        "sentiment": "positive",
    }

    insights = MeetingInsights.model_validate(payload)
    assert insights.sentiment == SentimentLabel.POSITIVE
    assert insights.action_items[0].priority == PriorityLevel.HIGH
    assert insights.action_items[0].deadline == "Friday"


def test_meeting_insights_defaults_and_optional_fields() -> None:
    """Empty decisions/action_items and missing owner/deadline use safe defaults."""
    insights = MeetingInsights.model_validate(
        {
            "executive_summary": "Quick sync with no firm action items.",
            "key_topics": ["Status check"],
        }
    )

    assert insights.decisions == []
    assert insights.action_items == []
    assert insights.sentiment == SentimentLabel.NEUTRAL

    item = ActionItem(task="Follow up with vendor")
    assert item.owner == "Unassigned"
    assert item.priority == PriorityLevel.MEDIUM
    assert item.deadline is None


@pytest.mark.parametrize(
    "bad_payload",
    [
        {"executive_summary": "Missing topics", "key_topics": []},
        {"executive_summary": "Too many topics", "key_topics": [f"t{i}" for i in range(9)]},
        {"executive_summary": "", "key_topics": ["Topic"]},
        {
            "executive_summary": "Bad sentiment",
            "key_topics": ["Topic"],
            "sentiment": "ecstatic",
        },
        {
            "executive_summary": "Bad priority",
            "key_topics": ["Topic"],
            "action_items": [{"task": "Ship it", "priority": "urgent"}],
        },
    ],
)
def test_meeting_insights_rejects_invalid_constraints(bad_payload: dict) -> None:
    """Schema rejects empty/oversized topic lists, blank summaries, and invalid enums."""
    with pytest.raises(ValidationError):
        MeetingInsights.model_validate(bad_payload)


def test_api_response_models_round_trip() -> None:
    """TranscribeResponse and AnalyzeResponse serialize and validate cleanly."""
    telemetry = LatencyTelemetry(
        audio_duration_s=10.0,
        vad_time_s=0.1,
        asr_time_s=1.4,
        extraction_time_s=0.8,
        total_time_s=2.3,
        rtf=0.15,
    )
    segment = TranscriptSegment(start_s=0.5, end_s=4.2, text="Hello world.")

    transcribe = TranscribeResponse(
        transcript="Hello world.",
        segments=[segment],
        telemetry=telemetry,
        backend="faster_whisper",
        vad_enabled=True,
    )
    assert transcribe.segments[0].text == "Hello world."

    analyze = AnalyzeResponse(
        transcript="Hello world.",
        segments=[segment],
        insights=MeetingInsights(
            executive_summary="Greeting exchanged.",
            key_topics=["Greeting"],
        ),
        telemetry=telemetry,
        backend="faster_whisper",
        vad_enabled=True,
    )
    reparsed = AnalyzeResponse.model_validate_json(analyze.model_dump_json())
    assert reparsed.insights.key_topics == ["Greeting"]
