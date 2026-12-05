"""Pydantic data contracts for structured meeting insights and API telemetry."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, Field


class SentimentLabel(StrEnum):
    """Overall conversational tone detected in the audio transcript."""

    POSITIVE = "positive"
    NEUTRAL = "neutral"
    NEGATIVE = "negative"
    MIXED = "mixed"


class PriorityLevel(StrEnum):
    """Urgency tier assigned to an extracted action item."""

    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class ActionItem(BaseModel):
    """Single actionable follow-up item extracted from a transcript."""

    task: str = Field(..., min_length=1, description="Concrete next step or deliverable")
    owner: str = Field(default="Unassigned", min_length=1, description="Person or role responsible")
    priority: PriorityLevel = PriorityLevel.MEDIUM
    deadline: str | None = Field(default=None, description="Mentioned due date or timeframe")


class MeetingInsights(BaseModel):
    """Strict structured summary produced by the schema-constrained extractor."""

    executive_summary: str = Field(
        ..., min_length=1, description="2-4 sentence summary of the audio"
    )
    key_topics: list[str] = Field(..., min_length=1, max_length=8)
    decisions: list[str] = Field(default_factory=list)
    action_items: list[ActionItem] = Field(default_factory=list)
    sentiment: SentimentLabel = SentimentLabel.NEUTRAL


class TranscriptSegment(BaseModel):
    """Timestamped text segment produced by the ASR stage."""

    start_s: float = Field(..., ge=0.0)
    end_s: float = Field(..., ge=0.0)
    text: str


class LatencyTelemetry(BaseModel):
    """Per-stage timing and Real-Time Factor metrics for observability."""

    audio_duration_s: float = Field(..., ge=0.0)
    vad_time_s: float = Field(..., ge=0.0)
    asr_time_s: float = Field(..., ge=0.0)
    extraction_time_s: float = Field(default=0.0, ge=0.0)
    total_time_s: float = Field(..., ge=0.0)
    rtf: float = Field(..., ge=0.0, description="(vad_time_s + asr_time_s) / audio_duration_s")


class TranscribeResponse(BaseModel):
    """Response payload for POST /v1/transcribe."""

    transcript: str
    segments: list[TranscriptSegment] = Field(default_factory=list)
    telemetry: LatencyTelemetry
    backend: str
    vad_enabled: bool


class AnalyzeResponse(BaseModel):
    """Response payload for POST /v1/analyze."""

    transcript: str
    segments: list[TranscriptSegment] = Field(default_factory=list)
    insights: MeetingInsights
    telemetry: LatencyTelemetry
    backend: str
    vad_enabled: bool


class HealthResponse(BaseModel):
    """Response payload for GET /health."""

    status: str
    device: str
    keep_models_loaded: bool
    models_loaded: list[str]
