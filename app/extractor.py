"""Schema-constrained structured insights extractor powered by Qwen2.5 + Outlines."""

from __future__ import annotations

import importlib.util
import json
import re
import threading
import time
from dataclasses import dataclass
from typing import Any

import torch

from app.memory import release_torch_memory
from app.schemas import ActionItem, MeetingInsights, SentimentLabel

SYSTEM_PROMPT = (
    "You are an expert technical meeting analyst. Extract accurate, concise structured "
    "insights strictly grounded in the transcript. Never invent facts, owners, or deadlines "
    "not stated in the text. Return valid JSON matching the MeetingInsights schema."
)

REDUCE_SYSTEM_PROMPT = (
    "You are merging partial JSON meeting summaries from sequential transcript chunks into "
    "one unified MeetingInsights JSON object. Synthesize a cohesive 2-4 sentence "
    "executive_summary, keep 1-8 deduplicated key_topics, deduplicate decisions and "
    "action_items, and infer overall sentiment."
)

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)


@dataclass(frozen=True)
class ExtractionResult:
    """Output wrapper returned by InsightsExtractor."""

    insights: MeetingInsights
    raw_json: str
    extraction_time_s: float
    chunks_processed: int
    valid_on_first_try: bool


def extract_json_candidate(raw_text: str) -> str:
    """Strip optional markdown code fences or prose around a JSON object."""
    cleaned = raw_text.strip()
    fence_match = _JSON_FENCE_RE.search(cleaned)
    if fence_match:
        return fence_match.group(1).strip()

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        return cleaned[start : end + 1]
    return cleaned


def chunk_transcript(
    transcript: str,
    tokenizer: Any | None = None,
    *,
    max_tokens: int = 3000,
    overlap_tokens: int = 250,
) -> list[str]:
    """Split long transcripts into overlapping token windows.

    Why: Small local LLMs lose recall or exceed context budgets on 60+ minute
    meetings; overlapping chunks preserve context across boundaries before map-reduce.
    """
    cleaned = transcript.strip()
    if not cleaned:
        return []
    if max_tokens <= 0:
        raise ValueError("max_tokens must be positive.")

    step = max(1, max_tokens - max(0, overlap_tokens))
    if tokenizer is not None and hasattr(tokenizer, "encode") and hasattr(tokenizer, "decode"):
        token_ids = tokenizer.encode(cleaned, add_special_tokens=False)
        if len(token_ids) <= max_tokens:
            return [cleaned]
        chunks: list[str] = []
        for idx in range(0, len(token_ids), step):
            window = token_ids[idx : idx + max_tokens]
            decoded = str(tokenizer.decode(window, skip_special_tokens=True)).strip()
            if decoded:
                chunks.append(decoded)
            if idx + max_tokens >= len(token_ids):
                break
        return chunks

    # Fallback heuristic (~0.75 words per BPE token) when no tokenizer is loaded.
    words = cleaned.split()
    max_words = max(1, int(max_tokens * 0.75))
    overlap_words = max(0, int(overlap_tokens * 0.75))
    word_step = max(1, max_words - overlap_words)
    if len(words) <= max_words:
        return [cleaned]

    word_chunks: list[str] = []
    for idx in range(0, len(words), word_step):
        segment = " ".join(words[idx : idx + max_words]).strip()
        if segment:
            word_chunks.append(segment)
        if idx + max_words >= len(words):
            break
    return word_chunks


def merge_partial_insights(partials: list[MeetingInsights]) -> MeetingInsights:
    """Deterministic fallback reducer that deduplicates chunked MeetingInsights."""
    if not partials:
        return InsightsExtractor.empty_insights()
    if len(partials) == 1:
        return partials[0]

    summaries = [p.executive_summary.strip() for p in partials if p.executive_summary.strip()]
    executive_summary = " ".join(summaries[:3]).strip() or partials[0].executive_summary

    seen_topics: set[str] = set()
    key_topics: list[str] = []
    for p in partials:
        for topic in p.key_topics:
            key = topic.strip().lower()
            if key and key not in seen_topics:
                seen_topics.add(key)
                key_topics.append(topic.strip())
            if len(key_topics) >= 8:
                break
        if len(key_topics) >= 8:
            break

    seen_decisions: set[str] = set()
    decisions: list[str] = []
    for p in partials:
        for dec in p.decisions:
            key = dec.strip().lower()
            if key and key not in seen_decisions:
                seen_decisions.add(key)
                decisions.append(dec.strip())

    seen_tasks: set[tuple[str, str]] = set()
    action_items: list[ActionItem] = []
    for p in partials:
        for item in p.action_items:
            task_key = (item.task.strip().lower(), item.owner.strip().lower())
            if task_key not in seen_tasks:
                seen_tasks.add(task_key)
                action_items.append(item)

    sentiments = {p.sentiment for p in partials}
    if len(sentiments) == 1:
        overall_sentiment = partials[0].sentiment
    elif SentimentLabel.MIXED in sentiments or (
        SentimentLabel.POSITIVE in sentiments and SentimentLabel.NEGATIVE in sentiments
    ):
        overall_sentiment = SentimentLabel.MIXED
    else:
        overall_sentiment = partials[-1].sentiment

    return MeetingInsights(
        executive_summary=executive_summary,
        key_topics=key_topics or ["General discussion"],
        decisions=decisions,
        action_items=action_items,
        sentiment=overall_sentiment,
    )


class InsightsExtractor:
    """Extracts validated MeetingInsights JSON using Qwen2.5 + Outlines."""

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-1.5B-Instruct",
        device: str = "cpu",
        quantization: str = "auto",
        max_tokens_per_chunk: int = 3000,
        chunk_overlap_tokens: int = 250,
        max_new_tokens: int = 768,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.quantization = self._resolve_quantization(device, quantization)
        self.max_tokens_per_chunk = max_tokens_per_chunk
        self.chunk_overlap_tokens = chunk_overlap_tokens
        self.max_new_tokens = max_new_tokens

        self._tokenizer: Any | None = None
        self._model: Any | None = None
        self._outlines_model: Any | None = None
        self._constrained_generator: Any | None = None
        self._unconstrained_generator: Any | None = None
        self._lock = threading.Lock()

    @staticmethod
    def _resolve_quantization(device: str, requested: str) -> str:
        """Select 4-bit NF4 on constrained CUDA cards when bitsandbytes is available."""
        req = requested.strip().lower()
        if req not in {"auto", "4bit", "none"}:
            raise ValueError(
                f"Unsupported quantization mode {requested!r}. Use 'auto', '4bit', or 'none'."
            )
        if device != "cuda":
            return "none"
        if req == "none":
            return "none"

        try:
            import bitsandbytes  # noqa: F401
        except ImportError:
            return "none"

        if req == "4bit":
            return "4bit"

        try:
            if torch.cuda.is_available():
                vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
                return "4bit" if vram_gb < 8.0 else "none"
        except Exception:
            pass
        return "4bit"

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @staticmethod
    def empty_insights() -> MeetingInsights:
        """Return a valid default schema payload when no speech was transcribed."""
        return MeetingInsights(
            executive_summary="No speech was detected in the provided audio.",
            key_topics=["No speech detected"],
            decisions=[],
            action_items=[],
            sentiment=SentimentLabel.NEUTRAL,
        )

    def _ensure_loaded(self) -> None:
        if self._constrained_generator is not None:
            return

        with self._lock:
            if self._constrained_generator is not None:
                return

            import outlines
            from transformers import (
                AutoModelForCausalLM,
                AutoTokenizer,
                BitsAndBytesConfig,
                PreTrainedModel,
            )

            # Skip Dynamo/Inductor compilation when Triton is absent (e.g., Windows),
            # otherwise outlines_core's @torch.compile bitmask kernel stalls tracing.
            if importlib.util.find_spec("triton") is None:
                try:
                    torch._dynamo.config.disable = True
                except Exception:
                    pass

            common_kwargs: dict[str, Any] = {"low_cpu_mem_usage": True}
            # Avoid HF Hub kernel injection (e.g., liger-kernels) without Triton.
            if hasattr(PreTrainedModel, "set_use_kernels"):
                common_kwargs["use_kernels"] = False

            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            if self.quantization == "4bit":
                bnb_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.float16,
                    bnb_4bit_use_double_quant=True,
                )
                self._model = AutoModelForCausalLM.from_pretrained(
                    self.model_name,
                    quantization_config=bnb_config,
                    # Pin directly to GPU 0 so accelerate never spills 4-bit weights to CPU.
                    device_map={"": 0},
                    **common_kwargs,
                )
            else:
                dtype = torch.float16 if self.device == "cuda" else torch.float32
                self._model = AutoModelForCausalLM.from_pretrained(
                    self.model_name,
                    dtype=dtype,
                    **common_kwargs,
                )
                self._model.to(self.device)

            self._model.eval()
            self._outlines_model = outlines.from_transformers(self._model, self._tokenizer)
            self._constrained_generator = outlines.Generator(
                self._outlines_model, MeetingInsights
            )
            self._unconstrained_generator = outlines.Generator(self._outlines_model, None)

    def _run_generator(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        constrained: bool,
    ) -> str:
        """Invoke the Outlines constrained or unconstrained generator with deterministic args."""
        from outlines.inputs import Chat

        self._ensure_loaded()
        generator = (
            self._constrained_generator if constrained else self._unconstrained_generator
        )
        prompt = Chat(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ]
        )
        with self._lock, torch.inference_mode():
            output = generator(
                prompt,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
            )
        return str(output).strip()

    @staticmethod
    def _build_chunk_prompt(chunk_text: str) -> str:
        schema_hint = json.dumps(MeetingInsights.model_json_schema(), indent=2)
        return (
            "Analyze the following transcript and extract structured meeting insights.\n\n"
            f"Target JSON Schema:\n{schema_hint}\n\n"
            f"Transcript:\n{chunk_text}"
        )

    @staticmethod
    def _build_reduce_prompt(partials: list[MeetingInsights]) -> str:
        serialized = json.dumps([p.model_dump(mode="json") for p in partials], indent=2)
        return (
            "Merge these sequential partial chunk summaries into one final "
            "MeetingInsights JSON.\n\n"
            f"Partial Insights:\n{serialized}"
        )

    def _generate_validated(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        constrained: bool,
        max_retries: int = 1,
    ) -> tuple[MeetingInsights, str, bool]:
        """Generate JSON and validate with Pydantic, retrying once if needed."""
        raw = self._run_generator(system_prompt, user_prompt, constrained=constrained)
        try:
            insights = MeetingInsights.model_validate_json(raw)
            return insights, raw, True
        except Exception as first_exc:
            candidate = extract_json_candidate(raw)
            if candidate != raw:
                try:
                    insights = MeetingInsights.model_validate_json(candidate)
                    return insights, candidate, False
                except Exception:
                    pass

            if not constrained or max_retries <= 0:
                raise ValueError(
                    f"Model output failed MeetingInsights validation: {first_exc}"
                ) from first_exc

            retry_prompt = (
                f"{user_prompt}\n\n"
                f"Previous output failed schema validation ({first_exc}). "
                "Respond ONLY with valid JSON matching MeetingInsights."
            )
            retry_raw = self._run_generator(system_prompt, retry_prompt, constrained=True)
            insights = MeetingInsights.model_validate_json(extract_json_candidate(retry_raw))
            return insights, retry_raw, False

    def extract_raw(self, transcript: str, *, constrained: bool = True) -> tuple[str, float]:
        """Run single-pass generation and return raw model text + latency (for benchmarking)."""
        if not transcript.strip():
            default_json = self.empty_insights().model_dump_json()
            return default_json, 0.0

        self._ensure_loaded()
        chunks = chunk_transcript(
            transcript,
            self._tokenizer,
            max_tokens=self.max_tokens_per_chunk,
            overlap_tokens=self.chunk_overlap_tokens,
        )
        t0 = time.perf_counter()
        raw = self._run_generator(
            SYSTEM_PROMPT,
            self._build_chunk_prompt(chunks[0]),
            constrained=constrained,
        )
        return raw, time.perf_counter() - t0

    def extract(self, transcript: str, *, constrained: bool = True) -> ExtractionResult:
        """Extract validated MeetingInsights, using map-reduce for long transcripts."""
        cleaned = transcript.strip()
        if not cleaned:
            empty = self.empty_insights()
            return ExtractionResult(
                insights=empty,
                raw_json=empty.model_dump_json(),
                extraction_time_s=0.0,
                chunks_processed=0,
                valid_on_first_try=True,
            )

        self._ensure_loaded()
        t0 = time.perf_counter()
        chunks = chunk_transcript(
            cleaned,
            self._tokenizer,
            max_tokens=self.max_tokens_per_chunk,
            overlap_tokens=self.chunk_overlap_tokens,
        )

        if len(chunks) == 1:
            insights, raw_json, first_try = self._generate_validated(
                SYSTEM_PROMPT,
                self._build_chunk_prompt(chunks[0]),
                constrained=constrained,
            )
            return ExtractionResult(
                insights=insights,
                raw_json=raw_json,
                extraction_time_s=time.perf_counter() - t0,
                chunks_processed=1,
                valid_on_first_try=first_try,
            )

        partials: list[MeetingInsights] = []
        all_first_try = True
        for chunk in chunks:
            part, _raw, ok = self._generate_validated(
                SYSTEM_PROMPT,
                self._build_chunk_prompt(chunk),
                constrained=constrained,
            )
            partials.append(part)
            all_first_try = all_first_try and ok

        try:
            merged, raw_json, reduce_ok = self._generate_validated(
                REDUCE_SYSTEM_PROMPT,
                self._build_reduce_prompt(partials),
                constrained=constrained,
            )
            all_first_try = all_first_try and reduce_ok
        except Exception:
            merged = merge_partial_insights(partials)
            raw_json = merged.model_dump_json()
            all_first_try = False

        return ExtractionResult(
            insights=merged,
            raw_json=raw_json,
            extraction_time_s=time.perf_counter() - t0,
            chunks_processed=len(chunks),
            valid_on_first_try=all_first_try,
        )

    def unload(self) -> None:
        """Delete LLM and Outlines artifacts and reclaim CUDA/CPU memory."""
        with self._lock:
            for attr in (
                "_constrained_generator",
                "_unconstrained_generator",
                "_outlines_model",
                "_model",
                "_tokenizer",
            ):
                obj = getattr(self, attr, None)
                if obj is not None:
                    del obj
                    setattr(self, attr, None)
        release_torch_memory()
