"""Lightweight Streamlit UI for testing Speech-to-Insights interactively."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any

import requests
import streamlit as st

from app.config import Settings
from app.pipeline import PipelineManager


@st.cache_resource
def get_local_pipeline() -> PipelineManager:
    """Cache a single PipelineManager instance across Streamlit reruns."""
    return PipelineManager(Settings.from_env())


def _call_api(
    api_url: str,
    file_bytes: bytes,
    filename: str,
    backend: str,
    use_vad: bool,
    language: str,
) -> dict[str, Any]:
    endpoint = f"{api_url.rstrip('/')}/v1/analyze"
    response = requests.post(
        endpoint,
        files={"file": (filename, file_bytes)},
        data={
            "backend": backend,
            "use_vad": str(use_vad).lower(),
            "language": language,
        },
        timeout=600,
    )
    response.raise_for_status()
    return response.json()


def _run_local(
    file_bytes: bytes,
    filename: str,
    backend: str,
    use_vad: bool,
    language: str,
) -> dict[str, Any]:
    suffix = Path(filename).suffix or ".wav"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(file_bytes)
        tmp_path = Path(tmp.name)

    try:
        pipeline = get_local_pipeline()
        res = pipeline.analyze_file(
            tmp_path,
            backend=backend,
            use_vad=use_vad,
            language=language or None,
        )
        return res.model_dump(mode="json")
    finally:
        tmp_path.unlink(missing_ok=True)


def main() -> None:
    """Render the Speech-to-Insights interactive web interface."""
    st.set_page_config(page_title="Speech-to-Insights", layout="wide")
    st.title("Speech-to-Insights: Multimodal Audio-to-JSON Pipeline")
    st.caption(
        "Silero VAD + Whisper (PyTorch / faster-whisper INT8) + "
        "Schema-Constrained Qwen2.5 Extraction"
    )

    with st.sidebar:
        st.header("Configuration")
        mode = st.radio(
            "Execution Mode",
            options=["FastAPI Server", "Direct Local Pipeline"],
            index=0,
        )
        api_url = st.text_input(
            "FastAPI Base URL",
            value=os.getenv("API_BASE_URL", "http://localhost:8000"),
            disabled=(mode != "FastAPI Server"),
        )
        backend = st.selectbox("ASR Backend", options=["faster_whisper", "pytorch"], index=0)
        use_vad = st.checkbox("Enable Silero VAD", value=True)
        language = st.text_input("Language Hint (blank = auto)", value="en")

    uploaded = st.file_uploader(
        "Upload meeting or voice memo audio",
        type=["wav", "mp3", "m4a", "flac"],
    )

    if uploaded is None:
        st.info("Upload a `.wav`, `.mp3`, `.m4a`, or `.flac` file to extract structured insights.")
        return

    file_bytes = uploaded.getvalue()
    st.audio(file_bytes)

    if st.button("Analyze Audio", type="primary"):
        with st.spinner("Running VAD, ASR, and schema-constrained LLM extraction..."):
            try:
                if mode == "FastAPI Server":
                    data = _call_api(
                        api_url,
                        file_bytes,
                        uploaded.name,
                        backend,
                        use_vad,
                        language.strip(),
                    )
                else:
                    data = _run_local(
                        file_bytes,
                        uploaded.name,
                        backend,
                        use_vad,
                        language.strip(),
                    )
            except Exception as exc:
                st.error(f"Pipeline execution failed: {exc}")
                return

        telemetry = data["telemetry"]
        insights = data["insights"]

        st.subheader("Latency Telemetry")
        cols = st.columns(5)
        cols[0].metric("Audio (s)", f"{telemetry['audio_duration_s']:.2f}")
        cols[1].metric("VAD (s)", f"{telemetry['vad_time_s']:.3f}")
        cols[2].metric("ASR (s)", f"{telemetry['asr_time_s']:.2f}")
        cols[3].metric("Extract (s)", f"{telemetry['extraction_time_s']:.2f}")
        cols[4].metric("ASR RTF", f"{telemetry['rtf']:.3f}")

        st.subheader("Executive Summary")
        st.write(insights["executive_summary"])
        st.markdown(
            f"**Sentiment:** `{insights['sentiment']}` &nbsp;|&nbsp; "
            f"**Topics:** {', '.join(f'`{t}`' for t in insights['key_topics'])}"
        )

        left, right = st.columns(2)
        with left:
            st.subheader("Action Items")
            if insights["action_items"]:
                st.dataframe(insights["action_items"], use_container_width=True)
            else:
                st.caption("No concrete action items extracted.")

        with right:
            st.subheader("Key Decisions")
            if insights["decisions"]:
                for dec in insights["decisions"]:
                    st.markdown(f"- {dec}")
            else:
                st.caption("No explicit decisions recorded.")

        st.subheader("Transcript")
        st.text_area("Full Transcript", value=data["transcript"], height=160)

        with st.expander("Timestamped Segments & Raw JSON"):
            st.json(data)


if __name__ == "__main__":
    main()
