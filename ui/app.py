import logging
import os
import time
import uuid

import requests
import streamlit as st
from dotenv import load_dotenv

logger = logging.getLogger("ui")
if not logger.handlers:
    logging.basicConfig(level=logging.INFO)

# Load environment variables explicitly from the root directory (for local development)
env_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".env"))
load_dotenv(dotenv_path=env_path)


def _get_setting(key: str, default: str = "") -> str:
    """Read config from environment variables first, falling back to Streamlit secrets."""
    val = os.getenv(key)
    if val:
        return val
    try:
        return str(st.secrets.get(key, default))
    except Exception:
        return default


LANGSMITH_STATUS = (
    f"Enabled ({_get_setting('LANGSMITH_PROJECT', 'production-grade-rag')})"
    if _get_setting("LANGSMITH_API_KEY")
    else "Standby (LANGSMITH_API_KEY not set)"
)

# --- PAGE CONFIG ---
st.set_page_config(
    page_title="Enterprise Agentic RAG",
    page_icon=":material/smart_toy:",
    layout="wide",
)

# --- SESSION MANAGEMENT ---
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())
    logger.info("New user session created: %s", st.session_state.session_id)

if "messages" not in st.session_state:
    st.session_state.messages = []


# --- SIDEBAR ---
with st.sidebar:
    st.title("Agent OS")
    st.divider()
    st.success(f"LangSmith: {LANGSMITH_STATUS}", icon=":material/monitoring:")
    st.info(f"Memory ID: {st.session_state.session_id[:8]}", icon=":material/memory:")

    if st.button("Clear history & memory", icon=":material/delete:", width="stretch", type="primary"):
        logger.warning("Memory wipe triggered for session: %s", st.session_state.session_id)
        st.session_state.messages = []
        st.session_state.session_id = str(uuid.uuid4())
        st.rerun()

# --- MAIN CHAT ---
st.title("Enterprise agentic assistant")


# Display history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Chat Input
if prompt := st.chat_input("Ask about your documentation..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Assistant Response
    with st.chat_message("assistant"):
        with st.status("Agent is thinking...", expanded=True) as status:
            try:
                base_url = _get_setting("BACKEND_URL", "http://localhost:8000").rstrip("/")
                url = f"{base_url}/query"
                payload = {"q": prompt, "thread_id": st.session_state.session_id}
                headers = {
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {_get_setting('RAG_API_KEY')}",
                }
                response = requests.post(url, json=payload, headers=headers, timeout=180)
                try:
                    data = response.json()
                except ValueError as json_err:
                    raise RuntimeError(
                        f"Backend returned non-JSON HTTP {response.status_code}: {response.text[:200]}"
                    ) from json_err

                if data.get("status") == "Blocked by guardrails.":
                    status.update(label="Blocked by guardrails", state="complete", expanded=False)
                    full_answer = data.get("answer", "Blocked by guardrails.")
                elif data.get("status") == "Cache hit — instant response.":
                    status.update(label="Cache hit — instant response", state="complete", expanded=False)
                    full_answer = data.get("answer", "No response.")
                elif "answer" in data:
                    status.update(label="Answer synthesized", state="complete", expanded=False)
                    full_answer = data.get("answer", "No response.")
                elif "job_id" in data:
                    job_id = data["job_id"]
                    poll_url = f"{base_url}/query/status/{job_id}"
                    result_data = None
                    max_attempts = 60
                    for attempt in range(max_attempts):
                        poll_resp = requests.get(poll_url, headers=headers, timeout=30)
                        poll_resp.raise_for_status()
                        poll_data = poll_resp.json()
                        job_status = poll_data.get("status", "UNKNOWN")
                        status.write(f"Job status: {job_status} (attempt {attempt + 1}/{max_attempts})")
                        if job_status in ("SUCCESS", "FAILURE"):
                            result_data = poll_data.get("result") or poll_data.get("error")
                            break
                        time.sleep(2)
                    if result_data is None:
                        raise RuntimeError("Polling timed out waiting for the RAG job to complete.")
                    if isinstance(result_data, dict):
                        data = result_data
                        status.update(label="Answer synthesized", state="complete", expanded=False)
                        full_answer = data.get("answer", "No response.")
                    else:
                        raise RuntimeError(f"RAG job failed: {result_data}")
                else:
                    raise RuntimeError(f"Unexpected /query response: {data}")

                for step in data.get("thought_process", []):
                    st.write(f"- {step}")

                sources = data.get("sources", [])
                if sources:
                    with st.expander("View retrieved context (sources)"):
                        for i, source in enumerate(sources):
                            preview = source[:100].replace("\n", " ") + "..."
                            with st.expander(f"Chunk {i + 1}: {preview}"):
                                st.info(source)
            except Exception as e:
                logger.error("UI-Backend connection failed: %s", e)
                status.update(label="Connection failed", state="error")
                st.error(f"Backend offline or request failed: {e}")
                st.stop()

        def _stream_answer():
            for chunk in full_answer.split(" "):
                yield chunk + " "
                time.sleep(0.01)

        st.write_stream(_stream_answer)
        st.session_state.messages.append({"role": "assistant", "content": full_answer})
        logger.info("Chat cycle completed successfully.")
