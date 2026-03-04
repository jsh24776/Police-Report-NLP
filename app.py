import json
import os
import time
import streamlit as st

from pipeline import run_pipeline
from json_utils import extract_json
from model_client import chat
from prompts import QA_SYSTEM
from retriever import chunk_text, format_chunks_for_prompt, retrieve_chunks


def _normalize_api_key(key: str) -> str:
    k = (key or "").strip()
    if len(k) >= 2 and ((k[0] == '"' and k[-1] == '"') or (k[0] == "'" and k[-1] == "'")):
        k = k[1:-1].strip()
    return k


def _mask_key(key: str) -> str:
    k = (key or "").strip()
    if not k:
        return "(missing)"
    if len(k) <= 12:
        return k[:3] + "..." + k[-2:]
    return k[:6] + "..." + k[-4:]


def _parse_rate_limited_seconds(err: str) -> float | None:
    s = (err or "").strip()
    if not s:
        return None
    s_l = s.lower()
    if "rate_limited:" in s_l:
        try:
            raw = s.split(":", 1)[1].strip()
            return float(raw)
        except Exception:
            return None
    if "rate_limited" in s_l:
        return 0.0
    return None


@st.cache_data(show_spinner=False, ttl=60 * 60, max_entries=256)
def _cached_chat_json_response(
    *,
    provider: str,
    model: str,
    base_url: str,
    system_prompt: str,
    user_prompt: str,
    json_mode: bool = True,
) -> str:
    return chat(
        provider=provider,  # type: ignore[arg-type]
        model=model,
        base_url=base_url,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.0,
        top_p=0.9,
        max_tokens=1024,  # FIX: was None (unlimited but effectively short). 1024 gives room for detailed answers.
        json_mode=json_mode,
    )


# Allow Streamlit secrets to provide the key without hardcoding.
# Users can set `.streamlit/secrets.toml` with: GROQ_API_KEY="gsk_..."
GROQ_KEY_SOURCE = "missing"
try:
    env_key = _normalize_api_key(os.getenv("GROQ_API_KEY", ""))
    if env_key:
        os.environ["GROQ_API_KEY"] = env_key
        GROQ_KEY_SOURCE = "env"
    elif "GROQ_API_KEY" in st.secrets:
        os.environ["GROQ_API_KEY"] = _normalize_api_key(str(st.secrets["GROQ_API_KEY"]))
        GROQ_KEY_SOURCE = "secrets"

    # Allow secrets.toml to configure Groq defaults when env vars are not set.
    # (Useful when users prefer secrets.toml instead of environment variables.)
    for k in ["GROQ_MODEL", "GROQ_BASE_URL", "GROQ_TIMEOUT_S", "GROQ_MAX_RETRIES", "JSON_PARSE_RETRY"]:
        if not os.getenv(k) and k in st.secrets:
            os.environ[k] = str(st.secrets[k]).strip()
except Exception:
    pass

# --- PAGE SETUP ---
st.set_page_config(page_title="Police Report NLP", page_icon="???", layout="wide")

# --- AI SUMMARY STYLE (RIGHT PANEL ONLY) ---
st.markdown(
    """
<style>
:root {
  --card: #ffffff;
  --ink: #1b1b1b;
  --muted: #6b6b6b;
  --accent: #2f5f4a;
  --accent-2: #a45a2a;
  --border: #e6e2d8;
}

.section-title {
  font-size: 1.05rem;
  font-weight: 700;
  letter-spacing: 0.02em;
  text-transform: uppercase;
  color: var(--muted);
  margin: 0 0 0.75rem 0;
}

.card {
  background: var(--card);
  border: 1px solid var(--border);
  border-radius: 14px;
  padding: 1rem 1.25rem;
  box-shadow: 0 1px 0 rgba(0,0,0,0.03);
}

.card h3 {
  margin: 0 0 0.3rem 0;
  font-size: 1rem;
  color: var(--muted);
  font-weight: 600;
}

.card p {
  margin: 0;
  font-size: 1.1rem;
  font-weight: 700;
  color: var(--ink);
}

.badge {
  display: inline-block;
  padding: 0.2rem 0.6rem;
  border-radius: 999px;
  font-size: 0.85rem;
  font-weight: 700;
  background: #edf2ee;
  color: var(--accent);
  border: 1px solid #d7e3db;
}

.badge.warn {
  background: #f8efe7;
  color: var(--accent-2);
  border: 1px solid #edd9c6;
}

.list-pill {
  display: inline-block;
  margin: 0.25rem 0.3rem 0 0;
  padding: 0.25rem 0.6rem;
  border-radius: 999px;
  font-size: 0.85rem;
  background: #f1f0eb;
  border: 1px solid var(--border);
  color: var(--ink);
}

.muted {
  color: var(--muted);
}

.ai-summary-divider {
  border: none;
  border-top: 1px solid var(--border);
  margin: 1.25rem 0;
}
</style>
""",
    unsafe_allow_html=True,
)

# --- INITIALIZE SESSION STATE ---
if "summary_result" not in st.session_state:
    st.session_state["summary_result"] = None
if "context" not in st.session_state:
    st.session_state["context"] = None
if "messages" not in st.session_state:
    st.session_state["messages"] = []
if "report_chunks" not in st.session_state:
    st.session_state["report_chunks"] = []

# --- HELPERS ---
def as_list(value):
    if isinstance(value, list):
        items = []
        for v in value:
            if isinstance(v, dict):
                name = v.get("name") if "name" in v else None
                items.append(name or json.dumps(v, ensure_ascii=True))
            else:
                items.append(str(v))
        return items
    if value is None:
        return []
    return [str(value)]


def render_pills(items):
    if not items:
        st.markdown('<span class="muted">Not stated in the report.</span>', unsafe_allow_html=True)
        return
    pills = "".join([f'<span class="list-pill">{item}</span>' for item in items])
    st.markdown(pills, unsafe_allow_html=True)


def decode_uploaded_text(uploaded_file) -> str:
    raw = uploaded_file.read()
    for encoding in ("utf-8", "cp1252", "latin-1"):
        try:
            text = raw.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    else:
        text = raw.decode("utf-8", errors="replace")

    # Fix common mojibake (smart quotes / apostrophes) if present.
    try:
        if "â€" in text or "Ã" in text:
            fixed = text.encode("latin-1", errors="ignore").decode("utf-8", errors="ignore")
            if fixed:
                text = fixed
    except Exception:
        pass
    return text


def format_structured_answer(payload: dict) -> str:
    answer = payload.get("answer", "Not stated in the report.")
    if isinstance(answer, list):
        answer = " ".join(str(x) for x in answer if str(x).strip())
    elif not isinstance(answer, str):
        answer = str(answer)
    answer = " ".join(answer.split()).strip()
    if not answer:
        answer = "NOT STATED IN REPORT."
    chunk_ids = payload.get("evidence_chunk_ids", [])
    if not isinstance(chunk_ids, list):
        chunk_ids = []
    uncertainties = payload.get("uncertainties", [])
    if not isinstance(uncertainties, list):
        uncertainties = []
    confidence = payload.get("confidence_0_100", "NOT STATED")

    return (
        f"**Answer**\n{answer}\n\n"
        f"**Evidence Chunk IDs**\n{', '.join(chunk_ids) if chunk_ids else 'NOT STATED'}\n\n"
        f"**Uncertainties**\n"
        f"{'; '.join(uncertainties) if uncertainties else 'None stated'}\n\n"
        f"**Confidence (0-100)**\n{confidence}"
    )


# --- SIDEBAR ---
with st.sidebar:
    st.title("Settings")

    provider_label = st.selectbox("Inference provider", ["Groq (hosted)", "Ollama (local)"])
    provider = "groq" if provider_label.startswith("Groq") else "ollama"

    if provider == "groq":
        model = st.text_input("Groq model", value=os.getenv("GROQ_MODEL", "llama-3.1-8b-instant"))
        key_present = bool(os.getenv("GROQ_API_KEY"))
        st.caption("Authentication")
        groq_key_input = st.text_input(
            "Groq API key (optional if env/secrets set)",
            value="",
            type="password",
            help="Preferred: set GROQ_API_KEY in your environment. Optionally paste it here for this session only.",
        )
        if groq_key_input.strip():
            os.environ["GROQ_API_KEY"] = _normalize_api_key(groq_key_input)
            st.session_state["groq_key_source"] = "sidebar"
            key_present = True
        st.write("Groq key status: " + ("Detected" if key_present else "Missing"))
        if not key_present:
            st.warning(
                "Groq provider selected but GROQ_API_KEY is not available to the Streamlit process. "
                "Set it in the same terminal BEFORE starting Streamlit, or add it to `.streamlit/secrets.toml`."
            )
        with st.expander("Diagnostics (Groq)", expanded=False):
            active_key = _normalize_api_key(os.getenv("GROQ_API_KEY", ""))
            active_source = st.session_state.get("groq_key_source", GROQ_KEY_SOURCE)
            st.write(f"GROQ_API_KEY source: {active_source}")
            st.write(f"GROQ_API_KEY preview: {_mask_key(active_key)}")
            st.write(f"GROQ_API_KEY length: {len(active_key)}")
            if active_key and "REPLACE_ME" in active_key:
                st.error("Your GROQ_API_KEY is still the placeholder value. Update env var or `.streamlit/secrets.toml`.")
            if active_key and not active_key.startswith("gsk_"):
                st.warning("GROQ_API_KEY does not start with `gsk_`. Double-check for copied quotes/spaces.")
        with st.expander("Advanced (Groq)", expanded=False):
            base_url = st.text_input(
                "Groq base URL",
                value=os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1"),
            )
    else:
        model = st.text_input("Ollama model", value=os.getenv("OLLAMA_MODEL", "mistral:7b-instruct-q4_0"))
        base_url = st.text_input("Ollama base URL (inference)", value=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"))
        st.info("Ensure Ollama is running locally before processing reports.")

    st.caption("Retrieval embeddings (optional, Ollama only)")
    embedding_model = st.text_input("Embedding model", value="")
    embedding_base_url = st.text_input("Ollama base URL (embeddings)", value=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"))
    if st.button("Clear All Data"):
        st.session_state.summary_result = None
        st.session_state.context = None
        st.session_state.messages = []
        st.session_state.report_chunks = []
        st.rerun()

# --- MAIN UI ---
st.title("Police Report Summarizer")
st.write("Extracting structured intelligence from raw narratives.")

uploaded_file = st.file_uploader("Upload Incident Report (.txt)", type="txt")

if uploaded_file:
    report_text = decode_uploaded_text(uploaded_file)

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Raw Report")
        st.text_area("Original Text", report_text, height=400)

    with col2:
        st.subheader("AI Summary")

        if st.button("Process Report"):
            with st.spinner("Analyzing..."):
                try:
                    if provider == "groq" and not os.getenv("GROQ_API_KEY"):
                        raise RuntimeError(
                            "GROQ_API_KEY is not set for this Streamlit process. "
                            "Stop Streamlit, set the env var in the same terminal, and restart; "
                            "or add it to `.streamlit/secrets.toml`."
                        )
                    result = run_pipeline(
                        report_text,
                        provider=provider,
                        model=model,
                        base_url=base_url,
                        use_cache=True,
                        embedding_model=embedding_model,
                        embedding_base_url=embedding_base_url,
                    )
                    st.session_state["summary_result"] = result
                    st.session_state["context"] = result.get("condensed_summary") or report_text
                    st.session_state["report_chunks"] = chunk_text(report_text)
                except Exception as e:
                    st.error(f"Error: {e}")

        if st.session_state["summary_result"]:
            data = st.session_state["summary_result"]
            trusted = data.get("trusted_output") or {}

            # Top line badges
            incident = trusted.get("incident_type") or "Unknown"
            outcome = trusted.get("case_status") or "Unknown"
            st.markdown(
                f'<span class="badge">{incident}</span> <span class="badge warn">{outcome}</span>',
                unsafe_allow_html=True,
            )
            st.markdown('<hr class="ai-summary-divider" />', unsafe_allow_html=True)

            # Key facts cards
            c1, c2, c3 = st.columns(3)
            with c1:
                st.markdown(
                    f'<div class="card"><h3>Date & Time</h3><p>{trusted.get("date_time") or "Unknown"}</p></div>',
                    unsafe_allow_html=True,
                )
            with c2:
                st.markdown(
                    f'<div class="card"><h3>Location</h3><p>{trusted.get("location") or "Unknown"}</p></div>',
                    unsafe_allow_html=True,
                )
            with c3:
                parties_count = len(as_list(trusted.get("suspect_information")))
                st.markdown(
                    f'<div class="card"><h3>Involved Parties</h3><p>{parties_count}</p></div>',
                    unsafe_allow_html=True,
                )

            st.markdown('<hr class="ai-summary-divider" />', unsafe_allow_html=True)

            tabs = st.tabs(["Condensed Brief", "Key Entities", "Evidence", "Validation", "Raw JSON"])

            with tabs[0]:
                st.markdown('<div class="section-title">Condensed Summary</div>', unsafe_allow_html=True)
                st.write(data.get("condensed_summary") or "Not stated in the report.")

            with tabs[1]:
                st.markdown('<div class="section-title">Suspects</div>', unsafe_allow_html=True)
                render_pills(as_list(trusted.get("suspect_information")))
                st.markdown('<div class="section-title">Victims</div>', unsafe_allow_html=True)
                render_pills(as_list(trusted.get("victims")))
                st.markdown('<div class="section-title">Witnesses</div>', unsafe_allow_html=True)
                render_pills(as_list(trusted.get("witnesses")))

            with tabs[2]:
                st.markdown('<div class="section-title">Evidence</div>', unsafe_allow_html=True)
                render_pills(as_list(trusted.get("evidence")))
                st.markdown('<div class="section-title">Weapons</div>', unsafe_allow_html=True)
                render_pills(as_list(trusted.get("weapon_used")))

            with tabs[3]:
                st.markdown('<div class="section-title">Validation</div>', unsafe_allow_html=True)
                st.json(data.get("validation") or {})

            with tabs[4]:
                st.json(data)

    # --- CHATBOT SECTION ---
    st.divider()
    st.subheader("Follow-up Inquiry")

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    if prompt := st.chat_input("Ask a specific question about this case:"):
        if not st.session_state["context"]:
            st.error("Please process a report first!")
        else:
            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)

            with st.chat_message("assistant"):
                try:
                    retrieved = retrieve_chunks(
                        query=prompt,
                        chunks=st.session_state.get("report_chunks") or [],
                        top_k=8,  # FIX: was 6, increased so timeline/suspect questions get full context
                        include_neighbors=True,
                        embedding_model=embedding_model or None,
                        base_url=embedding_base_url if embedding_model else None,
                    )
                    chunk_context = format_chunks_for_prompt(retrieved)
                    with st.expander("Retrieved Chunks (debug)", expanded=False):
                        st.text(chunk_context)
                    system_prompt = (
                        f"{QA_SYSTEM} "
                        "Return JSON only with keys: answer, evidence_chunk_ids, "
                        "uncertainties, confidence_0_100."
                    )
                    user_prompt = (
                        f"Retrieved chunks:\n{chunk_context}\n\n"
                        f"Question: {prompt}\n\n"
                        "Rules:\n"
                        "- evidence_chunk_ids must be an array like [\"C001\", \"C003\"].\n"
                        "- If unsupported, answer exactly: NOT STATED IN REPORT.\n"
                    )

                    def _do_chat() -> str:
                        return _cached_chat_json_response(
                            provider=provider,
                            model=model,
                            base_url=base_url,
                            system_prompt=system_prompt,
                            user_prompt=user_prompt,
                            json_mode=True,
                        )

                    try:
                        response = _do_chat()
                    except Exception as e:
                        err_s = str(e).lower()
                        if "failed_generation" in err_s or "failed to generate json" in err_s:
                            # Groq sometimes returns 400 when strict JSON mode cannot be satisfied.
                            # Retry once without response_format/json_mode enforcement and parse best-effort.
                            response = _cached_chat_json_response(
                                provider=provider,
                                model=model,
                                base_url=base_url,
                                system_prompt=system_prompt,
                                user_prompt=user_prompt,
                                json_mode=False,
                            )
                        else:
                            wait_s = _parse_rate_limited_seconds(str(e))
                            if wait_s is not None:
                                wait_s = max(0.0, min(60.0, wait_s))
                                if wait_s > 0:
                                    st.warning(
                                        f"Groq rate limited this request. Waiting {int(wait_s)}s and retrying once..."
                                    )
                                    time.sleep(wait_s + 0.5)
                                    response = _do_chat()
                                else:
                                    st.warning("Groq rate limited this request. Please wait a moment and try again.")
                                    raise
                            else:
                                raise
                    try:
                        structured = extract_json(response)
                    except ValueError:
                        structured = {
                            "answer": "NOT STATED IN REPORT.",
                            "evidence_chunk_ids": [],
                            "uncertainties": ["Model returned invalid JSON."],
                            "confidence_0_100": 0,
                        }
                    rendered = format_structured_answer(structured)
                    st.markdown(rendered)
                    st.session_state.messages.append({"role": "assistant", "content": rendered})
                except Exception as e:
                    wait_s = _parse_rate_limited_seconds(str(e))
                    if wait_s is not None:
                        msg = f"Chat Error: rate limited by Groq"
                        if wait_s and wait_s > 0:
                            msg += f" (retry after ~{int(wait_s)}s)"
                        msg += ". Try again in a moment or increase `GROQ_MAX_RETRIES` in `.streamlit/secrets.toml`."
                        st.error(msg)
                    else:
                        st.error(f"Chat Error: {e}")