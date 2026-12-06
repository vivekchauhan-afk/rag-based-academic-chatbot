"""Streamlit frontend: conversation history (left), chat (centre), FAQ (right), query box (bottom)."""

import html
import json
from typing import Any, Dict, Optional

import httpx
import streamlit as st

import frontend_api as api
from frontend_auth import is_signed_in, is_sso_enabled
from component import (
    GUARDRAIL_MESSAGES,
    INTENT_LABELS,
    PROCESS_STEPS,
    intent_chip_html,
    render_conversation_list,
    render_downloads,
    render_faq_panel,
    render_feedback,
    render_navigation,
    render_processing,
    render_report_form,
    render_sources,
    show_footer,
    show_header,
    show_sidebar_status,
)
from config import BASE_DIR, COLLEGE_WEBSITE, PAGE_ICON, QUICK_QUESTIONS, settings


st.set_page_config(
    page_title=settings.app_title,
    page_icon=PAGE_ICON,
    layout="wide",
    initial_sidebar_state="expanded",
)

WORKSPACE_ASSISTANT = "💬 AI Assistant"


def load_css() -> None:
    """Load the NIT Kurukshetra stylesheet from the project root."""
    style_file = BASE_DIR / "style.css"
    if style_file.exists():
        st.markdown(f"<style>{style_file.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


load_css()

# Campus sign-in gate (production). Streamlit's OIDC login is configured in .streamlit/secrets.toml.
if is_sso_enabled() and not is_signed_in():
    st.markdown(
        """
        <div class="welcome-card">
            <h3>NIT Kurukshetra AI Assistant</h3>
            <p>Please sign in with your institute account to use the assistant. Your conversations,
            feedback and reports are private to your account.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.button("Sign in with campus account", type="primary", on_click=st.login)
    st.stop()


@st.cache_data(ttl=15, show_spinner=False)
def cached_health() -> Optional[Dict[str, Any]]:
    return api.fetch_health()


@st.cache_data(ttl=600, show_spinner=False)
def cached_questions() -> list:
    return api.fetch_quick_questions() or list(QUICK_QUESTIONS)


@st.cache_data(ttl=300, show_spinner=False)
def cached_updates() -> list:
    return api.fetch_updates()


# ---------------------------------------------------------------- session state

st.session_state.setdefault("active_conversation_id", None)
st.session_state.setdefault("pending_question", None)
st.session_state.setdefault("session_id", None)
if st.session_state.session_id is None:
    import uuid

    st.session_state.session_id = uuid.uuid4().hex


def select_conversation(conversation_id: str) -> None:
    st.session_state.active_conversation_id = conversation_id
    st.session_state.pending_question = None


def start_new_chat() -> None:
    st.session_state.active_conversation_id = None
    st.session_state.pending_question = None


def delete_conversation(conversation_id: str) -> None:
    try:
        api.delete_conversation(conversation_id)
        st.toast("Conversation deleted.")
    except httpx.HTTPError:
        st.toast("Could not delete the conversation.", icon="⚠️")
    if st.session_state.active_conversation_id == conversation_id:
        st.session_state.active_conversation_id = None


def queue_question(question: str) -> None:
    st.session_state.pending_question = question


# ------------------------------------------------------------ answer rendering

def render_assistant_body(content: str, payload: Dict[str, Any], message_id: Optional[int],
                          feedback_rating: Optional[str] = None, feedback_reason: str = "") -> None:
    """Render one assistant answer with citations, links, feedback and the report form.

    Used for live answers and for answers reloaded from history, so both behave identically.
    """
    if not payload.get("blocked") and payload.get("intent") in INTENT_LABELS:
        st.markdown(intent_chip_html(payload["intent"]), unsafe_allow_html=True)
    st.markdown(content)
    if payload.get("blocked"):
        st.caption(GUARDRAIL_MESSAGES.get(str(payload.get("guardrail_status")), "🛡️ This request can't be answered here."))
    elif payload.get("pii_redacted"):
        st.caption("🔒 Personal contact details were automatically masked for privacy.")

    key = str(message_id or "live")
    render_sources(payload.get("sources", []), key_prefix=f"m{key}")
    render_downloads(payload.get("downloads", []), key_prefix=f"m{key}")
    render_navigation(payload.get("navigation", []), key_prefix=f"m{key}")

    if message_id is not None:
        render_feedback(message_id, feedback_rating, feedback_reason)
        render_report_form(message_id, key=key)


def _step_for(status_text: str, current: int) -> int:
    """Map a backend status message to the step tracker (never moves backwards)."""
    text = status_text.lower()
    step = current
    if "official documents" in text or "document to download" in text:
        step = 1
    elif "website" in text or "official page" in text or "more information" in text:
        step = 2
    elif "writing" in text:
        step = 3
    return max(step, current)


def run_live_turn(question: str, history: list) -> None:
    """Stream one question: animated processing card -> streamed answer -> final rendering."""
    with st.chat_message("user"):
        st.markdown(html.escape(question))

    is_new_conversation = st.session_state.active_conversation_id is None
    with st.chat_message("assistant"):
        processing = st.empty()
        answer_slot = st.empty()
        step, label, intent = 0, f"{PROCESS_STEPS[0]}…", None
        render_processing(processing, step, label)

        streamed = ""
        final: Optional[Dict[str, Any]] = None
        try:
            for event in api.stream_chat(
                question,
                history,
                conversation_id=st.session_state.active_conversation_id,
                session_id=st.session_state.session_id,
            ):
                kind = event.get("type")
                if kind == "intent":
                    intent = str(event.get("intent") or "") or None
                    if not streamed:
                        render_processing(processing, step, label, intent)
                elif kind == "status":
                    label = str(event.get("text", label)).rstrip(".") + "…"
                    step = _step_for(label, step)
                    if not streamed:
                        render_processing(processing, step, label, intent)
                elif kind == "token":
                    if not streamed:
                        processing.empty()
                    streamed += event.get("text", "")
                    answer_slot.markdown(streamed + " ▍")
                elif kind == "replace":
                    streamed = event.get("text", "")
                    answer_slot.markdown(streamed or " ")
                elif kind == "final":
                    final = event.get("response", {})
                elif kind == "error":
                    processing.empty()
                    answer_slot.empty()
                    st.error(event.get("detail", "The service could not complete this answer."))
                    return
        except httpx.ConnectError:
            processing.empty()
            answer_slot.empty()
            st.error(
                "Could not connect to the backend service. Start it with "
                f"`py -3.12 -m uvicorn backend.main:app --host 127.0.0.1 --port {settings.backend_port}` and retry."
            )
            return
        except httpx.HTTPStatusError as exc:
            processing.empty()
            answer_slot.empty()
            detail = "Request could not be processed."
            try:
                detail = exc.response.json().get("detail", detail)
            except Exception:
                pass
            st.error(f"Service error: {detail}")
            return
        except Exception:
            processing.empty()
            answer_slot.empty()
            st.error("Unexpected error while contacting the assistant. Please retry.")
            return

        processing.empty()
        answer_slot.empty()
        if not final:
            st.error("The assistant returned no answer. Please retry.")
            return

        if final.get("conversation_id"):
            st.session_state.active_conversation_id = final["conversation_id"]
        render_assistant_body(
            final.get("answer") or "No response generated.",
            final,
            final.get("message_id"),
        )

    # A new conversation must appear in the sidebar history, which is drawn before this point.
    if is_new_conversation and final and final.get("conversation_id"):
        st.rerun()


def render_history(messages: list) -> None:
    for msg in messages:
        if msg["role"] == "user":
            with st.chat_message("user"):
                st.markdown(html.escape(msg["content"]))
        else:
            with st.chat_message("assistant"):
                render_assistant_body(
                    msg["content"],
                    msg.get("payload") or {},
                    msg["id"],
                    feedback_rating=msg.get("feedback_rating"),
                    feedback_reason=msg.get("feedback_reason") or "",
                )


def render_welcome() -> None:
    st.markdown(
        """
        <div class="welcome-card">
            <h3>Welcome 👋</h3>
            <p>Ask about the academic calendar, admissions and fees, hostels, placements,
            syllabus and exam rules, official circulars and forms, or the institute website.</p>
            <p class="welcome-hint">Answers cite official NIT Kurukshetra sources. Use
            <strong>👍 / 👎</strong> and <strong>🚩 Report</strong> under any answer to help us improve.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------- sidebar

health_data = cached_health()

with st.sidebar:
    st.title(f"{PAGE_ICON} NIT Kurukshetra")
    st.caption("Official Campus & Academic Assistant")

    mode = st.radio(
        "Choose Workspace",
        [
            WORKSPACE_ASSISTANT,
            "📥 Official Document Finder",
            "📍 Website Navigator",
            "🧮 Attendance & CGPA Tools",
        ],
    )

    if mode == WORKSPACE_ASSISTANT:
        st.button("➕ New chat", type="primary", width="stretch", on_click=start_new_chat)
        st.markdown("##### 🕘 Conversation history")
        render_conversation_list(
            api.list_conversations(),
            active_id=st.session_state.active_conversation_id,
            on_select=select_conversation,
            on_delete=delete_conversation,
        )
    st.divider()
    st.link_button("🌐 Visit nitkkr.ac.in", COLLEGE_WEBSITE, width="stretch")
    with st.expander("🔒 Privacy & account"):
        st.caption("Your conversations, feedback and reports are visible only to you.")
        if st.button("Prepare my data export", width="stretch"):
            try:
                st.session_state.export_json = json.dumps(api.export_my_data(), ensure_ascii=False, indent=2)
            except httpx.HTTPError:
                st.error("Data export is unavailable right now.")
        if st.session_state.get("export_json"):
            st.download_button(
                "⬇️ Download my data (JSON)",
                data=st.session_state.export_json,
                file_name="my-assistant-data.json",
                mime="application/json",
                width="stretch",
            )
        confirm = st.checkbox("I understand this permanently deletes my data", key="erase_confirm")
        if st.button("🗑️ Delete all my data", disabled=not confirm, width="stretch"):
            try:
                api.erase_my_data()
                st.session_state.active_conversation_id = None
                st.toast("Your data has been deleted.")
                st.rerun()
            except httpx.HTTPError:
                st.error("Could not delete your data. Please try again.")
        if is_sso_enabled():
            st.button("Sign out", on_click=st.logout, width="stretch")
    if mode != WORKSPACE_ASSISTANT:
        show_sidebar_status(health_data)


# ------------------------------------------------------------------- main area

show_header()

if mode == WORKSPACE_ASSISTANT:
    chat_col, faq_col = st.columns([3.3, 1.15], gap="large")

    with faq_col:
        render_faq_panel(cached_questions(), on_pick=queue_question, health=health_data, updates=cached_updates())

    with chat_col:
        messages = []
        active_id = st.session_state.active_conversation_id
        if active_id:
            try:
                messages = api.get_messages(active_id)
            except httpx.HTTPError:
                st.session_state.active_conversation_id = None
                st.warning("That conversation could not be loaded. Starting a new one.")
        if not messages and not st.session_state.pending_question:
            render_welcome()
        render_history(messages)

    # Chat input is placed at page level so Streamlit pins it to the bottom of the viewport.
    typed = st.chat_input("Ask about NIT Kurukshetra academics, hostels, placements, fees or forms…")
    question = typed or st.session_state.pending_question
    st.session_state.pending_question = None

    if question:
        history = messages
        with chat_col:
            run_live_turn(question.strip(), history)

elif mode == "📥 Official Document Finder":
    st.subheader("📥 Search Official NIT Kurukshetra PDFs & Circulars")
    doc_query = st.text_input("Search by document title or keyword (e.g., calendar, syllabus, hostel, placement)")
    if st.button("Search Documents", type="primary") and doc_query.strip():
        try:
            resp = api.search_downloads(doc_query.strip())
            if resp.status_code == 400:
                st.warning(resp.json().get("detail", "Query blocked by policy."))
            else:
                resp.raise_for_status()
                items = resp.json()
                if not items:
                    st.info("No matching official documents found.")
                else:
                    render_downloads(items, key_prefix="docfinder")
        except Exception as exc:
            st.error(f"Unable to query backend: {exc}")

elif mode == "📍 Website Navigator":
    st.subheader("📍 Find Official NIT Kurukshetra Website Pages")
    nav_query = st.text_input("Search website section or portal (e.g., admissions, library, administration, CSE)")
    if st.button("Find Official Pages", type="primary") and nav_query.strip():
        try:
            resp = api.search_navigation(nav_query.strip())
            if resp.status_code == 400:
                st.warning(resp.json().get("detail", "Query blocked by policy."))
            else:
                resp.raise_for_status()
                items = resp.json()
                if not items:
                    st.info("No matching official webpages found.")
                else:
                    render_navigation(items, key_prefix="navigator")
        except Exception as exc:
            st.error(f"Unable to query backend: {exc}")

elif mode == "🧮 Attendance & CGPA Tools":
    st.subheader("🧮 Student Academic Utilities")
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### Attendance Eligibility Calculator")
        attended = st.number_input("Classes Attended", min_value=0, max_value=5000, value=30)
        total = st.number_input("Total Classes Conducted", min_value=1, max_value=5000, value=45)
        required = st.slider("Required Attendance (%)", min_value=50.0, max_value=95.0, value=75.0, step=0.5)
        if st.button("Calculate Attendance", width="stretch"):
            try:
                data = api.post_tool(
                    "/api/tools/attendance",
                    {
                        "attended_classes": int(attended),
                        "total_classes": int(total),
                        "required_percentage": float(required),
                    },
                )
                if data["meets_requirement"]:
                    st.success(data["note"])
                else:
                    st.warning(data["note"])
            except Exception as exc:
                st.error(f"Calculation error: {exc}")

    with col2:
        st.markdown("#### CGPA Summary Helper")
        cgpa = st.number_input("CGPA (out of 10.0)", min_value=0.0, max_value=10.0, value=8.25, step=0.05)
        use_factor = st.checkbox("Apply conversion multiplier (from your batch ordinance)", value=False)
        factor = st.number_input("Multiplier", min_value=8.0, max_value=11.0, value=9.5, step=0.1) if use_factor else None
        if st.button("Compute CGPA Summary", width="stretch"):
            try:
                payload: Dict[str, Any] = {"cgpa": float(cgpa)}
                if factor is not None:
                    payload["conversion_factor"] = float(factor)
                data = api.post_tool("/api/tools/cgpa", payload)
                st.info(html.unescape(data["note"]))
            except Exception as exc:
                st.error(f"Calculation error: {exc}")

show_footer()
