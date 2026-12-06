"""Reusable, HTML-escaped Streamlit UI components for the NIT Kurukshetra frontend."""

import html
from typing import Any, Callable, Dict, List, Optional, Sequence

import streamlit as st

from config import APP_SUBTITLE, APP_TITLE, FOOTER
from frontend_api import stable_key, submit_feedback, submit_report

PROCESS_STEPS = [
    "Understanding your question",
    "Searching official records",
    "Checking the official website",
    "Writing the answer",
]

REPORT_CATEGORIES: Dict[str, str] = {
    "wrong_answer": "The answer is wrong",
    "outdated_information": "The information is outdated",
    "broken_link": "A link does not work",
    "missing_information": "Important information is missing",
    "offensive_or_unsafe": "The answer is offensive or unsafe",
    "other": "Something else",
}

FEEDBACK_REASONS: Dict[str, str] = {
    "": "Choose a reason (optional)",
    "incorrect": "Factually incorrect",
    "outdated": "Outdated",
    "incomplete": "Incomplete",
    "not_relevant": "Did not answer my question",
    "broken_link": "Link does not work",
    "other": "Other",
}


def show_header() -> None:
    """Render the institutional header banner without exposing internal system details."""
    st.markdown(
        f"""
        <div class="main-header">
            <h1>{html.escape(APP_TITLE)}</h1>
            <p>{html.escape(APP_SUBTITLE)} — National Institute of Technology Kurukshetra</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def show_footer() -> None:
    """Render safe institutional footer."""
    st.markdown("---")
    st.markdown(
        f'<div class="footer">{html.escape(FOOTER)}</div>',
        unsafe_allow_html=True,
    )


# ------------------------------------------------------------------ answers

def render_sources(sources: List[Dict[str, Any]], key_prefix: str = "live") -> None:
    """Render verified source citations with optional clickable links."""
    if not sources:
        return
    with st.expander(f"📄 Verified sources ({len(sources)})", expanded=False):
        for idx, src in enumerate(sources):
            title = str(src.get("title") or src.get("source") or "Unknown")
            name = html.escape(title)
            citation = src.get("citation")
            badge = f"[{int(citation)}] " if isinstance(citation, int) else ""
            details = []
            if src.get("doc_date"):
                details.append(html.escape(str(src["doc_date"])))
            if src.get("page") not in (None, ""):
                details.append(f"page {html.escape(str(src['page']))}")
            if src.get("origin") == "web":
                details.append("🌐 live website")
            detail_text = " · ".join(details)
            snippet = html.escape(str(src.get("snippet", "")))
            url = str(src.get("url") or "").strip()

            st.markdown(
                f"""
                <div class="source-box">
                    <strong>{badge}{name}</strong>{f" <small>({detail_text})</small>" if detail_text else ""}<br>
                    <small>{snippet}</small>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if url.startswith(("http://", "https://")):
                st.link_button(
                    f"🔗 Open {title[:50]}",
                    url,
                    key=f"{key_prefix}_src_{idx}_{stable_key(url)}",
                )


def render_downloads(downloads: List[Dict[str, Any]], key_prefix: str = "live") -> None:
    """Render official downloadable document links."""
    if not downloads:
        return
    st.markdown("#### 📥 Official Downloads")
    for idx, item in enumerate(downloads):
        url = str(item.get("url") or "").strip()
        filename = str(item.get("filename") or item.get("title") or "Document")
        if url.startswith(("http://", "https://")):
            st.link_button(
                f"⬇️ {filename}",
                url,
                key=f"{key_prefix}_dl_{idx}_{stable_key(url)}",
            )


def render_navigation(navigation: List[Dict[str, Any]], key_prefix: str = "live") -> None:
    """Render official NIT Kurukshetra website navigation cards."""
    if not navigation:
        return
    st.markdown("#### 📍 Official Website Navigation")
    for idx, nav in enumerate(navigation):
        section = html.escape(str(nav.get("parent_title") or "NIT Kurukshetra"))
        title = html.escape(str(nav.get("title") or "Official Page"))
        url = str(nav.get("url") or "").strip()

        st.markdown(
            f"""
            <div class="navigation-box">
                <strong>Section:</strong> {section}<br>
                <strong>Page:</strong> {title}
            </div>
            """,
            unsafe_allow_html=True,
        )
        if url.startswith(("http://", "https://")):
            st.link_button(
                f"🌐 Open {str(nav.get('title', 'Website'))[:40]}",
                url,
                key=f"{key_prefix}_nav_{idx}_{stable_key(url)}",
            )


# ------------------------------------------------------- processing feedback

INTENT_LABELS: Dict[str, str] = {
    "download": "📥 Looking for an official document",
    "navigate": "🧭 Finding the official page",
    "information": "📚 Answering from official sources",
    "calculator": "🧮 Doing the calculation",
}

# What a user sees when a request is declined; never the internal category name.
GUARDRAIL_MESSAGES: Dict[str, str] = {
    "prompt_injection": "🛡️ This request tried to change how the assistant works, so it was not processed.",
    "architecture_probe": "🛡️ Details about how the assistant is built are not shared.",
    "pii_detected": "🔒 Your message contained personal identifiers (such as Aadhaar, PAN or card numbers). "
                    "Please remove them and ask again.",
    "off_topic": "ℹ️ The assistant answers questions about NIT Kurukshetra only.",
    "unsafe_content": "🛡️ This request can't be answered here.",
    "output_leakage": "🛡️ Part of the answer was withheld by a safety check. Please rephrase your question.",
    "invalid_input": "ℹ️ The question could not be understood. Please rephrase it.",
}


def intent_chip_html(intent: Optional[str]) -> str:
    label = INTENT_LABELS.get(intent or "")
    return f'<span class="intent-chip intent-{html.escape(intent or "")}">{html.escape(label)}</span>' if label else ""


def processing_indicator(active_step: int, label: str, intent: Optional[str] = None) -> str:
    """HTML for the 'assistant is working' card: animated dots, live label, intent chip, and step tracker."""
    items = []
    for idx, step in enumerate(PROCESS_STEPS):
        state = "done" if idx < active_step else ("active" if idx == active_step else "todo")
        items.append(f'<li class="proc-step {state}"><span class="proc-dot"></span>{html.escape(step)}</li>')
    percent = max(8, min(100, int((active_step + 1) / len(PROCESS_STEPS) * 100)))
    return (
        '<div class="proc-card" role="status" aria-live="polite">'
        '<div class="proc-head">'
        '<span class="proc-dots" aria-hidden="true"><i></i><i></i><i></i></span>'
        f'<span class="proc-label">{html.escape(label)}</span>'
        f"{intent_chip_html(intent)}"
        "</div>"
        f'<ol class="proc-steps">{"".join(items)}</ol>'
        f'<div class="proc-bar"><div style="width:{percent}%"></div></div>'
        "</div>"
    )


def render_processing(placeholder, active_step: int, label: str, intent: Optional[str] = None) -> None:
    placeholder.markdown(processing_indicator(active_step, label, intent), unsafe_allow_html=True)


# ------------------------------------------------------------------ feedback

def _record_thumb(message_id: int, key: str) -> None:
    choice = st.session_state.get(key)
    if choice is None:
        return
    rating = "up" if choice == 1 else "down"
    ok = submit_feedback(message_id, rating)
    st.session_state[f"fb_saved_{message_id}"] = rating if ok else None
    if ok:
        st.toast("Thanks! Your feedback helps us improve." if rating == "up" else "Thanks. Tell us what went wrong below.")
    else:
        st.toast("Could not save feedback right now. Please try again.", icon="⚠️")


def render_feedback(message_id: Optional[int], saved_rating: Optional[str], saved_reason: str = "") -> None:
    """Thumbs up/down under an answer; a thumbs-down opens an optional reason + comment form."""
    if message_id is None:
        return
    saved_key = f"fb_saved_{message_id}"
    if saved_key not in st.session_state:
        st.session_state[saved_key] = saved_rating

    current = st.session_state[saved_key]
    cols = st.columns([1.3, 4])
    with cols[0]:
        st.feedback(
            "thumbs",
            key=f"fb_{message_id}",
            on_change=_record_thumb,
            args=(message_id, f"fb_{message_id}"),
        )
    with cols[1]:
        if current == "up":
            st.caption("Thanks for the feedback.")
        elif current == "down":
            st.caption("Thanks — we will review this answer. Add details below if you can.")

    if current == "down":
        with st.form(key=f"fb_form_{message_id}", border=False, clear_on_submit=False):
            reason = st.selectbox(
                "What was wrong?",
                options=list(FEEDBACK_REASONS.keys()),
                format_func=lambda k: FEEDBACK_REASONS[k],
                index=list(FEEDBACK_REASONS.keys()).index(saved_reason) if saved_reason in FEEDBACK_REASONS else 0,
            )
            comment = st.text_input("Details (optional, do not include personal information)", max_chars=1000)
            if st.form_submit_button("Send details"):
                if submit_feedback(message_id, "down", reason, comment):
                    st.toast("Details saved. Thank you!")
                else:
                    st.toast("Could not save details. Please try again.", icon="⚠️")


def render_report_form(message_id: Optional[int], key: str, title: str = "🚩 Report a problem with this answer") -> None:
    """Structured problem report: category, description, and a link to the answer it concerns."""
    with st.expander(title, expanded=False):
        with st.form(key=f"report_{key}", clear_on_submit=True, border=False):
            category = st.selectbox(
                "Type of problem",
                options=list(REPORT_CATEGORIES.keys()),
                format_func=lambda k: REPORT_CATEGORIES[k],
            )
            description = st.text_area(
                "Describe the problem (at least 10 characters)",
                placeholder="For example: the hostel fee shown is for 2019, the current circular says ...",
                max_chars=1500,
            )
            st.caption("Please do not include personal details such as phone numbers or e-mail addresses.")
            submitted = st.form_submit_button("Submit report", type="primary")
        if submitted:
            if len(description.strip()) < 10:
                st.warning("Please describe the problem in at least 10 characters.")
                return
            report_id = submit_report(category, description.strip(), message_id)
            if report_id:
                st.success(f"Thank you. Report #{report_id} has been recorded for review.")
            else:
                st.error("We could not record your report. Please try again shortly.")


# ----------------------------------------------------------- side panels

def render_conversation_list(
    conversations: Sequence[Dict[str, Any]],
    active_id: Optional[str],
    on_select: Callable[[str], None],
    on_delete: Callable[[str], None],
) -> None:
    """Left sidebar chat history: one row per conversation with a delete control."""
    if not conversations:
        st.caption("No conversations yet. Ask a question to start one.")
        return
    for conv in conversations:
        cid = conv["id"]
        is_active = cid == active_id
        title = conv.get("title") or "Conversation"
        label = title if len(title) <= 34 else title[:33] + "…"
        name_col, del_col = st.columns([6, 1], vertical_alignment="center")
        with name_col:
            st.button(
                label,
                key=f"conv_{cid}",
                type="primary" if is_active else "tertiary",
                width="stretch",
                on_click=on_select,
                args=(cid,),
                help=title,
            )
        with del_col:
            st.button("✕", key=f"del_{cid}", type="tertiary", help="Delete this conversation", on_click=on_delete, args=(cid,))


def render_updates(updates: Sequence[Dict[str, Any]]) -> None:
    """'What's new': documents recently added or changed on the official website."""
    rows = []
    for item in list(updates)[:5]:
        url = str(item.get("url") or "")
        if not url.startswith(("https://", "http://")):
            continue
        tag = '<span class="new-tag">New</span>' if item.get("kind") == "new" else '<span class="upd-tag">Updated</span>'
        rows.append(
            f'<li><a href="{html.escape(url, quote=True)}" target="_blank" rel="noopener noreferrer">'
            f'{html.escape(str(item.get("title") or url))}</a>{tag}</li>'
        )
    if rows:
        st.markdown("#### ✨ What's new")
        st.markdown(f'<ul class="whats-new">{"".join(rows)}</ul>', unsafe_allow_html=True)


def render_faq_panel(questions: Sequence[str], on_pick: Callable[[str], None], health: Optional[Dict[str, Any]],
                     updates: Sequence[Dict[str, Any]] = ()) -> None:
    """Right-hand panel: one-click frequent questions, recent website updates and knowledge-base status."""
    st.markdown("#### ❓ Frequently asked")
    st.caption("Tap a question to ask it in the chat.")
    for idx, question in enumerate(questions):
        st.button(question, key=f"faq_{idx}", width="stretch", on_click=on_pick, args=(question,))

    render_updates(updates)

    st.markdown("#### 📊 Knowledge base")
    if not health:
        st.warning("Assistant service is unreachable.")
    else:
        if health.get("status") == "ok":
            st.success("Service online", icon="✅")
        else:
            st.warning("Service degraded: index not loaded", icon="⚠️")
        st.markdown(
            f"""
            <div class="kb-stats">
                <div><strong>{int(health.get('indexed_chunks', 0)):,}</strong><span>passages</span></div>
                <div><strong>{int(health.get('downloadable_files', 0)):,}</strong><span>PDFs</span></div>
                <div><strong>{int(health.get('navigation_pages', 0)):,}</strong><span>web pages</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with st.expander("💬 Report a general issue"):
        render_report_form(None, key="general", title="Describe the issue")


def show_sidebar_status(health_data: Optional[Dict[str, Any]]) -> None:
    """Public-safe knowledge base readiness stats in the sidebar (used by the non-chat workspaces)."""
    st.sidebar.markdown("## 📊 Campus Knowledge Base")
    if not health_data:
        st.sidebar.warning("Backend API is currently unreachable. Start FastAPI first.")
        return

    status = health_data.get("status", "degraded")
    if status == "ok":
        st.sidebar.success("Service Online")
    else:
        st.sidebar.warning("Service Degraded (Knowledge base index not loaded)")

    st.sidebar.info(
        f"**Institute:** {health_data.get('institute', 'NIT Kurukshetra')}\n\n"
        f"**Indexed Passages:** {health_data.get('indexed_chunks', 0):,}\n\n"
        f"**Official PDFs:** {health_data.get('downloadable_files', 0):,}\n\n"
        f"**Website Pages:** {health_data.get('navigation_pages', 0):,}"
    )
