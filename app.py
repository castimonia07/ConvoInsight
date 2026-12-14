"""
ConvoInsight - AI-Powered Meeting & Video Intelligence Assistant (Streamlit UI)
Run with:  streamlit run app.py

Presentation layer only. The backend (run_pipeline, RAG, transcription,
summarisation, extraction) is called exactly as before and is never modified.

Assumes your pipeline file is main.py (the one containing run_pipeline).
If it has a different name, change the import below.
"""
import copy
import html
import os
import re
import tempfile
import time
from datetime import datetime

import streamlit as st

from main import run_pipeline
from core.rag_engine import ask_question

esc = html.escape

# ------------------------------------------------------------------ #
# Page config & styling
# ------------------------------------------------------------------ #
st.set_page_config(
    page_title="ConvoInsight",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    /* ---------- Layout ---------- */
    /* top padding clears Streamlit's fixed header so nothing gets clipped */
    .block-container {padding-top: 4.5rem; padding-bottom: 5rem; max-width: 1080px;}
    #MainMenu, footer {visibility: hidden;}
    div[data-testid="stVerticalBlockBorderWrapper"] {border-radius: 14px;}
    .stButton > button, .stDownloadButton > button {border-radius: 10px;}

    /* ---------- Hero ---------- */
    .hero {
        padding: 1.1rem 1.4rem;
        border-radius: 14px;
        border: 1px solid rgba(129,140,248,.28);
        background: linear-gradient(135deg, rgba(99,102,241,.16), rgba(139,92,246,.07) 60%, rgba(128,128,128,.04));
        margin-bottom: 1.1rem;
    }
    .hero-kicker {
        font-size: .7rem; letter-spacing: .09em; text-transform: uppercase;
        opacity: .6; margin-bottom: .25rem;
    }
    .hero-title {
        font-size: 1.4rem; font-weight: 650; line-height: 1.3;
        display: -webkit-box; -webkit-line-clamp: 2; -webkit-box-orient: vertical;
        overflow: hidden; word-break: break-word;
    }
    .hero-sub {font-size: .95rem; opacity: .75; margin-top: .35rem; line-height: 1.5;}
    .hero-meta {
        margin-top: .45rem; font-size: .78rem; opacity: .6;
        white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
    }

    /* ---------- Stat pills ---------- */
    .stat-row {display: flex; gap: .6rem; flex-wrap: wrap; margin-bottom: 1rem;}
    .stat {
        display: flex; align-items: baseline; gap: .45rem;
        padding: .4rem .85rem; border-radius: 999px; font-size: .8rem;
        border: 1px solid rgba(128,128,128,.25); background: rgba(128,128,128,.06);
    }
    .stat-v {font-weight: 650; font-size: .95rem;}
    .stat-l {opacity: .65;}

    /* ---------- Cards ---------- */
    .card {
        border: 1px solid rgba(128,128,128,.25); border-radius: 14px;
        padding: 1rem 1.2rem; background: rgba(128,128,128,.05); height: 100%;
    }
    .card .card-t {font-weight: 600; margin-bottom: .25rem;}
    .card .card-d {font-size: .88rem; opacity: .7; line-height: 1.5;}

    .sc-head {display: flex; align-items: center; justify-content: space-between; margin-bottom: .4rem;}
    .sc-title {font-weight: 600; font-size: .95rem;}
    .sc-label {font-size: .7rem; letter-spacing: .09em; text-transform: uppercase; opacity: .6;}
    .sc-badge {
        font-size: .72rem; padding: .1rem .55rem; border-radius: 999px;
        background: rgba(99,102,241,.18); border: 1px solid rgba(99,102,241,.35);
    }
    .sc-badge.muted {background: rgba(128,128,128,.12); border-color: rgba(128,128,128,.3); opacity: .8;}

    /* Summary card is visually dominant */
    div[data-testid="stVerticalBlockBorderWrapper"]:has(.summary-marker) {
        border-left: 3px solid rgba(129,140,248,.8);
    }
    div[data-testid="stVerticalBlockBorderWrapper"]:has(.summary-marker) p,
    div[data-testid="stVerticalBlockBorderWrapper"]:has(.summary-marker) li {
        font-size: 1.03rem; line-height: 1.75;
    }

    /* Empty states */
    .empty {text-align: center; padding: 1.3rem .8rem; opacity: .85;}
    .empty-title {font-weight: 600; font-size: .92rem;}
    .empty-hint {font-size: .8rem; opacity: .65; margin-top: .25rem;}

    /* Page headers */
    .page-title {font-size: 1.25rem; font-weight: 650; margin: 0;}
    .page-sub {font-size: .85rem; opacity: .65; margin: .15rem 0 .9rem;}

    /* ---------- Transcript ---------- */
    .tx p {margin: 0 0 .85rem 0; line-height: 1.75; font-size: .95rem;}
    .tx mark {background: rgba(250,204,21,.35); color: inherit; padding: 0 .15rem; border-radius: 3px;}

    /* ---------- Sidebar ---------- */
    .side-brand {font-weight: 700; font-size: 1.05rem;}
    .side-sub {font-size: .78rem; opacity: .65; line-height: 1.4;}
    .side-label {
        font-size: .7rem; letter-spacing: .09em; text-transform: uppercase;
        opacity: .55; margin: .9rem 0 .3rem;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] {gap: .15rem;}
    section[data-testid="stSidebar"] div[role="radiogroup"] > label {
        padding: .45rem .7rem; border-radius: 10px; margin: 0; width: 100%;
        border: 1px solid transparent;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] > label:hover {background: rgba(128,128,128,.10);}
    section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) {
        background: rgba(99,102,241,.16); border-color: rgba(99,102,241,.35);
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] > label > div:first-of-type {display: none;}
    .st-key-start_over button {
        border-color: rgba(239,68,68,.5) !important; color: #f87171 !important;
    }
    .st-key-start_over button:hover {background: rgba(239,68,68,.10) !important;}

    /* ---------- Chat ---------- */
    [data-testid="stChatMessage"] {
        border-radius: 14px; padding: .85rem 1rem; margin-bottom: .5rem; background: transparent;
    }
    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
        background: rgba(128,128,128,.09);
    }
    [data-testid="stChatInput"] {border-radius: 16px;}
    .chat-empty {text-align: center; padding: 2.2rem 1rem 1.1rem;}
    .chat-empty .t {font-size: 1.25rem; font-weight: 650;}
    .chat-empty .s {font-size: .88rem; opacity: .65; margin-top: .3rem;}

    /* ---------- Responsive ---------- */
    @media (max-width: 640px) {
        .block-container {padding-left: 1rem; padding-right: 1rem;}
        .hero-title {font-size: 1.15rem;}
        .hero {padding: .9rem 1rem;}
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ------------------------------------------------------------------ #
# Session state
# ------------------------------------------------------------------ #
DEFAULTS = {
    "result": None,        # raw output of run_pipeline (never modified)
    "meeting_id": None,    # ID of the currently active meeting
    "messages": [],        # chat history [{"role":..., "content":...}]
    "source_label": None,
    "processed_at": None,
    "pending_prompt": None,
    "seek_to_seconds": 0,
}

# Deep-copy defaults so mutable values such as the messages list are not shared.
for _key, _value in DEFAULTS.items():
    st.session_state.setdefault(_key, copy.deepcopy(_value))


def reset_session():
    """Reset all session data, including the active meeting and chat history."""
    for key, value in DEFAULTS.items():
        st.session_state[key] = copy.deepcopy(value)


# ------------------------------------------------------------------ #
# Text helpers (presentation only - the raw result is never mutated)
# ------------------------------------------------------------------ #
_BULLET_RE = re.compile(r"^(?:[-*•]|\d+[.)])\s+")
_EMPTY_WORDS = {"", "none", "n/a", "na", "nil", "null", "no", "nothing"}
_EMPTY_KEYWORDS = ("action item", "decision", "question", "found", "identified",
                   "mentioned", "discussed", "applicable", "noted", "extracted")


def clean_markdown_text(text) -> str:
    """Strip Markdown formatting characters and collapse whitespace.
    Used for single-line plain text such as titles."""
    if text is None:
        return ""
    s = str(text)
    s = re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", s)              # links / images
    s = re.sub(r"^\s{0,3}#{1,6}\s*", "", s, flags=re.M)           # headings
    s = re.sub(r"(\*\*|__)(.+?)\1", r"\2", s, flags=re.S)         # bold
    s = re.sub(r"(?<![\w*])\*(?=\S)(.+?)(?<=\S)\*(?![\w*])", r"\1", s)  # italics
    s = s.replace("`", "").replace("**", "")
    s = re.sub(r"\s+", " ", s).strip().strip("*_ ").strip()
    if len(s) > 1 and s[0] in "\"'“‘" and s[-1] in "\"'”’":
        s = s[1:-1].strip()
    return s


def coerce_text(value) -> str:
    """Turn whatever the backend returned into a plain string."""
    if value is None:
        return ""
    content = getattr(value, "content", None)
    if isinstance(content, str):
        return content
    if isinstance(value, (list, tuple)):
        return "\n".join(f"- {str(v).strip()}" for v in value if str(v).strip())
    return str(value)


def is_empty_value(text: str) -> bool:
    """True when the backend text means 'nothing found' (e.g. 'None')."""
    probe = clean_markdown_text(text).lower().strip(" .-•:;")
    if probe in _EMPTY_WORDS:
        return True
    single_line = "\n" not in text.strip()
    if single_line and len(probe) <= 100 and re.match(r"^(there (are|were|is|was) )?(no|none)\b", probe):
        return any(k in probe for k in _EMPTY_KEYWORDS)
    return False


def count_items(text: str) -> int:
    lines = [ln for ln in text.splitlines() if ln.strip()]
    bullets = [ln for ln in lines if _BULLET_RE.match(ln)]
    return len(bullets) if bullets else len(lines)


def strip_summary_heading(summary: str) -> str:
    """Drop a redundant leading 'Meeting Summary' style heading line."""
    lines = summary.strip().splitlines()
    while lines and not lines[0].strip():
        lines.pop(0)
    if lines:
        first = clean_markdown_text(lines[0]).lower().rstrip(":").strip()
        if first in {"meeting summary", "summary", "video summary", "executive summary"}:
            rest = "\n".join(lines[1:]).strip()
            return rest or summary.strip()
    return summary.strip()


def to_display_markdown(text: str) -> str:
    """Display-only tweak: turn '•' bullets into Markdown list items."""
    return re.sub(r"^(\s*)•\s+", r"\1- ", text, flags=re.M)


def truncate_middle(text, limit: int = 64) -> str:
    text = str(text or "")
    if len(text) <= limit:
        return text
    keep = limit - 1
    head = keep * 2 // 3
    return text[:head] + "…" + text[-(keep - head):]


def stream_text(text: str, delay: float = 0.012):
    """Yield text word by word for a typing effect."""
    for word in text.split(" "):
        yield word + " "
        time.sleep(delay)


# ------------------------------------------------------------------ #
# Timestamp citations & original media player
# ------------------------------------------------------------------ #
TIMESTAMP_RE = re.compile(
    r"\[(\d{2}):(\d{2}):(\d{2})\s*[–—-]\s*"
    r"(\d{2}):(\d{2}):(\d{2})\]"
)


def timestamp_to_seconds(hours, minutes, seconds):
    """Convert HH:MM:SS into total seconds."""
    return int(hours) * 3600 + int(minutes) * 60 + int(seconds)


def render_answer_with_timestamps(text: str, message_index: int):
    """Render assistant text with clickable timestamp citation buttons."""
    cursor = 0
    citation_index = 0

    for match in TIMESTAMP_RE.finditer(text):
        before = text[cursor:match.start()]
        if before:
            st.markdown(before)

        sh, sm, ss, eh, em, es = match.groups()
        start_seconds = timestamp_to_seconds(sh, sm, ss)
        citation = f"{sh}:{sm}:{ss}–{eh}:{em}:{es}"

        if st.button(
            f"▶ {citation}",
            key=f"timestamp_{message_index}_{citation_index}",
            help=f"Play recording from {sh}:{sm}:{ss}",
        ):
            st.session_state.seek_to_seconds = start_seconds
            st.rerun()

        cursor = match.end()
        citation_index += 1

    remainder = text[cursor:]
    if remainder:
        st.markdown(remainder)


def render_media_player(result: dict):
    """Display original media and request playback from the selected timestamp."""
    source = result.get("source")
    if not source:
        st.warning("Original media source is unavailable.")
        return

    source = str(source)
    seek_time = max(0, int(st.session_state.seek_to_seconds or 0))
    extension = os.path.splitext(source.split("?", 1)[0])[1].lower()

    st.markdown("### Original Recording")

    try:
        if extension in {".mp3", ".wav", ".m4a"}:
            st.audio(source, start_time=seek_time)
        else:
            st.video(source, start_time=seek_time)

        if seek_time:
            st.caption(
                "Playback start requested: "
                f"{seek_time // 3600:02d}:"
                f"{(seek_time % 3600) // 60:02d}:"
                f"{seek_time % 60:02d}"
            )
    except Exception as exc:
        st.error(f"Unable to load the original recording: {exc}")


SECTION_META = {
    "action_items": {
        "label": "Action Items",
        "subtitle": "Tasks and follow-ups mentioned in the video.",
        "empty": "No action items found",
        "hint": "Nothing in this recording was identified as a task or follow-up.",
    },
    "decisions": {
        "label": "Decisions",
        "subtitle": "Conclusions and agreements reached.",
        "empty": "No decisions found",
        "hint": "No clear decisions were identified in this recording.",
    },
    "questions": {
        "label": "Open Questions",
        "subtitle": "Questions raised that were left unanswered.",
        "empty": "No open questions found",
        "hint": "No unresolved questions were identified in this recording.",
    },
}


def prepare_view(result: dict) -> dict:
    """Build ONE normalised, display-ready view of the result.
    Every section (Overview, detail pages, report) reads from this view,
    which guarantees consistent rendering."""
    transcript = coerce_text(result.get("transcript"))
    view = {
        "title": clean_markdown_text(result.get("title")) or "Untitled video",
        "summary": strip_summary_heading(coerce_text(result.get("summary"))),
        "transcript": transcript,
        "sections": {},
    }
    for key, meta in SECTION_META.items():
        raw = coerce_text(result.get(key))
        empty = is_empty_value(raw)
        text = "" if empty else raw.strip()
        view["sections"][key] = {
            **meta,
            "text": text,
            "count": 0 if empty else count_items(text),
        }
    return view


def build_report(view: dict) -> str:
    parts = [f"# {view['title']}\n", f"## Summary\n{view['summary'] or 'No summary available.'}\n"]
    for sec in view["sections"].values():
        parts.append(f"## {sec['label']}\n{sec['text'] or sec['empty'] + '.'}\n")
    parts.append(f"## Full Transcript\n{view['transcript']}\n")
    return "\n".join(parts)


# ------------------------------------------------------------------ #
# UI helpers
# ------------------------------------------------------------------ #
def render_empty_state(message: str, hint: str = ""):
    hint_html = f'<div class="empty-hint">{esc(hint)}</div>' if hint else ""
    st.markdown(
        f'<div class="empty"><div class="empty-title">{esc(message)}</div>{hint_html}</div>',
        unsafe_allow_html=True,
    )


def render_page_header(title: str, subtitle: str = ""):
    st.markdown(
        f'<div class="page-title">{esc(title)}</div><div class="page-sub">{esc(subtitle)}</div>',
        unsafe_allow_html=True,
    )


def render_section_card(section: dict):
    """Bordered card with a header, count badge and Markdown body (or empty state)."""
    with st.container(border=True):
        badge = (f'<span class="sc-badge">{section["count"]}</span>' if section["count"]
                 else '<span class="sc-badge muted">0</span>')
        st.markdown(
            f'<div class="sc-head"><span class="sc-title">{esc(section["label"])}</span>{badge}</div>',
            unsafe_allow_html=True,
        )
        if section["text"]:
            st.markdown(to_display_markdown(section["text"]))
        else:
            render_empty_state(section["empty"], section["hint"])


def render_hero(view: dict):
    """Show the active meeting title, source, processing time and meeting ID."""
    source = st.session_state.source_label or ""
    processed = st.session_state.processed_at or ""
    meeting_id = st.session_state.meeting_id or "Unknown"
    st.markdown(
        f"""
        <div class="hero">
          <div class="hero-kicker">Video analysis</div>
          <div class="hero-title" title="{esc(view['title'], quote=True)}">{esc(view['title'])}</div>
          <div class="hero-meta" title="{esc(source, quote=True)}">
            {esc(truncate_middle(source))} &nbsp;·&nbsp; Processed {esc(processed)}
            &nbsp;·&nbsp; Meeting ID: {esc(meeting_id)}
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ------------------------------------------------------------------ #
# Page renderers
# ------------------------------------------------------------------ #
def render_overview(view: dict):
    words = len(view["transcript"].split())
    st.markdown(
        f"""
        <div class="stat-row">
          <div class="stat"><span class="stat-v">{words:,}</span><span class="stat-l">words transcribed</span></div>
          <div class="stat"><span class="stat-v">~{max(1, words // 150)} min</span><span class="stat-l">of speech</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.container(border=True):
        st.markdown('<span class="summary-marker"></span><div class="sc-label">Summary</div>',
                    unsafe_allow_html=True)
        if view["summary"]:
            st.markdown(to_display_markdown(view["summary"]))
        else:
            render_empty_state("No summary available")

    c1, c2, c3 = st.columns(3)
    for col, key in zip((c1, c2, c3), ("action_items", "decisions", "questions")):
        with col:
            render_section_card(view["sections"][key])


def render_section_page(view: dict, key: str):
    sec = view["sections"][key]
    n = sec["count"]
    sub = f"{n} item{'s' if n != 1 else ''} · {sec['subtitle']}" if n else sec["subtitle"]
    render_page_header(sec["label"], sub)
    render_section_card(sec)


def render_transcript(view: dict):
    text = view["transcript"]
    paragraphs = []
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if len(lines) >= 4:
        paragraphs = lines
    elif lines:
        sentences = re.split(r"(?<=[.!?।])\s+", " ".join(lines))
        paragraphs = [" ".join(sentences[i:i + 4]) for i in range(0, len(sentences), 4)]

    render_page_header("Transcript", "Full text of the recording. Search to jump to a keyword.")
    left, right = st.columns([4, 1])
    with left:
        search = st.text_input("Search transcript", placeholder="Search for a word or phrase",
                               label_visibility="collapsed")
    with right:
        st.download_button("Download .txt", text, "transcript.txt", use_container_width=True)

    needle = search.strip()
    shown = [p for p in paragraphs if needle.lower() in p.lower()] if needle else paragraphs

    if needle:
        st.caption(f"{len(shown)} matching paragraph(s)")
    else:
        st.caption(f"{len(paragraphs)} paragraph(s) · {len(text.split()):,} words")

    with st.container(border=True, height=540):
        if not shown:
            render_empty_state("No matches found" if needle else "Transcript is empty",
                               "Try a different keyword." if needle else "")
            return
        pattern = re.compile(re.escape(esc(needle)), re.I) if needle else None
        body = ""
        for p in shown:
            safe = esc(p)
            if pattern:
                safe = pattern.sub(lambda m: f"<mark>{m.group(0)}</mark>", safe)
            body += f"<p>{safe}</p>"
        # Single block with no blank lines so text is never parsed as Markdown
        st.markdown(f'<div class="tx">{body}</div>', unsafe_allow_html=True)


def render_chat(result: dict):
    left, right = st.columns([5, 1])

    with left:
        render_page_header(
            "Chat",
            "Ask questions about this video. Click timestamps to jump to the recording.",
        )

    with right:
        if st.session_state.messages and st.button(
            "Clear chat",
            key="clear_chat",
            use_container_width=True,
        ):
            st.session_state.messages = []
            st.rerun()

    typed = st.chat_input("Ask a question about this video...")
    prompt = typed or st.session_state.pending_prompt
    st.session_state.pending_prompt = None

    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})

    if not st.session_state.messages:
        st.markdown(
            '<div class="chat-empty"><div class="t">Ask anything about this video</div>'
            '<div class="s">Answers are generated from the transcript.</div></div>',
            unsafe_allow_html=True,
        )
        suggestions = [
            "What were the main topics discussed?",
            "Who is responsible for what?",
            "What deadlines were mentioned?",
            "Give me a 3-bullet recap.",
        ]
        cols = st.columns(2)
        for i, suggestion in enumerate(suggestions):
            if cols[i % 2].button(
                suggestion, key=f"sugg_{i}", use_container_width=True
            ):
                st.session_state.pending_prompt = suggestion
                st.rerun()
    else:
        for index, msg in enumerate(st.session_state.messages):
            with st.chat_message(msg["role"]):
                if msg["role"] == "assistant":
                    render_answer_with_timestamps(msg["content"], index)
                else:
                    st.markdown(msg["content"])

    if prompt:
        try:
            result_meeting_id = result.get("meeting_id")
            active_meeting_id = st.session_state.meeting_id
            if not result_meeting_id or result_meeting_id != active_meeting_id:
                raise ValueError(
                    "Active meeting ID does not match the RAG chain."
                )

            with st.spinner("Thinking..."):
                answer = ask_question(result["rag_chain"], prompt)

            st.session_state.messages.append({
                "role": "assistant",
                "content": str(answer),
            })
            st.rerun()

        except Exception as exc:
            st.error(f"Sorry, I hit an error: {exc}")


# ------------------------------------------------------------------ #
# Prepare display view from the (untouched) pipeline result
# ------------------------------------------------------------------ #
result = st.session_state.result
view = prepare_view(result) if result else None

# ------------------------------------------------------------------ #
# Sidebar - input + navigation
# ------------------------------------------------------------------ #
with st.sidebar:
    st.markdown(
        '<div class="side-brand">ConvoInsight</div>'
        '<div class="side-sub">AI-Powered Meeting &amp; Video Intelligence Assistant</div>',
        unsafe_allow_html=True,
    )

    st.markdown('<div class="side-label">Source</div>', unsafe_allow_html=True)
    input_mode = st.radio(
        "Source type",
        ["YouTube URL", "Upload file", "Local path"],
        label_visibility="collapsed",
    )

    source = None
    uploaded = None
    if input_mode == "YouTube URL":
        source = st.text_input("YouTube link", placeholder="https://youtube.com/watch?v=...")
    elif input_mode == "Upload file":
        uploaded = st.file_uploader(
            "Audio / video file",
            type=["mp3", "wav", "m4a", "mp4", "mkv", "mov", "webm"],
        )
    else:
        source = st.text_input("File path", placeholder="C:/videos/meeting.mp4")

    language = st.selectbox("Language", ["english", "hindi"])

    process_clicked = st.button("Process video", type="primary", use_container_width=True)

    section = None
    if view:
        st.markdown('<div class="side-label">Explore</div>', unsafe_allow_html=True)
        nav_labels = {"overview": "Overview"}
        for k, sec in view["sections"].items():
            nav_labels[k] = f"{sec['label']}  ·  {sec['count']}" if sec["count"] else sec["label"]
        nav_labels["transcript"] = "Transcript"
        nav_labels["chat"] = "Chat"

        section = st.radio(
            "Section",
            list(nav_labels),
            format_func=nav_labels.get,
            label_visibility="collapsed",
        )

        st.markdown('<div class="side-label">Session</div>', unsafe_allow_html=True)
        st.download_button(
            "Download report (.md)",
            data=build_report(view),
            file_name="meeting_report.md",
            mime="text/markdown",
            use_container_width=True,
        )
        if st.button("Start over", key="start_over", use_container_width=True):
            reset_session()
            st.rerun()

# ------------------------------------------------------------------ #
# Processing (backend call unchanged)
# ------------------------------------------------------------------ #
if process_clicked:
    target = None
    label = None

    if uploaded is not None:
        suffix = os.path.splitext(uploaded.name)[1]
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
        tmp.write(uploaded.getbuffer())
        tmp.close()
        target, label = tmp.name, uploaded.name
    elif source and source.strip():
        target, label = source.strip(), source.strip()

    if not target:
        st.sidebar.error("Please provide a YouTube URL, file upload or path.")
    else:
        try:
            with st.status("Processing your video...", expanded=True) as status:
                st.write("Downloading and splitting audio, transcribing, summarizing, "
                         "extracting insights and building the knowledge base.")
                st.write("This can take a few minutes for long videos.")
                new_result = run_pipeline(target, language)
                status.update(label="Processing complete", state="complete", expanded=False)

            # Save the pipeline result and its meeting ID together.
            st.session_state.result = new_result
            st.session_state.meeting_id = new_result.get("meeting_id")
            st.session_state.messages = []
            st.session_state.pending_prompt = None
            st.session_state.seek_to_seconds = 0
            st.session_state.source_label = label
            st.session_state.processed_at = datetime.now().strftime("%d %b %Y, %H:%M")
            st.rerun()
        except Exception as e:  # noqa: BLE001
            st.error(f"Something went wrong while processing: {e}")

# ------------------------------------------------------------------ #
# Main area
# ------------------------------------------------------------------ #
if not view:
    st.markdown(
        """
        <div class="hero">
          <div class="hero-kicker">AI-Powered Meeting &amp; Video Intelligence Assistant</div>
          <div class="hero-title">ConvoInsight</div>
          <div class="hero-sub">Paste a YouTube link or upload a recording to get a summary,
          action items, decisions and open questions, then chat with the content.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    c1, c2, c3 = st.columns(3)
    cards = [
        (c1, "Summarize", "A transcript, a generated title and a concise summary."),
        (c2, "Extract", "Action items, decisions and open questions, organized."),
        (c3, "Chat", "Ask questions about the video and get answers from its content."),
    ]
    for col, title, desc in cards:
        with col:
            st.markdown(
                f'<div class="card"><div class="card-t">{title}</div>'
                f'<div class="card-d">{desc}</div></div>',
                unsafe_allow_html=True,
            )
    st.write("")
    st.info("Add a source in the sidebar and click **Process video** to begin.")
    st.stop()

render_hero(view)

# Keep the original recording available across all sections.
render_media_player(result)

if section == "overview":
    render_overview(view)
elif section in view["sections"]:
    render_section_page(view, section)
elif section == "transcript":
    render_transcript(view)
elif section == "chat":
    render_chat(result)