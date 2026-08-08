"""
AI Health Report Analyzer — Frontend
======================================

Streamlit dashboard that talks to the FastAPI backend (main.py) to:
  * Upload and analyze medical reports (PDF/image)
  * Show a health dashboard with test results, risks, and diet suggestions
  * Provide an AI chat (RAG) interface scoped to a single report
  * Browse / search / delete report history
  * Look up terms in the medical dictionary extracted from a report

Run with:
    streamlit run app.py
"""

from __future__ import annotations

import os
import re
import textwrap
from datetime import datetime
from typing import Any

import requests
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

BACKEND_URL = os.getenv("BACKEND_URL", "http://127.0.0.1:8000")

st.set_page_config(
    page_title="AI Health Report Analyzer",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --------------------------------------------------------------------------
# Styling — blue healthcare palette, rounded glassmorphism cards
# --------------------------------------------------------------------------

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    /* ---- Palette (kept as CSS vars so every rule below stays in sync) ---- */
    :root {
        --bg-deep: #07040f;
        --bg-mid: #130826;
        --bg-glow: #2e1065;
        --purple: #8b5cf6;
        --purple-dark: #6d28d9;
        --violet: #a855f7;
        --cyan: #22d3ee;
        --blue: #3b82f6;
        --green: #22c55e;
        --yellow: #f59e0b;
        --red: #ef4444;
        --card-bg: rgba(255, 255, 255, 0.05);
        --card-border: rgba(139, 92, 246, 0.18);
    }

    /* Hide default Streamlit chrome for a cleaner SaaS look */
    #MainMenu, footer { visibility: hidden; height: 0; }
    /* Keep the header itself (it contains the sidebar expand/collapse arrow)
       but make it visually blend into the dark background. */
    header[data-testid="stHeader"] {
        background: transparent;
        box-shadow: none;
    }

    .stApp {
        background: radial-gradient(circle at 15% 0%, var(--bg-glow) 0%, var(--bg-mid) 45%, var(--bg-deep) 100%);
    }

    /* ---- Cards ---- */
    .glass-card {
        background: var(--card-bg);
        backdrop-filter: blur(14px);
        border: 1px solid var(--card-border);
        border-radius: 18px;
        padding: 1.4rem 1.6rem;
        margin-bottom: 1.1rem;
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.35);
        transition: transform 0.18s ease, border-color 0.18s ease, box-shadow 0.18s ease;
    }
    .glass-card:hover {
        border-color: rgba(139, 92, 246, 0.55);
        box-shadow: 0 8px 28px rgba(139, 92, 246, 0.18);
        transform: translateY(-2px);
    }
    .glass-card h3, .glass-card .stSubheader {
        margin-top: 0;
    }

    /* ---- Feature cards (dashboard grid) ---- */
    .feature-card {
        background: var(--card-bg);
        border: 1px solid var(--card-border);
        border-radius: 16px;
        padding: 1.2rem 1.3rem;
        margin-bottom: 1rem;
        min-height: 150px;
        transition: transform 0.18s ease, border-color 0.18s ease, box-shadow 0.18s ease;
    }
    .feature-card:hover {
        border-color: var(--purple);
        box-shadow: 0 0 22px rgba(139, 92, 246, 0.28);
        transform: translateY(-3px);
    }
    .feature-card .f-icon { font-size: 1.6rem; margin-bottom: 0.4rem; }
    .feature-card .f-title { font-weight: 700; font-size: 1.02rem; margin-bottom: 0.25rem; color: #f2edff; }
    .feature-card .f-desc { font-size: 0.85rem; color: rgba(230, 225, 245, 0.65); margin-bottom: 0.5rem; min-height: 2.6em; }
    .feature-card .f-link { font-size: 0.82rem; font-weight: 600; color: var(--cyan); }

    /* ---- Hero ---- */
    .hero {
        background: linear-gradient(120deg, var(--purple-dark) 0%, var(--purple) 55%, var(--cyan) 100%);
        border-radius: 22px;
        padding: 2.2rem 2.4rem;
        color: white;
        margin-bottom: 1.6rem;
        box-shadow: 0 12px 36px rgba(109, 40, 217, 0.4);
        position: relative;
        overflow: hidden;
    }
    .hero::after {
        content: "";
        position: absolute;
        top: -40%; right: -10%;
        width: 260px; height: 260px;
        background: rgba(255, 255, 255, 0.14);
        border-radius: 50%;
    }
    .hero h1 {
        font-weight: 800;
        letter-spacing: -0.02em;
        margin-bottom: 0.25rem;
    }
    .hero p {
        font-size: 1.02rem;
        opacity: 0.92;
        margin: 0;
    }

    .score-badge {
        font-size: 2.2rem;
        font-weight: 700;
    }

    /* Risk / status badges */
    .badge {
        display: inline-block;
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 700;
    }
    .badge-low, .badge-normal { background: rgba(34, 197, 94, 0.18); color: #86efac; border: 1px solid rgba(34,197,94,0.4); }
    .badge-moderate, .badge-high-value { background: rgba(245, 158, 11, 0.18); color: #fcd34d; border: 1px solid rgba(245,158,11,0.4); }
    .badge-high, .badge-critical { background: rgba(239, 68, 68, 0.18); color: #fca5a5; border: 1px solid rgba(239,68,68,0.4); }

    /* ---- Alerts ---- */
    .alert-critical, .alert-ok {
        border-radius: 14px;
        padding: 1rem 1.25rem;
        font-weight: 600;
        margin-bottom: 0.5rem;
    }
    .alert-critical {
        background: rgba(239, 68, 68, 0.16);
        border: 1px solid var(--red);
        color: #fecaca;
    }
    .alert-ok {
        background: rgba(34, 197, 94, 0.14);
        border: 1px solid var(--green);
        color: #bbf7d0;
    }

    /* ---- Sidebar ---- */
    section[data-testid="stSidebar"] {
        background: rgba(10, 5, 22, 0.97);
        border-right: 1px solid rgba(139, 92, 246, 0.14);
        min-width: 270px !important;
        max-width: 280px !important;
    }

    /* Static (active, non-clickable) nav row */
    .nav-item {
        display: flex;
        align-items: center;
        gap: 0.5rem;
        font-weight: 700;
        font-size: 0.95rem;
        padding: 0.55rem 0.8rem;
        border-radius: 10px;
        margin-bottom: 0.3rem;
    }
    .nav-item-active {
        background: linear-gradient(120deg, var(--purple-dark), var(--violet));
        border: 1px solid rgba(168, 85, 247, 0.7);
        color: #ffffff;
        box-shadow: 0 0 16px rgba(168, 85, 247, 0.45);
    }

    /* Clickable (inactive) nav rows -- these are real st.button elements.
       Each is preceded by a <div class="nav-marker"> so we can target just
       these buttons and not other buttons in the sidebar. */
    .nav-marker + div[data-testid="stButton"] {
        margin-bottom: 0.3rem;
    }
    .nav-marker + div[data-testid="stButton"] button {
        background: transparent;
        border: 1px solid transparent;
        color: rgba(255, 255, 255, 0.7);
        text-align: left;
        justify-content: flex-start;
        font-weight: 600;
        border-radius: 10px;
        padding: 0.55rem 0.8rem;
        box-shadow: none;
    }
    .nav-marker + div[data-testid="stButton"] button:hover {
        background: rgba(139, 92, 246, 0.14);
        border-color: rgba(139, 92, 246, 0.4);
        color: white;
        transform: none;
    }

    /* ---- Active Report card (green accents) ---- */
    .active-report-heading {
        font-size: 0.72rem;
        font-weight: 800;
        letter-spacing: 0.06em;
        color: var(--green);
        margin: 0.9rem 0 0.4rem 0.1rem;
    }
    .active-report-card {
        background: rgba(34, 197, 94, 0.07);
        border: 1px solid rgba(34, 197, 94, 0.35);
        border-radius: 14px;
        padding: 0.8rem 0.95rem;
        margin-bottom: 0.5rem;
        box-shadow: 0 0 14px rgba(34, 197, 94, 0.12);
    }
    .active-report-card.active-report-empty {
        background: rgba(255, 255, 255, 0.03);
        border: 1px dashed rgba(255, 255, 255, 0.18);
        box-shadow: none;
    }
    .ar-row { display: flex; align-items: center; gap: 0.4rem; }
    .ar-filename { font-weight: 700; color: #f2edff; font-size: 0.9rem; }
    .ar-id { font-size: 0.76rem; color: rgba(255,255,255,0.55); margin-top: 0.15rem; }
    .view-report-marker + div[data-testid="stButton"] button {
        background: rgba(34, 197, 94, 0.16);
        border: 1px solid rgba(34, 197, 94, 0.5);
        color: #86efac;
        font-weight: 700;
    }
    .view-report-marker + div[data-testid="stButton"] button:hover {
        background: rgba(34, 197, 94, 0.28);
    }

    /* ---- How to use card (purple accents) ---- */
    .howto-card {
        background: rgba(139, 92, 246, 0.08);
        border: 1px solid rgba(139, 92, 246, 0.35);
        border-radius: 14px;
        padding: 0.8rem 0.95rem;
        margin-top: 0.6rem;
    }
    .howto-title { font-weight: 700; color: #e9d5ff; margin-bottom: 0.3rem; font-size: 0.9rem; }
    .howto-desc { font-size: 0.78rem; color: rgba(255,255,255,0.6); line-height: 1.35; }
    section[data-testid="stSidebar"] .streamlit-expanderHeader {
        font-size: 0.8rem;
        color: var(--cyan);
        font-weight: 600;
    }

    /* ---- Medical Disclaimer card ---- */
    .sidebar-disclaimer {
        background: rgba(35, 20, 5, 0.85);
        border: 1px solid rgba(245, 158, 11, 0.45);
        border-radius: 12px;
        padding: 0.75rem 0.9rem;
        font-size: 0.76rem;
        color: #fde68a;
        margin: 0.7rem 0;
        line-height: 1.4;
    }
    .disc-title { font-weight: 800; color: var(--yellow); margin-bottom: 0.25rem; font-size: 0.85rem; }

    /* ---- Bottom branding card ---- */
    .sidebar-footer-card {
        background: rgba(139, 92, 246, 0.06);
        border: 1px solid rgba(139, 92, 246, 0.25);
        border-radius: 14px;
        padding: 0.9rem;
        text-align: center;
        margin-top: 0.5rem;
    }
    .footer-heart {
        font-size: 1.4rem;
        filter: drop-shadow(0 0 10px rgba(217, 70, 239, 0.65));
        margin-bottom: 0.2rem;
    }
    .footer-title { font-weight: 700; font-size: 0.85rem; color: rgba(230, 225, 245, 0.9); }
    .footer-sub { font-size: 0.75rem; color: rgba(255,255,255,0.45); margin-top: 0.15rem; }

    /* ---- Buttons ---- */
    .stButton > button {
        border-radius: 10px;
        font-weight: 600;
        border: 1px solid rgba(255, 255, 255, 0.14);
        transition: transform 0.12s ease, box-shadow 0.12s ease;
    }
    .stButton > button[kind="primary"] {
        background: linear-gradient(120deg, var(--purple-dark), var(--violet));
        border: none;
        box-shadow: 0 6px 18px rgba(139, 92, 246, 0.4);
    }
    .stButton > button:hover {
        transform: translateY(-1px);
    }

    /* ---- File uploader ---- */
    [data-testid="stFileUploaderDropzone"] {
        background: rgba(255, 255, 255, 0.04);
        border: 1.5px dashed rgba(139, 92, 246, 0.55);
        border-radius: 16px;
    }

    /* ---- Scrollbar ---- */
    ::-webkit-scrollbar { width: 8px; height: 8px; }
    ::-webkit-scrollbar-track { background: transparent; }
    ::-webkit-scrollbar-thumb { background: rgba(139, 92, 246, 0.45); border-radius: 8px; }
    ::-webkit-scrollbar-thumb:hover { background: rgba(139, 92, 246, 0.7); }

    /* ======================================================================
       Test result cards
       ====================================================================== */
    @keyframes cardFadeIn {
        from { opacity: 0; transform: translateY(8px); }
        to   { opacity: 1; transform: translateY(0); }
    }
    .test-cards-grid {
        display: flex;
        flex-direction: column;
        gap: 1rem;
        margin-top: 0.8rem;
    }
    .test-card {
        position: relative;
        background: rgba(255, 255, 255, 0.05);
        backdrop-filter: blur(14px);
        border: 1px solid rgba(139, 92, 246, 0.18);
        border-left: 4px solid var(--tc-color, #8b5cf6);
        border-radius: 14px;
        padding: 1.1rem 1.2rem;
        opacity: 0;
        animation: cardFadeIn 0.45s ease forwards;
        transition: transform 0.18s ease, box-shadow 0.18s ease, border-color 0.18s ease;
        overflow-wrap: anywhere;
        word-break: break-word;
    }
    .test-card:hover {
        transform: translateY(-3px);
        border-color: var(--tc-color, #8b5cf6);
        box-shadow: 0 10px 26px rgba(0, 0, 0, 0.4), 0 0 18px var(--tc-glow, rgba(139,92,246,0.2));
    }
    .test-card-head {
        display: flex;
        align-items: flex-start;
        justify-content: space-between;
        gap: 0.6rem;
        margin-bottom: 0.55rem;
    }
    .test-card-name {
        font-weight: 700;
        font-size: 1rem;
        color: #f2edff;
        line-height: 1.3;
    }
    .test-badge {
        flex-shrink: 0;
        font-size: 0.7rem;
        font-weight: 800;
        letter-spacing: 0.02em;
        padding: 0.2rem 0.6rem;
        border-radius: 999px;
        white-space: nowrap;
        background: var(--tc-badge-bg);
        color: var(--tc-badge-fg);
        border: 1px solid var(--tc-badge-border);
    }
    .test-card-value-row {
        display: flex;
        align-items: baseline;
        gap: 0.35rem;
        margin-bottom: 0.35rem;
    }
    .test-card-value {
        font-size: 1.35rem;
        font-weight: 800;
        color: #ffffff;
    }
    .test-card-unit {
        font-size: 0.85rem;
        color: rgba(230, 225, 245, 0.6);
        font-weight: 600;
    }
    .test-card-range {
        font-size: 0.78rem;
        color: rgba(230, 225, 245, 0.55);
        margin-bottom: 0.6rem;
    }
    .test-card-explanation {
        font-size: 0.84rem;
        line-height: 1.45;
        color: rgba(230, 225, 245, 0.78);
        border-top: 1px solid rgba(255, 255, 255, 0.08);
        padding-top: 0.6rem;
        overflow-wrap: anywhere;
        white-space: normal;
    }
    .test-card-explanation-label {
        font-size: 0.72rem;
        font-weight: 800;
        letter-spacing: 0.04em;
        text-transform: uppercase;
        color: rgba(230, 225, 245, 0.45);
        margin-bottom: 0.3rem;
    }

    /* ---- Suggested question chips (AI Chat page) ---- */
    .suggested-questions-label {
        font-size: 0.75rem;
        font-weight: 800;
        letter-spacing: 0.05em;
        text-transform: uppercase;
        color: rgba(230, 225, 245, 0.5);
        margin: 0.2rem 0 0.6rem 0.1rem;
    }
    .suggestion-marker + div[data-testid="stButton"] {
        margin-bottom: 0.5rem;
    }
    .suggestion-marker + div[data-testid="stButton"] button {
        background: rgba(139, 92, 246, 0.10);
        border: 1px solid rgba(139, 92, 246, 0.35);
        color: #e9d5ff;
        border-radius: 999px;
        font-size: 0.82rem;
        font-weight: 600;
        padding: 0.5rem 1rem;
        white-space: normal;
        line-height: 1.3;
        box-shadow: none;
    }
    .suggestion-marker + div[data-testid="stButton"] button:hover {
        background: rgba(139, 92, 246, 0.24);
        border-color: rgba(139, 92, 246, 0.65);
        color: #ffffff;
        transform: translateY(-1px);
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# --------------------------------------------------------------------------
# Session state
# --------------------------------------------------------------------------

if "active_report" not in st.session_state:
    st.session_state.active_report = None  # full report dict from backend
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []  # list[(role, text)]


# --------------------------------------------------------------------------
# API helpers
# --------------------------------------------------------------------------

def api_analyze(file) -> dict[str, Any] | None:
    try:
        files = {"file": (file.name, file.getvalue(), file.type or "application/octet-stream")}
        resp = requests.post(f"{BACKEND_URL}/analyze", files=files, timeout=120)
        if resp.status_code == 200:
            return resp.json()
        st.error(f"Analysis failed ({resp.status_code}): {resp.json().get('detail', resp.text)}")
    except requests.exceptions.ConnectionError:
        st.error("Could not reach the backend. Is `uvicorn main:app` running?")
    except requests.exceptions.Timeout:
        st.error("The analysis request timed out. Try again.")
    except Exception as exc:
        st.error(f"Unexpected error: {exc}")
    return None


def api_history() -> list[dict[str, Any]]:
    try:
        resp = requests.get(f"{BACKEND_URL}/history", timeout=30)
        if resp.status_code == 200:
            return resp.json()
        st.error(f"Could not load history ({resp.status_code}).")
    except requests.exceptions.ConnectionError:
        st.error("Could not reach the backend. Is `uvicorn main:app` running?")
    except Exception as exc:
        st.error(f"Unexpected error: {exc}")
    return []


def api_get_report(report_id: int) -> dict[str, Any] | None:
    try:
        resp = requests.get(f"{BACKEND_URL}/report/{report_id}", timeout=30)
        if resp.status_code == 200:
            return resp.json()
        st.error(f"Could not load report ({resp.status_code}).")
    except Exception as exc:
        st.error(f"Unexpected error: {exc}")
    return None


def api_delete_report(report_id: int) -> bool:
    try:
        resp = requests.delete(f"{BACKEND_URL}/report/{report_id}", timeout=30)
        return resp.status_code == 200
    except Exception as exc:
        st.error(f"Unexpected error: {exc}")
        return False


def api_ask_ai(report_id: int, question: str) -> str | None:
    try:
        resp = requests.post(
            f"{BACKEND_URL}/ask-ai",
            json={"report_id": report_id, "question": question},
            timeout=90,
        )
        if resp.status_code == 200:
            answer = resp.json().get("answer")
            if not answer:
                st.error("The backend returned an empty answer. Check the uvicorn console for a "
                         "'[ask-ai] gemini returned answer_len=0' log line — this usually means "
                         "Gemini's response was blocked or empty.")
            return answer
        st.error(f"AI chat failed ({resp.status_code}): {resp.json().get('detail', resp.text)}")
    except requests.exceptions.Timeout:
        st.error("The request to the backend timed out waiting for Gemini to respond. "
                  "Check the uvicorn console — the request may still be running there.")
    except requests.exceptions.ConnectionError:
        st.error("Could not reach the backend. Is `uvicorn main:app` running?")
    except Exception as exc:
        st.error(f"Unexpected error: {exc}")
    return None


# --------------------------------------------------------------------------
# Chart / card helpers
# --------------------------------------------------------------------------

TEST_STATUS_STYLE = {
    "critical": {"color": "#ef4444", "bg": "rgba(239,68,68,0.16)", "fg": "#fca5a5", "border": "rgba(239,68,68,0.45)", "emoji": "🔴"},
    "high": {"color": "#f97316", "bg": "rgba(249,115,22,0.16)", "fg": "#fdba74", "border": "rgba(249,115,22,0.45)", "emoji": "🟠"},
    "low": {"color": "#eab308", "bg": "rgba(234,179,8,0.16)", "fg": "#fde047", "border": "rgba(234,179,8,0.45)", "emoji": "🟡"},
    "normal": {"color": "#22c55e", "bg": "rgba(34,197,94,0.16)", "fg": "#86efac", "border": "rgba(34,197,94,0.45)", "emoji": "🟢"},
}


def test_card_html(test: dict[str, Any], delay: float = 0.0) -> str:
    """
    Build the HTML for a single test-result card.

    IMPORTANT: the returned string is dedented and stripped of its leading
    blank line. Streamlit's markdown renderer treats a blank line followed
    by 4+ spaces of indentation as an indented code block (a standard
    Markdown rule), which causes the raw HTML tags to be printed as plain
    text instead of being rendered. Feeding an f-string straight from a
    triple-quoted, indented literal into st.markdown() is what causes that.
    """
    status_raw = str(test.get("status", "")).strip()
    style = TEST_STATUS_STYLE.get(status_raw.lower(), TEST_STATUS_STYLE["normal"])
    name = test.get("test_name", "Unknown test")
    value = test.get("value", "—")
    unit = test.get("unit", "") or ""
    ref_range = test.get("reference_range", "N/A")
    explanation = test.get("explanation", "No explanation available.")

    html = f"""
    <div class="test-card" style="--tc-color:{style['color']}; --tc-glow:{style['color']}33;
        --tc-badge-bg:{style['bg']}; --tc-badge-fg:{style['fg']}; --tc-badge-border:{style['border']};
        animation-delay: {delay:.2f}s;">
        <div class="test-card-head">
            <div class="test-card-name">{name}</div>
            <div class="test-badge">{style['emoji']} {status_raw.upper() or 'UNKNOWN'}</div>
        </div>
        <div class="test-card-value-row">
            <span class="test-card-value">{value}</span>
            <span class="test-card-unit">{unit}</span>
        </div>
        <div class="test-card-range">Reference Range: {ref_range}</div>
        <div class="test-card-explanation">
            <div class="test-card-explanation-label">AI Explanation</div>
            {explanation}
        </div>
    </div>
    """
    return textwrap.dedent(html).strip()


def render_html(html: str) -> None:
    """st.markdown wrapper that always dedents/strips first so nothing
    accidentally renders as an indented code block."""
    st.markdown(textwrap.dedent(html).strip(), unsafe_allow_html=True)


# --------------------------------------------------------------------------
# Suggested questions (AI Chat) — generated from the active report's own
# test_results, never hardcoded and never mentioning a test that isn't
# actually present in the uploaded report.
# --------------------------------------------------------------------------

def _first_number(text: Any) -> float | None:
    """Pull the first numeric value out of a string like '8.6' or '399 x10^3/uL'."""
    match = re.search(r"[-+]?\d*\.?\d+", str(text) if text is not None else "")
    return float(match.group()) if match else None


def _range_bounds(range_str: Any) -> tuple[float, float] | None:
    """Parse a reference range string like '12.0 to 14.0' into (low, high)."""
    numbers = re.findall(r"[-+]?\d*\.?\d+", str(range_str) if range_str else "")
    if len(numbers) >= 2:
        return float(numbers[0]), float(numbers[1])
    return None


def _infer_direction(test: dict[str, Any]) -> str:
    """
    Work out whether a test result is actually 'high', 'low', or 'normal'
    by comparing its numeric value against its own reference range.

    The backend's `status` field can be "Critical" for either a high or a
    low abnormal value, so status alone doesn't tell us direction — we need
    to check the numbers to phrase a sensible question ("why is X low" vs
    "what does high X mean").
    """
    value = _first_number(test.get("value"))
    bounds = _range_bounds(test.get("reference_range"))
    if value is not None and bounds is not None:
        low, high = bounds
        if value < low:
            return "low"
        if value > high:
            return "high"
        return "normal"

    # Fall back to the status label when the numbers can't be parsed.
    status = str(test.get("status", "")).strip().lower()
    if status in ("low", "high"):
        return status
    if status == "critical":
        return "abnormal"
    return "normal"


def _chunked(items: list[str], size: int) -> list[list[str]]:
    return [items[i:i + size] for i in range(0, len(items), size)]


def generate_suggested_questions(data: dict[str, Any]) -> list[str]:
    """
    Build 3-5 suggested questions using only the test names, values, and
    abnormal/normal status that actually appear in this report's
    test_results. Nothing here is hardcoded to a specific test — the same
    logic runs for whatever tests the report happens to contain.
    """
    tests = data.get("test_results", []) or []
    if not tests:
        return []

    abnormal: list[tuple[str, str]] = []   # (name, "high"/"low"/"abnormal"), deduped
    normal_names: list[str] = []
    seen: set[str] = set()

    for test in tests:
        name = str(test.get("test_name") or "").strip()
        if not name or name.lower() in seen:
            continue
        seen.add(name.lower())

        direction = _infer_direction(test)
        if direction in ("high", "low", "abnormal"):
            abnormal.append((name, direction))
        else:
            normal_names.append(name)

    questions: list[str] = []

    # 1) One targeted question per abnormal test (most concerning first,
    #    i.e. in the order they appear in the report), capped at 3.
    for name, direction in abnormal[:3]:
        if direction == "high":
            questions.append(f"What does my high {name} level mean?")
        elif direction == "low":
            questions.append(f"Why might my {name} be low?")
        else:
            questions.append(f"Can you explain my {name} result?")

    # 2) If there are multiple abnormal results, ask about connections
    #    between the *actual* abnormal tests in this report.
    if len(abnormal) >= 2:
        preview = ", ".join(name for name, _ in abnormal[:3])
        questions.append(f"Are there any patterns between my abnormal results ({preview})?")

    # 3) Point to the most important one when something is off.
    if abnormal:
        questions.append("Which result should I pay the most attention to?")

    # 4) If everything came back normal, ask about a real normal result
    #    plus general "understand my report" questions.
    if not abnormal and normal_names:
        questions.append(f"Can you explain my {normal_names[0]} result?")
        if len(normal_names) > 1:
            questions.append(f"What does my {normal_names[1]} result mean?")
        questions.append("Can you explain my report in simple language?")

    # 5) Fill up to 5 with general, always-safe questions if we're short.
    general_pool = [
        "Can you explain my report in simple language?",
        "What questions should I ask my doctor about these results?",
    ]
    for q in general_pool:
        if len(questions) >= 5:
            break
        if q not in questions:
            questions.append(q)

    # Dedupe while preserving order, then cap 3-5.
    final: list[str] = []
    for q in questions:
        if q not in final:
            final.append(q)
    return final[:5]


# --------------------------------------------------------------------------
# Sidebar navigation
# --------------------------------------------------------------------------

st.sidebar.markdown(
    textwrap.dedent(
        """
        <div style="margin-bottom: 0.6rem;">
            <span style="font-size: 1.55rem; font-weight: 800; color: #f5f3ff;">🩺❤️ Health <span
                  style="background: linear-gradient(120deg, #a855f7, #22d3ee);
                  -webkit-background-clip: text; -webkit-text-fill-color: transparent;">Analyzer</span></span><br/>
            <span style="font-size: 0.82rem; color: rgba(255,255,255,0.5);">AI-powered report insights</span>
        </div>
        """
    ).strip(),
    unsafe_allow_html=True,
)

NAV_OPTIONS = ["Dashboard", "Upload Report", "AI Chat", "History", "Medical Dictionary"]
NAV_ICONS = {
    "Dashboard": "🏠",
    "Upload Report": "📄",
    "AI Chat": "💬",
    "History": "🕐",
    "Medical Dictionary": "📖",
}
if "nav_page" not in st.session_state:
    st.session_state.nav_page = "Dashboard"

for _label in NAV_OPTIONS:
    _icon = NAV_ICONS[_label]
    if st.session_state.nav_page == _label:
        # Active item: plain highlighted div, not clickable
        st.sidebar.markdown(
            f'<div class="nav-item nav-item-active">{_icon} &nbsp; {_label}</div>',
            unsafe_allow_html=True,
        )
    else:
        # Inactive item: a real button styled to look like a nav row.
        # The marker div right before it lets our CSS target just this button.
        st.sidebar.markdown('<div class="nav-marker"></div>', unsafe_allow_html=True)
        if st.sidebar.button(f"{_icon}  {_label}", key=f"nav_btn_{_label}", use_container_width=True):
            st.session_state.nav_page = _label
            st.rerun()

page = st.session_state.nav_page

st.sidebar.markdown("---")

# ---- Active Report card ----
if st.session_state.active_report:
    d = st.session_state.active_report
    report_id = d.get("id") or d.get("report_id")
    st.sidebar.markdown(
        textwrap.dedent(
            f"""
            <div class="active-report-heading">ACTIVE REPORT</div>
            <div class="active-report-card">
                <div class="ar-row">📄 <span class="ar-filename">{d.get('filename', 'N/A')}</span></div>
                <div class="ar-id">Report ID: #{report_id}</div>
            </div>
            """
        ).strip(),
        unsafe_allow_html=True,
    )
    st.sidebar.markdown('<div class="view-report-marker"></div>', unsafe_allow_html=True)
    if st.sidebar.button("View Report →", key="view_report_btn", use_container_width=True):
        st.session_state.nav_page = "Dashboard"
        st.rerun()
else:
    st.sidebar.markdown(
        textwrap.dedent(
            """
            <div class="active-report-heading">ACTIVE REPORT</div>
            <div class="active-report-card active-report-empty">
                <div class="ar-filename">No Active Report</div>
                <div class="ar-id">Upload a report to start your analysis.</div>
            </div>
            """
        ).strip(),
        unsafe_allow_html=True,
    )

# ---- How to use this app ----
st.sidebar.markdown(
    textwrap.dedent(
        """
        <div class="howto-card">
            <div class="howto-title">❓ How to use this app</div>
            <div class="howto-desc">Upload your medical report, let AI analyze it, and explore your health insights.</div>
        </div>
        """
    ).strip(),
    unsafe_allow_html=True,
)
with st.sidebar.expander("View Guide →"):
    st.markdown(
        "1. Go to **Upload Report** and add a PDF or image.\n"
        "2. Click **Analyze Report** to run the AI analysis.\n"
        "3. View test results & risks on the **Dashboard**.\n"
        "4. Ask follow-up questions in **AI Chat**.\n"
        "5. Browse past reports in **History**."
    )

# ---- Medical Disclaimer ----
st.sidebar.markdown(
    textwrap.dedent(
        """
        <div class="sidebar-disclaimer">
            <div class="disc-title">⚠️ Medical Disclaimer</div>
            AI-assisted analysis is intended to help you understand your medical report
            and does not replace professional medical advice.
        </div>
        """
    ).strip(),
    unsafe_allow_html=True,
)

# ---- Bottom branding card ----
st.sidebar.markdown(
    textwrap.dedent(
        """
        <div class="sidebar-footer-card">
            <div class="footer-heart">💜</div>
            <div class="footer-title">Your Health, Our Priority</div>
            <div class="footer-sub">Stay informed. Stay healthy.</div>
        </div>
        """
    ).strip(),
    unsafe_allow_html=True,
)


# --------------------------------------------------------------------------
# Page: Upload Report
# --------------------------------------------------------------------------

def page_upload() -> None:
    st.header("📄 Upload & Analyze Report")
    st.write("Upload a PDF or image (PNG/JPG) of a medical/lab report for AI analysis.")

    uploaded_file = st.file_uploader(
        "Drag and drop a report here",
        type=["pdf", "png", "jpg", "jpeg"],
        accept_multiple_files=False,
    )

    if uploaded_file is not None:
        st.write(f"**Selected file:** {uploaded_file.name}")
        if st.button("🔍 Analyze Report", type="primary"):
            with st.spinner("Extracting text and analyzing with Gemini AI..."):
                result = api_analyze(uploaded_file)
            if result:
                st.session_state.active_report = {
                    "id": result.get("report_id"),
                    "filename": result.get("filename", uploaded_file.name),
                    "data": result,
                    "vector_ready": result.get("vector_ready", False),
                }
                st.session_state.chat_history = []
                st.toast("✅ Report analyzed successfully!", icon="✅")
                st.session_state.nav_page = "Dashboard"
                st.rerun()
            else:
                st.error("❌ Analysis failed. See the error above for details. You can adjust the file and try again.")


# --------------------------------------------------------------------------
# Page: Dashboard
# --------------------------------------------------------------------------

FEATURE_CARDS = [
    ("🧠", "AI Analysis", "Structured, plain-language breakdown of every value in your report."),
    ("⚠️", "Risk Detection", "Flags disease risks and highlights out-of-range results."),
    ("🧪", "Test Result Cards", "Every extracted test shown individually with status and explanation."),
    ("🥗", "Diet Planner", "Personalized diet suggestions based on your results."),
    ("💬", "AI Chat", "Ask questions and get answers scoped to your own report."),
    ("📚", "RAG Knowledge Base", "Answers grounded only in your uploaded report — no guessing."),
]


def page_dashboard() -> None:
    render_html(
        """
        <div class="hero">
            <h1>Your Health, Our Priority 👋</h1>
            <p>Upload your medical report and get AI-powered insights in seconds.</p>
        </div>
        """
    )

    hero_col1, hero_col2, _ = st.columns([1, 1, 4])
    with hero_col1:
        if st.button("📄 Upload Report", type="primary", use_container_width=True):
            st.session_state.nav_page = "Upload Report"
            st.rerun()
    with hero_col2:
        if st.button("💬 Ask AI", use_container_width=True):
            st.session_state.nav_page = "AI Chat"
            st.rerun()

    st.write("")
    feature_cols = st.columns(3)
    for i, (icon, title, desc) in enumerate(FEATURE_CARDS):
        with feature_cols[i % 3]:
            render_html(
                f"""
                <div class="feature-card">
                    <div class="f-icon">{icon}</div>
                    <div class="f-title">{title}</div>
                    <div class="f-desc">{desc}</div>
                    <div class="f-link">View Details →</div>
                </div>
                """
            )
    st.write("")

    report = st.session_state.active_report
    if not report:
        st.info("No report loaded. Go to **Upload Report** to analyze one, or select one from **History**.")
        return

    data = report["data"]
    emergency = data.get("emergency_alert", {}) or {}

    # Emergency banner
    if emergency.get("is_critical"):
        render_html(
            f'<div class="alert-critical">🚨 <strong>Emergency Alert:</strong> '
            f'{emergency.get("message", "Critical finding detected.")}</div>'
        )
    else:
        render_html(
            '<div class="alert-ok">✅ No critical emergency findings detected in this report.</div>'
        )

    st.write("")

    # Summary card
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.subheader("📝 Summary")
    st.write(data.get("summary", "No summary available."))
    st.markdown("</div>", unsafe_allow_html=True)

    # Disease risk cards
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.subheader("⚠️ Disease Risks")
    risks = data.get("disease_risks", []) or []
    if risks:
        risk_cols = st.columns(min(3, len(risks)) or 1)
        for i, risk in enumerate(risks):
            with risk_cols[i % len(risk_cols)]:
                level = risk.get("risk_level", "Unknown")
                emoji = {"Low": "🟢", "Moderate": "🟡", "High": "🔴"}.get(level, "⚪")
                st.markdown(f"**{emoji} {risk.get('disease', 'Unknown')}** — {level}")
                if risk.get("explanation"):
                    st.caption(risk["explanation"])
    else:
        st.write("No disease risks identified.")
    st.markdown("</div>", unsafe_allow_html=True)

    # Diet suggestions
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.subheader("🥗 Diet Recommendations")
    diets = data.get("diet_suggestions", []) or []
    if diets:
        for item in diets:
            st.markdown(f"**{item.get('condition', 'General')}**: {item.get('recommendation', '')}")
    else:
        st.write("No diet suggestions available.")
    st.markdown("</div>", unsafe_allow_html=True)

    # Test results — always show every extracted test, no status filter
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.subheader("🧪 Test Results")
    tests = data.get("test_results", []) or []
    if tests:
        cards_html = "".join(
            test_card_html(test, delay=0.05 * i) for i, test in enumerate(tests)
        )
        render_html(f'<div class="test-cards-grid">{cards_html}</div>')
    else:
        st.write("No test results available.")
    st.markdown("</div>", unsafe_allow_html=True)


# --------------------------------------------------------------------------
# Page: AI Chat
# --------------------------------------------------------------------------

def _ask_and_render(report_id: int, question: str) -> None:
    """Shared answer flow used by both the free-text chat input and the
    suggested-question chips, so a click behaves exactly like typing the
    same question would."""
    st.session_state.chat_history.append(("user", question))
    with st.chat_message("user"):
        st.write(question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            answer = api_ask_ai(report_id, question)
        if answer:
            st.write(answer)
            st.session_state.chat_history.append(("assistant", answer))
        else:
            st.write("Sorry, I couldn't get an answer right now.")


def page_ai_chat() -> None:
    st.header("💬 AI Chat — Ask About Your Report")

    report = st.session_state.active_report
    if not report:
        st.info("No report loaded. Analyze or select a report first.")
        return

    st.caption(f"Chatting about: **{report.get('filename', 'N/A')}** (Report ID {report.get('id')})")

    if not report.get("vector_ready", False):
        st.warning(
            "⚠️ AI Chat isn't available for this report because its search index "
            "failed to build (usually a missing/invalid `GEMINI_API_KEY` or an "
            "embedding-model error on the backend). Check the backend console log "
            "from when this report was analyzed, then re-analyze the report."
        )
        return

    for role, text in st.session_state.chat_history:
        with st.chat_message(role):
            st.write(text)

    # ---- Suggested Questions ----
    # Regenerated from this report's own test_results every run, so the
    # chips always match whichever report is currently active.
    data = report.get("data", {}) or {}
    suggestions = generate_suggested_questions(data)

    if suggestions:
        st.markdown('<div class="suggested-questions-label">💡 Suggested Questions</div>', unsafe_allow_html=True)
        clicked_question: str | None = None
        for row in _chunked(suggestions, 3):
            cols = st.columns(len(row))
            for col, q in zip(cols, row):
                with col:
                    st.markdown('<div class="suggestion-marker"></div>', unsafe_allow_html=True)
                    button_key = f"sugg_{report.get('id')}_{abs(hash(q)) % 100000}"
                    if st.button(q, key=button_key, use_container_width=True):
                        clicked_question = q
        if clicked_question:
            _ask_and_render(report["id"], clicked_question)

    question = st.chat_input("Ask a question about this report...")
    if question:
        _ask_and_render(report["id"], question)


# --------------------------------------------------------------------------
# Page: History
# --------------------------------------------------------------------------

def page_history() -> None:
    st.header("📚 Report History")

    records = api_history()
    if not records:
        st.info("No reports yet. Upload one to get started.")
        return

    search = st.text_input("🔎 Search by filename")
    sort_order = st.selectbox("Sort by date", ["Newest first", "Oldest first"])

    if search:
        records = [r for r in records if search.lower() in r["filename"].lower()]

    records.sort(key=lambda r: r["created_at"], reverse=(sort_order == "Newest first"))

    for record in records:
        with st.container():
            st.markdown('<div class="glass-card">', unsafe_allow_html=True)
            col1, col2, col3, col4 = st.columns([3, 2, 1, 1])
            with col1:
                st.write(f"**{record['filename']}**")
                try:
                    ts = datetime.fromisoformat(record["created_at"]).strftime("%Y-%m-%d %H:%M")
                except ValueError:
                    ts = record["created_at"]
                st.caption(f"Uploaded: {ts}")
            with col2:
                test_count = len((record.get("data", {}) or {}).get("test_results", []) or [])
                st.write(f"Tests extracted: **{test_count}**")
            with col3:
                if st.button("View", key=f"view_{record['id']}"):
                    full = api_get_report(record["id"])
                    if full:
                        st.session_state.active_report = {
                            "id": full["id"],
                            "filename": full["filename"],
                            "data": full["data"],
                            "vector_ready": full.get("vector_ready", False),
                        }
                        st.session_state.chat_history = []
                        st.success("Loaded into Dashboard / AI Chat.")
            with col4:
                if st.button("Delete", key=f"delete_{record['id']}"):
                    if api_delete_report(record["id"]):
                        st.success("Deleted.")
                        st.rerun()
                    else:
                        st.error("Failed to delete report.")
            st.markdown("</div>", unsafe_allow_html=True)


# --------------------------------------------------------------------------
# Page: Medical Dictionary
# --------------------------------------------------------------------------

def page_medical_dictionary() -> None:
    st.header("📖 Medical Dictionary")

    report = st.session_state.active_report
    if not report:
        st.info("No report loaded. The dictionary is extracted from the active report's analysis.")
        return

    dictionary = report["data"].get("medical_dictionary", {}) or {}
    if not dictionary:
        st.write("No medical terms were extracted from this report.")
        return

    search_term = st.text_input("🔎 Search a medical term")

    entries = dictionary.items()
    if search_term:
        entries = [(k, v) for k, v in entries if search_term.lower() in k.lower()]

    if not entries:
        st.write("No matching terms found.")
        return

    for term, definition in entries:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown(f"**{term}**")
        st.write(definition)
        st.markdown("</div>", unsafe_allow_html=True)


# --------------------------------------------------------------------------
# Router
# --------------------------------------------------------------------------

PAGES = {
    "Dashboard": page_dashboard,
    "Upload Report": page_upload,
    "AI Chat": page_ai_chat,
    "History": page_history,
    "Medical Dictionary": page_medical_dictionary,
}

PAGES[page]()