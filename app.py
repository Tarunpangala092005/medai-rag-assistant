"""
MedAI -- Streamlit chatbot + dashboard for the medical RAG assistant.

Left:  a real chat (ask, attach a photo, keep asking follow-ups).
Right: Diagnosis dashboard for the latest answer -- top 5 possible
       conditions with risk level, why / supporting
       evidence, Explainable AI, nearby hospitals, doctor summary and
       PDF download -- plus Sources and Report tabs.

The Gemini API key is read once from the server-side .env file
(GOOGLE_API_KEY). It is never rendered, and error messages shown in
the UI are scrubbed so the key can't leak through an exception.
"""
import html
import os
import sys
from dotenv import load_dotenv

load_dotenv()  # must run BEFORE importing src.rag_chain, which reads
                # env vars (model names) at module import time

import streamlit as st
from PIL import Image

sys.path.append(os.path.dirname(__file__))
from src.rag_chain import MedicalRAGChatbot
from src.image_utils import describe_image
from src.hospital_finder import find_nearby_hospitals
from src.report_pdf import (build_pdf_report, RISK_LEGEND, RISK_VS_LIKELIHOOD,
                            CONFIDENCE_NOTE)

st.set_page_config(page_title="MedAI - Medical Assistant", page_icon="🩺", layout="wide")

RISK_COLORS = {"high": "#D64545", "moderate": "#E08E0B", "low": "#2E9E5B", "unknown": "#9AA3AF"}
WEIGHT_WIDTH = {"high": 90, "medium": 60, "low": 30}

# India-wide emergency numbers (routing can vary a little by state).
EMERGENCY_NUMBERS = [
    ("112", "National Emergency", "Police, Fire, Ambulance"),
    ("108", "Ambulance Services", "Medical Emergency"),
    ("104", "Health Helpline", "Health advice / disaster"),
]

QUICK_QUESTIONS = {
    "What could this be?": "What could this be?",
    "Treatment options": "What are the treatment options for the most likely condition?",
    "Is it serious?": "Is this serious? Should I be worried?",
    "How to prevent?": "How can I prevent this or stop it from getting worse?",
    "Can it spread?": "Is this contagious? Can it spread to other people?",
}

TRUSTED_SOURCES = {
    "WebMD": "https://www.webmd.com",
    "Mayo Clinic": "https://www.mayoclinic.org",
    "CDC": "https://www.cdc.gov",
    "NHS": "https://www.nhs.uk",
    "MedlinePlus": "https://medlineplus.gov",
    "WHO": "https://www.who.int",
}


# Match our colours to whichever theme Streamlit is showing (light or dark).
def _is_dark() -> bool:
    try:
        return st.context.theme.type == "dark"
    except Exception:
        pass
    try:
        return (st.get_option("theme.base") or "").lower() == "dark"
    except Exception:
        return False


_dark = _is_dark()
st.markdown("<style>:root{" + ("--bg:#0f1420;--text:#e8ecf6;--card:#181f2f;--chat:#1f2840;--text2:#c9d1e6;--danger-bg:#3a1d22;--danger-line:#7a3a40;--danger-line2:#6b343a;--danger-text:#ffc9c9;--danger-text2:#ffbcbc;--soft:#1d2537;--line:#303a52;--text3:#c2cbe0;--muted:#9aa5c0;--tint:#26355c;--track:#2b344a;--warn-bg:#3a2e14;--warn-line:#7a6128;--warn-text:#ffd77a;--pill:#222b40;--pill-line:#333e58;--pill-text:#d3daee;--btn-bg:#2a3a63;--btn-hover:#34497f;--btn-line:#6479b3;--btn-text:#ffffff;" if _dark else "--bg:#f3f6fc;--text:#1b2437;--card:#ffffff;--chat:#f4f7ff;--text2:#2b3550;--danger-bg:#fdecec;--danger-line:#f0b8b8;--danger-line2:#f6c9c9;--danger-text:#6b1717;--danger-text2:#7a1f1f;--soft:#f7f9fd;--line:#e3e9f5;--text3:#3b4763;--muted:#6b7590;--tint:#e8efff;--track:#e9edf5;--warn-bg:#fff6e5;--warn-line:#f4dba6;--warn-text:#8a5a00;--pill:#f4f6fa;--pill-line:#e3e7ee;--pill-text:#33415c;--btn-bg:#ffffff;--btn-hover:#eef3ff;--btn-line:#cfd8ea;--btn-text:#1b2437;") + "}</style>", unsafe_allow_html=True)

# ---------------------------------------------------------------- CSS
st.markdown("""
<style>
#MainMenu, footer, .stAppDeployButton { visibility: hidden; }
header[data-testid="stHeader"] { background: transparent; }
.stApp { background: var(--bg); color: var(--text); }
/* Accent colours set here too, so the look doesn't depend on .streamlit/config.toml being found */
button[kind="primary"], [data-testid="stBaseButton-primary"] {
    background: #2f6bff !important; border-color: #2f6bff !important; color: #ffffff !important; }
button[data-baseweb="tab"][aria-selected="true"] { color: #2f6bff !important; }
[data-baseweb="tab-highlight"] { background-color: #2f6bff !important; }
.block-container { padding-top: 1.4rem; max-width: 1560px; }

/* ---- sidebar: dark navy like the mockup ---- */
[data-testid="stSidebar"] { background: linear-gradient(180deg, #0b1738 0%, #102250 100%); }
[data-testid="stSidebar"] * { color: #e8eeff; }
[data-testid="stSidebar"] .stButton > button,
[data-testid="stSidebar"] .stDownloadButton > button {
    background: #2f6bff; color: #ffffff; border: none; border-radius: 10px;
    font-weight: 600;
}
[data-testid="stSidebar"] .stButton > button:hover,
[data-testid="stSidebar"] .stDownloadButton > button:hover { background: #4a7fff; color: #fff; }
[data-testid="stSidebar"] div[data-testid="stVerticalBlockBorderWrapper"],
[data-testid="stSidebar"] div[data-testid="stVerticalBlock"] { background: transparent !important; }
[data-testid="stSidebar"] [data-testid="stExpander"] {
    border: 1px solid rgba(255,255,255,0.14); border-radius: 10px; background: rgba(255,255,255,0.04);
}
.brand { display:flex; align-items:center; gap:10px; margin-bottom:2px; }
.brand .logo { font-size:1.9rem; }
.brand .name { font-size:1.35rem; font-weight:700; line-height:1.1; }
.brand .tag  { font-size:0.75rem; opacity:0.75; }
.privacy-card {
    background: rgba(46,158,91,0.14); border: 1px solid rgba(46,158,91,0.45);
    border-radius: 12px; padding: 12px 14px; font-size: 0.82rem; margin-top: 14px;
}

/* ---- main area: only containers created through card() become white cards ---- */
[class*="st-key-card_"] { background: var(--card); border-radius: 14px; }
[data-testid="stChatMessage"] { background: var(--chat); border-radius: 14px; padding: 10px 14px; }
.cond-why { font-size:0.93rem; color:var(--text2); margin:2px 0 14px 38px; line-height:1.55; }
.top-disclaimer { background:var(--danger-bg); border:1px solid var(--danger-line); border-left:6px solid #c72c2c;
                  border-radius:10px; padding:14px 20px; font-size:1.05rem; line-height:1.55;
                  color:var(--danger-text); margin:4px 0 14px 0; }
.top-disclaimer b { font-size:1.12rem; }
.legend { background:var(--soft); border:1px solid var(--line); border-radius:10px; padding:10px 12px;
          font-size:0.8rem; color:var(--text3); margin:8px 0 10px 0; line-height:1.55; }
.legend .row { margin-bottom:3px; }
.legend .note { margin-top:6px; color:var(--muted); }
a.source-pill { text-decoration:none; }
a.source-pill:hover { background:var(--tint); }

.page-title { font-size: 1.55rem; font-weight: 700; color: var(--text); margin: 0; }
.page-sub { color: var(--muted); font-size: 0.88rem; margin: 0 0 8px 0; }
.secure-chip { text-align:right; color:#2E9E5B; font-weight:600; font-size:0.88rem; padding-top:10px; }

.risk-pill { display:inline-block; padding:2px 12px; border-radius:999px; font-size:0.78rem;
             font-weight:600; color:#fff; }
.rank-bubble { display:inline-flex; align-items:center; justify-content:center; width:28px; height:28px;
               border-radius:50%; background:var(--tint); color:#2f6bff; font-weight:700; font-size:0.85rem; }
.rank-bubble.sel { background:#2f6bff; color:#fff; }
.cond-name { font-weight:600; color:var(--text); line-height:1.2; }
.cond-cat { font-size:0.78rem; color:var(--muted); }
.prog-track { background:var(--track); border-radius:999px; height:9px; width:100%; }
.prog-fill { height:9px; border-radius:999px; }
.pct { font-weight:600; color:var(--text); text-align:right; }

.conf-badge { display:inline-block; background:var(--warn-bg); border:1px solid var(--warn-line); color:var(--warn-text);
              border-radius:8px; padding:4px 10px; font-size:0.8rem; font-weight:600; }
.not-dx { color:#c72c2c; font-size:0.8rem; }

.factor-row { margin: 8px 0 12px 0; }
.factor-top { display:flex; justify-content:space-between; font-size:0.88rem; }
.factor-tag { font-size:0.75rem; font-weight:600; }

.medai-disclaimer { background:var(--danger-bg); border:1px solid var(--danger-line2); border-radius:10px;
                    padding:10px 14px; font-size:0.82rem; color:var(--danger-text2); margin-top:10px; }
.source-pill { display:inline-block; background:var(--pill); border:1px solid var(--pill-line); border-radius:8px;
               padding:5px 12px; margin:3px 6px 3px 0; font-size:0.82rem; color:var(--pill-text); font-weight:600; }
.emergency-num { text-align:center; background:var(--danger-bg); border-radius:10px; padding:8px 6px;
                 border:1px solid var(--danger-line2); }
.emergency-num .num { font-size:1.4rem; font-weight:800; color:#c72c2c; }
.emergency-num .lbl { font-size:0.72rem; color:var(--danger-text2); }

/* ---- widgets follow the same palette, whatever Streamlit's own theme is ---- */
[data-testid="stMain"] [data-testid="stMarkdownContainer"] :is(p,li,ol,ul,h1,h2,h3,h4,h5,h6,strong),
[data-testid="stMain"] :is(h1,h2,h3,h4,h5,h6),
[data-testid="stMain"] [data-testid="stWidgetLabel"] *,
[data-testid="stMain"] [data-testid="stCaptionContainer"] * { color: var(--text) !important; }
[data-testid="stMain"] button[data-baseweb="tab"] { background: transparent !important; }
[data-testid="stMain"] button[data-baseweb="tab"] p { color: var(--text) !important; }
[data-testid="stMain"] button[data-baseweb="tab"][aria-selected="true"] p { color: #2f6bff !important; }
[data-testid="stMain"] [data-testid="stExpander"] :is(details, summary),
[data-testid="stMain"] [data-testid="stFileUploaderDropzone"] { background: var(--card) !important; color: var(--text) !important; }
[data-testid="stMain"] [data-testid="stExpander"] summary * { color: var(--text) !important; }
[data-testid="stBottom"], [data-testid="stBottom"] > div { background: var(--bg) !important; }
[data-testid="stMain"] :is([data-baseweb="input"], [data-baseweb="base-input"], [data-baseweb="textarea"], [data-testid="stChatInput"] > div),
[data-testid="stMain"] :is(input, textarea) { background: var(--card) !important; color: var(--text) !important; }
[data-testid="stMain"] :is(input, textarea)::placeholder { color: var(--muted) !important; }
[data-testid="stSidebar"] :is([data-baseweb="input"], [data-baseweb="base-input"], input) { background: #16264d !important; }
[data-testid="stSidebar"] [data-testid="stExpander"] :is(details, summary) { background: transparent !important; }

/* ---- BUTTONS: clearly visible in both themes (normal, popover, segmented, uploader, chat send) ---- */
[data-testid="stMain"] button:not([kind="primary"]):not([data-testid="stBaseButton-primary"]):not([data-baseweb="tab"]):not([data-testid="stBaseButton-segmented_controlActive"]),
[data-testid="stPopoverBody"] button:not([kind="primary"]):not([data-testid="stBaseButton-primary"]),
[data-testid="stBottom"] button {
    background: var(--btn-bg) !important; color: var(--btn-text) !important;
    border: 1px solid var(--btn-line) !important; opacity: 1 !important; }
[data-testid="stMain"] button:not([kind="primary"]):not([data-testid="stBaseButton-primary"]):not([data-baseweb="tab"]):not([data-testid="stBaseButton-segmented_controlActive"]) :is(p, span, div, svg, path),
[data-testid="stPopoverBody"] button:not([kind="primary"]) :is(p, span, div, svg, path),
[data-testid="stBottom"] button :is(p, span, div, svg, path) {
    color: var(--btn-text) !important; fill: var(--btn-text) !important; }
[data-testid="stMain"] button:not([kind="primary"]):not([data-testid="stBaseButton-primary"]):not([data-baseweb="tab"]):hover,
[data-testid="stPopoverBody"] button:not([kind="primary"]):hover,
[data-testid="stBottom"] button:hover { background: var(--btn-hover) !important; border-color: #2f6bff !important; }
[data-testid="stMain"] button:disabled { opacity: 0.55 !important; }
/* primary + selected segmented control: solid blue with white text */
[data-testid="stMain"] button[kind="primary"], [data-testid="stMain"] [data-testid="stBaseButton-primary"],
[data-testid="stMain"] [data-testid="stBaseButton-segmented_controlActive"] {
    background: #2f6bff !important; border: 1px solid #2f6bff !important; color: #ffffff !important; }
[data-testid="stMain"] button[kind="primary"] *, [data-testid="stMain"] [data-testid="stBaseButton-primary"] *,
[data-testid="stMain"] [data-testid="stBaseButton-segmented_controlActive"] * { color: #ffffff !important; fill: #ffffff !important; }
/* popover (Share Report) panel */
[data-testid="stPopoverBody"] { background: var(--card) !important; color: var(--text) !important; border: 1px solid var(--line) !important; }
[data-testid="stPopoverBody"] :is(p, li, span, label, h1, h2, h3, h4, strong) { color: var(--text) !important; }
[data-testid="stPopoverBody"] [data-testid="stCaptionContainer"] * { color: var(--muted) !important; }
/* file uploader text */
[data-testid="stMain"] [data-testid="stFileUploaderDropzone"] :is(span, small, p, div) { color: var(--text) !important; }

/* ---- responsive ---- */
.top-disclaimer, .legend, .cond-name { overflow-wrap: anywhere; }
[data-testid="stImage"] img { max-width: 100%; height: auto; }
@media (max-width: 1200px) {  /* tablet and small laptop: chat above results */
  .st-key-main_split [data-testid="stHorizontalBlock"]:not([data-testid="stColumn"] *) { flex-direction: column; }
  .st-key-main_split [data-testid="stColumn"]:not([data-testid="stColumn"] *) { width: 100% !important; flex: 1 1 100% !important; }
}
@media (max-width: 640px) {  /* phone */
  .block-container { padding: 3.2rem 0.7rem 1rem; }
  .top-disclaimer { font-size: 0.9rem; padding: 10px 12px; }
  .top-disclaimer b { font-size: 0.95rem; }
  .secure-chip { text-align: left; padding-top: 0; }
  .cond-why { margin-left: 0; }
  .pct { text-align: left; }
}
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------- Helpers
def esc(x) -> str:
    return html.escape(str(x if x is not None else ""))


def risk_key(risk_level) -> str:
    return (str(risk_level or "unknown")).strip().lower()


def stretch(fn, *args, **kwargs):
    """Full-width widget that works on both old and new Streamlit versions."""
    try:
        return fn(*args, width="stretch", **kwargs)
    except Exception:
        return fn(*args, use_container_width=True, **kwargs)


def cols(spec, **kwargs):
    """st.columns with vertical centring when the installed version supports it."""
    try:
        return st.columns(spec, vertical_alignment="center", **kwargs)
    except TypeError:
        return st.columns(spec, **kwargs)


def safe_error_text(exc: Exception, key: str) -> str:
    """Error text for display -- with the API key scrubbed out."""
    text = f"{type(exc).__name__}: {exc}"
    if key:
        text = text.replace(key, "***")
    return text[:500]


def progress_bar_html(percent, risk_level) -> str:
    pct = max(0, min(100, percent)) if isinstance(percent, (int, float)) else 0
    color = RISK_COLORS.get(risk_key(risk_level), "#9AA3AF")
    return (f'<div class="prog-track"><div class="prog-fill" '
            f'style="width:{pct}%; background:{color};"></div></div>')


def render_source_line(s: dict) -> str:
    title = s.get("title") or "Unknown source"
    source = s.get("source") or ""
    if source.startswith(("http://", "https://")):
        return f"- **[{title}]({source})**"
    return f"- **{title}** ({source})"


def render_hospitals_list(hospitals: list):
    for h in hospitals:
        st.markdown(
            f"- **{h.get('name', 'Hospital')}** — {h.get('distance_km', '?')} km"
            f"  \n  {h.get('address', '')}"
        )


def build_share_text(question: str, structured: dict) -> str:
    lines = ["MedAI preliminary assessment (not a diagnosis)", f"Reported: {question}", ""]
    for i, c in enumerate(structured.get("conditions") or [], 1):
        pct = c.get("likelihood_percent")
        pct_txt = f", ~{pct}%" if isinstance(pct, (int, float)) else ""
        lines.append(f"{i}. {c.get('name', 'Unknown')} ({c.get('risk_level', '?')} risk{pct_txt})")
    if structured.get("doctor_summary"):
        lines += ["", f"Summary: {structured['doctor_summary']}"]
    if structured.get("recommended_specialist"):
        lines.append(f"Suggested specialist: {structured['recommended_specialist']}")
    if structured.get("next_steps"):
        lines += ["", "Next steps:"] + [f"{n}. {t}" for n, t in enumerate(structured["next_steps"], 1)]
    lines += ["", "AI-generated; not a substitute for professional medical advice."]
    return "\n".join(lines)


def card(name: str, **kwargs):
    """Bordered container that gets the white-card style (needs Streamlit >= 1.39
    for the CSS hook; on older versions it still works, just without the white fill)."""
    try:
        return st.container(border=True, key=f"card_{name}", **kwargs)
    except TypeError:
        return st.container(border=True, **kwargs)


def choose_detail(options, fmt):
    """Stable selector for the explanation views (keeps its choice across reruns)."""
    if st.session_state.get("detail_view") not in options:
        st.session_state.pop("detail_view", None)   # stale value from an older version
    ctl = getattr(st, "segmented_control", None)
    if ctl:
        val = ctl("Details", options, format_func=fmt, default=options[0],
                  key="detail_view", label_visibility="collapsed")
        return val or options[0]
    return st.radio("Details", options, format_func=fmt, horizontal=True,
                    key="detail_view", label_visibility="collapsed")


def ensure_state():
    defaults = {
        "messages": [],            # chat log: role, content, history, image, emergency_banner
        "latest_result": None,
        "latest_question": "",
        "latest_image": None,      # most recent photo the user attached
        "image_description": "",   # its text description, reused for follow-ups
        "selected_condition_idx": 0,
        "pending_question": None,
        "saved_reports": [],       # [{"title", "pdf", "turn"}]
        "hospitals": [],
        "hospital_location": "",
        "uploader_n": 0,           # bumping this clears the file uploader
        "turn_id": 0,
        "pdf_cache": None,
        "flash": None,
    }
    for k, v in defaults.items():
        st.session_state.setdefault(k, v)


def reset_chat():
    st.session_state.messages = []
    st.session_state.latest_result = None
    st.session_state.latest_question = ""
    st.session_state.latest_image = None
    st.session_state.image_description = ""
    st.session_state.selected_condition_idx = 0
    st.session_state.pdf_cache = None
    st.session_state.uploader_n += 1


ensure_state()

if not isinstance(st.session_state.get("latest_result"), dict):
    st.session_state.latest_result = None

if st.session_state.flash:
    st.toast(st.session_state.flash)
    st.session_state.flash = None

# ---------------------------------------------------------- Sidebar
api_key = os.getenv("GOOGLE_API_KEY", "")

with st.sidebar:
    st.markdown(
        '<div class="brand"><div class="logo">🩺</div><div>'
        '<div class="name">MedAI</div><div class="tag">Your health companion</div>'
        '</div></div>', unsafe_allow_html=True)
    st.write("")

    if not api_key:
        st.error(
            "The server is missing its Gemini API key. Add `GOOGLE_API_KEY` to the "
            "`.env` file on the server (see `.env.example`), then restart the app."
        )
        st.stop()

    if stretch(st.button, "➕  New Chat", key="new_chat"):
        reset_chat()
        st.rerun()

    n_saved = len(st.session_state.saved_reports)
    with st.expander(f"📑 Saved Reports ({n_saved})", expanded=False):
        if not n_saved:
            st.caption("Reports you save will appear here.")
        for i, r in enumerate(st.session_state.saved_reports):
            st.caption(f"{i + 1}. {r['title'][:50]}{'…' if len(r['title']) > 50 else ''}")
            st.download_button("⬇ Download PDF", data=r["pdf"],
                               file_name=f"health_report_{i + 1}.pdf",
                               mime="application/pdf", key=f"saved_dl_{i}")

    with st.expander("⚙️ Settings", expanded=False):
        use_search = st.checkbox(
            "Live web search grounding", value=True,
            help="Cites real pages from Mayo Clinic, NHS, CDC and others. "
                 "Slower, but better sourced.")
        show_debug = st.checkbox(
            "Show debug info", value=False,
            help="Shows the raw model output under the Diagnosis tab.")

    st.markdown(
        '<div class="privacy-card">🔒 <b>Your data is private and secure.</b><br>'
        'API keys stay on the backend and are never shown in the app.</div>',
        unsafe_allow_html=True)
    st.caption("Powered by Google Gemini · OpenStreetMap hospital data")
    kb_status = st.empty()   # filled in after the bot is created

# ---------------------------------------------------------- Header
h1, h2 = st.columns([3, 1])
with h1:
    st.markdown('<p class="page-title">🩺 Medical AI Assistant</p>'
                '<p class="page-sub">Multimodal · Evidence-based · Explainable · Trusted</p>',
                unsafe_allow_html=True)
with h2:
    st.markdown('<div class="secure-chip">🛡️ Your data is private and secure</div>',
                unsafe_allow_html=True)


st.markdown(
    '<div class="top-disclaimer">⚠️ <b>Medical disclaimer:</b> This AI provides '
    "preliminary health information, not a diagnosis, and it is not a substitute "
    "for a qualified medical professional. Do not delay emergency care based on "
    "this response. If symptoms are severe, rapidly worsening, or life-threatening, "
    "call emergency services (112 in India) or seek urgent medical care.</div>",
    unsafe_allow_html=True)

# ---------------------------------------------------------- Load bot
# The bot returns immediately; the embedding model + FAISS index load in a
# background thread (see src/rag_chain.py), so the page appears right away.
@st.cache_resource(show_spinner=False)
def load_bot(key: str):
    return MedicalRAGChatbot(key)


bot = load_bot(api_key)
kb_status.caption("📚 Knowledge base: ready" if getattr(bot, "kb_loaded", True)
                  else "⏳ Knowledge base loading in background…")

col_chat, col_dash = st.container(key="main_split").columns([1, 1.5], gap="large")

# ======================================================== CHAT PANEL
with col_chat:
    chat_box = card("chat", height=560)
    with chat_box:
        with st.chat_message("assistant", avatar="🩺"):
            st.markdown("**Hello! I'm your Medical AI Assistant.**")
            st.markdown(
                "Describe your symptoms or attach a photo, and I'll suggest the most "
                "likely possibilities with the evidence behind them. You can keep "
                "asking follow-up questions."
            )
            st.info("This is not a diagnosis. For medical emergencies, seek immediate care.")
        for msg in st.session_state.messages:
            avatar = "🩺" if msg["role"] == "assistant" else "🙂"
            with st.chat_message(msg["role"], avatar=avatar):
                if msg.get("image") is not None:
                    st.image(msg["image"], width=220)
                if msg.get("emergency_banner"):
                    st.error(msg["emergency_banner"])
                st.markdown(msg["content"])

    if st.session_state.latest_result:
        labels = list(QUICK_QUESTIONS)
        for group in (labels[:3], labels[3:]):
            qcols = st.columns(len(group))
            for qc, label in zip(qcols, group):
                if stretch(qc.button, label, key=f"qq_{label}"):
                    st.session_state.pending_question = QUICK_QUESTIONS[label]

    with st.expander("📎 Attach a photo (JPG or PNG)", expanded=False):
        uploaded_file = st.file_uploader(
            "Attach a photo", type=["jpg", "jpeg", "png"],
            label_visibility="collapsed", key=f"uploader_{st.session_state.uploader_n}",
        )
        image_obj = Image.open(uploaded_file) if uploaded_file else None
        if image_obj:
            st.image(image_obj, width=160)
    if image_obj:
        st.caption("📎 Photo attached — it will be sent with your next message.")

    typed_question = st.chat_input("Type your message here…")
    question = st.session_state.pending_question or typed_question
    st.session_state.pending_question = None

# ======================================================== PROCESS TURN
if question:
    history_for_prompt = [
        {"role": m["role"], "content": m.get("history") or m["content"]}
        for m in st.session_state.messages
    ]
    turn_failed = False

    with chat_box:
        with st.chat_message("user", avatar="🙂"):
            if image_obj is not None:
                st.image(image_obj, width=220)
            st.markdown(question)
        with st.chat_message("assistant", avatar="🩺"):
            try:
                image_description = st.session_state.image_description
                if image_obj is not None:
                    with st.spinner("Analyzing your photo…"):
                        try:
                            image_description = describe_image(api_key, image_obj)
                        except Exception as e:
                            image_description = ""
                            st.warning("Couldn't analyze the photo, continuing with text only. "
                                       + safe_error_text(e, api_key))
                with st.spinner("Finding relevant medical information…"):
                    result = bot.answer(question, history_for_prompt, image_description,
                                        use_search=use_search)

                # Refresh the hospital list on emergencies if the user has set a location.
                if result.get("is_emergency") and st.session_state.hospital_location:
                    try:
                        st.session_state.hospitals = find_nearby_hospitals(
                            st.session_state.hospital_location) or []
                    except Exception:
                        pass
            except Exception as e:
                turn_failed = True
                st.error(
                    "I couldn't generate an assessment this time. If the message below "
                    "mentions 429, quota or RESOURCE_EXHAUSTED, the Gemini free-tier rate "
                    "limit was hit — wait a minute and send your message again."
                )
                st.code(safe_error_text(e, api_key), language=None)

    if not turn_failed:
        st.session_state.messages.append(
            {"role": "user", "content": question, "image": image_obj})
        st.session_state.messages.append({
            "role": "assistant",
            "content": result["answer"],
            "history": result.get("history_text"),
            "emergency_banner": result.get("emergency_banner"),
        })
        st.session_state.latest_result = result
        st.session_state.latest_question = question
        if image_obj is not None:
            st.session_state.latest_image = image_obj
            st.session_state.image_description = image_description
        st.session_state.selected_condition_idx = 0
        st.session_state.turn_id += 1
        st.session_state.uploader_n += 1   # clears the attached photo
        st.rerun()


# ======================================================== DASHBOARD
def get_pdf(result, structured):
    """Builds the PDF once per turn/hospital-list and caches the bytes."""
    sig = (st.session_state.turn_id, st.session_state.hospital_location,
           len(st.session_state.hospitals))
    cache = st.session_state.pdf_cache
    if cache and cache[0] == sig:
        return cache[1]
    try:
        data = build_pdf_report(
            st.session_state.latest_question, structured,
            result.get("sources", []), st.session_state.hospitals,
        )
    except Exception as e:
        st.caption(f"⚠️ PDF report unavailable: {safe_error_text(e, api_key)}")
        data = None
    st.session_state.pdf_cache = (sig, data)
    return data


def render_actions(prefix: str, result, structured):
    pdf_bytes = get_pdf(result, structured)
    if pdf_bytes:
        stretch(st.download_button, "⬇  Download Full Report (PDF)", data=pdf_bytes,
                file_name="health_assessment_report.pdf", mime="application/pdf",
                type="primary", key=f"{prefix}_dl")
    already = any(r["turn"] == st.session_state.turn_id for r in st.session_state.saved_reports)
    if stretch(st.button, "✅ Saved" if already else "💾  Save to My Reports",
               key=f"{prefix}_save", disabled=already or not pdf_bytes):
        st.session_state.saved_reports.append({
            "title": st.session_state.latest_question or "Untitled report",
            "pdf": pdf_bytes, "turn": st.session_state.turn_id,
        })
        st.session_state.flash = "Saved to My Reports (see the sidebar)."
        st.rerun()
    popover = getattr(st, "popover", None)
    share = stretch(popover, "↗  Share Report") if popover else st.expander("↗  Share Report")
    with share:
        st.code(build_share_text(st.session_state.latest_question, structured), language=None)
        st.caption("Copy this text to share the assessment.")
    if stretch(st.button, "💬  Start a New Chat", key=f"{prefix}_new"):
        reset_chat()
        st.rerun()


with col_dash:
    result = st.session_state.latest_result
    structured = result.get("structured") if result else None

    tab_diag, tab_sources, tab_report = st.tabs(["🩺 Diagnosis", "📚 Sources", "📄 Report"])

    # ---------------- Diagnosis tab ----------------
    with tab_diag:
        if result and result.get("is_emergency"):
            st.markdown(
                f'<div class="medai-disclaimer">🚨 <b>{esc(result.get("emergency_banner"))}</b><br>'
                f'Flagged for: {esc("; ".join(result.get("emergency_reasons", [])))}</div>',
                unsafe_allow_html=True)

        if not result:
            st.info("Describe your symptoms in the chat and your top possible conditions, "
                    "evidence and next steps will appear here.")
        elif not structured:
            st.warning("The assistant replied, but no structured assessment was available.")
            st.markdown(result.get("answer") or "_(empty answer)_")
        else:
            conditions = structured.get("conditions") or []

            # ---- Top conditions ----
            with card("conditions"):
                head = st.columns([3, 2])
                head[0].markdown(f"#### Top {len(conditions)} Possible Condition"
                                 f"{'s' if len(conditions) != 1 else ''}"
                                 if conditions else "#### Possible Conditions")
                conf = structured.get("overall_confidence")
                if conf and conf != "Unknown":
                    head[1].markdown(
                        f'<div style="text-align:right"><span class="conf-badge" title="{esc(CONFIDENCE_NOTE)}">'
                        f'AI confidence: {esc(conf)}</span></div>', unsafe_allow_html=True)
                st.markdown('<div class="not-dx">⚠️ These are possible conditions, '
                            'not a diagnosis.</div>', unsafe_allow_html=True)

                legend_rows = "".join(
                    f'<div class="row"><span class="risk-pill" style="background:'
                    f'{RISK_COLORS[lvl.lower()]};">{esc(lvl)}</span> {esc(txt)}</div>'
                    for lvl, txt in RISK_LEGEND)
                st.markdown(
                    f'<div class="legend"><b>What the risk levels mean</b>{legend_rows}'
                    f'<div class="note">{esc(RISK_VS_LIKELIHOOD)}</div></div>',
                    unsafe_allow_html=True)

                if not conditions:
                    st.warning("No possible conditions could be named yet. Tell me more about "
                               "your symptoms (what, where, how long, how severe).")
                sel_idx = min(st.session_state.selected_condition_idx,
                              max(len(conditions) - 1, 0))
                for i, c in enumerate(conditions):
                    risk = c.get("risk_level", "Unknown")
                    pct = c.get("likelihood_percent")
                    rk = risk_key(risk)
                    row = cols([0.45, 3.3, 1.3, 2.4, 0.7, 0.6])
                    row[0].markdown(
                        f'<span class="rank-bubble{" sel" if i == sel_idx else ""}">{i + 1}</span>',
                        unsafe_allow_html=True)
                    row[1].markdown(
                        f'<div class="cond-name">{esc(c.get("name", "Unknown"))}</div>'
                        f'<div class="cond-cat">{esc(c.get("category", ""))}</div>',
                        unsafe_allow_html=True)
                    row[2].markdown(
                        f'<span class="risk-pill" style="background:'
                        f'{RISK_COLORS.get(rk, "#9AA3AF")};">{esc(risk)}</span>',
                        unsafe_allow_html=True)
                    row[3].markdown(progress_bar_html(pct, risk), unsafe_allow_html=True)
                    pct_label = f"{pct}%" if isinstance(pct, (int, float)) else "—"
                    row[4].markdown(f'<div class="pct">{pct_label}</div>', unsafe_allow_html=True)
                    if stretch(row[5].button, "▴" if i == sel_idx else "▾",
                               key=f"sel_{st.session_state.turn_id}_{i}",
                               help="Show the full reasoning for this condition"):
                        st.session_state.selected_condition_idx = i
                        st.rerun()
                    # The reason is always visible under its row.
                    st.markdown(
                        f'<div class="cond-why"><b>Why:</b> '
                        f'{esc(c.get("why") or "No reason was provided for this condition.")}</div>',
                        unsafe_allow_html=True)

            # ---- Explanation for the selected condition ----
            if conditions:
                sel = conditions[sel_idx]
                sup = sel.get("supporting_evidence") or []
                shared_sources = result.get("sources") or []
                views = ["why", "sup", "xai", "src"]
                labels = {
                    "why": "Why This Condition?",
                    "sup": f"Supporting Evidence ({len(sup)})",
                    "xai": "Explainable AI",
                    "src": f"Sources ({len(shared_sources)})",
                }
                with card("detail"):
                    st.markdown(f"##### {sel.get('name', 'Selected condition')}")
                    view = choose_detail(views, lambda v: labels[v])

                    if view == "why":
                        img = st.session_state.latest_image
                        findings = structured.get("image_findings") or []
                        why_text = sel.get("why") or "No explanation provided."
                        if img is not None and findings:
                            wl, wr = st.columns([1.5, 1])
                            with wl:
                                st.write(why_text)
                                st.markdown("**Key visual features detected**")
                                for f in findings:
                                    st.markdown(f"✅ {f}")
                            with wr:
                                st.image(img, caption="Your photo", width=260)
                        else:
                            st.write(why_text)

                    elif view == "sup":
                        if sup:
                            for e in sup:
                                st.markdown(f"✅ {e}")
                        else:
                            st.caption("No supporting evidence listed.")

                    elif view == "xai":
                        factors = sel.get("key_factors") or []
                        st.caption("What the AI weighed, and whether each factor pushed it "
                                   "toward or away from this condition.")
                        if factors:
                            for f in factors:
                                effect = str(f.get("effect", "")).strip().lower()
                                weight = str(f.get("weight", "Medium")).strip().lower()
                                supports = effect.startswith("support")
                                color = "#2E9E5B" if supports else "#D64545"
                                width = WEIGHT_WIDTH.get(weight, 50)
                                st.markdown(
                                    f'<div class="factor-row"><div class="factor-top">'
                                    f'<span>{esc(f.get("factor"))}</span>'
                                    f'<span class="factor-tag" style="color:{color}">'
                                    f'{"Supports" if supports else "Against"} · '
                                    f'{esc(f.get("weight", "Medium"))} weight</span></div>'
                                    f'<div class="prog-track"><div class="prog-fill" '
                                    f'style="width:{width}%; background:{color};"></div></div></div>',
                                    unsafe_allow_html=True)
                        else:
                            st.caption("No factor breakdown was returned for this condition.")
                        st.markdown(f"**AI confidence: {structured.get('overall_confidence', 'Unknown')}**")
                        st.caption(CONFIDENCE_NOTE)
                        if structured.get("confidence_reason"):
                            st.markdown(f"**Why:** {structured['confidence_reason']}")
                        if structured.get("limitations"):
                            st.markdown(f"**Limitations:** {structured['limitations']}")

                    else:  # "src" -- exactly the same list as the Sources tab and the PDF
                        if shared_sources:
                            for s_ in shared_sources:
                                st.markdown(render_source_line(s_))
                        else:
                            st.caption("No sources were returned for this response.")

            # ---- Recommended next steps | Home remedies ----
            c_steps, c_home = st.columns(2)
            with c_steps:
                with card("steps"):
                    st.markdown("**🧭 Recommended Next Steps**")
                    steps = structured.get("next_steps") or []
                    if steps:
                        for n, t in enumerate(steps, 1):
                            st.markdown(f"{n}. {t}")
                    else:
                        st.caption("See a doctor to get this checked, and seek urgent care "
                                   "if symptoms become severe or rapidly worsen.")
            with c_home:
                with card("home"):
                    st.markdown("**🌿 Home Remedies**")
                    remedies = structured.get("home_remedies") or []
                    if remedies:
                        for t in remedies:
                            st.markdown(f"✅ {t}")
                        st.caption("Home care does not replace medical advice.")
                    else:
                        st.info("No home remedies are recommended for these conditions. "
                                "Please follow the next steps and see a doctor for treatment.")

            if structured.get("clarifying_questions"):
                with card("clarify"):
                    st.markdown("**❓ Questions that would help narrow this down**")
                    for q in structured["clarifying_questions"]:
                        st.markdown(f"- {q}")

            # ---- Hospitals | Doctor summary | Actions ----
            c_hosp, c_doc, c_act = st.columns([1.15, 1.15, 0.9])
            with c_hosp:
                with card("hospitals"):
                    st.markdown("**🏥 Nearby Hospitals**")
                    loc = st.text_input(
                        "Your city or area", key="loc_input",
                        placeholder="Your city or area", label_visibility="collapsed")
                    if stretch(st.button, "Find Nearest Hospital", key="find_hosp"):
                        if not loc.strip():
                            st.warning("Enter a city or area first.")
                        else:
                            with st.spinner("Looking up hospitals…"):
                                try:
                                    found = find_nearby_hospitals(loc.strip()) or []
                                except Exception:
                                    found = []
                            st.session_state.hospitals = found
                            st.session_state.hospital_location = loc.strip()
                            if not found:
                                st.info("No hospitals found, or the lookup failed.")
                    if st.session_state.hospitals:
                        if st.session_state.hospital_location:
                            st.caption(f"Based on: {st.session_state.hospital_location}")
                        render_hospitals_list(st.session_state.hospitals)
                    else:
                        st.caption("Enter your location to see hospitals near you.")
            with c_doc:
                with card("doctor"):
                    st.markdown("**📋 Doctor Summary**")
                    st.write(structured.get("doctor_summary") or "—")
                    if structured.get("recommended_specialist"):
                        st.caption(f"Suggested specialist: {structured['recommended_specialist']}")
            with c_act:
                with card("actions"):
                    st.markdown("**Actions**")
                    render_actions("dx", result, structured)

            st.markdown("**🚑 Emergency numbers (India)**")
            ecols = st.columns(3)
            for ec, (num, label, sub) in zip(ecols, EMERGENCY_NUMBERS):
                ec.markdown(
                    f'<div class="emergency-num"><div class="num">{num}</div>'
                    f'<div class="lbl">{label}<br>{sub}</div></div>',
                    unsafe_allow_html=True)

            if show_debug:
                with st.expander("🐞 Debug: raw model output"):
                    st.caption("JSON parsed OK" if result.get("parsed_ok")
                               else "⚠️ JSON parsing FAILED — showing fallback wrapper")
                    st.code(result.get("raw_text", ""), language=None)

    # ---------------- Sources tab ----------------
    with tab_sources:
        st.markdown("**Medical sources used in this response**")
        if result and result.get("sources"):
            for s in result["sources"]:
                st.markdown(render_source_line(s))
        else:
            st.caption("Sources for the current response will appear here.")

    # ---------------- Report tab ----------------
    with tab_report:
        if not structured:
            st.info("Ask a question in the chat to generate a downloadable report.")
        else:
            st.markdown("**📄 Full assessment report**")
            st.caption("Includes possible conditions, evidence, explainable-AI factors, "
                       "doctor summary, sources and nearby hospitals.")
            render_actions("rp", result, structured)

    # ---------------- Footer ----------------
    st.markdown(
        '<div style="margin-top:10px"><span style="color:#6b7590;font-size:0.82rem;'
        'margin-right:8px;">Trusted medical sources:</span>'
        + "".join(f'<a class="source-pill" href="{u}" target="_blank" rel="noopener">{n}</a>'
                  for n, u in TRUSTED_SOURCES.items())
        + "</div>", unsafe_allow_html=True)