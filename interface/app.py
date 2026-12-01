"""
IntelliReview — light Streamlit interface for the existing review system.

The page code below only handles user input and presentation. Review work
continues to run through the project's existing SecurityAgent and Coordinator.

Optional syntax-highlighted editor:
    pip install streamlit-ace
Without it, a styled Streamlit text editor is used.
"""

import html

import streamlit as st
from agents.security_agent import SecurityAgent
from coordinator.coordinator import Coordinator

st.set_page_config(
    page_title="IntelliReview",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ----------------------------- THEME -----------------------------
# Keep the interface close to the supplied white-and-indigo reference.

st.markdown(r"""
<style>
:root {
 --bg:#ffffff; --panel:#ffffff; --panel2:#f7f8ff; --border:#e1e6f1;
 --text:#111c36; --muted:#586987; --blue:#4f46e5; --cyan:#3478f6;
 --purple:#8b5cf6; --green:#42b875; --red:#ef6268; --orange:#f59e0b;
}
html,body,[class*="css"],.stApp {font-family:Inter,'Segoe UI',Arial,sans-serif;color:var(--text)}
.stApp {background:var(--bg)}
[data-testid="stHeader"] {background:rgba(255,255,255,.96);border-bottom:1px solid #e8ebf3}
[data-testid="stSidebar"] {background:#f8f9fc;border-right:1px solid #e5e9f2;width:18.5vw!important;min-width:185px!important;max-width:300px!important}
[data-testid="stSidebar"] > div:first-child {padding:24px 16px}
[data-testid="stSidebar"] [role="radiogroup"] {gap:7px}
[data-testid="stSidebar"] [role="radio"] {padding:11px 13px;border-radius:11px;transition:.15s}
[data-testid="stSidebar"] [role="radio"]:hover {background:#f1f2ff}
[data-testid="stSidebar"] [role="radio"]:has(input:checked) {background:#eceeff;color:#3432c8}
[data-testid="stSidebar"] [role="radio"]:has(input:checked) p {color:#3432c8;font-weight:700}
/* Keep every page's content below Streamlit's fixed toolbar. */
.block-container {padding-top:3rem!important;padding-bottom:3rem;padding-left:clamp(20px,2vw,34px)!important;padding-right:clamp(20px,2vw,34px)!important;max-width:1500px}
h1,h2,h3,h4 {color:var(--text);letter-spacing:-.025em}
.brand {display:flex;align-items:center;gap:12px;padding:3px 2px 38px}
.brand-icon {width:48px;height:48px;border-radius:14px;display:grid;place-items:center;
 background:linear-gradient(135deg,#4f46e5,#6255ed);color:white;font-size:21px;font-weight:700;
 box-shadow:0 5px 14px #4f46e533}
.brand-name {font-size:1.22rem;font-weight:700;color:#111c36}
.brand-sub {font-size:.8rem;color:#53647f;margin-top:3px}
.eyebrow {display:inline-block;padding:8px 15px;border-radius:99px;
 border:1px solid #e2e5ff;background:#f2f3ff;color:#3633c9;font-size:.9rem;font-weight:600}
.hero {font-size:clamp(2rem,3.4vw,3rem);font-weight:750;line-height:1.12;letter-spacing:-.045em;margin:21px 0 17px;color:#111c36}
.grad {background:linear-gradient(90deg,#5145d8,#3430b8);-webkit-background-clip:text;background-clip:text;color:transparent}
.copy {color:#596984;font-size:1.08rem;line-height:1.55;max-width:620px}
.panel {background:linear-gradient(135deg,#fff,#fafbff);border:1px solid #e4e8f2;
 border-radius:15px;padding:18px;box-shadow:0 2px 8px #25365a08}
.feature-panel {min-height:68px;display:flex;align-items:center;gap:13px;padding:12px 15px}
.feature-icon {width:48px;height:48px;flex:0 0 48px;display:grid;place-items:center;
 border-radius:13px;background:#eef0ff;color:#4541dc;font-size:23px;font-weight:700}
.feature-title {font-weight:700;color:#111c36;font-size:1.05rem;margin-bottom:4px}
.feature-copy {color:#586987;font-size:.94rem;line-height:1.45}
.language-tags {display:flex;gap:8px;margin-left:auto;flex-wrap:wrap}
.language-tag {background:#f0f2fa;border-radius:24px;padding:9px 12px;color:#34425e;font-size:.9rem;white-space:nowrap}
.language-logo {display:inline-grid;place-items:center;width:20px;height:20px;vertical-align:middle;margin-right:4px}
.feature-icon svg,.language-logo svg {width:23px;height:23px;display:block}
.agent {height:100%;min-height:112px;background:#fff;border:1px solid #dfe5f0;
 border-radius:14px;padding:13px;transition:.18s;box-shadow:0 2px 5px #24395a08}
.agent:hover {transform:translateY(-2px);border-color:#b9c3ff;box-shadow:0 8px 22px #3346a312}
.agent-icon {width:38px;height:38px;border-radius:11px;display:grid;place-items:center;margin-bottom:8px}
.agent-icon svg {width:22px;height:22px;display:block}
.agent-name {font-weight:700;color:#111c36;margin-bottom:6px;font-size:1.06rem}
.muted {color:#596984;font-size:.9rem;line-height:1.5}
.metric {background:#fff;border:1px solid #e1e6f1;border-radius:14px;padding:15px;min-height:98px}
.metric-label {font-size:.78rem;color:#667692;margin-bottom:7px}
.metric-value {font-size:1.65rem;font-weight:700;color:#111c36}
.finding {background:#fff;border:1px solid #e1e6f1;border-radius:14px;padding:16px;margin:10px 0}
.pill {display:inline-block;border-radius:99px;padding:4px 9px;font-size:.72rem;
 font-weight:700;text-transform:uppercase;letter-spacing:.04em}
.critical {background:#fff0f1;color:#c43d45;border:1px solid #ffd5d8}
.high {background:#fff4e9;color:#be5c13;border:1px solid #ffdfbd}
.medium {background:#fff9df;color:#987400;border:1px solid #f8e7a2}
.low {background:#edf4ff;color:#315eaa;border:1px solid #d4e4ff}
.info {background:#f1f3f7;color:#59677e;border:1px solid #e1e5ec}
div.stButton>button {border-radius:9px;border:1px solid #dfe4ef;
 background:#fff;color:#172033;font-weight:600;transition:.18s;min-height:42px}
div.stButton>button:hover {border-color:#b9c3ff;color:#3432c8;box-shadow:0 5px 16px #4f46e518;transform:translateY(-1px)}
div.stButton>button[data-testid="stBaseButton-primary"] {border-color:#5145d8;
 background:#5145d8;color:white}
div.stButton>button[data-testid="stBaseButton-primary"]:hover {border-color:#4338ca;background:#4338ca;color:white;box-shadow:0 5px 16px #4f46e533}
.stTextInput input,.stTextArea textarea,.stSelectbox div[data-baseweb="select"]>div {
 background:#fff!important;color:#18233c!important;border-color:#dce2ed!important;border-radius:9px!important}
.stTextArea textarea {font-family:Consolas,monospace!important;font-size:.88rem!important;line-height:1.55!important}
[data-testid="stFileUploader"] {background:#fff;border:1px dashed #cbd4e4;border-radius:13px;padding:10px}
[data-testid="stMetricLabel"] {color:#667692!important}
[data-testid="stMetricValue"] {color:#111c36!important}
[data-testid="stExpander"] {background:#fff;border:1px solid #e1e6f1;border-radius:12px}
hr {border-color:#e3e7f0!important}
.topbar {display:flex;justify-content:flex-end;align-items:center;gap:22px;color:#41516d;
 border-bottom:1px solid #e7eaf2;padding:0 5px 8px;margin:12px 0 12px;font-size:1.15rem}
.avatar {width:34px;height:34px;display:grid;place-items:center;border-radius:50%;background:#edf0f8;color:#41516d}
.hero-art {height:220px;position:relative;display:flex;align-items:center;justify-content:center;overflow:visible}
.art-orb {position:absolute;width:300px;height:260px;border-radius:50%;background:radial-gradient(circle,#eef0ff,#f8f9ff 68%,transparent 70%)}
.laptop {position:relative;width:330px;z-index:1;transform:scale(.78) rotate(-2deg);margin-top:0}
.laptop-screen {height:190px;background:linear-gradient(140deg,#33476c,#182944);border:8px solid #263653;border-bottom-width:13px;border-radius:13px 13px 5px 5px;
 box-shadow:0 13px 25px #263b5d38;padding:18px 16px;color:#c5d4f2;font:12px/2 Consolas,monospace}
.code-line {height:6px;border-radius:5px;background:#7183a7;margin:9px 0;width:55%;opacity:.9}
.code-line.blue {background:#62a1fa;width:38%}.code-line.purple {background:#a78bfa;width:65%}.code-line.cyan {background:#54d1cf;width:46%}.code-line.short {width:28%}
.laptop-base {height:14px;width:365px;margin-left:-18px;background:linear-gradient(#eef2fb,#c5d0e6);border-radius:2px 2px 18px 18px;box-shadow:0 9px 12px #546b9c2c}
.check-card {position:absolute;right:-2px;top:48px;z-index:2;background:#fff;border:1px solid #e0e5f2;border-radius:13px;padding:9px 12px;box-shadow:0 10px 28px #33446b20;color:#26334d;font-size:.78rem;line-height:1.9}
.check-card span {color:#38b875;font-size:1rem;margin-right:7px}
.float-code {position:absolute;top:45px;left:5%;z-index:2;background:#eef0ff;border-radius:12px;padding:11px;color:#4941d8;font-weight:700;font-size:1.1rem;box-shadow:0 5px 15px #4f46e522}
@media(max-width:900px){.hero-art{height:220px}.check-card{right:0;top:35px}.laptop{transform:scale(.72) rotate(-2deg)}.feature-panel{align-items:flex-start}.language-tags{margin-left:0}}
@media(max-width:640px){[data-testid="stSidebar"]{width:78vw!important}.hero-art{height:190px}.laptop{transform:scale(.62) rotate(-2deg);margin-top:0}.check-card{transform:scale(.8);transform-origin:top right}.float-code{top:15px}.feature-panel{flex-wrap:wrap}.language-tags{width:100%}}
footer,#MainMenu {visibility:hidden}
</style>
""", unsafe_allow_html=True)

# -------------------------- SESSION STATE -------------------------

for key, default in {
    "navigation": "Home",
    "review_result": None,
    "source_code": "",
    "uploaded_filename": "",
    "review_language": "Python",
}.items():
    if key not in st.session_state:
        st.session_state[key] = default


@st.cache_resource(show_spinner="Loading IntelliReview agents...")
def get_coordinator():
    # Keep one coordinator and its loaded models available across reruns.
    return Coordinator(security_agent=SecurityAgent())


def go(page):
    # Store navigation in Streamlit state so buttons can switch pages.
    st.session_state.navigation = page


def header(title, subtitle):
    # Shared heading style for the secondary pages.
    st.markdown(f"<h1 style='margin-bottom:3px'>{title}</h1><p style='color:#596984'>{subtitle}</p>",
                unsafe_allow_html=True)


def metric_card(label, value, color="#60a5fa", note=""):
    # Render a compact summary card; escape values that can come from a report.
    st.markdown(f"""
    <div class="metric"><div class="metric-label">{html.escape(str(label))}</div>
    <div class="metric-value" style="color:{color}">{html.escape(str(value))}</div>
    <div class="muted">{html.escape(str(note))}</div></div>""", unsafe_allow_html=True)


def agent_card(icon, name, description, color):
    # The dashboard uses these cards to introduce the four review agents.
    st.markdown(f"""
    <div class="agent">
      <div class="agent-icon" style="color:{color};background:{color}20;border:1px solid {color}55">{icon}</div>
      <div class="agent-name">{name}</div><div class="muted">{description}</div>
    </div>""", unsafe_allow_html=True)


def show_finding(item, number):
    # Show one report finding, escaping report text before inserting it into HTML.
    sev = str(item.get("severity", "info")).lower()
    sev_class = sev if sev in {"critical", "high", "medium", "low"} else "info"
    start, end = item.get("line_start"), item.get("line_end")
    location = "Location not specified" if start is None else (
        f"Lines {start}–{end}" if end and end != start else f"Line {start}"
    )
    title = html.escape(str(item.get('title', 'Untitled finding')))
    agent = html.escape(str(item.get('agent', 'Unknown agent')))
    category = html.escape(str(item.get('category', 'General')))
    st.markdown(f"""
    <div class="finding">
      <div style="display:flex;justify-content:space-between;gap:10px;flex-wrap:wrap">
        <b style="color:#111c36">{number}. {title}</b>
        <span class="pill {sev_class}">{html.escape(sev)}</span>
      </div>
      <div class="muted" style="margin-top:8px">{agent} · {html.escape(location)} · {category}</div>
    </div>""", unsafe_allow_html=True)
    st.markdown("**Issue description**")
    st.write(item.get("message") or "No explanation provided.")
    if item.get("evidence"):
        st.markdown("**Code evidence**")
        st.code(str(item["evidence"]))
    st.markdown("**Suggested improvement**")
    st.write(item.get("recommendation") or "No recommendation provided.")
    if item.get("suggested_test"):
        st.info(item["suggested_test"])
    for test in item.get("suggested_tests") or []:
        st.write(f"- {test}")
    if item.get("rule_id"):
        st.caption(f"Rule ID: {item['rule_id']}")
    details = item.get("security_details")
    if details:
        with st.expander("Security model details and limitations"):
            p = details.get("primary_prediction") or {}
            s = details.get("secondary_prediction") or {}
            c1, c2 = st.columns(2)
            c1.metric("Primary probability", f"{float(p.get('vulnerability_probability',0) or 0):.1%}")
            c2.metric("Neural probability", f"{float(s.get('vulnerability_probability',0) or 0):.1%}")
            st.write(f"Model agreement: **{details.get('agreement')}**")
            for text in details.get("limitations", []):
                st.caption(f"• {text}")


# ------------------------------- SIDEBAR --------------------------
# Streamlit reruns this script after interactions; the radio widget keeps the
# selected page in session state so navigation remains consistent.

with st.sidebar:
    st.markdown("""
    <div class="brand">
      <div class="brand-icon">&lt;/&gt;</div>
      <div><div class="brand-name">IntelliReview</div><div class="brand-sub">AI-Powered Code Review</div></div>
    </div>""", unsafe_allow_html=True)
    page_icons = {"Home": "⌂", "Code Review": "</>", "Review Results": "▥", "About": "ⓘ"}
    current_page = st.radio(
        "NAVIGATION",
        ["Home", "Code Review", "Review Results", "About"],
        format_func=lambda page: f"{page_icons[page]}   {page}",
        label_visibility="collapsed",
        key="navigation",
    )
    st.markdown("<br><hr>", unsafe_allow_html=True)
    st.markdown("<div class='muted' style='padding:14px 8px;border-top:1px solid #e1e6f1'>Multi-Agent Intelligent System</div>",
                unsafe_allow_html=True)


# ------------------------------- HOME ------------------------------
# The home page introduces the supported languages and review agents.

if current_page == "Home":
    st.markdown("""
    <div class='topbar'>
      <span title='Notifications' aria-label='Notifications'>
        <svg width='20' height='20' viewBox='0 0 24 24' fill='none' stroke='currentColor' stroke-width='1.8' stroke-linecap='round' stroke-linejoin='round'><path d='M18 8a6 6 0 0 0-12 0c0 7-3 7-3 9h18c0-2-3-2-3-9'/><path d='M10 21h4'/></svg>
      </span>
      <span class='avatar' aria-label='Profile'>
        <svg width='19' height='19' viewBox='0 0 24 24' fill='none' stroke='currentColor' stroke-width='1.8' stroke-linecap='round' stroke-linejoin='round'><circle cx='12' cy='8' r='3.5'/><path d='M5 20c.7-3.3 3.1-5 7-5s6.3 1.7 7 5'/></svg>
      </span>
    </div>
    """,
                unsafe_allow_html=True)
    left, right = st.columns([1.08, .92], gap="large", vertical_alignment="center")
    with left:
        st.markdown("""
        <div class="eyebrow"><svg style="width:18px;height:18px;vertical-align:-4px;margin-right:7px" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="m12 3 9 5-9 5-9-5 9-5Z"/><path d="m3 12 9 5 9-5M3 16l9 5 9-5"/></svg>Multi-Agent Code Review System</div>
        <div class="hero">Welcome to <span class="grad">IntelliReview</span></div>
        <div class="copy">Analyze your code and understand potential issues using four specialized AI agents.</div>
        """, unsafe_allow_html=True)
        st.write("")
        action, learn = st.columns([1, .85])
        with action:
            st.button(
                "▶  Start Code Review",
                type="primary",
                use_container_width=True,
                on_click=go,
                args=("Code Review",),
            )
        with learn:
            st.button(
                "▣  Learn More",
                use_container_width=True,
                on_click=go,
                args=("About",),
            )
    with right:
        st.markdown("""
        <div class="hero-art">
          <div class="art-orb"></div>
          <div class="float-code">&lt;/&gt;</div>
          <div class="laptop">
            <div class="laptop-screen"><div class="code-line blue"></div><div class="code-line purple"></div>
              <div class="code-line cyan short"></div><div class="code-line purple short"></div>
              <div class="code-line"></div><div class="code-line blue short"></div><div class="code-line cyan"></div>
            </div><div class="laptop-base"></div>
          </div>
          <div class="check-card"><div><span>✓</span> Security Analysis</div><div><span>✓</span> Bug Detection</div>
            <div><span>✓</span> Code Quality</div><div><span>✓</span> Testing Review</div></div>
        </div>
        """, unsafe_allow_html=True)
    st.write("")
    feature_a, feature_b = st.columns([1.08, 1], gap="large")
    with feature_a:
        st.markdown("""
        <div class="panel feature-panel"><div class="feature-icon"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.3" stroke-linecap="round" stroke-linejoin="round"><path d="m8 8-4 4 4 4M16 8l4 4-4 4M14 5l-4 14"/></svg></div>
          <div><div class="feature-title">Supported Languages</div><div class="feature-copy">Python and C/C++</div></div>
          <div class="language-tags">
            <span class="language-tag"><span class="language-logo"><svg viewBox="0 0 24 24" aria-hidden="true"><path fill="#3478c6" d="M12 2c-5 0-5 2-5 5v2h6v1H5c-3 0-4 2-4 5s2 5 5 5h2v-3c0-2 2-4 4-4h5c2 0 3-2 3-4V7c0-3-3-5-8-5Zm-3 3a1 1 0 1 1 0 2 1 1 0 0 1 0-2Z"/><path fill="#ffd343" d="M12 22c5 0 5-2 5-5v-2h-6v-1h8c3 0 4-2 4-5s-2-5-5-5h-2v3c0 2-2 4-4 4H7c-2 0-3 2-3 4v2c0 3 3 5 8 5Zm3-3a1 1 0 1 1 0-2 1 1 0 0 1 0 2Z"/></svg></span>Python</span>
            <span class="language-tag"><span class="language-logo"><svg viewBox="0 0 24 24" aria-hidden="true"><path fill="#2866c5" d="M12 1 22 6.5v11L12 23 2 17.5v-11L12 1Z"/><text x="12" y="16" text-anchor="middle" font-size="10" font-weight="700" fill="white">C++</text></svg></span>C/C++</span>
          </div>
        </div>""", unsafe_allow_html=True)
    with feature_b:
        st.markdown("""
        <div class="panel feature-panel"><div class="feature-icon"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.3" stroke-linecap="round" stroke-linejoin="round"><path d="M13 2 4 13h7l-1 9 10-12h-7l1-8Z"/></svg></div>
          <div><div class="feature-title">Automated Analysis</div>
            <div class="feature-copy">Comprehensive and multi-faceted code review with a consolidated report</div></div>
        </div>""", unsafe_allow_html=True)
    st.markdown("<h2 style='margin-top:25px;padding-bottom:5px;border-bottom:1px solid #e2e7f0'>Four Specialist Agents</h2>", unsafe_allow_html=True)
    cols = st.columns(4, gap="medium")
    agent_info = [
        ("<svg viewBox='0 0 24 24' fill='none' stroke='currentColor' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'><path d='M12 3 20 6v5c0 5-3.4 8.2-8 10-4.6-1.8-8-5-8-10V6l8-3Z'/><path d='m8.5 12 2.2 2.2 4.8-5'/></svg>", "Security Agent", "Security classification using trained ML models.", "#e65b70"),
        ("<svg viewBox='0 0 24 24' fill='none' stroke='currentColor' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'><path d='M8 8c-2-2-3-4-1-5l3 3M16 8c2-2 3-4 1-5l-3 3M7 9h10v7a5 5 0 0 1-10 0V9Z'/><path d='M4 11H2m20 0h-2M4 16H2m20 0h-2M12 9V6m-3 7h.01M15 13h.01'/></svg>", "Bug Detection", "Identifies potential programming bugs.", "#16a36a"),
        ("<svg viewBox='0 0 24 24' fill='none' stroke='currentColor' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'><path d='m8 8-4 4 4 4M16 8l4 4-4 4M14 5l-4 14'/></svg>", "Code Quality", "Analyzes code structure and maintainability.", "#3994e8"),
        ("<svg viewBox='0 0 24 24' fill='none' stroke='currentColor' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'><path d='M9 3h6m-5 0v6l-5 9a2 2 0 0 0 2 3h10a2 2 0 0 0 2-3l-5-9V3'/><path d='M8 15h8'/></svg>", "Testing Agent", "Identifies testing opportunities and testability concerns.", "#8050dd"),
    ]
    for col, info in zip(cols, agent_info):
        with col:
            agent_card(*info)
    st.caption("Automated findings are suggestions and should be reviewed by a developer.")


# ---------------------------- CODE REVIEW --------------------------
# Users can paste code or upload a source file. Streamlit Ace is optional;
# the text-area fallback keeps the review workflow available without it.

elif current_page == "Code Review":
    header("Code Review", "Submit Python or C/C++ source code for multi-agent analysis.")
    c1, c2 = st.columns(2)
    with c1:
        language = st.selectbox("Programming language", ["Python", "C/C++"], key="review_language")
    with c2:
        uploaded = st.file_uploader("Upload source file", type=["py", "cpp", "cc", "c", "h", "hpp", "txt"])
    default_filename = "sample.py" if language == "Python" else "sample.cpp"
    code_from_file, filename = "", default_filename
    if uploaded is not None:
        try:
            code_from_file = uploaded.getvalue().decode("utf-8")
            filename = uploaded.name
            st.success(f"Loaded {filename}")
        except UnicodeDecodeError:
            st.error("The uploaded file must use UTF-8 encoding.")
    filename = st.text_input("File name", value=filename, key="filename_input")
    initial_code = code_from_file if uploaded is not None and code_from_file else st.session_state.source_code
    st.markdown("<div class='panel' style='padding:12px 15px;margin:8px 0'><b style='color:#60a5fa'>●</b> &nbsp; Source editor <span class='muted'>· Syntax highlighting available with Streamlit Ace</span></div>",
                unsafe_allow_html=True)
    try:
        from streamlit_ace import st_ace
        code = st_ace(
            value=initial_code,
            language="python" if language == "Python" else "c_cpp",
            theme="tomorrow_night",
            key=f"ace_{language}",
            height=390,
            font_size=14,
            tab_size=4,
            wrap=True,
            show_gutter=True,
            show_print_margin=False,
            auto_update=True,
        )
    except ImportError:
        st.info("Optional: run `pip install streamlit-ace` for a CodeMirror-style syntax-highlighted editor.")
        code = st.text_area("Source code", value=initial_code, height=390,
                            key=f"source_editor_{language}", label_visibility="collapsed")
    code = code if isinstance(code, str) else initial_code
    if st.button("⚡  Analyze Code", type="primary", use_container_width=True):
        if not code.strip():
            st.warning("Please paste or upload source code before analysis.")
        elif len(code) > 500_000:
            st.error("Please submit a source file smaller than 500 KB.")
        else:
            try:
                with st.spinner("Running all four specialist agents..."):
                    # The UI label is C/C++, while backend agents use the canonical "cpp" key.
                    analysis_language = "cpp" if language == "C/C++" else "python"
                    result = get_coordinator().analyze(
                        code=code,
                        language=analysis_language,
                        filename=filename.strip() or default_filename,
                    )
                # Keep the user-facing report label consistent with the dropdown.
                result["language"] = language
                st.session_state.review_result = result
                st.session_state.source_code = code
                st.session_state.uploaded_filename = filename.strip() or default_filename
                execution = result.get("agent_execution", {})
                st.success("Analysis completed.")
                x, y, z = st.columns(3)
                with x:
                    metric_card("TOTAL FINDINGS", result.get("total_findings", 0), "#356be0", "After deduplication")
                with y:
                    metric_card("AGENTS COMPLETED", execution.get("successful_agents", 0), "#23845c", "Out of four agents")
                with z:
                    metric_card("AGENT ERRORS", execution.get("failed_agents", 0), "#cf4952", "Execution failures")
                st.button(
                    "Open Review Results",
                    on_click=go,
                    args=("Review Results",),
                )
            except Exception as exc:
                st.error(f"Analysis could not be completed: {type(exc).__name__}: {exc}")


# --------------------------- REVIEW RESULTS ------------------------
# Present aggregate counts first, then let users filter and inspect findings.

elif current_page == "Review Results":
    result = st.session_state.review_result
    if not result:
        header("Review Results", "Your consolidated code-review report will appear here.")
        st.info("No analysis is available yet. Submit code from the Code Review page first.")
        st.button(
            "Go to Code Review",
            type="primary",
            on_click=go,
            args=("Code Review",),
        )
    else:
        header("Review Results", "Consolidated findings from the IntelliReview specialist agents.")
        findings = result.get("findings", [])
        severity = result.get("summary", {}).get("severity", {})
        execution = result.get("agent_execution", {})
        metrics = [
            ("TOTAL", result.get("total_findings", len(findings)), "#356be0"),
            ("CRITICAL", severity.get("critical", 0), "#cf4952"),
            ("HIGH", severity.get("high", 0), "#fb923c"),
            ("MEDIUM", severity.get("medium", 0), "#facc15"),
            ("LOW / INFO", severity.get("low", 0)+severity.get("info", 0), "#38bdf8"),
        ]
        cols = st.columns(5)
        for col, (label, value, color) in zip(cols, metrics):
            with col:
                metric_card(label, value, color, "Review findings")
        st.markdown("<h2 style='margin-top:28px'>Agent Execution</h2>", unsafe_allow_html=True)
        agent_labels = {"security":"Security Agent","bug_detection":"Bug Detection",
                        "code_quality":"Code Quality","testing":"Testing Agent"}
        cols = st.columns(4)
        for col, (key, label) in zip(cols, agent_labels.items()):
            status = execution.get("agents", {}).get(key, {})
            ok = status.get("status") == "completed"
            with col:
                metric_card(label.upper(), "COMPLETED" if ok else "FAILED / UNKNOWN",
                            "#23845c" if ok else "#cf4952",
                            f"{status.get('findings_count', 0)} findings")
        st.markdown("<h2 style='margin-top:28px'>Findings by Severity</h2>", unsafe_allow_html=True)
        chart = {
            "Severity": ["Critical","High","Medium","Low","Info"],
            "Findings": [severity.get(k,0) for k in ["critical","high","medium","low","info"]],
        }
        if sum(chart["Findings"]):
            st.bar_chart(chart, x="Severity", y="Findings", color="#2878ff", height=220)
        st.markdown("<h2 style='margin-top:28px'>Detailed Findings</h2>", unsafe_allow_html=True)
        agents = sorted({source for f in findings for source in f.get("agent_sources",[f.get("agent","Unknown")])})
        f1, f2 = st.columns(2)
        with f1:
            agent_filter = st.selectbox("Filter by agent", ["All Agents"]+agents)
        with f2:
            severity_filter = st.selectbox("Filter by severity", ["All Severities","Critical","High","Medium","Low","Info"])
        filtered = list(findings)
        if agent_filter != "All Agents":
            filtered = [f for f in filtered if agent_filter in f.get("agent_sources",[f.get("agent","Unknown")])]
        if severity_filter != "All Severities":
            filtered = [f for f in filtered if str(f.get("severity","info")).lower()==severity_filter.lower()]
        if not filtered:
            st.info("No findings match the selected filters.")
        else:
            st.caption(f"Showing {len(filtered)} of {len(findings)} findings")
            for i, item in enumerate(filtered, 1):
                show_finding(item, i)
        if result.get("agent_errors"):
            st.markdown("<h2>Agent Errors</h2>", unsafe_allow_html=True)
            for error in result["agent_errors"]:
                st.error(f"{error.get('agent','Unknown')}: {error.get('message','Unknown error')}")
        with st.expander("Report metadata and security limitations"):
            st.write(f"**Language:** {result.get('language','Unknown')}")
            st.write(f"**File:** {result.get('filename') or 'Not specified'}")
            st.code(result.get("source_hash", "Not available"))
            st.write(f"Findings before deduplication: {result.get('total_findings_before_deduplication','Not available')}")
            for item in findings:
                details = item.get("security_details")
                if details:
                    st.markdown("**Security Agent limitations**")
                    for limitation in details.get("limitations", []):
                        st.write(f"- {limitation}")
        st.button(
            "Analyze another file",
            type="primary",
            on_click=go,
            args=("Code Review",),
        )


# -------------------------------- ABOUT ----------------------------
# Describe the existing agent/coordinator architecture and its limitations.

elif current_page == "About":
    header("About IntelliReview", "A multi-agent intelligent system for automated source-code review.")
    st.markdown("""
    <div class="panel">
      <div class="eyebrow">PROJECT OVERVIEW</div>
      <h2>One workspace. Four specialist agents.</h2>
      <p class="copy">IntelliReview analyzes Python and C/C++ source code by combining trained
      machine-learning vulnerability classifiers with specialist static-analysis agents.
      A central Coordinator normalizes and consolidates the results into one report.</p>
    </div>
    """, unsafe_allow_html=True)
    st.markdown("<h2 style='margin-top:25px'>System Architecture</h2>", unsafe_allow_html=True)
    st.markdown("""
    <div class="panel" style="text-align:center">
      <b style="color:#60a5fa">STREAMLIT USER INTERFACE</b>
      <div class="muted">↓</div>
      <div style="padding:13px;border:1px solid #cbd5ff;border-radius:11px;background:#f2f4ff;color:#202b46">
        <b>CENTRAL COORDINATOR</b><div class="muted">Orchestration · Normalization · Deduplication · Prioritization</div>
      </div>
      <div class="muted">↓</div>
      <div style="display:grid;grid-template-columns:repeat(4,1fr);gap:8px">
        <div class="panel"><b style="color:#fb7185">Security</b><div class="muted">ML models</div></div>
        <div class="panel"><b style="color:#4ade80">Bug Detection</b><div class="muted">Static rules</div></div>
        <div class="panel"><b style="color:#38bdf8">Code Quality</b><div class="muted">AST / patterns</div></div>
        <div class="panel"><b style="color:#a78bfa">Testing</b><div class="muted">Static checks</div></div>
      </div>
      <div class="muted">↓</div><b style="color:#2874b8">CONSOLIDATED REVIEW REPORT</b>
    </div>""", unsafe_allow_html=True)
    st.markdown("<h2 style='margin-top:25px'>Technology Stack</h2>", unsafe_allow_html=True)
    tech = [("Python","Application logic"),("PyTorch","Neural models"),("Scikit-learn","Baseline classifier"),
            ("Streamlit","User interface"),("Pandas / NumPy","Data processing"),("Joblib","Model persistence"),
            ("Pytest","Automated testing"),("JSON","Configurations and reports")]
    cols = st.columns(4)
    for i,(name,desc) in enumerate(tech):
        with cols[i%4]:
            st.markdown(f"<div class='panel' style='margin-bottom:10px'><b>{name}</b><div class='muted'>{desc}</div></div>",unsafe_allow_html=True)
    st.warning("IntelliReview provides preliminary automated findings. Model predictions and static-analysis warnings require developer verification. The Testing Agent does not execute submitted programs.")
    st.caption("IntelliReview · University Semester Project")
