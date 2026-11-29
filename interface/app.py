
"""
IntelliReview - Streamlit GUI

Light-themed interface for the Multi-Agent Code Review System.

Features:
- Home dashboard
- Python and C/C++ code review
- Source file upload
- Four-agent Coordinator integration
- Detailed findings and recommendations
- Review results with severity filters
- About page
"""

import streamlit as st

from agents.security_agent import SecurityAgent
from coordinator.coordinator import Coordinator


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="IntelliReview",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)


# =========================================================
# CUSTOM LIGHT THEME
# =========================================================

st.markdown(
    """
    <style>
    .stApp {
        background-color: #F7F9FC;
    }

    [data-testid="stSidebar"] {
        background-color: #FFFFFF;
        border-right: 1px solid #E5EAF2;
    }

    .main-title {
        color: #183B65;
        font-size: 32px;
        font-weight: 700;
        margin-bottom: 5px;
    }

    .subtitle {
        color: #64748B;
        font-size: 15px;
    }

    .stButton button {
        border-radius: 7px;
        font-weight: 600;
    }

    div[data-testid="stMetric"] {
        background-color: #FFFFFF;
        border: 1px solid #E5EAF2;
        padding: 15px;
        border-radius: 10px;
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# SESSION STATE
# =========================================================

if "review_result" not in st.session_state:
    st.session_state.review_result = None

if "source_code" not in st.session_state:
    st.session_state.source_code = ""

if "uploaded_filename" not in st.session_state:
    st.session_state.uploaded_filename = ""


# =========================================================
# COORDINATOR INITIALIZATION
# =========================================================

@st.cache_resource
def get_coordinator():

    security_agent = SecurityAgent()

    coordinator = Coordinator(
        security_agent=security_agent
    )

    return coordinator


# =========================================================
# NAVIGATION CALLBACK
# =========================================================

def navigate_to_code_review():
    st.session_state["navigation"] = "Code Review"


# =========================================================
# HEADER FUNCTION
# =========================================================

def show_header(title, description):

    st.markdown(
        f'<div class="main-title">{title}</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        f'<div class="subtitle">{description}</div>',
        unsafe_allow_html=True,
    )

    st.write("")


# =========================================================
# FINDING DISPLAY FUNCTION
# =========================================================

def display_finding(finding):

    severity = str(
        finding.get("severity", "info")
    ).lower()

    severity_icons = {
        "critical": "🔴",
        "high": "🟠",
        "medium": "🟡",
        "low": "🔵",
        "info": "⚪",
        "informational": "⚪",
    }

    icon = severity_icons.get(severity, "⚪")

    title = finding.get(
        "title",
        "Untitled Finding",
    )

    with st.container(border=True):

        st.markdown(f"### {icon} {title}")

        col1, col2, col3 = st.columns(3)

        col1.caption(
            f"Agent: {finding.get('agent', 'Unknown')}"
        )

        col2.caption(
            f"Severity: {severity.title()}"
        )

        line_start = finding.get("line_start")
        line_end = finding.get("line_end")

        if line_start is not None:

            location = f"Line {line_start}"

            if line_end is not None and line_end != line_start:
                location += f"–{line_end}"

        else:
            location = "Not specified"

        col3.caption(f"Location: {location}")

        st.markdown("**What is the issue?**")

        st.write(
            finding.get(
                "message",
                "No explanation provided.",
            )
        )

        evidence = finding.get("evidence")

        if evidence:

            st.markdown("**Code Evidence**")

            st.code(evidence)

        st.markdown("**Suggested Improvement**")

        st.write(
            finding.get(
                "recommendation",
                "No recommendation provided.",
            )
        )

        suggested_test = finding.get("suggested_test")

        if suggested_test:

            st.markdown("**Suggested Test**")

            st.info(suggested_test)

        suggested_tests = finding.get("suggested_tests", [])

        if suggested_tests:

            st.markdown("**Additional Suggested Tests**")

            for test in suggested_tests:
                st.write(f"- {test}")

        rule_id = finding.get("rule_id")

        if rule_id:
            st.caption(f"Rule ID: {rule_id}")


# =========================================================
# REVIEW RESULTS FUNCTION
# =========================================================

def display_results(result):

    findings = result.get("findings", [])

    summary = result.get("summary", {})

    execution = result.get("agent_execution", {})

    show_header(
        "Review Results",
        "Understand the issues detected in your source code.",
    )

    # -----------------------------------------------------
    # SUMMARY CARDS
    # -----------------------------------------------------

    st.subheader("Analysis Summary")

    total = result.get(
        "total_findings",
        len(findings),
    )

    severity = summary.get("severity", {})

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Findings",
        total,
    )

    col2.metric(
        "Critical",
        severity.get("critical", 0),
    )

    col3.metric(
        "High",
        severity.get("high", 0),
    )

    col4.metric(
        "Medium",
        severity.get("medium", 0),
    )

    st.write("")

    # -----------------------------------------------------
    # AGENT EXECUTION STATUS
    # -----------------------------------------------------

    st.subheader("Agent Execution")

    agent_names = {
        "security": "Security Agent",
        "bug_detection": "Bug Detection",
        "code_quality": "Code Quality",
        "testing": "Testing Agent",
    }

    agent_status = execution.get("agents", {})

    columns = st.columns(4)

    for index, (key, label) in enumerate(agent_names.items()):

        status = agent_status.get(key, {})

        with columns[index]:

            if status.get("status") == "completed":
                st.success(label)

            else:
                st.error(label)

            st.caption(
                f"{status.get('findings_count', 0)} findings"
            )

    st.divider()

    # -----------------------------------------------------
    # FINDING FILTERS
    # -----------------------------------------------------

    st.subheader("Detailed Findings")

    available_agents = sorted({
        source
        for finding in findings
        for source in finding.get(
            "agent_sources",
            [finding.get("agent", "Unknown")],
        )
    })

    filter_col1, filter_col2 = st.columns(2)

    with filter_col1:

        selected_agent = st.selectbox(
            "Filter by Agent",
            ["All Agents"] + available_agents,
        )

    with filter_col2:

        selected_severity = st.selectbox(
            "Filter by Severity",
            [
                "All Severities",
                "Critical",
                "High",
                "Medium",
                "Low",
                "Info",
            ],
        )

    filtered_findings = findings.copy()

    if selected_agent != "All Agents":

        filtered_findings = [
            finding
            for finding in filtered_findings
            if selected_agent in finding.get(
                "agent_sources",
                [finding.get("agent", "Unknown")],
            )
        ]

    if selected_severity != "All Severities":

        filtered_findings = [
            finding
            for finding in filtered_findings
            if finding.get(
                "severity",
                "info",
            ).lower() == selected_severity.lower()
        ]

    # -----------------------------------------------------
    # DISPLAY FINDINGS
    # -----------------------------------------------------

    if not filtered_findings:

        st.info(
            "No findings match the selected filters."
        )

    else:

        st.caption(
            f"Showing {len(filtered_findings)} finding(s)"
        )

        for finding in filtered_findings:
            display_finding(finding)

    # -----------------------------------------------------
    # SECURITY LIMITATIONS
    # -----------------------------------------------------

    security_findings = [
        finding
        for finding in findings
        if "security" in finding.get(
            "agent",
            "",
        ).lower()
    ]

    for finding in security_findings:

        details = finding.get("security_details")

        if details:

            limitations = details.get("limitations", [])

            if limitations:

                with st.expander(
                    "Security Analysis Limitations"
                ):

                    for limitation in limitations:
                        st.write(f"- {limitation}")

    # -----------------------------------------------------
    # AGENT ERRORS
    # -----------------------------------------------------

    errors = result.get("agent_errors", [])

    if errors:

        st.warning(
            "Some agents could not complete their analysis."
        )

        for error in errors:

            st.write(
                f"**{error.get('agent', 'Unknown')}**: "
                f"{error.get('message', 'Unknown error')}"
            )

    # -----------------------------------------------------
    # REPORT INFORMATION
    # -----------------------------------------------------

    st.divider()

    col1, col2 = st.columns(2)

    col1.caption(
        f"Language: {result.get('language', 'Unknown')}"
    )

    col2.caption(
        f"File: {result.get('filename') or 'Not specified'}"
    )


# =========================================================
# SIDEBAR NAVIGATION
# =========================================================

with st.sidebar:

    st.markdown("## 🔍 IntelliReview")

    st.caption("AI-Powered Code Review")

    st.divider()

    page = st.radio(
        "Navigation",
        [
            "Home",
            "Code Review",
            "Review Results",
            "About",
        ],
        key="navigation",
    )

    st.divider()

    st.caption(
        "Multi-Agent Intelligent System"
    )


# =========================================================
# HOME PAGE
# =========================================================

if page == "Home":

    show_header(
        "Welcome to IntelliReview",
        "Analyze your code and understand potential issues.",
    )

    col1, col2 = st.columns([2, 1])

    with col1:

        st.markdown("### Automated Code Review")

        st.write(
            "IntelliReview uses four independent AI agents "
            "to analyze source code and provide understandable "
            "review findings."
        )

        st.write("")

        st.button(
            "Start Code Review",
            type="primary",
            on_click=navigate_to_code_review,
        )

    with col2:

        st.info(
            "**Supported Languages**\n\n"
            "- Python\n"
            "- C/C++"
        )

    st.divider()

    st.subheader("Four Specialist Agents")

    columns = st.columns(4)

    agent_descriptions = [
        (
            "🛡️ Security Agent",
            "Security classification",
        ),
        (
            "🐛 Bug Detection",
            "Potential programming bugs",
        ),
        (
            "💻 Code Quality",
            "Code structure and maintainability",
        ),
        (
            "🧪 Testing Agent",
            "Testing opportunities",
        ),
    ]

    for column, (name, description) in zip(
        columns,
        agent_descriptions,
    ):

        with column:

            with st.container(border=True):

                st.markdown(f"**{name}**")

                st.caption(description)


# =========================================================
# CODE REVIEW PAGE
# =========================================================

elif page == "Code Review":

    show_header(
        "Code Review",
        "Submit your source code for analysis.",
    )

    # -----------------------------------------------------
    # LANGUAGE SELECTION
    # -----------------------------------------------------

    language = st.selectbox(
        "Select Programming Language",
        [
            "Python",
            "C/C++",
        ],
    )

    # -----------------------------------------------------
    # FILE UPLOAD
    # -----------------------------------------------------

    uploaded_file = st.file_uploader(
        "Upload Source File (Optional)",
        type=[
            "py",
            "cpp",
            "cc",
            "c",
            "h",
            "hpp",
            "txt",
        ],
    )

    uploaded_code = ""

    if language == "Python":
        default_filename = "sample.py"

    else:
        default_filename = "sample.cpp"

    filename = default_filename

    if uploaded_file is not None:

        try:

            uploaded_code = uploaded_file.getvalue().decode(
                "utf-8"
            )

            filename = uploaded_file.name

            st.success(
                f"Uploaded: {uploaded_file.name}"
            )

        except UnicodeDecodeError:

            st.error(
                "The uploaded file must use UTF-8 encoding."
            )

    # -----------------------------------------------------
    # SOURCE CODE EDITOR
    # -----------------------------------------------------

    default_code = (
        uploaded_code
        if uploaded_file is not None
        else st.session_state.source_code
    )

    code = st.text_area(
        "Source Code",
        value=default_code,
        height=350,
        placeholder="Paste your source code here...",
        key="review_code_editor",
    )

    filename = st.text_input(
        "File Name",
        value=filename,
    )

    st.write("")

    # -----------------------------------------------------
    # ANALYZE BUTTON
    # -----------------------------------------------------

    if st.button(
        "Analyze Code",
        type="primary",
        use_container_width=True,
    ):

        if not code.strip():

            st.warning(
                "Please enter or upload source code."
            )

        else:

            try:

                with st.spinner(
                    "Analyzing code with four specialist agents..."
                ):

                    coordinator = get_coordinator()

                    result = coordinator.analyze(
                        code=code,
                        language=language,
                        filename=filename,
                    )

                    st.session_state.review_result = result

                    st.session_state.source_code = code

                    st.session_state.uploaded_filename = filename

                st.success(
                    "Code analysis completed successfully."
                )

                st.subheader("Quick Summary")

                col1, col2 = st.columns(2)

                col1.metric(
                    "Total Findings",
                    result.get("total_findings", 0),
                )

                col2.metric(
                    "Successful Agents",
                    result.get(
                        "agent_execution",
                        {},
                    ).get(
                        "successful_agents",
                        0,
                    ),
                )

                st.info(
                    "Open the Review Results page to see "
                    "detailed explanations and suggested improvements."
                )

            except Exception as error:

                st.error(
                    f"Analysis could not be completed: {error}"
                )


# =========================================================
# REVIEW RESULTS PAGE
# =========================================================

elif page == "Review Results":

    if st.session_state.review_result is None:

        show_header(
            "Review Results",
            "Your analysis report will appear here.",
        )

        st.info(
            "No review results are available yet. "
            "Go to Code Review and analyze your source code first."
        )

        st.button(
            "Start Code Review",
            type="primary",
            on_click=navigate_to_code_review,
        )

    else:

        display_results(
            st.session_state.review_result
        )


# =========================================================
# ABOUT PAGE
# =========================================================

elif page == "About":

    show_header(
        "About IntelliReview",
        "A Multi-Agent Intelligent System for Automated Code Review.",
    )

    st.markdown("### Project Overview")

    st.write(
        "IntelliReview analyzes Python and C/C++ source code "
        "using four independent specialist agents coordinated "
        "through a central Coordinator."
    )

    st.divider()

    st.markdown("### System Components")

    components = [
        (
            "Security Agent",
            "Performs model-based security classification.",
        ),
        (
            "Bug Detection Agent",
            "Identifies potential programming bugs.",
        ),
        (
            "Code Quality Agent",
            "Analyzes code structure and maintainability.",
        ),
        (
            "Testing Agent",
            "Identifies testing opportunities and testability concerns.",
        ),
        (
            "Coordinator",
            "Runs agents and consolidates their findings.",
        ),
    ]

    for name, description in components:

        with st.container(border=True):

            st.markdown(f"**{name}**")

            st.caption(description)

    st.divider()

    st.markdown("### Supported Languages")

    st.write(
        "- Python\n"
        "- C/C++"
    )

    st.divider()

    st.caption(
        "IntelliReview - University Semester Project"
    )

    st.info(
        "Automated findings are suggestions and should be "
        "reviewed by a developer."
    )
