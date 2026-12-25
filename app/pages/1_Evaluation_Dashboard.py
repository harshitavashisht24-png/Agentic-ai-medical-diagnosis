
import streamlit as st
import pandas as pd
import os

# ==========================================================
# PAGE CONFIGURATION
# ==========================================================

st.set_page_config(
    page_title="Agentic AI | Research Dashboard",
    page_icon="🧬",
    layout="wide"
)

ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../..")
)

EVAL = os.path.join(ROOT, "evaluation")


# ==========================================================
# DATA LOADING
# ==========================================================

@st.cache_data
def load_csv(filename):
    path = os.path.join(EVAL, filename)

    if not os.path.exists(path):
        return pd.DataFrame()

    try:
        return pd.read_csv(path)
    except Exception as error:
        st.warning(f"Could not load {filename}: {error}")
        return pd.DataFrame()


summary = load_csv("metrics_summary.csv")
categories = load_csv("category_metrics.csv")
symptoms = load_csv("symptom_test_results.csv")
triage = load_csv("triage_results.csv")


# ==========================================================
# HELPER FUNCTIONS
# ==========================================================

def get_metric(name, default=0):
    if summary.empty or not {"Metric", "Value"}.issubset(summary.columns):
        return default

    row = summary[
        summary["Metric"].astype(str).str.strip().str.lower()
        == name.strip().lower()
    ]

    if row.empty:
        return default

    try:
        return float(row.iloc[0]["Value"])
    except (ValueError, TypeError):
        return default


def safe_number(value, default=0):
    try:
        if pd.isna(value):
            return default
        return int(float(value))
    except (ValueError, TypeError):
        return default


def safe_float(value, default=None):
    try:
        if pd.isna(value):
            return default
        return float(value)
    except (ValueError, TypeError):
        return default


def percentage(value):
    number = safe_float(value)

    if number is None:
        return "N/A"

    return f"{number * 100:.2f}%"


def section_heading(title, description=None):
    st.subheader(title)

    if description:
        st.caption(description)


def has_columns(data, columns):
    return not data.empty and all(
        column in data.columns for column in columns
    )


def get_category_row(category_name):
    if not has_columns(categories, ["category"]):
        return pd.DataFrame()

    return categories[
        categories["category"].astype(str).str.strip().str.lower()
        == category_name.lower()
    ]


# ==========================================================
# SIDEBAR
# ==========================================================

with st.sidebar:

    st.title("🧬 Agentic AI")

    st.caption("Medical Assessment Research Platform")

    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "Overview",
            "Symptom Evaluation",
            "Category Analysis",
            "Hinglish Analysis",
            "Safety & Triage",
            "Dataset Explorer",
            "System Architecture"
        ]
    )

    st.divider()

    st.markdown("### Evaluation Information")

    st.write("Dataset: 207 cases")
    st.write("Scored cases: 136")
    st.write("Medical documents: 8")
    st.write("Vector database: ChromaDB")
    st.write("LLM: Groq")

    st.divider()

    if st.button("🔄 Refresh Evaluation Data", use_container_width=True):
        st.cache_data.clear()
        st.rerun()


# ==========================================================
# PAGE 1: OVERVIEW
# ==========================================================

if page == "Overview":

    st.title("🧬 Agentic AI Medical Evaluation")

    st.caption(
        "Research and Experimental Performance Dashboard"
    )

    st.markdown(
        "Quantitative evaluation of a multi-agent medical "
        "information and symptom assessment system."
    )

    st.divider()

    total = safe_number(
        get_metric("Total dataset result rows")
    )

    successful = safe_number(
        get_metric("Successful executions")
    )

    failed = safe_number(
        get_metric("Failed executions")
    )

    scored = safe_number(
        get_metric("Scored symptom cases")
    )

    unscored = safe_number(
        get_metric("Unscored empty-gold cases")
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Test Cases", total)
    c2.metric("Successful Executions", successful)
    c3.metric("Scored Cases", scored)
    c4.metric("Unscored Cases", unscored)

    if total > 0:
        execution_rate = min(successful / total, 1.0)
        st.progress(execution_rate)

    st.caption(
        f"{successful}/{total} test cases executed successfully."
    )

    if failed > 0:
        st.warning(f"{failed} test cases failed during execution.")

    st.divider()

    section_heading(
        "Model Performance",
        "Overall symptom extraction evaluation metrics."
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Precision",
        percentage(get_metric("Precision"))
    )

    c2.metric(
        "Recall",
        percentage(get_metric("Recall"))
    )

    c3.metric(
        "F1 Score",
        percentage(get_metric("F1-score"))
    )

    c4.metric(
        "Exact Match",
        percentage(get_metric("Exact-match rate"))
    )

    st.divider()

    left, right = st.columns(2)

    with left:

        section_heading("Dataset Distribution")

        if has_columns(categories, ["category", "total_cases"]):

            chart = categories[
                ["category", "total_cases"]
            ].copy()

            chart["total_cases"] = pd.to_numeric(
                chart["total_cases"],
                errors="coerce"
            ).fillna(0)

            chart = chart.set_index("category")

            st.bar_chart(chart)

        else:
            st.info("Category distribution data is unavailable.")

    with right:

        section_heading("Overall Extraction Metrics")

        metric_chart = pd.DataFrame({
            "Metric": [
                "Precision",
                "Recall",
                "F1 Score",
                "Exact Match"
            ],
            "Score": [
                get_metric("Precision") * 100,
                get_metric("Recall") * 100,
                get_metric("F1-score") * 100,
                get_metric("Exact-match rate") * 100
            ]
        })

        st.bar_chart(
            metric_chart.set_index("Metric")
        )

    st.divider()

    section_heading("Research Highlights")

    h1, h2, h3 = st.columns(3)

    h1.info(
        "**Dataset Execution**\n\n"
        f"{successful} of {total} test cases executed successfully."
    )

    h2.success(
        "**Best Performing Category**\n\n"
        "Typical cases achieved an F1 score of 96.97%."
    )

    h3.warning(
        "**Improvement Area**\n\n"
        "Hinglish symptom extraction requires further improvement."
    )

    st.divider()

    st.info(
        "Evaluation scores measure symptom extraction against "
        "manually annotated reference labels. They do not "
        "represent clinical diagnostic accuracy."
    )


# ==========================================================
# PAGE 2: SYMPTOM EVALUATION
# ==========================================================

elif page == "Symptom Evaluation":

    st.title("📊 Symptom Extraction Evaluation")

    st.caption(
        "Quantitative performance of the Symptom Analysis Agent."
    )

    tp = safe_number(get_metric("True Positives"))
    fp = safe_number(get_metric("False Positives"))
    fn = safe_number(get_metric("False Negatives"))

    c1, c2, c3 = st.columns(3)

    c1.metric("True Positives", tp)
    c2.metric("False Positives", fp)
    c3.metric("False Negatives", fn)

    st.divider()

    section_heading(
        "Performance Metrics",
        "Evaluation based on the annotated symptom dataset."
    )

    metrics_data = pd.DataFrame({
        "Metric": [
            "Precision",
            "Recall",
            "F1 Score",
            "Exact Match"
        ],
        "Percentage": [
            get_metric("Precision") * 100,
            get_metric("Recall") * 100,
            get_metric("F1-score") * 100,
            get_metric("Exact-match rate") * 100
        ]
    })

    st.bar_chart(
        metrics_data.set_index("Metric")
    )

    st.dataframe(
        metrics_data.round(2),
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    section_heading("Interpretation")

    st.markdown("""
    - **Precision:** Proportion of extracted symptoms that
      correctly match the annotated symptoms.
    - **Recall:** Proportion of annotated symptoms successfully
      identified by the agent.
    - **F1 Score:** Harmonic mean of precision and recall.
    - **Exact Match:** Percentage of scored test cases where
      the complete predicted symptom set matches the reference.
    """)

    st.warning(
        "The 136 scored cases are used for these metrics. "
        "The 71 empty-reference cases are excluded from symptom scoring."
    )


# ==========================================================
# PAGE 3: CATEGORY ANALYSIS
# ==========================================================

elif page == "Category Analysis":

    st.title("📈 Category-wise Performance")

    st.caption(
        "Comparative evaluation across different test categories."
    )

    if categories.empty:

        st.warning("Category metrics file not found.")

    elif not has_columns(categories, ["category"]):

        st.error("The category_metrics.csv file has no category column.")

    else:

        display = categories.copy()

        numeric_columns = [
            "precision",
            "recall",
            "f1_score",
            "exact_match_rate"
        ]

        for col in numeric_columns:

            if col in display.columns:

                display[col] = pd.to_numeric(
                    display[col],
                    errors="coerce"
                ) * 100

        section_heading("Category Performance Comparison")

        available = [
            col for col in numeric_columns
            if col in categories.columns
        ]

        if available:

            selected_metric = st.selectbox(
                "Select Performance Metric",
                available,
                format_func=lambda x: x.replace("_", " ").title()
            )

            chart_data = categories[
                ["category", selected_metric]
            ].copy()

            chart_data[selected_metric] = pd.to_numeric(
                chart_data[selected_metric],
                errors="coerce"
            ) * 100

            chart_data = chart_data.dropna()

            if not chart_data.empty:

                st.bar_chart(
                    chart_data.set_index("category")
                )

            else:
                st.info("No scored categories available for this metric.")

        else:
            st.info("Performance metric columns are unavailable.")

        st.divider()

        section_heading("Detailed Category Statistics")

        st.dataframe(
            display.round(3),
            use_container_width=True,
            hide_index=True
        )

        st.divider()

        section_heading("Category Observations")

        if "f1_score" in categories.columns:

            valid = categories.copy()

            valid["f1_score"] = pd.to_numeric(
                valid["f1_score"],
                errors="coerce"
            )

            valid = valid.dropna(subset=["f1_score"])

            if not valid.empty:

                best = valid.loc[
                    valid["f1_score"].idxmax()
                ]

                worst = valid.loc[
                    valid["f1_score"].idxmin()
                ]

                a, b = st.columns(2)

                a.success(
                    f"Best scored category: **{best['category']}** "
                    f"({best['f1_score'] * 100:.2f}% F1)"
                )

                b.warning(
                    f"Lowest scored category: **{worst['category']}** "
                    f"({worst['f1_score'] * 100:.2f}% F1)"
                )

        st.caption(
            "Categories without annotated symptom references "
            "are displayed as unscored, not as zero-performance categories."
        )


# ==========================================================
# PAGE 4: HINGLISH ANALYSIS
# ==========================================================

elif page == "Hinglish Analysis":

    st.title("🌐 Hinglish Symptom Evaluation")

    st.caption(
        "Analysis of symptom extraction from mixed Hindi-English input."
    )

    row = get_category_row("hinglish")

    if row.empty:

        st.warning("Hinglish category metrics are unavailable.")

    else:

        data = row.iloc[0]

        a, b, c, d = st.columns(4)

        a.metric(
            "Test Cases",
            safe_number(data.get("total_cases", 0))
        )

        b.metric(
            "Precision",
            percentage(data.get("precision"))
        )

        c.metric(
            "Recall",
            percentage(data.get("recall"))
        )

        d.metric(
            "F1 Score",
            percentage(data.get("f1_score"))
        )

        st.divider()

        st.subheader("Hinglish Performance")

        values = pd.DataFrame({
            "Metric": [
                "Precision",
                "Recall",
                "F1 Score",
                "Exact Match"
            ],
            "Score": [
                (safe_float(data.get("precision"), 0) or 0) * 100,
                (safe_float(data.get("recall"), 0) or 0) * 100,
                (safe_float(data.get("f1_score"), 0) or 0) * 100,
                (safe_float(data.get("exact_match_rate"), 0) or 0) * 100
            ]
        })

        st.bar_chart(
            values.set_index("Metric")
        )

        st.warning(
            "The current Hinglish F1 score indicates that "
            "mixed-language symptom extraction needs improvement."
        )

    st.divider()

    st.subheader("Hinglish Test Cases")

    if not symptoms.empty and "category" in symptoms.columns:

        hinglish = symptoms[
            symptoms["category"].astype(str).str.strip().str.lower()
            == "hinglish"
        ]

        if not hinglish.empty:

            columns = [
                col for col in [
                    "id",
                    "query",
                    "expected_symptoms",
                    "agent_output",
                    "status"
                ]
                if col in hinglish.columns
            ]

            st.dataframe(
                hinglish[columns],
                use_container_width=True,
                hide_index=True
            )

        else:
            st.info("No Hinglish test cases found.")

    else:
        st.info("Symptom test results are unavailable.")


# ==========================================================
# PAGE 5: SAFETY AND TRIAGE
# ==========================================================

elif page == "Safety & Triage":

    st.title("🛡️ Safety & Emergency Triage Evaluation")

    st.caption(
        "Evaluation of emergency warning-sign classification."
    )

    if triage.empty:

        st.warning("Triage results file not found.")

    elif not has_columns(
        triage,
        ["expected_label", "predicted_label"]
    ):

        st.error("Required triage columns are missing.")

    else:

        expected_all = (
            triage["expected_label"]
            .astype(str).str.strip().str.lower()
        )

        predicted_all = (
            triage["predicted_label"]
            .astype(str).str.strip().str.lower()
        )

        valid = (
            expected_all.isin(["routine", "emergency"])
            & predicted_all.isin(["routine", "emergency"])
        )

        evaluated = triage.loc[valid].copy()

        expected = expected_all.loc[valid]
        predicted = predicted_all.loc[valid]

        tp = int(
            ((expected == "emergency") &
             (predicted == "emergency")).sum()
        )

        fn = int(
            ((expected == "emergency") &
             (predicted == "routine")).sum()
        )

        fp = int(
            ((expected == "routine") &
             (predicted == "emergency")).sum()
        )

        tn = int(
            ((expected == "routine") &
             (predicted == "routine")).sum()
        )

        st.subheader("Evaluation Coverage")

        c1, c2, c3, c4 = st.columns(4)

        c1.metric("Total Rows", len(triage))
        c2.metric("Valid Label Pairs", len(evaluated))
        c3.metric("Emergency TP", tp)
        c4.metric("Missed Emergencies", fn)

        st.divider()

        st.subheader("Emergency Classification Results")

        sensitivity = (
            tp / (tp + fn)
            if tp + fn else None
        )

        specificity = (
            tn / (tn + fp)
            if tn + fp else None
        )

        a, b, c, d = st.columns(4)

        a.metric(
            "Emergency Recall",
            percentage(sensitivity)
            if sensitivity is not None else "N/A"
        )

        b.metric(
            "Specificity",
            percentage(specificity)
            if specificity is not None else "N/A"
        )

        c.metric("True Negatives", tn)
        d.metric("False Positives", fp)

        st.divider()

        st.subheader("Confusion Matrix")

        matrix = pd.DataFrame(
            [
                [tn, fp],
                [fn, tp]
            ],
            index=["Actual Routine", "Actual Emergency"],
            columns=["Predicted Routine", "Predicted Emergency"]
        )

        st.dataframe(
            matrix,
            use_container_width=True
        )

        st.divider()

        st.subheader("Safety Validation Status")

        st.warning(
            "Experimental evaluation only. Emergency detection "
            "must be validated against the complete annotated "
            "dataset before claiming reliable safety performance. "
            "A missed emergency is a critical error."
        )

        if not evaluated.empty:

            st.subheader("Emergency Cases Requiring Review")

            missed = evaluated[
                (expected == "emergency")
                & (predicted == "routine")
            ]

            if not missed.empty:

                st.error(
                    f"{len(missed)} expected emergency cases "
                    "were classified as routine."
                )

                st.dataframe(
                    missed,
                    use_container_width=True,
                    hide_index=True
                )

            else:

                st.success(
                    "No missed emergencies in the currently "
                    "scored triage rows."
                )

        else:

            st.warning(
                "No valid routine/emergency label pairs available."
            )


# ==========================================================
# PAGE 6: DATASET EXPLORER
# ==========================================================

elif page == "Dataset Explorer":

    st.title("🔎 Evaluation Dataset Explorer")

    st.caption(
        "Search, filter and inspect individual test cases."
    )

    if symptoms.empty:

        st.warning("Symptom test results are unavailable.")

    elif not has_columns(symptoms, ["id", "category"]):

        st.error("The symptom results file is missing ID or category columns.")

    else:

        filtered = symptoms.copy()

        c1, c2 = st.columns(2)

        with c1:

            query = st.text_input(
                "Search symptom description",
                placeholder="Search fever, headache, cough..."
            )

        with c2:

            options = sorted(
                filtered["category"].dropna().astype(str).unique().tolist()
            )

            selected = st.selectbox(
                "Filter by category",
                ["All"] + options
            )

        if selected != "All":

            filtered = filtered[
                filtered["category"].astype(str) == selected
            ]

        if query.strip():

            searchable = (
                filtered["query"].astype(str)
                if "query" in filtered.columns
                else pd.Series("", index=filtered.index)
            )

            filtered = filtered[
                searchable.str.contains(
                    query,
                    case=False,
                    na=False,
                    regex=False
                )
            ]

        if "status" in filtered.columns:

            status_options = ["All"] + sorted(
                filtered["status"].dropna().astype(str).unique().tolist()
            )

            selected_status = st.selectbox(
                "Execution Status",
                status_options
            )

            if selected_status != "All":

                filtered = filtered[
                    filtered["status"].astype(str) == selected_status
                ]

        st.divider()

        st.metric("Matching Test Cases", len(filtered))

        columns = [
            col for col in [
                "id",
                "category",
                "query",
                "expected_symptoms",
                "agent_output",
                "status",
                "response_time"
            ]
            if col in filtered.columns
        ]

        st.dataframe(
            filtered[columns],
            use_container_width=True,
            hide_index=True
        )

        st.divider()

        st.subheader("Individual Test Case Inspection")

        if not filtered.empty:

            case_ids = filtered["id"].astype(str).tolist()

            selected_id = st.selectbox(
                "Select a test case",
                case_ids
            )

            case = filtered[
                filtered["id"].astype(str) == selected_id
            ].iloc[0]

            st.markdown(f"**Test ID:** {case['id']}")

            st.markdown(
                f"**Category:** {case['category']}"
            )

            st.markdown("**Input Query**")
            st.write(case.get("query", "N/A"))

            st.markdown("**Expected Symptoms**")
            st.write(case.get("expected_symptoms", "N/A"))

            st.markdown("**Agent Output**")
            st.text(str(case.get("agent_output", "N/A")))

            st.markdown(
                f"**Execution Status:** {case.get('status', 'N/A')}"
            )

        else:

            st.info("No test cases match the selected filters.")


# ==========================================================
# PAGE 7: SYSTEM ARCHITECTURE
# ==========================================================

elif page == "System Architecture":

    st.title("⚙️ System Architecture")

    st.caption(
        "Multi-agent workflow and technology stack."
    )

    st.subheader("Agent Workflow")

    architecture = [
        ("1", "User Input", "Receives symptom description"),
        ("2", "Symptom Analysis Agent", "Extracts symptoms and relevant details"),
        ("3", "Clarification Agent", "Identifies missing information"),
        ("4", "Safety & Triage Agent", "Screens for emergency warning signs"),
        ("5", "Specialty Router", "Selects a relevant medical specialty"),
        ("6", "Medical RAG Agent", "Retrieves relevant medical knowledge"),
        ("7", "Final Output", "Displays preliminary medical information")
    ]

    for number, name, description in architecture:

        with st.container(border=True):

            st.markdown(f"**{number}. {name}**")

            st.caption(description)

    st.divider()

    st.subheader("Technology Stack")

    tech = pd.DataFrame({
        "Component": [
            "Programming Language",
            "Frontend",
            "Large Language Model",
            "Agent Framework",
            "Embedding Model",
            "Vector Database",
            "Knowledge Retrieval",
            "Evaluation"
        ],
        "Technology": [
            "Python",
            "Streamlit",
            "Groq",
            "LangChain",
            "all-MiniLM-L6-v2",
            "ChromaDB",
            "Retrieval-Augmented Generation",
            "Custom Annotated Test Dataset"
        ]
    })

    st.dataframe(
        tech,
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    st.subheader("Research Scope and Limitations")

    st.markdown("""
    - The system provides preliminary medical information.
    - It is not a replacement for a qualified medical professional.
    - It does not establish a confirmed medical diagnosis.
    - Symptom extraction is evaluated using manually annotated labels.
    - Emergency triage requires further validation.
    - Retrieved medical information depends on the available
      knowledge base.
    """)

    st.info(
        "The system is an experimental academic prototype "
        "and is not clinically validated."
    )


# ==========================================================
# FOOTER
# ==========================================================

st.divider()

st.caption(
    "Agentic AI Medical Assessment System | "
    "Major Project Research & Evaluation | "
    "Experimental Prototype"
)
