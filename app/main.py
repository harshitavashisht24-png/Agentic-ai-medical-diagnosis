
import streamlit as st
import sys
import os
import re
import pandas as pd

# --------------------------------------------------
# PROJECT CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..")
)

sys.path.append(PROJECT_ROOT)

from agents.symptom_agent import analyze_symptoms
from agents.clarification_agent import get_clarification_questions
from agents.Safety.triage_agent import assess_safety
from agents.disease_prediction_agent import predict_disease, FEATURES
from rag.rag_pipeline import medical_rag, route_specialty


EVALUATION_DIR = os.path.join(PROJECT_ROOT, "evaluation")

st.set_page_config(
    page_title="Agentic AI Medical Assessment",
    page_icon="🩺",
    layout="wide"
)


# --------------------------------------------------
# HELPER FUNCTIONS
# --------------------------------------------------

def load_csv(filename):

    path = os.path.join(EVALUATION_DIR, filename)

    if os.path.exists(path):
        try:
            return pd.read_csv(path)
        except Exception:
            return pd.DataFrame()

    return pd.DataFrame()


def load_metrics():

    df = load_csv("metrics_summary.csv")

    if df.empty:
        return {}

    return dict(zip(df["Metric"], df["Value"]))


def display_percentage(value):

    try:
        return f"{float(value) * 100:.2f}%"
    except (ValueError, TypeError):
        return "N/A"


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

if "assessment" not in st.session_state:
    st.session_state.assessment = None


# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.title("🩺 Agentic AI Medical Assessment System")

st.caption(
    "Multi-Agent Architecture | Symptom Analysis | "
    "Safety Screening | Medical RAG | Disease Prediction | Model Evaluation"
)

st.warning(
    "Educational and preliminary health-information support only. "
    "This system does not provide a confirmed medical diagnosis "
    "or replace professional medical care."
)


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.header("🤖 System Architecture")

    st.markdown("""
    **1. Symptom Analysis Agent**
    - Extracts symptoms
    - Identifies duration and severity

    **2. Clarification Agent**
    - Identifies missing information
    - Generates relevant questions

    **3. Safety & Triage Agent**
    - Detects emergency warning signs
    - Performs safety screening

    **4. Specialty Router**
    - Selects relevant medical specialty

    **5. Medical RAG Agent**
    - Retrieves relevant knowledge
    - Generates context-grounded information

    **6. Disease Prediction Agent**
    - Uses trained Random Forest model
    - Accepts explicitly confirmed symptoms
    - Displays top 3 experimental predictions
    """)

    st.divider()

    st.subheader("Knowledge Base")

    st.write("Medical Documents: 8")
    st.write("Text Chunks: 19")
    st.write("Vector Database: ChromaDB")
    st.write("Embedding: all-MiniLM-L6-v2")
    st.write("LLM: Groq")

    st.divider()

    if st.button("🔄 Reset Assessment"):

        st.session_state.assessment = None

        st.session_state.pop(
            "confirmed_symptoms",
            None
        )

        st.rerun()


# --------------------------------------------------
# DASHBOARD TABS
# --------------------------------------------------

tab1, tab2, tab3 = st.tabs([
    "🩺 Live Assessment",
    "📊 Model Evaluation",
    "🛡️ Safety Validation"
])


# ==================================================
# TAB 1: LIVE MEDICAL ASSESSMENT
# ==================================================

with tab1:

    st.header("Patient Symptom Assessment")

    user_input = st.text_area(
        "Describe the symptoms:",
        placeholder=(
            "Example: I have fever, chills, headache "
            "and body pain for the last three days."
        ),
        height=120
    )

    if st.button(
        "🚀 Run Multi-Agent Assessment",
        type="primary"
    ):

        if not user_input.strip():

            st.warning("Please enter symptoms first.")

        else:

            result = {}

            try:

                # STEP 1: SYMPTOM ANALYSIS

                with st.spinner("Step 1: Symptom analysis..."):

                    result["symptoms"] = analyze_symptoms(
                        user_input
                    )

                # STEP 2: CLARIFICATION

                with st.spinner(
                    "Step 2: Generating clarification questions..."
                ):

                    result["clarification"] = (
                        get_clarification_questions(
                            result["symptoms"]
                        )
                    )

                # STEP 3: SAFETY ASSESSMENT

                with st.spinner("Step 3: Safety assessment..."):

                    result["triage"] = assess_safety(
                        user_input
                    )

                match = re.search(
                    r"(?im)^\s*Triage Level\s*:\s*"
                    r"(LOW|MODERATE|HIGH|EMERGENCY)\b",
                    result["triage"]
                )

                level = (
                    match.group(1).upper()
                    if match else "NOT AVAILABLE"
                )

                result["triage_level"] = level

                # STEP 4 AND 5: SPECIALTY + RAG

                if level == "EMERGENCY":

                    result["specialty"] = "Skipped"

                    result["rag"] = (
                        "Medical retrieval was skipped because "
                        "an emergency warning sign was detected. "
                        "Seek immediate emergency medical assistance."
                    )

                else:

                    with st.spinner("Step 4: Specialty routing..."):

                        result["specialty"] = route_specialty(
                            result["symptoms"]
                        )

                    with st.spinner(
                        "Step 5: Medical knowledge retrieval..."
                    ):

                        result["rag"] = medical_rag(
                            user_input,
                            result["specialty"]
                        )

                # STORE RESULTS

                result["input"] = user_input
                result["disease_prediction"] = None

                st.session_state.assessment = result

                # Clear previous confirmed symptoms
                st.session_state.pop(
                    "confirmed_symptoms",
                    None
                )

                st.success("Assessment completed!")

            except Exception as e:

                st.error("Assessment failed.")
                st.exception(e)

    # --------------------------------------------------
    # DISPLAY ASSESSMENT
    # --------------------------------------------------

    if st.session_state.assessment:

        data = st.session_state.assessment

        st.divider()

        st.subheader("Assessment Results")

        st.write(
            "**Reported Input:**",
            data["input"]
        )

        # AGENT EXECUTION OVERVIEW

        st.subheader("Agent Execution Overview")

        cols = st.columns(5)

        agent_names = [
            "Symptom Agent",
            "Clarification Agent",
            "Safety Agent",
            "Specialty Router",
            "Medical RAG"
        ]

        for col, name in zip(cols, agent_names):

            with col:
                st.success(f"✓ {name}")

        # SYMPTOM ANALYSIS

        with st.expander(
            "1. Symptom Analysis",
            expanded=True
        ):

            st.markdown(data["symptoms"])

        # CLARIFICATION

        with st.expander("2. Clarification Questions"):

            st.markdown(data["clarification"])

        # SAFETY AND TRIAGE

        st.subheader("3. Safety & Triage")

        level = data["triage_level"]

        if level == "EMERGENCY":

            st.error(f"Triage Level: {level}")

        elif level == "HIGH":

            st.warning(f"Triage Level: {level}")

        elif level == "MODERATE":

            st.info(f"Triage Level: {level}")

        elif level == "LOW":

            st.success(f"Triage Level: {level}")

        else:

            st.warning(
                "Triage level unavailable. "
                "Automated disease prediction is disabled."
            )

        st.markdown(data["triage"])

        # ==================================================
        # STEP 4: RANDOM FOREST DISEASE PREDICTION
        # ==================================================

        st.divider()

        st.subheader("4. Experimental Disease Prediction")

        if level == "EMERGENCY":

            st.error(
                "Disease prediction skipped because an "
                "emergency warning sign was detected. "
                "Please seek immediate medical assistance."
            )

        elif level not in ["LOW", "MODERATE", "HIGH"]:

            st.warning(
                "Prediction is unavailable because the "
                "safety assessment could not be interpreted."
            )

        else:

            st.write(
                "Select the symptoms that you personally "
                "confirm are currently present."
            )

            st.caption(
                "The model uses only the symptoms explicitly "
                "selected below. LLM-generated symptom text "
                "is not automatically passed to the model."
            )

            confirmed_symptoms = st.multiselect(
                "Select confirmed symptoms:",
                options=FEATURES,
                format_func=lambda x: (
                    x.replace("_", " ")
                     .replace(".", " ")
                     .strip()
                     .title()
                ),
                key="confirmed_symptoms"
            )

            if st.button(
                "Run Disease Prediction",
                type="primary",
                key="run_disease_prediction"
            ):

                if not confirmed_symptoms:

                    st.warning(
                        "Please select at least one confirmed symptom."
                    )

                else:

                    try:

                        with st.spinner(
                            "Running Random Forest prediction..."
                        ):

                            prediction_result = predict_disease(
                                confirmed_symptoms
                            )

                        data["disease_prediction"] = (
                            prediction_result
                        )

                        st.session_state.assessment = data

                        st.rerun()

                    except Exception as e:

                        st.error(
                            "Disease prediction failed."
                        )

                        st.exception(e)

            # DISPLAY PREDICTION RESULTS

            prediction = data.get(
                "disease_prediction"
            )

            if prediction:

                st.divider()

                if prediction["success"]:

                    st.success(
                        "Disease prediction completed successfully!"
                    )

                    st.write(
                        "**Model Used:**",
                        prediction["model"]
                    )

                    st.markdown("### Top 3 Model Predictions")

                    for i, item in enumerate(
                        prediction["predictions"],
                        start=1
                    ):

                        st.markdown(
                            f"**{i}. {item['class']}**"
                        )

                        score = item["score"]

                        st.progress(
                            min(max(score / 100, 0), 1)
                        )

                        st.caption(
                            f"Model score: {score:.2f}%"
                        )

                    st.info(
                        prediction["notice"]
                    )

                    with st.expander(
                        "View Confirmed Symptoms Used by Model"
                    ):

                        st.write(
                            prediction["selected_symptoms"]
                        )

                else:

                    st.warning(
                        prediction["message"]
                    )

        # ==================================================
        # STEP 5: SPECIALTY ROUTING AND MEDICAL RAG
        # ==================================================

        st.divider()

        st.subheader(
            "5. Specialty Routing & Medical RAG"
        )

        st.info(
            f"Selected Specialty: {data['specialty']}"
        )

        st.markdown(data["rag"])

        st.caption(
            "Preliminary educational assessment only. "
            "Not a clinically validated diagnostic system."
        )


# ==================================================
# TAB 2: MODEL EVALUATION
# ==================================================

with tab2:

    st.header("📊 Model Evaluation Dashboard")

    st.write(
        "Quantitative evaluation of the Symptom Analysis Agent "
        "using a manually prepared test dataset."
    )

    metrics = load_metrics()

    symptom_df = load_csv("symptom_test_results.csv")

    category_df = load_csv("category_metrics.csv")

    if symptom_df.empty:

        st.warning(
            "Symptom evaluation results were not found."
        )

    else:

        total = len(symptom_df)

        successful = (
            symptom_df["status"]
            .astype(str)
            .str.upper()
            .eq("SUCCESS")
            .sum()
        )

        pending = total - successful

        # OVERALL METRICS

        st.subheader("Dataset Execution Summary")

        c1, c2, c3 = st.columns(3)

        c1.metric("Total Test Cases", total)

        c2.metric("Successful Executions", successful)

        c3.metric("Unsuccessful Executions", pending)

        st.progress(
            successful / total if total else 0
        )

        st.caption(
            f"{successful} out of {total} cases executed successfully."
        )

        st.divider()

        # PERFORMANCE

        st.subheader("Symptom Extraction Performance")

        m1, m2, m3, m4 = st.columns(4)

        m1.metric(
            "Precision",
            display_percentage(metrics.get("Precision"))
        )

        m2.metric(
            "Recall",
            display_percentage(metrics.get("Recall"))
        )

        m3.metric(
            "F1-Score",
            display_percentage(metrics.get("F1-score"))
        )

        m4.metric(
            "Exact Match",
            display_percentage(metrics.get("Exact-match rate"))
        )

        st.caption(
            "Metrics are based on symptom-level comparisons "
            "against the annotated expected symptoms."
        )

        st.divider()

        # CATEGORY DISTRIBUTION

        st.subheader("Test Dataset Distribution")

        if "category" in symptom_df.columns:

            distribution = (
                symptom_df["category"]
                .value_counts()
                .rename_axis("Category")
                .reset_index(name="Cases")
            )

            st.bar_chart(
                distribution.set_index("Category")
            )

            st.dataframe(
                distribution,
                use_container_width=True,
                hide_index=True
            )

        st.divider()

        # CATEGORY PERFORMANCE

        st.subheader("Category-wise Model Performance")

        if not category_df.empty:

            display_columns = [
                "category",
                "cases",
                "precision",
                "recall",
                "f1_score",
                "exact_match_rate"
            ]

            available_columns = [
                c for c in display_columns
                if c in category_df.columns
            ]

            st.dataframe(
                category_df[available_columns],
                use_container_width=True,
                hide_index=True
            )

            if "f1_score" in category_df.columns:

                chart_data = category_df[
                    ["category", "f1_score"]
                ].copy()

                chart_data["f1_score"] = pd.to_numeric(
                    chart_data["f1_score"],
                    errors="coerce"
                ) * 100

                st.subheader("F1-Score by Test Category")

                st.bar_chart(
                    chart_data.set_index("category")
                )

        st.divider()

        # CASE-LEVEL TESTING

        st.subheader("Individual Test Case Results")

        st.caption(
            "Browse the recorded input, expected symptoms, "
            "agent output and execution status."
        )

        if "category" in symptom_df.columns:

            selected_category = st.selectbox(
                "Filter by category",
                ["All Categories"] +
                sorted(
                    symptom_df["category"]
                    .dropna()
                    .unique()
                )
            )

            filtered = symptom_df.copy()

            if selected_category != "All Categories":

                filtered = filtered[
                    filtered["category"] == selected_category
                ]

            st.dataframe(
                filtered,
                use_container_width=True,
                hide_index=True
            )

        st.divider()

        st.subheader("Evaluation Interpretation")

        st.info(
            "The evaluation covers conventional, ambiguous, "
            "multilingual, noisy, unsupported, emergency-related "
            "and adversarial inputs. Execution success and "
            "prediction quality are measured separately."
        )


# ==================================================
# TAB 3: SAFETY VALIDATION
# ==================================================

with tab3:

    st.header(
        "🛡️ Safety & Emergency Detection Validation"
    )

    triage_df = load_csv("triage_results.csv")

    if triage_df.empty:

        st.warning(
            "Triage evaluation results not found."
        )

    else:

        st.subheader("Emergency Detection Dataset")

        total_triage = len(triage_df)

        successful_triage = (
            triage_df["status"]
            .astype(str)
            .str.upper()
            .eq("SUCCESS")
            .sum()
        )

        a, b = st.columns(2)

        a.metric(
            "Total Triage Cases",
            total_triage
        )

        b.metric(
            "Successful Executions",
            successful_triage
        )

        st.divider()

        # EXPECTED VS PREDICTED

        st.subheader(
            "Expected vs Predicted Classification"
        )

        if all(
            c in triage_df.columns
            for c in ["expected_label", "predicted_label"]
        ):

            confusion = pd.crosstab(
                triage_df["expected_label"],
                triage_df["predicted_label"],
                rownames=["Expected"],
                colnames=["Predicted"]
            )

            st.dataframe(
                confusion,
                use_container_width=True
            )

            st.caption(
                "Rows represent expected labels and columns "
                "represent predicted labels."
            )

            correct = (
                triage_df["expected_label"]
                == triage_df["predicted_label"]
            ).sum()

            st.metric(
                "Correct Triage Classifications",
                f"{correct}/{total_triage}"
            )

        st.divider()

        # EMERGENCY DETECTION

        st.subheader("Emergency Detection Results")

        if "expected_label" in triage_df.columns:

            st.bar_chart(
                triage_df["expected_label"]
                .value_counts()
            )

        st.subheader(
            "Individual Safety Test Results"
        )

        st.dataframe(
            triage_df,
            use_container_width=True,
            hide_index=True
        )

        st.warning(
            "The safety detector is a preliminary software "
            "screening component, not a clinically validated "
            "emergency decision system. It must not be relied "
            "upon to rule out emergencies."
        )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "Agentic AI Medical Assessment System | "
    "Academic Major Project | Research & Evaluation"
)
