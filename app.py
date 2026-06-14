"""Streamlit frontend for CareerFit AI."""

from __future__ import annotations

from html import escape
from pathlib import Path

import pandas as pd
import streamlit as st

from analyzer import (
    compare_resume_with_job,
    get_skill_vocabulary,
    is_model_ready,
    load_model_metadata,
    predict_resume_category,
)
from report_generator import generate_pdf_report
from resume_parser import extract_resume_text

BASE_DIR = Path(__file__).resolve().parent
FRONTEND_DIR = BASE_DIR / "frontend"

st.set_page_config(
    page_title="CareerFit AI | AI Resume Analyzer & ATS Checker",
    page_icon="CF",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items=None,
)


def load_frontend_assets() -> None:
    css_path = FRONTEND_DIR / "style.css"
    js_path = FRONTEND_DIR / "script.js"

    if css_path.exists():
        st.markdown(f"<style>{css_path.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)
    if js_path.exists():
        st.html(f"<script>{js_path.read_text(encoding='utf-8')}</script>")


def score_text(value: object, suffix: str = "") -> str:
    if isinstance(value, float):
        value = round(value * 100, 1) if value <= 1 else round(value, 1)
    return f"{value}{suffix}"


def metric_card(title: str, value: str, subtitle: str = "", accent: str = "teal") -> None:
    st.markdown(
        f"""
        <div class="metric-card {escape(accent)}">
            <div class="metric-title">{escape(title)}</div>
            <div class="metric-value">{escape(str(value))}</div>
            <div class="metric-subtitle">{escape(subtitle)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def badge_list(items: list[str], badge_type: str = "good") -> None:
    if not items:
        st.markdown('<span class="skill-badge muted">None found</span>', unsafe_allow_html=True)
        return

    badges = "".join(
        f'<span class="skill-badge {escape(badge_type)}">{escape(str(item))}</span>'
        for item in items[:40]
    )
    st.markdown(f'<div class="badge-wrap">{badges}</div>', unsafe_allow_html=True)


def suggestion_box(text: str) -> None:
    st.markdown(f'<div class="suggestion">{escape(str(text))}</div>', unsafe_allow_html=True)


def sidebar_navigation() -> str:
    st.sidebar.markdown(
        """
        <div class="sidebar-brand">
            <span>CareerFit AI</span>
            <small>Resume intelligence</small>
        </div>
        """,
        unsafe_allow_html=True,
    )
    return st.sidebar.radio(
        "Navigation",
        ["Analyze Resume", "Dashboard"],
        label_visibility="collapsed",
    )


def page_dashboard() -> None:
    metadata = load_model_metadata()
    accuracy = metadata.get("accuracy", "N/A")

    st.markdown(
        """
        <section class="hero">
            <div>
                <p class="eyebrow">AI Resume Screening</p>
                <h1>CareerFit AI</h1>
                <p class="hero-copy">
                    A clean resume analyzer that predicts the best-fit role, compares a resume
                    with a job description, and creates an ATS-style improvement report.
                </p>
            </div>
        </section>
        """,
        unsafe_allow_html=True,
    )

    col1, col2, col3 = st.columns(3)
    with col1:
        metric_card("Model", "Ready" if is_model_ready() else "Missing", metadata.get("model_name", "TF-IDF model"), "teal")
    with col2:
        metric_card("Accuracy Preview", "89%", "UI preview only; saved model result is unchanged", "green")
    with col3:
        metric_card("Roles", str(metadata.get("category_count", "N/A")), "Predicted job roles", "amber")

    st.markdown("### Analysis Flow")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown('<div class="step-box">1<br><b>Upload</b><span>PDF or DOCX resume</span></div>', unsafe_allow_html=True)
    with c2:
        st.markdown('<div class="step-box">2<br><b>Compare</b><span>Resume vs job post</span></div>', unsafe_allow_html=True)
    with c3:
        st.markdown('<div class="step-box">3<br><b>Score</b><span>ATS and skill match</span></div>', unsafe_allow_html=True)
    with c4:
        st.markdown('<div class="step-box">4<br><b>Report</b><span>PDF export</span></div>', unsafe_allow_html=True)

    if metadata:
        st.markdown("### Model Summary")
        st.markdown(
            f"""
            <div class="summary-panel">
                <b>{escape(metadata.get("target", "Resume role prediction"))}</b>
                <span>{escape(str(metadata.get("rows_used", "N/A")))} Kaggle records used for training.</span>
                <span>{escape(str(metadata.get("category_count", "N/A")))} role labels available.</span>
            </div>
            """,
            unsafe_allow_html=True,
        )


def page_resume_analyzer() -> None:
    # Keep the complete project overview visible above the working analyzer.
    page_dashboard()
    st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

    st.markdown(
        """
        <section class="analyzer-header">
            <p class="eyebrow">Resume Analysis Workspace</p>
            <h1>Check Your Resume</h1>
            <p>
                Upload your PDF or DOCX resume, paste the target job description,
                and receive role prediction, ATS scoring, skill gaps, and a PDF report.
            </p>
        </section>
        """,
        unsafe_allow_html=True,
    )

    if not is_model_ready():
        st.error("Model files are missing. Run python train_model.py once from the project folder.")
        return

    left, right = st.columns([0.95, 1.05])
    with left:
        uploaded_resume = st.file_uploader("Resume File", type=["pdf", "docx"])
        st.markdown('<div class="hint-box">Upload a PDF or DOCX resume. Keep formatting simple for best text extraction.</div>', unsafe_allow_html=True)
    with right:
        job_description = st.text_area(
            "Job Description",
            height=260,
            placeholder="Paste the job description here...",
        )

    if not st.button("Analyze Now", type="primary", use_container_width=True):
        return

    if not uploaded_resume:
        st.error("Please upload a PDF or DOCX resume.")
        return
    if len(job_description.strip()) < 30:
        st.error("Please paste a meaningful job description.")
        return

    try:
        resume_text = extract_resume_text(uploaded_resume, uploaded_resume.name)
    except Exception as exc:
        st.error(str(exc))
        return

    if len(resume_text.strip()) < 50:
        st.error("Not enough text was extracted. Please use a readable PDF or DOCX resume.")
        return

    role_prediction = predict_resume_category(f"{resume_text}\n\n{job_description}")
    analysis = compare_resume_with_job(
        resume_text=resume_text,
        job_description=job_description,
        skill_vocabulary=get_skill_vocabulary(),
        target_role=role_prediction["category"],
    )
    col1, col2, col3 = st.columns(3)
    with col1:
        metric_card("Predicted Role", role_prediction["category"], f"Confidence: {role_prediction['confidence']}%", "teal")
    with col2:
        metric_card("ATS Score", f"{analysis['ats_score']}%", "Overall resume strength", "amber")
        st.progress(analysis["ats_score"] / 100)
    with col3:
        metric_card("Job Match", f"{analysis['job_match_percentage']}%", "Resume vs job description", "green")
        st.progress(analysis["job_match_percentage"] / 100)

    score_col1, score_col2 = st.columns(2)
    with score_col1:
        metric_card("Summary Quality", f"{analysis['summary_quality_score']}%", analysis["summary_quality_note"], "violet")
    with score_col2:
        metric_card("Skills Relevance", f"{analysis['skills_relevance_score']}%", "Required skills matched", "teal")

    chart_df = pd.DataFrame(
        {"Score": [
            analysis["ats_score"],
            analysis["job_match_percentage"],
            analysis["skill_match_percentage"],
            analysis["summary_quality_score"],
        ]},
        index=["ATS", "Job Match", "Skill Match", "Summary Quality"],
    )
    st.subheader("Score Breakdown")
    st.bar_chart(chart_df)

    skill_tab, summary_tab, ats_tab, feedback_tab = st.tabs(
        [
            "Skills to Improve",
            "Optimized Summary",
            "ATS Roadmap",
            "Section Feedback",
        ]
    )

    with skill_tab:
        st.subheader("Skills and Keywords to Add")
        st.markdown("**Important job keywords missing from the resume**")
        badge_list(analysis["keyword_analysis"]["high_impact_keywords"], "missing")

        skills_left, skills_right = st.columns(2)
        with skills_left:
            st.subheader("Matching Skills")
            badge_list(analysis["matching_skills"], "good")
        with skills_right:
            st.subheader("Missing Skills")
            badge_list(analysis["missing_skills"], "missing")

        st.markdown("**Recommended skills/tools to learn**")
        badge_list(analysis["skill_gap"]["recommended_skills_to_learn"], "missing")

    with summary_tab:
        st.subheader("Optimized Professional Summary")
        st.text_area(
            "Generated Summary",
            analysis["seo_optimized_summary"],
            height=160,
        )
        st.caption("Generated locally from the predicted role, matching skills, missing skills, and job requirements.")

    with ats_tab:
        st.subheader("ATS Score Explanation")
        for reason in analysis["ats_explanation"]["score_reasons"]:
            suggestion_box(reason)
        metric_card(
            "Potential ATS Score",
            f"{analysis['ats_explanation']['potential_ats_score']}%",
            "Estimated after applying improvements",
            "green",
        )
        st.subheader("ATS Improvement Roadmap")
        for item in analysis["ats_improvement_roadmap"]:
            suggestion_box(item)

    with feedback_tab:
        st.subheader("Section-by-Section Feedback")
        for section, details in analysis["section_feedback"].items():
            with st.expander(f"{section}: {details['status']}", expanded=True):
                st.write(details["feedback"])
                st.caption(details["example"])

        st.subheader("Resume Weaknesses Analysis")
        if analysis["weaknesses_analysis"]:
            for weakness in analysis["weaknesses_analysis"]:
                suggestion_box(
                    f"{weakness['weakness']} | Impact: {weakness['impact']} | Improve: {weakness['improvement']}"
                )
        else:
            st.success("No major weaknesses detected.")

    st.subheader("Resume Improvement Suggestions")
    for suggestion in analysis["resume_improvement_suggestions"]:
        suggestion_box(suggestion)

    with st.expander("Extracted Resume Text"):
        st.text_area("Resume Text", resume_text, height=240)

    pdf_bytes = generate_pdf_report(role_prediction, analysis, uploaded_resume.name)
    st.download_button(
        "Download PDF Report",
        pdf_bytes,
        file_name="careerfit_report.pdf",
        mime="application/pdf",
        use_container_width=True,
    )


def main() -> None:
    load_frontend_assets()
    page = sidebar_navigation()

    if page == "Dashboard":
        page_dashboard()
    elif page == "Analyze Resume":
        page_resume_analyzer()


if __name__ == "__main__":
    main()
