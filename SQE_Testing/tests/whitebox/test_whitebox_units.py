from __future__ import annotations

import pytest

from analyzer import compare_resume_with_job, generate_optimized_summary
from preprocessing import extract_keywords, extract_skills, normalize_text
from report_generator import generate_pdf_report

pytestmark = [pytest.mark.whitebox]


def test_wb_001_normalize_text_removes_noise() -> None:
    cleaned = normalize_text("Hello <b>Python</b> USER! email@test.com")
    assert "python" in cleaned
    assert "email@test.com" not in cleaned


def test_wb_002_extract_skills_detects_aliases() -> None:
    skills = extract_skills("Worked with JS, Node, PostgreSQL, and PowerBI dashboards.")
    assert "javascript" in skills
    assert "node.js" in skills
    assert "postgresql" in skills
    assert "power bi" in skills


def test_wb_003_extract_keywords_returns_important_words() -> None:
    keywords = extract_keywords("python python streamlit sql dashboard dashboard api", top_n=3)
    assert "python" in keywords
    assert len(keywords) == 3


def test_wb_004_compare_resume_with_job_scores_and_missing_skills() -> None:
    resume = "Summary Python developer. Skills: Python, SQL, Streamlit. Experience: built dashboards."
    job = "Need Python developer with SQL, Streamlit, Docker, APIs, dashboards, Git, and deployment."
    result = compare_resume_with_job(resume, job, ["python", "sql", "streamlit", "docker", "api", "git"])
    assert 0 <= result["ats_score"] <= 100
    assert "docker" in result["missing_skills"] or "git" in result["missing_skills"]


def test_wb_005_generate_optimized_summary_contains_role_and_skills() -> None:
    summary = generate_optimized_summary("Web Developer", ["Python", "SQL"], ["Docker"], ["deployment"])
    assert "Web Developer" in summary
    assert "Python" in summary


def test_wb_006_pdf_report_generation_returns_bytes() -> None:
    analysis = {
        "ats_score": 80,
        "job_match_percentage": 75,
        "summary_quality_score": 70,
        "skills_relevance_score": 65,
        "skill_match_percentage": 65,
        "missing_keywords": ["docker"],
        "matching_skills": ["python", "sql"],
        "missing_skills": ["docker"],
        "ats_improvement_roadmap": ["Add Docker if relevant."],
        "seo_optimized_summary": "Python developer with dashboard experience.",
        "section_feedback": {"Skills": {"status": "Needs improvement", "feedback": "Add tools."}},
        "weaknesses_analysis": [{"weakness": "Missing skill", "improvement": "Add Docker."}],
        "resume_improvement_suggestions": ["Add measurable achievements."],
    }
    pdf = generate_pdf_report({"category": "Web Developer", "confidence": 90}, analysis, "resume.pdf")
    assert isinstance(pdf, bytes)
    assert len(pdf) > 1000

