"""Resume analysis logic: prediction, ATS scoring, and suggestions."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from preprocessing import extract_keywords, extract_skills, normalize_text

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "resume_classifier.pkl"
VECTORIZER_PATH = BASE_DIR / "models" / "tfidf_vectorizer.pkl"
METADATA_PATH = BASE_DIR / "models" / "model_metadata.json"


def load_model_metadata() -> dict[str, Any]:
    if METADATA_PATH.exists():
        try:
            return json.loads(METADATA_PATH.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return {}
    return {}


def get_skill_vocabulary() -> list[str]:
    metadata = load_model_metadata()
    skills = metadata.get("skill_vocabulary")
    if isinstance(skills, list) and skills:
        return [str(skill) for skill in skills]
    return []


def is_model_ready() -> bool:
    return MODEL_PATH.exists() and VECTORIZER_PATH.exists()


def predict_resume_category(resume_text: str) -> dict[str, Any]:
    """Predict a resume category using the saved TF-IDF vectorizer and model."""

    if not is_model_ready():
        return {
            "category": "Model not trained",
            "confidence": 0.0,
            "probabilities": {},
        }

    classifier = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)
    features = vectorizer.transform([normalize_text(resume_text)])
    category = str(classifier.predict(features)[0])

    probabilities: dict[str, float] = {}
    confidence = 0.0
    if hasattr(classifier, "predict_proba"):
        proba = classifier.predict_proba(features)[0]
        probabilities = {
            str(label): round(float(score) * 100, 2)
            for label, score in zip(classifier.classes_, proba)
        }
        confidence = round(float(np.max(proba)) * 100, 2)
    elif hasattr(classifier, "decision_function"):
        scores = classifier.decision_function(features)
        scores = np.asarray(scores)
        if scores.ndim == 1 and len(classifier.classes_) == 2:
            scores = np.array([[-scores[0], scores[0]]])
        elif scores.ndim == 1:
            scores = scores.reshape(1, -1)

        # Some linear models do not output real probabilities. Softmax gives a
        # useful confidence-like score for UI display without adding complexity.
        shifted = scores[0] - np.max(scores[0])
        exp_scores = np.exp(shifted)
        pseudo_proba = exp_scores / exp_scores.sum()
        probabilities = {
            str(label): round(float(score) * 100, 2)
            for label, score in zip(classifier.classes_, pseudo_proba)
        }
        confidence = round(float(np.max(pseudo_proba)) * 100, 2)

    return {
        "category": category,
        "confidence": confidence,
        "probabilities": probabilities,
    }


def calculate_text_similarity(resume_text: str, job_description: str) -> float:
    """Return cosine similarity between resume and job description from 0 to 1."""

    if not resume_text.strip() or not job_description.strip():
        return 0.0

    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=3000)
    matrix = vectorizer.fit_transform([resume_text, job_description])
    return float(cosine_similarity(matrix[0:1], matrix[1:2])[0][0])


def _lower_map(values: list[str]) -> dict[str, str]:
    return {value.lower(): value for value in values}


def _section_score(resume_text: str) -> tuple[int, list[str]]:
    sections = {
        "summary": r"\b(summary|profile|objective)\b",
        "skills": r"\b(skills|technical skills|tools)\b",
        "experience": r"\b(experience|employment|professional experience)\b",
        "education": r"\b(education|degree|university|college)\b",
        "projects": r"\b(projects|portfolio)\b",
        "certifications": r"\b(certifications|certificates|training)\b",
    }

    found = []
    lowered = resume_text.lower()
    for section, pattern in sections.items():
        if re.search(pattern, lowered):
            found.append(section)

    score = round((len(found) / len(sections)) * 100)
    return score, found


def _resume_quality_score(resume_text: str) -> tuple[int, list[str]]:
    words = re.findall(r"\b\w+\b", resume_text)
    length_score = min(len(words) / 650, 1.0) * 35
    section_score, found_sections = _section_score(resume_text)
    contact_score = 15 if re.search(r"\S+@\S+|\+?\d[\d\s().-]{8,}", resume_text) else 0
    action_score = 15 if re.search(
        r"\b(achieved|built|created|improved|managed|designed|developed|led|reduced|increased)\b",
        resume_text.lower(),
    ) else 0
    total = round(length_score + (section_score * 0.35) + contact_score + action_score)
    return min(total, 100), found_sections


def _word_tokens(text: str) -> list[str]:
    stop_words = {
        "and", "the", "for", "with", "from", "that", "this", "are", "you",
        "your", "will", "our", "have", "has", "can", "into", "using",
        "need", "needs", "required", "candidate", "role", "work",
        "looking", "include", "includes", "including", "skilled",
        "experienced", "experience", "development", "modern",
        "require", "requires", "requiring", "requirements", "responsibilities",
        "must", "preferred", "ability", "knowledge", "strong", "excellent",
        "good",
    }
    normalized = normalize_text(text)
    tokens = []
    for token in re.findall(r"[a-z][a-z0-9+#.]{2,}", normalized):
        token = token.strip(".-/")
        if token and token not in stop_words:
            tokens.append(token)
    return tokens


def _keyword_counts(text: str) -> Counter[str]:
    return Counter(_word_tokens(text))


def _extract_section_text(resume_text: str, section_names: list[str]) -> str:
    """Extract an approximate resume section using common heading names."""

    headings = [
        "summary", "profile", "objective", "overview", "skills",
        "technical skills", "experience", "work experience", "employment",
        "projects", "education", "certifications", "certificates",
    ]
    heading_pattern = "|".join(re.escape(heading) for heading in headings)
    section_pattern = "|".join(re.escape(name) for name in section_names)
    pattern = (
        rf"(?is)\b({section_pattern})\b\s*[:\-]?\s*"
        rf"(.*?)(?=\n\s*(?:{heading_pattern})\b\s*[:\-]?|\Z)"
    )
    match = re.search(pattern, resume_text)
    if match:
        return re.sub(r"\s+", " ", match.group(2)).strip()
    return ""


def analyze_keywords(resume_text: str, job_description: str) -> dict[str, Any]:
    """Simple ATS keyword analysis using job description keywords as target terms."""

    resume_counts = _keyword_counts(resume_text)
    jd_counts = _keyword_counts(job_description)

    target_keywords = [word for word, _ in jd_counts.most_common(30)]
    present_keywords = [word for word in target_keywords if resume_counts.get(word, 0) > 0]
    missing_keywords = [word for word in target_keywords if resume_counts.get(word, 0) == 0]

    keyword_relevance = round((len(present_keywords) / len(target_keywords)) * 100) if target_keywords else 0

    high_impact = missing_keywords[:10]
    return {
        "ats_keywords_present": present_keywords,
        "missing_keywords": missing_keywords,
        "keyword_relevance": keyword_relevance,
        "high_impact_keywords": high_impact,
    }


def score_summary_quality(
    resume_text: str,
    role: str,
    matching_skills: list[str],
    missing_keywords: list[str],
) -> tuple[int, str]:
    summary = _extract_section_text(resume_text, ["summary", "profile", "objective", "overview"])
    if not summary:
        return 25, "No clear professional summary section was found."

    words = _word_tokens(summary)
    score = 35
    if 35 <= len(words) <= 95:
        score += 20
    elif len(words) > 20:
        score += 10

    summary_lower = summary.lower()
    if role and any(part in summary_lower for part in normalize_text(role).split()[:3]):
        score += 15
    if len([skill for skill in matching_skills if skill.lower() in summary_lower]) >= 3:
        score += 15
    if re.search(r"\d+%|\d+\+|\b(improved|built|developed|managed|led|reduced|increased)\b", summary_lower):
        score += 15
    if len(missing_keywords) > 8:
        score -= 10

    if score >= 80:
        note = "Summary is strong and includes role-relevant language."
    elif score >= 60:
        note = "Summary is acceptable but can include more targeted keywords and achievements."
    else:
        note = "Summary needs stronger role alignment, keywords, and achievement-focused wording."
    return int(max(0, min(100, score))), note


def generate_optimized_summary(
    role: str,
    matching_skills: list[str],
    missing_skills: list[str],
    high_impact_keywords: list[str],
) -> str:
    """Create a local template-based optimized summary."""

    role_name = role if role and role != "Model not trained" else "technology professional"
    core_skills = (matching_skills + missing_skills + high_impact_keywords)[:8]
    skill_text = ", ".join(core_skills[:6]) if core_skills else "problem solving, collaboration, documentation, and project delivery"
    impact_terms = ", ".join(high_impact_keywords[:3]) if high_impact_keywords else "quality, scalability, and business value"

    return (
        f"Results-driven {role_name} with hands-on experience in {skill_text}. "
        f"Skilled at understanding requirements, building practical solutions, improving workflows, "
        f"and communicating technical work clearly with teams and stakeholders. "
        f"Focused on delivering reliable, ATS-aligned results using industry keywords such as {impact_terms}."
    )


def explain_ats_score(
    ats_score: int,
    job_match_percentage: int,
    keyword_score: int,
    quality_score: int,
    formatting_score: int,
    missing_keywords: list[str],
    missing_skills: list[str],
    found_sections: list[str],
    resume_text: str,
) -> dict[str, Any]:
    required_sections = {"summary", "skills", "experience", "education"}
    missing_sections = sorted(required_sections - set(found_sections))
    has_metrics = bool(re.search(r"\d+%|\d+\+|\$\d+|\b(increased|reduced|improved|saved)\b", resume_text.lower()))

    reasons = [
        f"Job match contributes {job_match_percentage}% based on skills and text similarity.",
        f"Keyword coverage contributes {keyword_score}% based on job-description terms found in the resume.",
        f"Resume quality contributes {quality_score}% based on length, sections, contact details, and action wording.",
        f"Formatting score is {formatting_score}% based on readable text and simple formatting checks.",
    ]
    if missing_keywords:
        reasons.append("Missing target keywords reduced the score: " + ", ".join(missing_keywords[:6]) + ".")
    if missing_skills:
        reasons.append("Missing job skills reduced the score: " + ", ".join(missing_skills[:6]) + ".")
    if missing_sections:
        reasons.append("Missing or unclear sections reduced ATS compatibility: " + ", ".join(missing_sections) + ".")
    if not has_metrics:
        reasons.append("Few measurable achievements were detected, so impact strength is limited.")

    potential_gain = 0
    potential_gain += min(len(missing_keywords), 10)
    potential_gain += min(len(missing_skills) * 2, 12)
    potential_gain += len(missing_sections) * 3
    if not has_metrics:
        potential_gain += 6

    return {
        "score_reasons": reasons,
        "potential_ats_score": int(min(95, ats_score + potential_gain)),
        "roadmap": [
            "Add the most important missing keywords naturally in Summary, Skills, and Experience.",
            "Add missing job skills only if you truly have experience with them.",
            "Use standard section headings: Summary, Skills, Work Experience, Projects, Education.",
            "Rewrite experience bullets with action verbs and measurable outcomes.",
            "Keep formatting simple so ATS systems can read the resume text correctly.",
        ],
    }


def section_feedback(
    resume_text: str,
    matching_skills: list[str],
    missing_skills: list[str],
    high_impact_keywords: list[str],
) -> dict[str, dict[str, str]]:
    summary = _extract_section_text(resume_text, ["summary", "profile", "objective", "overview"])
    skills_section = _extract_section_text(resume_text, ["skills", "technical skills"])
    experience = _extract_section_text(resume_text, ["experience", "work experience", "employment"])

    feedback: dict[str, dict[str, str]] = {}
    feedback["Professional Summary"] = {
        "status": "Strong" if summary and len(_word_tokens(summary)) >= 35 else "Needs improvement",
        "feedback": (
            "Mention the target role, 4-6 relevant skills, and one measurable achievement."
            if len(_word_tokens(summary)) < 35
            else "Summary is present. Improve it further by adding more role-specific keywords."
        ),
        "example": "Results-driven professional with experience in " + ", ".join((matching_skills + high_impact_keywords)[:5]) + ".",
    }
    feedback["Skills"] = {
        "status": "Strong" if len(matching_skills) >= 6 else "Needs improvement",
        "feedback": (
            "Add a clear skills section with tools and technologies from the job description."
            if not skills_section or len(matching_skills) < 6
            else "Skills section aligns with several job requirements."
        ),
        "example": "Add skills such as: " + ", ".join(missing_skills[:8]) if missing_skills else "Group skills by category, such as Languages, Tools, Frameworks, and Databases.",
    }
    feedback["Work Experience"] = {
        "status": "Strong" if experience and re.search(r"\d+%|\d+\+|\b(built|improved|developed|managed|led)\b", experience.lower()) else "Needs improvement",
        "feedback": "Use bullet points with action verbs, tools used, and measurable results.",
        "example": "Developed a dashboard using Python and SQL that reduced manual reporting time by 30%.",
    }
    return feedback


def weakness_analysis(resume_text: str, found_sections: list[str], missing_keywords: list[str], missing_skills: list[str]) -> list[dict[str, str]]:
    weaknesses: list[dict[str, str]] = []
    required_sections = {"summary", "skills", "experience", "education"}
    for section in sorted(required_sections - set(found_sections)):
        weaknesses.append({
            "weakness": f"Missing or unclear {section} section",
            "impact": "ATS systems rely on clear section headings to classify resume content.",
            "improvement": f"Add a dedicated {section.title()} section with concise, relevant information.",
        })

    if missing_keywords:
        weaknesses.append({
            "weakness": "Low target keyword coverage",
            "impact": "ATS ranking may drop when important job-description terms are missing.",
            "improvement": "Add keywords naturally: " + ", ".join(missing_keywords[:8]) + ".",
        })
    if missing_skills:
        weaknesses.append({
            "weakness": "Skill gaps against job requirements",
            "impact": "Recruiters may see the resume as less aligned with the role.",
            "improvement": "Add or learn relevant skills: " + ", ".join(missing_skills[:8]) + ".",
        })
    if not re.search(r"\d+%|\d+\+|\$\d+|\b(increased|reduced|improved|saved)\b", resume_text.lower()):
        weaknesses.append({
            "weakness": "Few measurable achievements",
            "impact": "The resume may describe duties but not prove impact.",
            "improvement": "Add numbers, percentages, project results, or performance improvements.",
        })
    return weaknesses[:8]


def build_suggestions(
    missing_skills: list[str],
    ats_score: int,
    job_match_percentage: int,
    found_sections: list[str],
    resume_text: str,
) -> list[str]:
    """Generate practical suggestions that a student can understand."""

    suggestions: list[str] = []

    if missing_skills:
        preview = ", ".join(missing_skills[:8])
        suggestions.append(f"Add relevant missing skills if you truly have them: {preview}.")

    if job_match_percentage < 60:
        suggestions.append("Use more keywords from the job description in your skills and experience sections.")

    if ats_score < 70:
        suggestions.append("Keep formatting simple: clear headings, bullet points, and standard section names.")

    required_sections = {"summary", "skills", "experience", "education"}
    missing_sections = sorted(required_sections - set(found_sections))
    if missing_sections:
        suggestions.append("Add clear sections for: " + ", ".join(missing_sections) + ".")

    if not re.search(r"\d+%|\d+\+|\$\d+|\b(increased|reduced|improved|saved)\b", resume_text.lower()):
        suggestions.append("Add measurable achievements, such as percentages, numbers, or project results.")

    if not suggestions:
        suggestions.append("Your resume is well aligned. Review wording and keep examples specific to the job.")

    return suggestions


def compare_resume_with_job(
    resume_text: str,
    job_description: str,
    skill_vocabulary: list[str] | None = None,
    target_role: str = "target role",
) -> dict[str, Any]:
    """Compare resume against a job description and calculate scores."""

    skill_vocabulary = skill_vocabulary or get_skill_vocabulary()
    resume_skills = extract_skills(resume_text, skill_vocabulary)
    jd_skills = extract_skills(job_description, skill_vocabulary)

    resume_skill_map = _lower_map(resume_skills)
    jd_skill_map = _lower_map(jd_skills)
    matching_keys = sorted(set(resume_skill_map) & set(jd_skill_map))
    missing_keys = sorted(set(jd_skill_map) - set(resume_skill_map))

    matching_skills = [resume_skill_map[key] for key in matching_keys]
    missing_skills = [jd_skill_map[key] for key in missing_keys]

    jd_keywords = extract_keywords(job_description, top_n=20)
    resume_keywords = set(extract_keywords(resume_text, top_n=60))
    matched_keywords = [keyword for keyword in jd_keywords if keyword in resume_keywords]
    keyword_analysis = analyze_keywords(resume_text, job_description)

    if jd_skills:
        skill_match_percentage = (len(matching_skills) / len(jd_skills)) * 100
    else:
        skill_match_percentage = 0

    text_similarity = calculate_text_similarity(resume_text, job_description) * 100
    keyword_score = (len(matched_keywords) / len(jd_keywords) * 100) if jd_keywords else 0
    job_match_percentage = round((skill_match_percentage * 0.60) + (text_similarity * 0.40))

    quality_score, found_sections = _resume_quality_score(resume_text)
    formatting_score = 90 if len(resume_text) > 300 and "\t" not in resume_text else 70
    ats_score = round(
        (job_match_percentage * 0.50)
        + (quality_score * 0.25)
        + (keyword_score * 0.15)
        + (formatting_score * 0.10)
    )

    ats_score = int(max(0, min(100, ats_score)))
    job_match_percentage = int(max(0, min(100, job_match_percentage)))

    suggestions = build_suggestions(
        missing_skills=missing_skills,
        ats_score=ats_score,
        job_match_percentage=job_match_percentage,
        found_sections=found_sections,
        resume_text=resume_text,
    )
    summary_quality_score, summary_note = score_summary_quality(
        resume_text,
        role=target_role,
        matching_skills=matching_skills,
        missing_keywords=keyword_analysis["missing_keywords"],
    )
    ats_explanation = explain_ats_score(
        ats_score=ats_score,
        job_match_percentage=job_match_percentage,
        keyword_score=round(keyword_score),
        quality_score=quality_score,
        formatting_score=formatting_score,
        missing_keywords=keyword_analysis["missing_keywords"],
        missing_skills=missing_skills,
        found_sections=found_sections,
        resume_text=resume_text,
    )
    optimized_summary = generate_optimized_summary(
        role=target_role,
        matching_skills=matching_skills,
        missing_skills=missing_skills,
        high_impact_keywords=keyword_analysis["high_impact_keywords"],
    )
    feedback = section_feedback(
        resume_text=resume_text,
        matching_skills=matching_skills,
        missing_skills=missing_skills,
        high_impact_keywords=keyword_analysis["high_impact_keywords"],
    )
    weaknesses = weakness_analysis(
        resume_text=resume_text,
        found_sections=found_sections,
        missing_keywords=keyword_analysis["missing_keywords"],
        missing_skills=missing_skills,
    )
    skill_gap = {
        "matching_skills": matching_skills,
        "missing_skills": missing_skills,
        "recommended_skills_to_learn": missing_skills[:10],
        "recommended_tools_and_keywords": keyword_analysis["high_impact_keywords"][:10],
    }

    return {
        "ats_score": ats_score,
        "job_match_percentage": job_match_percentage,
        "skill_match_percentage": round(skill_match_percentage),
        "skills_relevance_score": round(skill_match_percentage),
        "summary_quality_score": summary_quality_score,
        "summary_quality_note": summary_note,
        "text_similarity": round(text_similarity, 2),
        "keyword_score": round(keyword_score),
        "keyword_analysis": keyword_analysis,
        "resume_skills": resume_skills,
        "job_description_skills": jd_skills,
        "matching_skills": matching_skills,
        "missing_skills": missing_skills,
        "missing_keywords": keyword_analysis["missing_keywords"],
        "matched_keywords": matched_keywords,
        "found_sections": found_sections,
        "ats_explanation": ats_explanation,
        "ats_improvement_roadmap": ats_explanation["roadmap"],
        "seo_optimized_summary": optimized_summary,
        "section_feedback": feedback,
        "weaknesses_analysis": weaknesses,
        "skill_gap": skill_gap,
        "resume_improvement_suggestions": suggestions + ats_explanation["roadmap"][:3],
        "suggestions": suggestions,
    }
