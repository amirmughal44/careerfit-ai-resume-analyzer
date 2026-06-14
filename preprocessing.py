"""Text cleaning and skill extraction utilities for the resume analyzer.

The functions in this file are intentionally simple and readable because this
project is designed for a university semester submission.
"""

from __future__ import annotations

import html
import re
from collections import Counter
from typing import Iterable

import pandas as pd


DEFAULT_SKILLS = [
    "python",
    "java",
    "javascript",
    "typescript",
    "c",
    "c++",
    "c#",
    "r",
    "sql",
    "mysql",
    "postgresql",
    "mongodb",
    "sqlite",
    "html",
    "css",
    "react",
    "angular",
    "vue",
    "node.js",
    "express",
    "django",
    "flask",
    "fastapi",
    "streamlit",
    "pandas",
    "numpy",
    "scikit-learn",
    "tensorflow",
    "keras",
    "pytorch",
    "nltk",
    "spacy",
    "machine learning",
    "deep learning",
    "data science",
    "data analysis",
    "data visualization",
    "statistics",
    "power bi",
    "tableau",
    "excel",
    "git",
    "github",
    "docker",
    "kubernetes",
    "aws",
    "azure",
    "gcp",
    "linux",
    "rest api",
    "api",
    "json",
    "xml",
    "etl",
    "spark",
    "hadoop",
    "airflow",
    "matplotlib",
    "seaborn",
    "plotly",
    "natural language processing",
    "nlp",
    "computer vision",
    "opencv",
    "classification",
    "regression",
    "clustering",
    "time series",
    "model deployment",
    "testing",
    "unit testing",
    "selenium",
    "jira",
    "agile",
    "scrum",
    "project management",
    "communication",
    "leadership",
    "problem solving",
    "customer service",
    "sales",
    "marketing",
    "accounting",
    "financial analysis",
    "bookkeeping",
    "recruitment",
    "human resources",
    "hr",
    "payroll",
    "graphic design",
    "photoshop",
    "illustrator",
    "figma",
    "ui design",
    "ux design",
    "web design",
    "cybersecurity",
    "networking",
    "tcp/ip",
    "firewall",
    "risk management",
]

SKILL_ALIASES = {
    "js": "javascript",
    "node": "node.js",
    "node js": "node.js",
    "react js": "react",
    "react.js": "react",
    "postgres": "postgresql",
    "ms excel": "excel",
    "advanced excel": "excel",
    "powerbi": "power bi",
    "sklearn": "scikit-learn",
    "sci kit learn": "scikit-learn",
    "ml": "machine learning",
    "dl": "deep learning",
    "natural language processing": "nlp",
    "amazon web services": "aws",
    "google cloud": "gcp",
    "google cloud platform": "gcp",
    "ui/ux": "ui design",
}

FALLBACK_STOP_WORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "has",
    "have",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "that",
    "the",
    "this",
    "to",
    "with",
    "you",
    "your",
}

_STOP_WORDS: set[str] | None = None


def get_stop_words() -> set[str]:
    """Return NLTK stop words, with a small fallback if NLTK data is missing."""

    global _STOP_WORDS
    if _STOP_WORDS is not None:
        return _STOP_WORDS

    try:
        from nltk.corpus import stopwords

        _STOP_WORDS = set(stopwords.words("english"))
    except Exception:
        _STOP_WORDS = FALLBACK_STOP_WORDS
    return _STOP_WORDS


def normalize_text(text: object) -> str:
    """Normalize text without stemming so phrase matching still works."""

    if text is None:
        return ""
    text = html.unescape(str(text))
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"\S+@\S+", " ", text)
    text = text.lower()
    text = re.sub(r"[^a-z0-9+#.\-/\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _canonical_skill_name(skill: str) -> str:
    skill = normalize_text(skill)
    return SKILL_ALIASES.get(skill, skill)


def _phrase_exists(text: str, phrase: str) -> bool:
    pattern = r"(?<![a-z0-9+#.])" + re.escape(phrase) + r"(?![a-z0-9+#.])"
    return re.search(pattern, text) is not None


def parse_skill_values(value: object) -> list[str]:
    """Split a dataset skills cell into individual skills."""

    if value is None or pd.isna(value):
        return []
    parts = re.split(r"[,;|/]", str(value))
    return [part.strip() for part in parts if part.strip()]


def build_skill_vocabulary(skill_values: Iterable[object] | None = None) -> list[str]:
    """Build a skill vocabulary from default skills and optional dataset skills."""

    skills = {_canonical_skill_name(skill) for skill in DEFAULT_SKILLS}

    if skill_values is not None:
        for value in skill_values:
            for skill in parse_skill_values(value):
                canonical = _canonical_skill_name(skill)
                if len(canonical) > 1:
                    skills.add(canonical)

    return sorted(skills, key=lambda item: (len(item), item), reverse=True)


def extract_skills(text: object, skill_vocabulary: Iterable[str] | None = None) -> list[str]:
    """Find known skills inside resume or job description text."""

    normalized = normalize_text(text)
    vocabulary = skill_vocabulary or DEFAULT_SKILLS
    found: set[str] = set()

    search_terms: dict[str, str] = {}
    for skill in vocabulary:
        canonical = _canonical_skill_name(skill)
        if len(canonical) > 1 or canonical in {"c", "r"}:
            search_terms[canonical] = canonical

    for alias, canonical in SKILL_ALIASES.items():
        search_terms[normalize_text(alias)] = canonical

    for phrase, canonical in sorted(search_terms.items(), key=lambda item: len(item[0]), reverse=True):
        if phrase and _phrase_exists(normalized, phrase):
            found.add(canonical)

    return sorted(found)


def extract_keywords(text: object, top_n: int = 20) -> list[str]:
    """Return common important words from text using a lightweight counter."""

    normalized = normalize_text(text)
    stop_words = get_stop_words()
    tokens = [
        token
        for token in re.findall(r"[a-z][a-z0-9+#.]{2,}", normalized)
        if token not in stop_words
    ]
    return [word for word, _ in Counter(tokens).most_common(top_n)]
