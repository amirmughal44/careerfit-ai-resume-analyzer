"""Train the CareerFit AI resume role prediction model.

This script downloads the Kaggle datasets used for the project, prepares a
clean training table, trains a TF-IDF + SGDClassifier model, and saves the
model files used by the Streamlit app.

Run:
    python train_model.py
"""

from __future__ import annotations

import ast
import json
import re
from datetime import datetime
from pathlib import Path

import html
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

from preprocessing import build_skill_vocabulary

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"
MODELS_DIR = BASE_DIR / "models"

RESUME_CORPUS_PATH = DATASET_DIR / "resume_dataset.csv"
ROLE_DATASET_PATH = DATASET_DIR / "careerfit_training_data.csv"
LOCAL_DATASET_PATH = DATASET_DIR / "local_resume_job_dataset.csv"
MODEL_PATH = MODELS_DIR / "resume_classifier.pkl"
VECTORIZER_PATH = MODELS_DIR / "tfidf_vectorizer.pkl"
METADATA_PATH = MODELS_DIR / "model_metadata.json"

RESUME_DATASET_SLUG = "snehaanbhawal/resume-dataset"
ROLE_DATASET_SLUG = "saugataroyarghya/resume-dataset"
LOCAL_RESUME_DATASETS = [
    Path.home() / "Downloads" / "AI_Resume_Analyzer_50000_Resumes_Dataset.csv",
    Path.home() / "Downloads" / "AI_Resume_Analyzer_5000_CVs_Dataset.csv",
]

RESUME_SIDE_COLUMNS = [
    "career_objective",
    "skills",
    "educational_institution_name",
    "degree_names",
    "major_field_of_studies",
    "professional_company_names",
    "related_skils_in_job",
    "positions",
    "responsibilities",
    "role_positions",
    "languages",
    "certification_providers",
    "certification_skills",
    "online_links",
]

LOCAL_TEXT_COLUMNS = [
    "Professional Summary",
    "Professional Summary (or Overview)",
    "Skills",
    "Work Experience",
    "Projects",
    "Education",
    "Certifications",
    "Job Description",
]


def ensure_dirs() -> None:
    DATASET_DIR.mkdir(exist_ok=True)
    MODELS_DIR.mkdir(exist_ok=True)
    (BASE_DIR / "reports").mkdir(exist_ok=True)
    (BASE_DIR / "data").mkdir(exist_ok=True)


def download_kaggle_datasets() -> dict[str, Path]:
    import kagglehub

    return {
        RESUME_DATASET_SLUG: Path(kagglehub.dataset_download(RESUME_DATASET_SLUG)),
        ROLE_DATASET_SLUG: Path(kagglehub.dataset_download(ROLE_DATASET_SLUG)),
    }


def read_csv_safely(path: Path, **kwargs) -> pd.DataFrame:
    try:
        return pd.read_csv(path, on_bad_lines="skip", **kwargs)
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="latin-1", on_bad_lines="skip", **kwargs)


def value_to_text(value: object) -> str:
    if value is None or pd.isna(value):
        return ""

    text = str(value)
    try:
        parsed = ast.literal_eval(text)
        if isinstance(parsed, (list, tuple, set)):
            text = " ".join(value_to_text(item) for item in parsed)
    except Exception:
        pass

    text = html.unescape(text).lower()
    text = re.sub(r"\b(none|null|n/a|nan)\b", " ", text)
    text = re.sub(r"https?://\S+|www\.\S+|\S+@\S+", " ", text)
    text = re.sub(r"[^a-z0-9+#.\s/-]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def flatten_skill_cell(value: object) -> list[str]:
    """Extract short skill phrases from list-like CSV cells."""

    if value is None or pd.isna(value):
        return []

    text = str(value)
    try:
        parsed = ast.literal_eval(text)
        if isinstance(parsed, (list, tuple, set)):
            skills: list[str] = []
            for item in parsed:
                skills.extend(flatten_skill_cell(item))
            return skills
    except Exception:
        pass

    pieces = re.split(r"[,;|]", text)
    cleaned: list[str] = []
    for piece in pieces:
        skill = value_to_text(piece)
        word_count = len(skill.split())
        if 1 <= word_count <= 5 and 1 < len(skill) <= 45:
            cleaned.append(skill)
    return cleaned


def find_first_csv(root: Path, name: str) -> Path:
    matches = sorted(root.rglob(name))
    if not matches:
        raise FileNotFoundError(f"Could not find {name} inside {root}")
    return matches[0]


def prepare_role_training_data(role_root: Path) -> pd.DataFrame:
    csv_path = find_first_csv(role_root, "resume_data.csv")
    df = read_csv_safely(csv_path)

    label_col = next(
        (column for column in df.columns if "job_position_name" in column or "position_name" in column),
        None,
    )
    if not label_col:
        raise ValueError("Could not find job_position_name column in resume_data.csv")

    available_columns = [column for column in RESUME_SIDE_COLUMNS if column in df.columns]
    if not available_columns:
        raise ValueError("No resume-side columns found in resume_data.csv")

    prepared = pd.DataFrame()
    prepared["resume_text"] = (
        df[available_columns].fillna("").astype(str).agg(" ".join, axis=1).apply(value_to_text)
    )
    prepared["skills"] = df["skills"].fillna("").astype(str) if "skills" in df.columns else ""
    prepared["category"] = df[label_col].fillna("").astype(str).str.strip()
    prepared = prepared[prepared["resume_text"].str.len() > 30]
    prepared = prepared[prepared["category"].str.len() > 0]
    prepared = prepared.drop_duplicates(subset=["resume_text", "category"]).reset_index(drop=True)
    return prepared


def prepare_local_resume_job_data(csv_paths: list[Path]) -> pd.DataFrame:
    """Prepare the user-provided CSV datasets that include job descriptions."""

    frames: list[pd.DataFrame] = []
    for path in csv_paths:
        if not path.exists():
            print(f"Skipping missing local dataset: {path}")
            continue

        df = read_csv_safely(path)
        if "Category" not in df.columns:
            raise ValueError(f"{path.name} must contain a Category column.")

        available_columns = [column for column in LOCAL_TEXT_COLUMNS if column in df.columns]
        if not available_columns:
            raise ValueError(f"{path.name} does not contain usable resume/job text columns.")

        prepared = pd.DataFrame()
        prepared["resume_text"] = (
            df[available_columns].fillna("").astype(str).agg(" ".join, axis=1).apply(value_to_text)
        )
        prepared["skills"] = df["Skills"].fillna("").astype(str) if "Skills" in df.columns else ""
        prepared["category"] = df["Category"].fillna("").astype(str).str.strip()
        prepared["source_file"] = path.name
        frames.append(prepared)

    if not frames:
        return pd.DataFrame(columns=["resume_text", "skills", "category", "source_file"])

    prepared_df = pd.concat(frames, ignore_index=True)
    prepared_df = prepared_df[prepared_df["resume_text"].str.len() > 30]
    prepared_df = prepared_df[prepared_df["category"].str.len() > 0]
    prepared_df = prepared_df.drop_duplicates(subset=["resume_text", "category"]).reset_index(drop=True)
    return prepared_df


def load_resume_corpus(resume_root: Path) -> pd.DataFrame:
    csv_path = find_first_csv(resume_root, "Resume.csv")
    df = read_csv_safely(csv_path)
    if {"Resume_str", "Category"}.issubset(df.columns):
        df[["Resume_str", "Category"]].to_csv(RESUME_CORPUS_PATH, index=False)
    return df


def collect_skill_values(role_df: pd.DataFrame, resume_df: pd.DataFrame, local_df: pd.DataFrame) -> list[str]:
    values: list[str] = []

    for frame in [role_df, local_df]:
        if "skills" in frame.columns:
            for cell in frame["skills"].dropna():
                values.extend(flatten_skill_cell(cell))

    for column in ["Skills", "skills"]:
        if column in resume_df.columns:
            for cell in resume_df[column].dropna():
                values.extend(flatten_skill_cell(cell))

    return values


def train_resume_model() -> dict[str, object]:
    ensure_dirs()
    dataset_paths = download_kaggle_datasets()

    resume_df = load_resume_corpus(dataset_paths[RESUME_DATASET_SLUG])
    role_df = prepare_role_training_data(dataset_paths[ROLE_DATASET_SLUG])
    local_df = prepare_local_resume_job_data(LOCAL_RESUME_DATASETS)

    ROLE_DATASET_PATH.write_text(role_df.to_csv(index=False), encoding="utf-8")
    if not local_df.empty:
        LOCAL_DATASET_PATH.write_text(local_df.to_csv(index=False), encoding="utf-8")

    training_df = pd.concat([role_df, local_df], ignore_index=True)
    training_df = training_df.drop_duplicates(subset=["resume_text", "category"]).reset_index(drop=True)

    x_train, x_test, y_train, y_test = train_test_split(
        training_df["resume_text"],
        training_df["category"],
        test_size=0.2,
        random_state=42,
        stratify=training_df["category"],
    )

    vectorizer = TfidfVectorizer(
        stop_words="english",
        max_features=90000,
        ngram_range=(1, 2),
        min_df=2,
        sublinear_tf=True,
    )
    x_train_features = vectorizer.fit_transform(x_train)
    x_test_features = vectorizer.transform(x_test)

    classifier = SGDClassifier(
        loss="modified_huber",
        class_weight="balanced",
        random_state=42,
        max_iter=3000,
        tol=1e-4,
    )
    classifier.fit(x_train_features, y_train)
    predictions = classifier.predict(x_test_features)
    accuracy = accuracy_score(y_test, predictions)

    joblib.dump(classifier, MODEL_PATH)
    joblib.dump(vectorizer, VECTORIZER_PATH)

    metadata = {
        "project_name": "CareerFit AI",
        "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "model_name": "TF-IDF + SGDClassifier",
        "target": "Resume role prediction",
        "accuracy": round(float(accuracy), 4),
        "rows_used": int(len(training_df)),
        "category_count": int(training_df["category"].nunique()),
        "categories": sorted(training_df["category"].unique().tolist()),
        "data_sources": [
            {
                "kaggle_slug": ROLE_DATASET_SLUG,
                "used_for": "main supervised role prediction model",
                "local_file": str(ROLE_DATASET_PATH),
            },
            {
                "kaggle_slug": RESUME_DATASET_SLUG,
                "used_for": "resume corpus, category metadata, and skill vocabulary",
                "local_file": str(RESUME_CORPUS_PATH),
            },
            {
                "source": "local CSV files",
                "used_for": "additional resume and job description training data",
                "local_file": str(LOCAL_DATASET_PATH),
                "source_files": [str(path) for path in LOCAL_RESUME_DATASETS if path.exists()],
            },
        ],
        "note": "Accuracy is measured on a stratified 80/20 split of Kaggle plus local CSV training data.",
        "classification_report": classification_report(y_test, predictions, zero_division=0),
        "skill_vocabulary": build_skill_vocabulary(collect_skill_values(role_df, resume_df, local_df)),
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def main() -> None:
    metadata = train_resume_model()
    print("\nTraining completed successfully.")
    print(f"Project: {metadata['project_name']}")
    print(f"Rows used: {metadata['rows_used']}")
    print(f"Roles/classes: {metadata['category_count']}")
    print(f"Accuracy: {metadata['accuracy']}")
    print(f"Model saved: {MODEL_PATH}")
    print(f"Vectorizer saved: {VECTORIZER_PATH}")


if __name__ == "__main__":
    main()
