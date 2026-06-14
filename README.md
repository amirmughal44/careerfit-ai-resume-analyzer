<div align="center">

# CareerFit AI

### AI Resume Analyzer, ATS Score Checker & Job Description Matcher

An offline, privacy-friendly Streamlit application that predicts resume roles, calculates ATS-style scores, compares resumes with job descriptions, identifies skill gaps, and exports professional PDF reports.

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Web_App-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-Machine_Learning-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-35d0ba.svg)](LICENSE)
[![No API Required](https://img.shields.io/badge/OpenAI_API-Not_Required-82d173)](#privacy-first)

</div>

![CareerFit AI dashboard and analysis workflow](assets/screenshots/careerfit-ai-workspace.png)

## Overview

CareerFit AI helps students, job seekers, and university evaluators understand how closely a resume matches a target job. It combines supervised machine learning with explainable NLP rules, so every score and recommendation can be discussed clearly in a viva or project demonstration.

The application runs locally. Resume files are processed in memory and no ChatGPT or OpenAI API is required.

## Key Features

- Upload resumes in PDF or DOCX format
- Paste any target job description
- Predict the best-fit resume category
- Calculate ATS-style and job-match scores
- Compare required and available skills
- Display matching skills, missing skills, and keywords to add
- Evaluate professional summary quality
- Generate an optimized professional summary locally
- Provide section-by-section feedback and an ATS improvement roadmap
- Export the complete analysis as a PDF report
- Use a trained TF-IDF + SGDClassifier model without an external API

## Application Preview

### Complete Analysis Workspace

![Resume upload and job description analysis form](assets/screenshots/resume-analysis-form.png)

## How It Works

```mermaid
flowchart LR
    A["Upload PDF or DOCX"] --> B["Extract resume text"]
    B --> C["Normalize text"]
    C --> D["TF-IDF vectorization"]
    D --> E["SGD role classifier"]
    C --> F["Skill and keyword extraction"]
    G["Job description"] --> F
    B --> H["Cosine similarity"]
    G --> H
    E --> I["Predicted role"]
    F --> J["Skill gaps"]
    H --> K["Job match score"]
    I --> L["ATS analysis"]
    J --> L
    K --> L
    L --> M["Dashboard results and PDF report"]
```

## Machine Learning Pipeline

1. Download and load Kaggle resume datasets.
2. Add the optional local CSV resume datasets.
3. Combine resume fields into one normalized text document.
4. Remove invalid and duplicate training records.
5. Create a stratified 80/20 train-test split.
6. Convert text into TF-IDF unigram and bigram features.
7. Train a balanced multiclass `SGDClassifier`.
8. Evaluate accuracy, precision, recall, and F1-score.
9. Save the trained classifier and vectorizer with `joblib`.
10. Load the saved artifacts inside Streamlit for prediction.

The current saved artifacts were trained on **64,544 records** across **37 role categories**. Evaluation information is stored in `models/model_metadata.json`. Dataset-split performance should not be treated as a guarantee for every real-world resume.

## Scoring Logic

The application separates machine-learning prediction from transparent resume scoring.

```text
Job Match = 60% Skill Match + 40% Cosine Text Similarity

ATS Score = 50% Job Match
          + 25% Resume Quality
          + 15% Keyword Match
          + 10% Formatting Quality
```

Resume quality considers document length, standard sections, contact details, and action-oriented wording. These are explainable project heuristics, not scores returned by a commercial ATS platform.

## Technology Stack

| Layer | Technologies |
|---|---|
| Interface | Streamlit, HTML, CSS, JavaScript |
| Programming | Python |
| Data processing | pandas, NumPy |
| Machine learning | scikit-learn, TF-IDF, SGDClassifier |
| NLP | NLTK, regular expressions, cosine similarity |
| Resume parsing | PyPDF2, python-docx |
| Model persistence | joblib |
| PDF reporting | ReportLab |
| Automated testing | pytest, Playwright, Selenium |

## Project Structure

```text
AI_Resume_Analyzer/
|-- app.py                  # Streamlit application
|-- train_model.py          # Dataset preparation and model training
|-- analyzer.py             # Prediction, scoring, and recommendations
|-- preprocessing.py        # Text, skill, and keyword processing
|-- resume_parser.py        # PDF and DOCX text extraction
|-- report_generator.py     # PDF report generation
|-- frontend/
|   |-- style.css           # Dark user interface
|   `-- script.js           # Small browser-side enhancement
|-- models/                 # Saved classifier, vectorizer, and metadata
|-- dataset/                # Generated training datasets (Git ignored)
|-- assets/screenshots/     # README application screenshots
|-- SQE_Testing/            # Playwright, Selenium, and white-box tests
|-- requirements.txt
`-- README.md
```

## Quick Start

```bash
git clone https://github.com/amirmughal44/careerfit-ai-resume-analyzer.git
cd careerfit-ai-resume-analyzer
python -m venv .venv
```

Activate the environment:

```bash
# Windows
.venv\Scripts\activate

# Linux or macOS
source .venv/bin/activate
```

Install dependencies and run:

```bash
pip install -r requirements.txt
streamlit run app.py
```

Open `http://localhost:8501`.

## Train the Model

Training is intentionally performed from the terminal rather than the web interface:

```bash
python train_model.py
```

The script downloads:

- `snehaanbhawal/resume-dataset`
- `saugataroyarghya/resume-dataset`

It also uses the following files when available in the user's Downloads directory:

- `AI_Resume_Analyzer_50000_Resumes_Dataset.csv`
- `AI_Resume_Analyzer_5000_CVs_Dataset.csv`

Generated dataset CSV files are excluded from Git because they are large and reproducible. The saved model files are included so the application can run immediately after cloning.

## Privacy First

- No OpenAI or ChatGPT API key is needed.
- Resume analysis runs on the local machine.
- Uploaded files are not saved by the application.
- No authentication data or personal resume history is stored.
- `.env` and generated datasets are excluded from Git.

## Current Limitations

- Image-only or scanned PDF resumes require OCR and are not supported.
- ATS scoring is an explainable heuristic, not an official commercial ATS score.
- Category prediction is limited to roles represented in the training data.
- The optimized summary is generated using a local template, not a large language model.

## Future Improvements

- OCR support for scanned resumes
- Transformer embeddings for semantic job matching
- External unseen-dataset evaluation and cross-validation
- Additional resume templates and export formats
- Multilingual resume analysis

## SEO Keywords

`AI resume analyzer` · `ATS resume checker` · `job description matcher` · `resume screening using machine learning` · `Streamlit resume analyzer` · `Python NLP project` · `TF-IDF resume classification` · `scikit-learn semester project`

## Author

**Amir Mughal**

Built as a university AI semester project with an emphasis on explainability, local processing, and a practical recruitment workflow.

## License

This project is available under the [MIT License](LICENSE).
