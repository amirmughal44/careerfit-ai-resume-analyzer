"""Shared pytest fixtures and simple Extent-style HTML report generation."""

from __future__ import annotations

import html
import os
import sys
from datetime import datetime
from pathlib import Path

import pytest
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

from utils.evidence import ensure_evidence_dirs

SQE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SQE_DIR.parent
sys.path.insert(0, str(PROJECT_ROOT))

APP_URL = os.getenv("APP_URL", "http://localhost:8501")
TEST_RESULTS: list[dict[str, str]] = []


@pytest.fixture(scope="session")
def app_url() -> str:
    return APP_URL


@pytest.fixture(scope="session", autouse=True)
def prepare_evidence_folders() -> None:
    ensure_evidence_dirs()


@pytest.fixture(scope="session")
def sample_resume_pdf() -> Path:
    """Create a small readable PDF resume used by upload tests."""

    path = SQE_DIR / "test_data" / "sample_resume.pdf"
    path.parent.mkdir(parents=True, exist_ok=True)

    c = canvas.Canvas(str(path), pagesize=letter)
    text = c.beginText(50, 740)
    lines = [
        "Amir Test Resume",
        "Email: test@example.com",
        "Professional Summary",
        "Python web developer with experience in Streamlit dashboards and data analysis.",
        "Skills: Python, SQL, JavaScript, Streamlit, Git, HTML, CSS, pandas.",
        "Professional Experience",
        "Built reporting dashboards and improved manual reporting workflow by 30%.",
        "Education",
        "BS Computer Science",
    ]
    for line in lines:
        text.textLine(line)
    c.drawText(text)
    c.save()
    return path


def pytest_runtest_logreport(report: pytest.TestReport) -> None:
    if report.when != "call":
        return

    TEST_RESULTS.append(
        {
            "test": report.nodeid,
            "status": report.outcome.upper(),
            "duration": f"{report.duration:.2f}s",
            "message": str(report.longrepr)[:700] if report.failed else "",
        }
    )


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    report_dir = SQE_DIR / "reports" / "extent-report"
    report_dir.mkdir(parents=True, exist_ok=True)
    total = len(TEST_RESULTS)
    passed = sum(1 for item in TEST_RESULTS if item["status"] == "PASSED")
    failed = sum(1 for item in TEST_RESULTS if item["status"] == "FAILED")
    skipped = sum(1 for item in TEST_RESULTS if item["status"] == "SKIPPED")

    rows = "\n".join(
        "<tr>"
        f"<td>{html.escape(item['test'])}</td>"
        f"<td class='{item['status'].lower()}'>{item['status']}</td>"
        f"<td>{item['duration']}</td>"
        f"<td>{html.escape(item['message'])}</td>"
        "</tr>"
        for item in TEST_RESULTS
    )
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    html_report = f"""<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <title>CareerFit AI Extent Report</title>
  <style>
    body {{ font-family: Arial, sans-serif; margin: 32px; background: #0f1721; color: #edf3f8; }}
    h1 {{ margin-bottom: 4px; }}
    .cards {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin: 24px 0; }}
    .card {{ background: #17212c; border: 1px solid #304154; border-radius: 8px; padding: 16px; }}
    .value {{ font-size: 28px; font-weight: 800; }}
    table {{ width: 100%; border-collapse: collapse; background: #121b25; }}
    th, td {{ border: 1px solid #304154; padding: 10px; vertical-align: top; }}
    th {{ background: #1e2a38; text-align: left; }}
    .passed {{ color: #82d173; font-weight: 700; }}
    .failed {{ color: #ff6b6b; font-weight: 700; }}
    .skipped {{ color: #f6bd60; font-weight: 700; }}
  </style>
</head>
<body>
  <h1>CareerFit AI Extent Report</h1>
  <p>Generated at {generated_at} for {APP_URL}</p>
  <div class="cards">
    <div class="card"><div>Total</div><div class="value">{total}</div></div>
    <div class="card"><div>Passed</div><div class="value passed">{passed}</div></div>
    <div class="card"><div>Failed</div><div class="value failed">{failed}</div></div>
    <div class="card"><div>Skipped</div><div class="value skipped">{skipped}</div></div>
  </div>
  <table>
    <tr><th>Test</th><th>Status</th><th>Duration</th><th>Message</th></tr>
    {rows}
  </table>
</body>
</html>"""
    (report_dir / "extent_report.html").write_text(html_report, encoding="utf-8")

