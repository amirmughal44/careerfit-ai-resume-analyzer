from __future__ import annotations

import pytest
from playwright.sync_api import Page, expect

from utils.evidence import take_playwright_screenshot

pytestmark = [pytest.mark.playwright, pytest.mark.ui]


def open_analyzer(page: Page, app_url: str) -> None:
    page.goto(app_url)
    page.get_by_text("Analyze Resume", exact=True).click()
    expect(page.get_by_role("heading", name="Analyze Resume")).to_be_visible()


@pytest.mark.smoke
def test_pw_001_dashboard_loads(page: Page, app_url: str) -> None:
    page.goto(app_url)
    expect(page.get_by_text("CareerFit AI").first).to_be_visible()
    expect(page.get_by_text("Dashboard", exact=True)).to_be_visible()
    expect(page.get_by_text("Analyze Resume", exact=True)).to_be_visible()
    take_playwright_screenshot(page, "PW_001_dashboard_loads")


@pytest.mark.sanity
def test_pw_002_navigation_to_analyzer(page: Page, app_url: str) -> None:
    open_analyzer(page, app_url)
    expect(page.get_by_text("Resume File")).to_be_visible()
    expect(page.get_by_text("Job Description")).to_be_visible()
    take_playwright_screenshot(page, "PW_002_navigation_to_analyzer")


@pytest.mark.validation
def test_pw_003_requires_resume_upload(page: Page, app_url: str) -> None:
    open_analyzer(page, app_url)
    page.get_by_label("Job Description").fill(
        "Python developer role requiring Streamlit, SQL, JavaScript, Git, APIs, dashboards, and deployment."
    )
    page.get_by_role("button", name="Analyze Now").click()
    expect(page.get_by_text("Please upload a PDF or DOCX resume.")).to_be_visible()
    take_playwright_screenshot(page, "PW_003_requires_resume_upload", "ValidationChecks")


@pytest.mark.validation
def test_pw_004_requires_meaningful_job_description(page: Page, app_url: str, sample_resume_pdf) -> None:
    open_analyzer(page, app_url)
    page.locator("input[type='file']").set_input_files(str(sample_resume_pdf))
    page.get_by_role("button", name="Analyze Now").click()
    expect(page.get_by_text("Please paste a meaningful job description.")).to_be_visible()
    take_playwright_screenshot(page, "PW_004_requires_meaningful_job_description", "ValidationChecks")


@pytest.mark.regression
def test_pw_005_complete_resume_analysis(page: Page, app_url: str, sample_resume_pdf) -> None:
    open_analyzer(page, app_url)
    page.locator("input[type='file']").set_input_files(str(sample_resume_pdf))
    page.get_by_label("Job Description").fill(
        "We need a Python web developer with Streamlit, SQL, JavaScript, APIs, Git, dashboards, "
        "data analysis, responsive web design, deployment, HTML, CSS, and pandas experience."
    )
    page.get_by_role("button", name="Analyze Now").click()
    expect(page.get_by_text("Predicted Role")).to_be_visible(timeout=30000)
    expect(page.get_by_text("ATS Score")).to_be_visible()
    expect(page.get_by_text("Job Match")).to_be_visible()
    expect(page.get_by_text("Download PDF Report")).to_be_visible()
    take_playwright_screenshot(page, "PW_005_complete_resume_analysis")


@pytest.mark.regression
def test_pw_006_pdf_report_download(page: Page, app_url: str, sample_resume_pdf) -> None:
    open_analyzer(page, app_url)
    page.locator("input[type='file']").set_input_files(str(sample_resume_pdf))
    page.get_by_label("Job Description").fill(
        "Python developer job requiring SQL, Streamlit, JavaScript, Git, dashboard creation, "
        "data analysis, REST APIs, deployment, HTML, CSS, and reporting."
    )
    page.get_by_role("button", name="Analyze Now").click()
    expect(page.get_by_text("Download PDF Report")).to_be_visible(timeout=30000)
    with page.expect_download() as download_info:
        page.get_by_role("button", name="Download PDF Report").click()
    download = download_info.value
    assert download.suggested_filename.endswith(".pdf")
    take_playwright_screenshot(page, "PW_006_pdf_report_download")

