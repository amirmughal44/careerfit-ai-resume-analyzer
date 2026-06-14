from __future__ import annotations

import pytest
from selenium import webdriver
from selenium.common.exceptions import WebDriverException
from selenium.webdriver.chrome.service import Service as ChromeService
from selenium.webdriver.common.by import By
from selenium.webdriver.edge.service import Service as EdgeService
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.support.ui import WebDriverWait
from webdriver_manager.chrome import ChromeDriverManager
from webdriver_manager.microsoft import EdgeChromiumDriverManager

from utils.evidence import take_selenium_screenshot

pytestmark = [pytest.mark.selenium, pytest.mark.ui]


@pytest.fixture()
def driver():
    options = webdriver.ChromeOptions()
    options.add_argument("--headless=new")
    options.add_argument("--window-size=1366,900")
    try:
        browser = webdriver.Chrome(service=ChromeService(ChromeDriverManager().install()), options=options)
    except WebDriverException:
        edge_options = webdriver.EdgeOptions()
        edge_options.add_argument("--headless=new")
        edge_options.add_argument("--window-size=1366,900")
        browser = webdriver.Edge(service=EdgeService(EdgeChromiumDriverManager().install()), options=edge_options)

    yield browser
    browser.quit()


def click_visible_text(driver, text: str) -> None:
    wait = WebDriverWait(driver, 20)
    locator = (By.XPATH, f"//*[normalize-space()='{text}']")
    wait.until(EC.element_to_be_clickable(locator)).click()


@pytest.mark.smoke
def test_se_001_dashboard_visible(driver, app_url: str) -> None:
    driver.get(app_url)
    WebDriverWait(driver, 20).until(EC.visibility_of_element_located((By.XPATH, "//*[contains(text(),'CareerFit AI')]")))
    assert "CareerFit AI" in driver.page_source
    take_selenium_screenshot(driver, "SE_001_dashboard_visible")


@pytest.mark.sanity
def test_se_002_navigation_visible(driver, app_url: str) -> None:
    driver.get(app_url)
    click_visible_text(driver, "Analyze Resume")
    WebDriverWait(driver, 20).until(EC.visibility_of_element_located((By.XPATH, "//*[contains(text(),'Resume File')]")))
    assert "Job Description" in driver.page_source
    take_selenium_screenshot(driver, "SE_002_navigation_visible")


@pytest.mark.validation
def test_se_003_missing_resume_validation(driver, app_url: str) -> None:
    driver.get(app_url)
    click_visible_text(driver, "Analyze Resume")
    textarea = WebDriverWait(driver, 20).until(EC.visibility_of_element_located((By.TAG_NAME, "textarea")))
    textarea.send_keys("Python developer role requiring Streamlit, SQL, dashboards, JavaScript, Git, and APIs.")
    click_visible_text(driver, "Analyze Now")
    WebDriverWait(driver, 20).until(
        EC.visibility_of_element_located((By.XPATH, "//*[contains(text(),'Please upload a PDF or DOCX resume.')]"))
    )
    take_selenium_screenshot(driver, "SE_003_missing_resume_validation", "ValidationChecks")

