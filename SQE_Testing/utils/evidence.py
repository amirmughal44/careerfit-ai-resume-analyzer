"""Evidence helpers for screenshots and test artifacts."""

from __future__ import annotations

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
EVIDENCE_DIR = BASE_DIR / "Evidence"
SCREENSHOT_DIR = EVIDENCE_DIR / "Screenshots"


def ensure_evidence_dirs() -> None:
    for folder in [
        SCREENSHOT_DIR / "PassedTests",
        SCREENSHOT_DIR / "FailedTests",
        SCREENSHOT_DIR / "ValidationChecks",
        SCREENSHOT_DIR / "Bugs",
        EVIDENCE_DIR / "Videos",
        EVIDENCE_DIR / "FailedTests",
        EVIDENCE_DIR / "PassedTests",
    ]:
        folder.mkdir(parents=True, exist_ok=True)


def screenshot_path(test_id: str, status: str = "PassedTests") -> Path:
    ensure_evidence_dirs()
    safe_name = "".join(char if char.isalnum() or char in "-_" else "_" for char in test_id)
    return SCREENSHOT_DIR / status / f"{safe_name}.png"


def take_playwright_screenshot(page, test_id: str, status: str = "PassedTests") -> Path:
    path = screenshot_path(test_id, status)
    page.screenshot(path=str(path), full_page=True)
    return path


def take_selenium_screenshot(driver, test_id: str, status: str = "PassedTests") -> Path:
    path = screenshot_path(test_id, status)
    driver.save_screenshot(str(path))
    return path

