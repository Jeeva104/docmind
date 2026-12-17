"""Step 3 Playwright UI verification script using bundled headless Chromium.

Captures screenshots in verification/screenshots/:
- desktop-rag.png (1280x800)
- desktop-agent.png (1280x800)
- mobile.png (390x844)
"""

import json
from pathlib import Path

from playwright.sync_api import sync_playwright

BASE_URL = "http://127.0.0.1:8000"
FIXTURE_PDF = Path("tests/fixtures/sample_report.pdf").resolve()
SCREENSHOT_DIR = Path("verification/screenshots")
UI_RESULTS_PATH = Path("verification/ui_results.json")


def check_no_overflow(page) -> dict:
    return page.evaluate(
        "() => ({ scrollWidth: document.documentElement.scrollWidth, innerWidth: window.innerWidth })"
    )


def main() -> int:
    SCREENSHOT_DIR.mkdir(parents=True, exist_ok=True)
    page_errors: list[str] = []
    console_errors: list[str] = []
    failed_requests: list[str] = []
    http_errors: list[dict] = []

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(viewport={"width": 1280, "height": 800})
        page = context.new_page()

        page.on("pageerror", lambda exc: page_errors.append(f"pageerror: {exc}"))
        page.on(
            "console",
            lambda msg: console_errors.append(msg.text)
            if msg.type == "error"
            else None,
        )
        page.on(
            "requestfailed",
            lambda req: failed_requests.append(f"{req.method} {req.url}: {req.failure}"),
        )
        page.on(
            "response",
            lambda res: http_errors.append({"url": res.url, "status": res.status})
            if res.status >= 400
            else None,
        )

        # 1. Load home page
        page.goto(f"{BASE_URL}/", wait_until="networkidle")
        assert "DocMind" in page.title()

        # 2. Upload sample PDF through UI
        page.set_input_files("#fileInput", str(FIXTURE_PDF))
        page.wait_for_selector(".doc-item", timeout=20000)
        doc_text = page.locator(".doc-item").first.inner_text()
        assert "sample_report.pdf" in doc_text, doc_text

        # 3. RAG Mode interaction & screenshot
        page.click("#ragModeBtn")
        page.fill("#questionInput", "What was the total annual revenue?")
        page.click("#sendBtn")
        page.wait_for_function(
            "() => !document.getElementById('sendBtn').disabled",
            timeout=30000,
        )
        rag_answer = page.locator(".msg.assistant .bubble").last.inner_text()
        has_sources = page.locator("details.panel-collapse").count() > 0
        if has_sources:
            page.locator("details.panel-collapse summary").first.click()
        desktop_overflow = check_no_overflow(page)
        page.screenshot(path=str(SCREENSHOT_DIR / "desktop-rag.png"), full_page=False)

        # 4. Agent Mode interaction & screenshot
        page.click("#agentModeBtn")
        page.fill(
            "#questionInput",
            "What is 18% of the total mentioned in the report, and what's today's date?",
        )
        page.click("#sendBtn")
        page.wait_for_function(
            "() => !document.getElementById('sendBtn').disabled",
            timeout=45000,
        )
        agent_answer = page.locator(".msg.assistant .bubble").last.inner_text()
        has_trace = page.locator(".trace-card").count() > 0
        page.screenshot(path=str(SCREENSHOT_DIR / "desktop-agent.png"), full_page=False)

        # 5. Mobile viewport check & screenshot
        page.set_viewport_size({"width": 390, "height": 844})
        page.wait_for_timeout(200)
        mobile_overflow = check_no_overflow(page)
        page.screenshot(path=str(SCREENSHOT_DIR / "mobile.png"), full_page=False)

        # 6. Delete document via UI button
        page.set_viewport_size({"width": 1280, "height": 800})
        page.click(".doc-item .btn-icon")
        page.wait_for_function(
            "() => document.getElementById('docCount').textContent === '0'",
            timeout=10000,
        )

        browser.close()

    llm_blocked = ("API_KEY_INVALID" in rag_answer or "API key not valid" in rag_answer or "Error: LLM" in rag_answer)
    unexpected_http_errors = [
        e for e in http_errors
        if not (llm_blocked and e["status"] == 502 and e["url"].endswith("/agent/chat"))
    ]
    unexpected_console_errors = [
        c for c in console_errors
        if not (llm_blocked and "502 (Bad Gateway)" in c)
    ]

    summary = {
        "page_errors": page_errors,
        "unexpected_console_errors": unexpected_console_errors,
        "failed_requests": failed_requests,
        "unexpected_http_errors": unexpected_http_errors,
        "llm_blocked": llm_blocked,
        "desktop_overflow": desktop_overflow,
        "mobile_overflow": mobile_overflow,
        "rag_status": "BLOCKED (missing/invalid GEMINI_API_KEY)" if llm_blocked else ("PASS" if has_sources else "FAIL"),
        "agent_status": "BLOCKED (missing/invalid GEMINI_API_KEY)" if llm_blocked else ("PASS" if has_trace else "FAIL"),
        "rag_answer_preview": rag_answer[:250],
        "rag_sources_rendered": has_sources,
        "agent_answer_preview": agent_answer[:250],
        "agent_trace_rendered": has_trace,
        "screenshots": [
            "verification/screenshots/desktop-rag.png",
            "verification/screenshots/desktop-agent.png",
            "verification/screenshots/mobile.png",
        ],
    }
    UI_RESULTS_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    assert not page_errors, f"Page errors found: {page_errors}"
    assert not unexpected_console_errors, f"Console errors found: {unexpected_console_errors}"
    assert not failed_requests, f"Failed network requests: {failed_requests}"
    assert not unexpected_http_errors, f"Unexpected HTTP errors: {unexpected_http_errors}"
    assert desktop_overflow["scrollWidth"] <= desktop_overflow["innerWidth"], desktop_overflow
    assert mobile_overflow["scrollWidth"] <= mobile_overflow["innerWidth"], mobile_overflow
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
