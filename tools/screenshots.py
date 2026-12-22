"""Take the README screenshots from a running dashboard.

    uv run streamlit run app/dashboard.py --server.port 8517
    uv run --with playwright python tools/screenshots.py

Uses the installed Google Chrome, so no extra browser is downloaded.
"""

import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

IMAGES = Path(__file__).parents[1] / "docs" / "images"
BASE = "http://127.0.0.1:8517"
ONLY = sys.argv[1:]  # page names, or nothing for all pages
PAGES = {"plan": "", "compare": "compare", "why": "why", "test_design": "test_design"}

with sync_playwright() as p:
    browser = p.chromium.launch(channel="chrome")
    page = browser.new_page(viewport={"width": 1360, "height": 1000}, device_scale_factor=1.5)
    page.emulate_media(color_scheme="light")
    for name, path in PAGES.items():
        if ONLY and name not in ONLY:
            continue
        page.goto(f"{BASE}/{path}")
        page.get_by_test_id("stHeading").first.wait_for(timeout=120_000)
        page.wait_for_function(
            "() => !document.querySelector("
            "'[data-testid=stStatusWidget],[data-testid=stSkeleton]')",
            timeout=120_000,
        )
        page.wait_for_timeout(2_000)
        page.screenshot(path=IMAGES / f"dashboard_{name}.png")
        print("saved", name)
    browser.close()
