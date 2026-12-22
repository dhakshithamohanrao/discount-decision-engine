"""Record what happens on the plan page while the budget changes.

uv run streamlit run app/dashboard.py --server.port 8517
uv run --with playwright python tools/budget_gif.py
"""

import io
from pathlib import Path

from PIL import Image
from playwright.sync_api import sync_playwright

TARGET = Path(__file__).parents[1] / "docs" / "gifs" / "budget.gif"
QUIET = "() => !document.querySelector('[data-testid=stStatusWidget],[data-testid=stSkeleton]')"
STEPS = [("ArrowRight", 10)] * 5 + [("ArrowLeft", 15)] * 5  # one press is 500 euros

frames, durations = [], []
with sync_playwright() as p:
    browser = p.chromium.launch(channel="chrome")
    page = browser.new_page(viewport={"width": 1200, "height": 960})
    page.goto("http://127.0.0.1:8517")
    page.get_by_test_id("stMetric").first.wait_for(timeout=120_000)

    def shoot(milliseconds: int) -> None:
        page.wait_for_timeout(700)
        page.wait_for_function(QUIET, timeout=60_000)
        page.wait_for_timeout(1_000)
        image = Image.open(io.BytesIO(page.screenshot())).convert("RGB")
        frames.append(image.resize((900, 720), Image.Resampling.LANCZOS))
        durations.append(milliseconds)

    shoot(2_500)
    slider = page.get_by_role("slider").first
    for key, presses in STEPS:
        slider.focus()
        for _ in range(presses):
            page.keyboard.press(key)
        shoot(1_700)
    browser.close()

TARGET.parent.mkdir(parents=True, exist_ok=True)
colors = [f.quantize(128, dither=Image.Dither.NONE) for f in frames]
colors[0].save(TARGET, save_all=True, append_images=colors[1:], duration=durations, loop=0)
print(f"{len(frames)} frames, {sum(durations) / 1000:.0f} s, {TARGET.stat().st_size / 1e6:.1f} MB")
