from pathlib import Path

from playwright.async_api import async_playwright


async def capture_screenshot(url: str, output_path: str) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    async with async_playwright() as playwright:
        browser = await playwright.chromium.launch()
        try:
            page = await browser.new_page()
            await page.goto(url, wait_until="networkidle")
            await page.screenshot(path=str(path), full_page=True)
        finally:
            await browser.close()
