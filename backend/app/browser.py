from pathlib import Path

from playwright.async_api import async_playwright


async def capture_screenshot(
    url: str,
    output_path: str,
    browser_name: str = "chrome",
    viewport: tuple[int, int] = (1440, 900),
) -> None:
    """使用指定浏览器和视口采集完整网页截图。"""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    async with async_playwright() as playwright:
        if browser_name not in {"chrome", "edge", "chromium"}:
            raise ValueError("不支持的浏览器")
        engine = playwright.chromium
        launch_options = {} if browser_name == "chromium" else {"channel": browser_name}
        browser = await engine.launch(**launch_options)
        try:
            page = await browser.new_page(viewport={"width": viewport[0], "height": viewport[1]})
            await page.goto(url, wait_until="networkidle")
            await page.screenshot(path=str(path), full_page=True)
        finally:
            await browser.close()
