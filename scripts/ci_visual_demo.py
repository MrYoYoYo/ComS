from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
BACKEND = ROOT / "backend"
ARTIFACTS = BACKEND / "artifacts"
BASELINES = ARTIFACTS / "baselines"
FIXTURE_DIR = ROOT / "ci_demo_site"
OUTPUT = ROOT / "ci-output"
PORT = 8765

HTML = """<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>ComS Demo Web</title><style>
*{box-sizing:border-box}body{margin:0;background:#f3f6fb;color:#17243b;font-family:Arial,"Microsoft YaHei",sans-serif}
header{height:76px;background:#fff;display:flex;align-items:center;justify-content:space-between;padding:0 72px;border-bottom:1px solid #e5eaf2}
.logo{font-size:24px;font-weight:800;color:#2367d1}.nav{display:flex;gap:36px;color:#52627a}
.hero{margin:42px auto 28px;max-width:1296px;min-height:270px;border-radius:18px;background:linear-gradient(115deg,#e5efff,#c5dcff 55%,#8db7ef);padding:54px 64px;position:relative;overflow:hidden}
.hero h1{font-size:42px;margin:0 0 16px}.hero p{font-size:18px;color:#50627c}.cta{margin-top:20px;border:0;border-radius:8px;background:#2875e8;color:#fff;padding:14px 28px;font-size:16px}
.cards{max-width:1296px;margin:28px auto;display:grid;grid-template-columns:repeat(3,1fr);gap:22px}
.card{background:#fff;border:1px solid #e3e9f2;border-radius:14px;padding:30px;min-height:170px;box-shadow:0 8px 24px #1a3c6810}
.card h2{font-size:20px;margin:0 0 12px}.card p{color:#68778e;line-height:1.7}
footer{margin:38px auto;max-width:1296px;color:#8390a3;border-top:1px solid #dce4ef;padding:24px}
</style></head><body>
<header><div class="logo">ComS · Demo</div><nav class="nav"><span>首页</span><span>产品</span><span>解决方案</span><span>关于我们</span></nav><strong>登录</strong></header>
<section class="hero"><h1>让网页体验更清晰</h1><p>基于视觉特征与布局关系的 Web UI 自动化检测演示页面</p><button class="cta">立即开始</button></section>
<section class="cards"><article class="card"><h2>视觉特征分析</h2><p>提取局部外观、颜色分布与纹理特征，辅助识别页面组件。</p></article><article class="card"><h2>布局关系建模</h2><p>结合相对位置、尺寸和空间邻接关系，分析组件结构变化。</p></article><article class="card"><h2>差异自动检测</h2><p>生成可视化结果，定位网页视觉回归与布局异常。</p></article></section>
<footer>ComS Web UI Visual Regression Demo · CI screenshot fixture</footer></body></html>"""

VARIANT_CSS = """
.hero h1{transform:translate(34px,12px)}
.cta{transform:translate(74px,22px)}
.cards{gap:22px}
.card:nth-child(2){transform:translateY(38px);min-height:210px}
"""


def wait_for(url: str, timeout: int = 45) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2) as response:
                if response.status == 200:
                    return
        except Exception:
            time.sleep(1)
    raise RuntimeError(f"Service did not become ready: {url}")


def post_json(url: str, payload: dict) -> dict:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=90) as response:
        return json.loads(response.read().decode("utf-8"))


def main() -> None:
    OUTPUT.mkdir(exist_ok=True)
    BASELINES.mkdir(parents=True, exist_ok=True)
    FIXTURE_DIR.mkdir(exist_ok=True)
    (FIXTURE_DIR / "index.html").write_text(HTML, encoding="utf-8")
    (FIXTURE_DIR / "changed.html").write_text(
        HTML.replace("</style>", VARIANT_CSS + "</style>"), encoding="utf-8"
    )

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(viewport={"width": 1440, "height": 1000}, device_scale_factor=1)
        page.goto("file://" + str((FIXTURE_DIR / "index.html").resolve()))
        page.screenshot(path=str(OUTPUT / "01-baseline.png"), full_page=True)
        page.goto("file://" + str((FIXTURE_DIR / "changed.html").resolve()))
        page.screenshot(path=str(OUTPUT / "02-modified.png"), full_page=True)
        browser.close()

    baseline_id = "ci-demo-baseline"
    (BASELINES / f"{baseline_id}.png").write_bytes((OUTPUT / "01-baseline.png").read_bytes())

    fixture_server = subprocess.Popen(
        [sys.executable, "-m", "http.server", str(PORT), "--directory", str(FIXTURE_DIR)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    app_server = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "backend.app.main:app", "--host", "127.0.0.1", "--port", "8000"],
        cwd=ROOT,
        stdout=(OUTPUT / "uvicorn.log").open("w", encoding="utf-8"),
        stderr=subprocess.STDOUT,
    )
    try:
        wait_for(f"http://127.0.0.1:8000/health")
        run = post_json(
            "http://127.0.0.1:8000/api/runs",
            {
                "url": f"http://127.0.0.1:{PORT}/changed.html",
                "baseline_id": baseline_id,
                "browser": "chromium",
                "viewport": "pc",
                "algorithm": "visual_layout",
            },
        )
        (OUTPUT / "comparison.json").write_text(
            json.dumps(run["comparison"], ensure_ascii=False, indent=2), encoding="utf-8"
        )

        with sync_playwright() as playwright:
            browser = playwright.chromium.launch()
            page = browser.new_page(viewport={"width": 1600, "height": 1100}, device_scale_factor=1)
            page.goto("http://127.0.0.1:8000/", wait_until="networkidle")
            page.wait_for_timeout(1200)
            page.screenshot(path=str(OUTPUT / "03-platform.png"), full_page=True)
            page.goto("http://127.0.0.1:8000/")
            page.wait_for_timeout(500)
            page.locator("#history-list .history-item").first.click()
            page.wait_for_timeout(700)
            page.screenshot(path=str(OUTPUT / "04-detection-result.png"), full_page=True)
            browser.close()

        for source, target in [
            (BACKEND / "artifacts" / "screenshots" / f"{run['id']}.png", OUTPUT / "02-api-captured.png"),
            (BACKEND / "artifacts" / "results" / f"{run['id']}.png", OUTPUT / "05-diff-annotated.png"),
        ]:
            if source.exists():
                target.write_bytes(source.read_bytes())

        print(json.dumps({
            "status": run["status"],
            "run_id": run["id"],
            "issue_count": len(run["comparison"].get("issues", [])),
            "component_counts": run["comparison"].get("component_counts"),
            "output_files": sorted(path.name for path in OUTPUT.iterdir() if path.is_file()),
        }, ensure_ascii=False, indent=2))
    finally:
        app_server.terminate()
        fixture_server.terminate()
        app_server.wait(timeout=10)
        fixture_server.wait(timeout=10)


if __name__ == "__main__":
    main()
