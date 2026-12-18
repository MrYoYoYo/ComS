import asyncio
import json
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from playwright.async_api import async_playwright

from backend.app.algorithms.pipeline import SUPPORTED_ALGORITHMS, analyze_screenshots
from backend.app.browser import capture_screenshot

app = FastAPI(title="ComS 视觉检测")
ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "artifacts"
BASELINE_DIR = DATA_DIR / "baselines"
SCREENSHOT_DIR = DATA_DIR / "screenshots"
RESULT_DIR = DATA_DIR / "results"
RECORDING_DIR = DATA_DIR / "recordings"
RUNS_FILE = DATA_DIR / "runs.json"
for directory in (BASELINE_DIR, SCREENSHOT_DIR, RESULT_DIR, RECORDING_DIR):
    directory.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=Path(__file__).parent / "static"), name="static")


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


class RunRequest(BaseModel):
    url: str = Field(min_length=8, max_length=2048)
    baseline_id: str | None = None
    browser: str = "chrome"
    viewport: str = "pc"
    session_id: str | None = None
    algorithm: str = "visual_layout"


class BaselineRequest(BaseModel):
    run_id: str
    name: str = Field(min_length=1, max_length=80)


browser_sessions: dict[str, tuple] = {}


def _read_runs() -> list[dict]:
    if not RUNS_FILE.exists():
        return []
    try:
        return json.loads(RUNS_FILE.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise HTTPException(status_code=500, detail="执行历史文件读取失败") from error


def _write_runs(runs: list[dict]) -> None:
    temporary_path = RUNS_FILE.with_suffix(".tmp")
    temporary_path.write_text(json.dumps(runs, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary_path.replace(RUNS_FILE)


def _image_url(path: Path | None) -> str | None:
    return f"/api/images/{path.name}" if path else None


@app.get("/")
async def home() -> FileResponse:
    return FileResponse(Path(__file__).parent / "static" / "index.html")


@app.get("/api/baselines")
async def list_baselines() -> list[dict]:
    return [
        {
            "id": path.stem,
            "name": re.sub(r"-[a-f0-9]{12}$", "", path.stem),
            "image": _image_url(path),
        }
        for path in sorted(BASELINE_DIR.glob("*.png"), key=lambda item: item.stat().st_mtime, reverse=True)
    ]


@app.get("/api/runs")
async def list_runs() -> list[dict]:
    return _read_runs()


@app.get("/api/analysis/{run_id}")
async def get_analysis(run_id: str) -> FileResponse:
    if not re.fullmatch(r"[a-f0-9]{12}", run_id):
        raise HTTPException(status_code=404, detail="算法分析记录不存在")
    analysis_path = RESULT_DIR / f"{run_id}.json"
    if not analysis_path.is_file():
        raise HTTPException(status_code=404, detail="算法分析记录不存在")
    return FileResponse(analysis_path, media_type="application/json")


@app.get("/api/recordings")
async def list_recordings() -> list[dict]:
    return [
        {"id": path.name, "name": path.stem}
        for path in sorted(RECORDING_DIR.glob("*.json"), key=lambda item: item.stat().st_mtime, reverse=True)
    ]


@app.post("/api/sessions")
async def open_manual_session(request: RunRequest) -> dict:
    parsed_url = urlparse(request.url)
    if parsed_url.scheme not in {"http", "https"} or not parsed_url.netloc:
        raise HTTPException(status_code=422, detail="请输入有效的 HTTP 或 HTTPS 网页地址")
    if request.browser not in {"chrome", "edge"} or request.viewport not in {"pc", "ipad"}:
        raise HTTPException(status_code=422, detail="浏览器或终端选项无效")
    viewports = {"pc": (1440, 900), "ipad": (820, 1180)}
    playwright = await async_playwright().start()
    try:
        browser = await playwright.chromium.launch(channel=request.browser, headless=False)
        page = await browser.new_page(
            viewport={"width": viewports[request.viewport][0], "height": viewports[request.viewport][1]}
        )
        await page.goto(request.url, wait_until="domcontentloaded")
    except Exception as error:
        await playwright.stop()
        raise HTTPException(status_code=502, detail=f"无法打开交互式浏览器：{error}") from error
    session_id = uuid.uuid4().hex[:12]
    browser_sessions[session_id] = (playwright, browser, page)
    return {"session_id": session_id, "status": "open"}


@app.on_event("shutdown")
async def close_manual_sessions() -> None:
    for playwright, browser, _ in browser_sessions.values():
        await browser.close()
        await playwright.stop()
    browser_sessions.clear()


@app.get("/api/images/{filename}")
async def get_image(filename: str) -> FileResponse:
    if not re.fullmatch(r"[\w\u4e00-\u9fff-]+\.png", filename):
        raise HTTPException(status_code=404, detail="图片不存在")
    for directory in (BASELINE_DIR, SCREENSHOT_DIR, RESULT_DIR):
        image_path = directory / filename
        if image_path.is_file():
            return FileResponse(image_path, media_type="image/png")
    raise HTTPException(status_code=404, detail="图片不存在")


@app.post("/api/runs")
async def create_run(request: RunRequest) -> dict:
    parsed_url = urlparse(request.url)
    if parsed_url.scheme not in {"http", "https"} or not parsed_url.netloc:
        raise HTTPException(status_code=422, detail="请输入有效的 HTTP 或 HTTPS 网页地址")
    if request.browser not in {"chrome", "edge", "chromium"}:
        raise HTTPException(status_code=422, detail="浏览器选项无效")
    viewports = {"pc": (1440, 900), "ipad": (820, 1180)}
    if request.viewport not in viewports:
        raise HTTPException(status_code=422, detail="终端选项无效")
    if request.algorithm not in SUPPORTED_ALGORITHMS:
        raise HTTPException(status_code=422, detail="检测算法选项无效")
    if request.baseline_id and not re.fullmatch(r"[\w-]{1,120}", request.baseline_id):
        raise HTTPException(status_code=422, detail="基准图编号无效")
    baseline_path = BASELINE_DIR / f"{request.baseline_id}.png" if request.baseline_id else None
    if baseline_path and not baseline_path.is_file():
        raise HTTPException(status_code=404, detail="所选基准图不存在")

    run_id = uuid.uuid4().hex[:12]
    actual_path = SCREENSHOT_DIR / f"{run_id}.png"
    diff_path = RESULT_DIR / f"{run_id}.png" if baseline_path else None
    analysis_path = RESULT_DIR / f"{run_id}.json"
    session = browser_sessions.pop(request.session_id, None) if request.session_id else None
    if request.session_id and session is None:
        raise HTTPException(status_code=404, detail="手动浏览器会话不存在或已关闭")
    captured_url = request.url
    try:
        if session:
            playwright, browser, page = session
            try:
                captured_url = page.url
                await page.screenshot(path=str(actual_path), full_page=True)
            finally:
                await browser.close()
                await playwright.stop()
        else:
            await capture_screenshot(request.url, str(actual_path), request.browser, viewports[request.viewport])
        outcome = await asyncio.to_thread(
            analyze_screenshots,
            baseline_path,
            actual_path,
            diff_path,
            request.algorithm,
        )
        temporary_analysis = analysis_path.with_suffix(".tmp")
        temporary_analysis.write_text(
            json.dumps(outcome["analysis"], ensure_ascii=False, separators=(",", ":")),
            encoding="utf-8",
        )
        temporary_analysis.replace(analysis_path)
    except Exception as error:
        actual_path.unlink(missing_ok=True)
        if diff_path:
            diff_path.unlink(missing_ok=True)
        analysis_path.unlink(missing_ok=True)
        raise HTTPException(status_code=502, detail=f"网页采集或图像比较失败：{error}") from error

    comparison = outcome["comparison"]
    run = {
        "id": run_id,
        "url": captured_url,
        "created_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "status": comparison["status"],
        "message": comparison["issues"][0]["description"] if not baseline_path else None,
        "baseline_id": request.baseline_id,
        "baseline_image": _image_url(baseline_path),
        "actual_image": _image_url(actual_path),
        "diff_image": _image_url(diff_path),
        "analysis_url": f"/api/analysis/{run_id}",
        "comparison": comparison,
    }
    runs = _read_runs()
    runs.insert(0, run)
    _write_runs(runs[:200])
    return run


@app.post("/api/baselines")
async def create_baseline(request: BaselineRequest) -> dict:
    if not re.fullmatch(r"[a-f0-9]{12}", request.run_id):
        raise HTTPException(status_code=422, detail="执行记录编号无效")
    actual_path = SCREENSHOT_DIR / f"{request.run_id}.png"
    if not actual_path.is_file():
        raise HTTPException(status_code=404, detail="找不到对应截图")
    safe_name = re.sub(r"[^\w\u4e00-\u9fff-]+", "-", request.name.strip()).strip("-")[:60]
    if not safe_name:
        raise HTTPException(status_code=422, detail="基准图名称无效")
    target_path = BASELINE_DIR / f"{safe_name}-{request.run_id}.png"
    target_path.write_bytes(actual_path.read_bytes())
    return {"id": target_path.stem, "name": target_path.stem, "image": _image_url(target_path)}


@app.post("/api/recordings")
async def save_recording(payload: dict) -> dict:
    name = payload.get("name")
    content = payload.get("content")
    if not isinstance(name, str) or not isinstance(content, dict):
        raise HTTPException(status_code=422, detail="录制文件内容无效")
    safe_name = re.sub(r"[^\w\u4e00-\u9fff-]+", "-", name.strip()).strip("-")[:60]
    if not safe_name:
        raise HTTPException(status_code=422, detail="录制名称无效")
    recording_path = RECORDING_DIR / f"{safe_name}.json"
    recording_path.write_text(json.dumps(content, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"id": recording_path.name, "name": recording_path.stem}


@app.post("/api/recordings/{recording_id}/replay")
async def replay_recording(recording_id: str) -> dict:
    if not re.fullmatch(r"[\w-]+\.json", recording_id):
        raise HTTPException(status_code=422, detail="录制编号无效")
    recording_path = RECORDING_DIR / recording_id
    if not recording_path.is_file():
        raise HTTPException(status_code=404, detail="录制记录不存在")
    try:
        process = await asyncio.create_subprocess_exec(
            "npm",
            "run",
            "replay",
            "--",
            str(recording_path),
            cwd=ROOT,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
        )
        output, _ = await asyncio.wait_for(process.communicate(), timeout=120)
    except asyncio.TimeoutError as error:
        process.kill()
        await process.wait()
        raise HTTPException(status_code=504, detail="录制回放超过 120 秒，已停止") from error
    except OSError as error:
        raise HTTPException(status_code=502, detail=f"无法启动回放工具：{error}") from error
    if process.returncode:
        message = output.decode("utf-8", errors="replace")[-1500:]
        raise HTTPException(status_code=502, detail=f"录制回放失败：{message}")
    return {"status": "ok", "output": output.decode("utf-8", errors="replace")[-1500:]}
