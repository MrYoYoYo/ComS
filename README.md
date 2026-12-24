# ComS

基于视觉特征与布局约束的 Web UI 自动化检测系统。

## 项目结构

- `web/`：前端页面及 Node.js 工具依赖。
- `server/src/`：FastAPI 服务、网页截图和正式自研检测算法。
- `server/scripts/`：后端辅助脚本。
- `server/tests/`：后端自动化测试。
- `experiments/`：Pixel Difference、ORB Feature Matching 和自研算法的论文对比实验。
- `research/`：参考论文、参考源码与研究记录。

## 环境准备

Python 3.10+、Node.js 18+。

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS / Linux:
source .venv/bin/activate
python -m pip install -r server/requirements.txt
python -m playwright install chromium
cd web
npm ci
```

## 启动系统

在项目根目录执行：

```bash
python -m uvicorn server.src.main:app --reload
```

浏览器访问 http://127.0.0.1:8000/ ，接口文档位于 http://127.0.0.1:8000/docs 。

## 测试

```bash
python -m pytest -q server/tests
```

## 对比实验

三组算法位于 `experiments/algorithms/`。其中 `ours.py` 只调用正式系统中的自研算法，不复制算法实现。实验数据放在 `experiments/dataset/`，运行结果放在 `experiments/results/`。
