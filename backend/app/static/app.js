const elements = {
  baseline: document.querySelector("#baseline-select"),
  history: document.querySelector("#history-list"),
  historyCount: document.querySelector("#history-count"),
  image: document.querySelector("#result-image"),
  empty: document.querySelector("#image-empty"),
  caption: document.querySelector("#image-caption"),
  status: document.querySelector("#run-status"),
  issueTable: document.querySelector("#issue-table"),
  issueSummary: document.querySelector("#issue-summary"),
  dimensions: document.querySelector("#image-dimensions"),
  algorithmNote: document.querySelector(".algorithm-note"),
  runTime: document.querySelector("#run-time"),
  title: document.querySelector("#page-title"),
  subtitle: document.querySelector("#page-subtitle"),
  back: document.querySelector("#back-button"),
  saveBaseline: document.querySelector("#save-baseline-button"),
  analysisLink: document.querySelector("#analysis-link"),
  recording: document.querySelector("#recording-select"),
  replay: document.querySelector("#replay-button"),
  toast: document.querySelector("#toast"),
};
let baselines = [];
let runs = [];
let selectedRun = null;
let currentMode = "baseline";
let activeSessionId = null;
let toastTimeout;

async function request(path, options = {}) {
  const response = await fetch(path, options);
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(payload.detail || `请求失败（${response.status}）`);
  return payload;
}

function showToast(message) {
  elements.toast.textContent = message;
  elements.toast.classList.add("visible");
  clearTimeout(toastTimeout);
  toastTimeout = setTimeout(() => elements.toast.classList.remove("visible"), 3200);
}

function setStatus(status, label) {
  elements.status.className = `status-badge ${status || "neutral"}`;
  elements.status.textContent = label || status || "待检测";
}

function renderBaselines() {
  const selected = elements.baseline.value;
  elements.baseline.replaceChildren(new Option("暂无基准图", ""));
  for (const baseline of baselines) {
    elements.baseline.add(new Option(baseline.name, baseline.id));
  }
  if (baselines.some((item) => item.id === selected)) elements.baseline.value = selected;
  else if (baselines.length) elements.baseline.value = baselines[0].id;
  if (!selectedRun) showBaseline();
}

function renderHistory() {
  elements.historyCount.textContent = String(runs.length);
  elements.history.replaceChildren();
  if (!runs.length) {
    const empty = document.createElement("div");
    empty.className = "empty-history";
    empty.textContent = "暂无执行记录";
    elements.history.append(empty);
    return;
  }
  for (const run of runs) {
    const item = document.createElement("div");
    item.className = `history-item${selectedRun?.id === run.id ? " active" : ""}`;
    item.setAttribute("role", "button");
    item.tabIndex = 0;
    const url = document.createElement("div");
    url.className = "history-url";
    url.textContent = run.url;
    const info = document.createElement("div");
    info.className = "history-info";
    const date = document.createElement("span");
    date.textContent = new Date(run.created_at).toLocaleString("zh-CN", { hour12: false });
    const status = document.createElement("span");
    status.className = `status-text ${run.status}`;
    status.textContent = run.status;
    info.append(date, status);
    item.append(url, info);
    item.addEventListener("click", () => selectRun(run));
    item.addEventListener("keydown", (event) => {
      if (event.key === "Enter" || event.key === " ") selectRun(run);
    });
    elements.history.append(item);
  }
}

function showBaseline() {
  selectedRun = null;
  currentMode = "baseline";
  renderHistory();
  const baseline = baselines.find((item) => item.id === elements.baseline.value);
  elements.title.textContent = baseline ? baseline.name : "基准图预览";
  elements.subtitle.textContent = baseline ? "当前选中的视觉检测基准截图。" : "选择基准图，或从左侧开始一次截图检测。";
  elements.back.hidden = true;
  elements.saveBaseline.hidden = true;
  elements.analysisLink.hidden = true;
  setStatus("neutral", "待检测");
  elements.issueSummary.textContent = "选择一条执行记录查看检测信息";
  elements.issueTable.innerHTML = '<tr><td class="table-empty" colspan="4">暂无差异信息</td></tr>';
  elements.runTime.textContent = "—";
  if (baseline) displayImage(baseline.image, baseline.name);
  else clearImage();
  activateTab("baseline");
}

function selectRun(run) {
  selectedRun = run;
  currentMode = run.diff_image ? "diff" : "actual";
  elements.title.textContent = "检测结果";
  elements.subtitle.textContent = run.url;
  elements.back.hidden = false;
  elements.saveBaseline.hidden = !run.actual_image;
  elements.analysisLink.hidden = !run.analysis_url;
  elements.analysisLink.href = run.analysis_url || "#";
  setStatus(run.status, run.status);
  elements.runTime.textContent = new Date(run.created_at).toLocaleString("zh-CN", { hour12: false });
  renderIssues(run);
  renderHistory();
  activateTab(currentMode);
  showCurrentImage();
}

function renderIssues(run) {
  const comparison = run.comparison;
  const algorithmNames = {
    pixel_difference: "Pixel Difference 对照",
    uied_baseline: "UIED 切片基线 + ORB",
    orb_only: "ORB 外观匹配",
    visual_layout: "视觉特征 + 布局联合",
  };
  elements.algorithmNote.textContent = `检测方法：${algorithmNames[comparison?.algorithm] || "未执行"} · 区域标签由所选算法生成`;
  const count = comparison?.boxes?.length || 0;
  elements.issueSummary.textContent = comparison
    ? `识别到 ${count} 个差异区域 · 像素变化 ${(comparison.change_ratio * 100).toFixed(2)}%`
    : run.message || "未生成比较结果";
  const issues = comparison?.issues || [{ type: "待建立基准", position: "—", description: run.message || "请先建立基准图", status: run.status }];
  elements.issueTable.replaceChildren();
  for (const issue of issues) {
    const row = document.createElement("tr");
    for (const value of [issue.type, issue.position, issue.description, run.status]) {
      const cell = document.createElement("td");
      cell.textContent = value;
      if (value === run.status) {
        const status = document.createElement("span");
        status.className = `status-text ${run.status}`;
        status.textContent = run.status;
        cell.replaceChildren(status);
      }
      row.append(cell);
    }
    elements.issueTable.append(row);
  }
}

function activateTab(mode) {
  currentMode = mode;
  document.querySelectorAll(".view-tab").forEach((tab) => tab.classList.toggle("active", tab.dataset.view === mode));
}

function showCurrentImage() {
  if (!selectedRun) return showBaseline();
  const url = currentMode === "baseline" ? selectedRun.baseline_image
    : currentMode === "actual" ? selectedRun.actual_image
      : selectedRun.diff_image || selectedRun.actual_image;
  const caption = currentMode === "baseline" ? "基准截图"
    : currentMode === "actual" ? "实际截图"
      : selectedRun.diff_image ? "差异标记结果" : "实际截图（该记录未比较）";
  if (url) displayImage(url, caption);
  else clearImage();
}

function displayImage(url, caption) {
  elements.empty.hidden = true;
  elements.image.hidden = false;
  elements.image.onload = () => {
    elements.dimensions.textContent = `${elements.image.naturalWidth} × ${elements.image.naturalHeight}`;
  };
  elements.image.onerror = () => {
    elements.image.hidden = true;
    elements.empty.hidden = false;
    elements.empty.querySelector("strong").textContent = "图片无法加载";
    elements.dimensions.textContent = "—";
  };
  elements.image.src = `${url}?t=${Date.now()}`;
  elements.caption.textContent = caption;
  elements.caption.hidden = false;
}

function clearImage() {
  elements.image.hidden = true;
  elements.empty.hidden = false;
  elements.empty.querySelector("strong").textContent = "等待选择基准截图";
  elements.caption.hidden = true;
  elements.dimensions.textContent = "—";
}

async function refreshData() {
  [baselines, runs] = await Promise.all([request("/api/baselines"), request("/api/runs")]);
  const recordings = await request("/api/recordings");
  renderBaselines();
  renderHistory();
  elements.recording.replaceChildren(new Option("选择录制文件", ""));
  recordings.forEach((item) => elements.recording.add(new Option(item.name, item.id)));
}

document.querySelector("#capture-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const button = document.querySelector("#capture-button");
  const sessionId = activeSessionId;
  activeSessionId = null;
  button.disabled = true;
  button.innerHTML = "<span>◌</span> 正在采集与分析…";
  try {
    const run = await request("/api/runs", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        url: document.querySelector("#url-input").value,
        baseline_id: elements.baseline.value || null,
        browser: document.querySelector("#browser-select").value,
        viewport: document.querySelector("#viewport-select").value,
        session_id: sessionId,
        algorithm: document.querySelector("#algorithm-select").value,
      }),
    });
    activeSessionId = null;
    runs.unshift(run);
    runs = runs.slice(0, 200);
    selectRun(run);
    showToast(run.status === "WARN" && !run.baseline_id ? "截图及组件切片已保存。请将截图设为基准图后执行比较。" : `检测完成：${run.status}`);
  } catch (error) {
    showToast(error.message);
  } finally {
    button.disabled = false;
    button.innerHTML = "<span>▶</span> 执行截图检测";
    if (sessionId) {
      document.querySelector("#manual-button").textContent = "↗ 打开网页并手动操作";
    }
  }
});

document.querySelector("#manual-button").addEventListener("click", async (event) => {
  const button = event.currentTarget;
  if (activeSessionId) {
    showToast("当前交互式浏览器已打开，请完成操作后执行截图检测");
    return;
  }
  const url = document.querySelector("#url-input").value;
  if (!url) {
    showToast("请先输入网页 URL");
    return;
  }
  button.disabled = true;
  button.textContent = "正在打开浏览器…";
  try {
    const result = await request("/api/sessions", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        url,
        browser: document.querySelector("#browser-select").value,
        viewport: document.querySelector("#viewport-select").value,
      }),
    });
    activeSessionId = result.session_id;
    button.textContent = "✓ 浏览器已打开 · 操作完成后截图";
    showToast("请在打开的浏览器中完成操作，再点击「执行截图检测」");
  } catch (error) {
    showToast(error.message);
    button.textContent = "↗ 打开网页并手动操作";
  } finally {
    button.disabled = false;
  }
});

document.querySelector("#recording-file").addEventListener("change", async (event) => {
  const [file] = event.target.files;
  if (!file) return;
  try {
    const content = JSON.parse(await file.text());
    await request("/api/recordings", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name: file.name.replace(/\.json$/i, ""), content }),
    });
    await refreshData();
    showToast("录制文件已保存到本地");
  } catch (error) {
    showToast(error instanceof SyntaxError ? "录制文件不是有效的 JSON" : error.message);
  } finally {
    event.target.value = "";
  }
});

elements.recording.addEventListener("change", () => {
  elements.replay.disabled = !elements.recording.value;
});

elements.replay.addEventListener("click", async () => {
  if (!elements.recording.value) return;
  try {
    await request(`/api/recordings/${encodeURIComponent(elements.recording.value)}/replay`, { method: "POST" });
    showToast("录制回放已完成");
  } catch (error) {
    showToast(error.message);
  }
});

elements.baseline.addEventListener("change", showBaseline);
elements.back.addEventListener("click", showBaseline);
elements.saveBaseline.addEventListener("click", async () => {
  if (!selectedRun) return;
  const name = prompt("为这张截图命名基准图：", new URL(selectedRun.url).hostname);
  if (!name?.trim()) return;
  try {
    await request("/api/baselines", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ run_id: selectedRun.id, name: name.trim() }),
    });
    selectedRun = null;
    await refreshData();
    showToast("基准图已保存");
  } catch (error) {
    showToast(error.message);
  }
});
document.querySelectorAll(".view-tab").forEach((tab) => tab.addEventListener("click", () => {
  activateTab(tab.dataset.view);
  showCurrentImage();
}));

document.querySelector("#collapse-button").addEventListener("click", (event) => {
  const collapsed = document.querySelector("#sidebar").classList.toggle("collapsed");
  event.currentTarget.textContent = collapsed ? "›" : "‹";
  event.currentTarget.title = collapsed ? "展开操作栏" : "折叠操作栏";
});

refreshData().catch((error) => showToast(`初始化失败：${error.message}`));
