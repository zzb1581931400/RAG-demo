const statusEl = document.querySelector("#status");
const answerEl = document.querySelector("#answer");
const sourcesEl = document.querySelector("#sources");
const askForm = document.querySelector("#askForm");
const ingestBtn = document.querySelector("#ingestBtn");

async function refreshHealth() {
  try {
    const res = await fetch("/api/health");
    const data = await res.json();
    const keyText = data.has_api_key ? "MiMo Key 已配置" : "MiMo Key 未配置";
    statusEl.textContent = `索引 Chunk：${data.index_count}；模型：${data.llm_model}；${keyText}`;
    if (data.index_error) {
      statusEl.textContent += `；索引检查失败：${data.index_error}`;
    }
  } catch (error) {
    statusEl.textContent = `状态检查失败：${error}`;
  }
}

askForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  const question = document.querySelector("#question").value.trim();
  const topK = Number(document.querySelector("#topK").value || 5);
  if (!question) {
    answerEl.textContent = "问题不能为空";
    answerEl.classList.add("error");
    return;
  }
  answerEl.textContent = "检索并生成中...";
  answerEl.classList.remove("empty", "error");
  sourcesEl.innerHTML = "";
  try {
    const res = await fetch("/api/ask", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({question, top_k: topK}),
    });
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.detail || "请求失败");
    }
    answerEl.textContent = data.answer || "没有返回回答";
    renderSources(data.sources || []);
  } catch (error) {
    answerEl.textContent = `问答失败：${error.message}`;
    answerEl.classList.add("error");
  }
});

ingestBtn.addEventListener("click", async () => {
  ingestBtn.disabled = true;
  statusEl.textContent = "正在重建索引...";
  try {
    const res = await fetch("/api/ingest", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({reset: true}),
    });
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.detail || "索引失败");
    }
    statusEl.textContent = `索引完成：文档 ${data.document_count}，Chunk ${data.chunk_count}`;
    await refreshHealth();
  } catch (error) {
    statusEl.textContent = `索引失败：${error.message}`;
  } finally {
    ingestBtn.disabled = false;
  }
});

function renderSources(sources) {
  sourcesEl.innerHTML = "";
  for (const source of sources) {
    const item = document.createElement("div");
    item.className = "source";
    const page = source.page ? ` p.${source.page}` : "";
    item.innerHTML = `
      <div class="source-title">
        <span>${escapeHtml(source.citation_id)} · ${escapeHtml(source.filename)}${page}</span>
        <span>${Number(source.score).toFixed(4)}</span>
      </div>
      <div class="source-preview">${escapeHtml(source.preview)}</div>
    `;
    sourcesEl.appendChild(item);
  }
}

function escapeHtml(value) {
  return String(value)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}

refreshHealth();

