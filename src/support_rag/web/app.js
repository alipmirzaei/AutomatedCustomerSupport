"use strict";

(() => {
  let threadId = "web-" + Math.random().toString(36).slice(2, 8);
  const sessionOverrides = {
    provider: "",
    model: "",
    apiKey: "",
  };

  const tabs = Array.from(document.querySelectorAll('[role="tab"]'));
  const panels = Array.from(document.querySelectorAll('[role="tabpanel"]'));

  function activateTab(targetTab) {
    tabs.forEach((tab) => {
      const selected = tab === targetTab;
      tab.setAttribute("aria-selected", String(selected));
      tab.tabIndex = selected ? 0 : -1;
    });
    panels.forEach((panel) => {
      const match = panel.id === targetTab.getAttribute("aria-controls");
      if (match) {
        panel.removeAttribute("hidden");
      } else {
        panel.setAttribute("hidden", "until-found");
      }
    });
  }

  tabs.forEach((tab, idx) => {
    tab.addEventListener("click", () => activateTab(tab));
    tab.addEventListener("keydown", (event) => {
      if (event.key === "ArrowRight" || event.key === "ArrowLeft") {
        event.preventDefault();
        const dir = event.key === "ArrowRight" ? 1 : -1;
        const next = tabs[(idx + dir + tabs.length) % tabs.length];
        activateTab(next);
        next.focus();
      }
    });
  });

  panels.forEach((panel) => {
    panel.addEventListener("beforematch", () => {
      const owner = tabs.find((t) => t.getAttribute("aria-controls") === panel.id);
      if (owner) activateTab(owner);
    });
  });

  // Theme toggle (two-state override + system default)
  const themeBtn = document.getElementById("themeToggleBtn");
  const colorMeta = document.querySelector('meta[name="color-scheme"]');

  function getSystemScheme() {
    return window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
  }

  function applyThemeLabel() {
    const content = colorMeta.getAttribute("content") || "light dark";
    const rendered = content === "light dark" ? getSystemScheme() : content;
    themeBtn.textContent = rendered === "dark" ? "Light Mode" : "Dark Mode";
  }

  themeBtn.addEventListener("click", () => {
    const current = colorMeta.getAttribute("content") || "light dark";
    const rendered = current === "light dark" ? getSystemScheme() : current;
    const target = rendered === "dark" ? "light" : "dark";
    const sys = getSystemScheme();
    try {
      if (target === sys) {
        localStorage.removeItem("color-scheme");
        colorMeta.setAttribute("content", "light dark");
      } else {
        localStorage.setItem("color-scheme", target);
        colorMeta.setAttribute("content", target);
      }
    } catch (_err) {
      colorMeta.setAttribute("content", target);
    }
    applyThemeLabel();
  });

  window.addEventListener("storage", (event) => {
    if (event.key === "color-scheme") {
      colorMeta.setAttribute("content", event.newValue || "light dark");
      applyThemeLabel();
    }
  });
  applyThemeLabel();

  // Light-dismiss Safari fallback for <dialog closedby="any">
  function wireDialogFallback(dialog) {
    if (!("closedBy" in HTMLDialogElement.prototype)) {
      dialog.addEventListener("click", (event) => {
        if (event.target !== dialog) return;
        const rect = dialog.getBoundingClientRect();
        const inside =
          rect.top <= event.clientY &&
          event.clientY <= rect.top + rect.height &&
          rect.left <= event.clientX &&
          event.clientX <= rect.left + rect.width;
        if (!inside) dialog.close();
      });
    }
  }

  const chunkDialog = document.getElementById("chunkDialog");
  const settingsDialog = document.getElementById("settingsDialog");
  wireDialogFallback(chunkDialog);
  wireDialogFallback(settingsDialog);

  // Settings dialog
  const openSettingsBtn = document.getElementById("openSettingsBtn");
  const closeSettingsBtn = document.getElementById("closeSettingsBtn");
  const resetSettingsBtn = document.getElementById("resetSettingsBtn");
  const settingsForm = document.getElementById("settingsForm");
  const settingProvider = document.getElementById("settingProvider");
  const settingModel = document.getElementById("settingModel");
  const settingApiKey = document.getElementById("settingApiKey");

  openSettingsBtn.addEventListener("click", () => {
    settingProvider.value = sessionOverrides.provider;
    settingModel.value = sessionOverrides.model;
    settingApiKey.value = sessionOverrides.apiKey;
    settingsDialog.showModal();
  });

  closeSettingsBtn.addEventListener("click", () => settingsDialog.close());
  resetSettingsBtn.addEventListener("click", () => {
    sessionOverrides.provider = "";
    sessionOverrides.model = "";
    sessionOverrides.apiKey = "";
    settingProvider.value = "";
    settingModel.value = "";
    settingApiKey.value = "";
    settingsDialog.close();
    loadStats();
  });

  settingsForm.addEventListener("submit", () => {
    sessionOverrides.provider = settingProvider.value;
    sessionOverrides.model = settingModel.value;
    sessionOverrides.apiKey = settingApiKey.value.trim();
    loadStats();
  });

  // Runtime pill
  const runtimePill = document.getElementById("runtimePill");
  const kbTotalBadge = document.getElementById("kbTotalBadge");

  async function loadStats() {
    try {
      const res = await fetch("/stats");
      if (!res.ok) return;
      const data = await res.json();
      const activeProvider = sessionOverrides.provider || data.provider;
      const activeModel = sessionOverrides.model || data.model;
      runtimePill.textContent = `${activeProvider}:${activeModel} · ${data.indexed_chunks} chunks`;
      kbTotalBadge.textContent = `${data.indexed_chunks} chunks`;
    } catch (_err) {
      runtimePill.textContent = "offline";
    }
  }

  // Chat & LangGraph Inspector
  const chatLog = document.getElementById("chatLog");
  const chatForm = document.getElementById("chatForm");
  const chatInput = document.getElementById("chatInput");
  const sendBtn = document.getElementById("sendBtn");
  const newThreadBtn = document.getElementById("newThreadBtn");

  const latencyBadge = document.getElementById("latencyBadge");
  const inspIntent = document.getElementById("inspIntent");
  const inspRetries = document.getElementById("inspRetries");
  const inspOutcome = document.getElementById("inspOutcome");
  const inspCitations = document.getElementById("inspCitations");
  const inspRewritten = document.getElementById("inspRewritten");
  const inspPath = document.getElementById("inspPath");
  const inspDocs = document.getElementById("inspDocs");

  function appendMessage(text, role) {
    const bubble = document.createElement("div");
    bubble.className = `msg msg-${role}`;
    bubble.setAttribute("dir", "auto");
    bubble.textContent = text;
    chatLog.appendChild(bubble);
    chatLog.scrollTop = chatLog.scrollHeight;
  }

  function renderInspector(data) {
    latencyBadge.textContent = `${data.latency_ms} ms`;
    inspIntent.textContent = data.intent || "—";
    inspRetries.textContent = String(data.retry_count ?? 0);

    if (data.abstained) {
      inspOutcome.textContent = "Abstained (No KB match)";
    } else if (data.escalated) {
      inspOutcome.textContent = "Escalated to Human";
    } else {
      inspOutcome.textContent = "Grounded Answer";
    }

    inspCitations.textContent =
      data.citations && data.citations.length > 0 ? data.citations.join(", ") : "none";
    inspRewritten.textContent = data.rewritten_query || "—";

    inspPath.replaceChildren();
    const pathNodes = data.graph_path || [];
    if (pathNodes.length === 0) {
      const empty = document.createElement("span");
      empty.className = "pill pill-neutral";
      empty.textContent = "—";
      inspPath.appendChild(empty);
    } else {
      pathNodes.forEach((node) => {
        const pill = document.createElement("span");
        pill.className =
          node === "escalate_to_human"
            ? "pill pill-warn"
            : node === "generate_answer"
              ? "pill pill-ok"
              : "pill pill-neutral";
        pill.textContent = node;
        inspPath.appendChild(pill);
      });
    }

    inspDocs.replaceChildren();
    const docs = data.retrieved_docs || [];
    if (docs.length === 0) {
      const p = document.createElement("p");
      p.className = "muted";
      p.textContent = "No contexts retrieved for this turn.";
      inspDocs.appendChild(p);
      return;
    }

    docs.forEach((doc) => {
      const card = document.createElement("div");
      card.className = "doc-item";

      const head = document.createElement("div");
      head.className = "doc-item-head";

      const idSpan = document.createElement("span");
      idSpan.textContent = `${doc.doc_id} (${doc.category})`;

      const statusSpan = document.createElement("span");
      statusSpan.className = doc.relevant ? "pill pill-ok" : "pill pill-neutral";
      statusSpan.textContent = doc.relevant ? "relevant" : `rrf ${doc.rrf_score}`;

      head.appendChild(idSpan);
      head.appendChild(statusSpan);

      const body = document.createElement("div");
      body.setAttribute("dir", "auto");
      body.textContent = doc.content;

      card.appendChild(head);
      card.appendChild(body);
      inspDocs.appendChild(card);
    });
  }

  async function sendQuery(queryText) {
    const trimmed = queryText.trim();
    if (!trimmed) return;

    appendMessage(trimmed, "user");
    chatInput.value = "";
    sendBtn.disabled = true;

    const payload = { query: trimmed, thread_id: threadId };
    if (sessionOverrides.provider) payload.provider = sessionOverrides.provider;
    if (sessionOverrides.model) payload.model = sessionOverrides.model;
    if (sessionOverrides.apiKey) payload.api_key = sessionOverrides.apiKey;

    try {
      const res = await fetch("/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await res.json();
      if (!res.ok) {
        appendMessage(`Error: ${data.detail || res.statusText}`, "assistant");
      } else {
        appendMessage(data.answer, "assistant");
        renderInspector(data);
      }
    } catch (err) {
      appendMessage(`Network error: ${err.message}`, "assistant");
    } finally {
      sendBtn.disabled = false;
      chatInput.focus();
    }
  }

  chatForm.addEventListener("submit", (event) => {
    event.preventDefault();
    sendQuery(chatInput.value);
  });

  document.querySelectorAll(".chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      const prompt = chip.getAttribute("data-prompt") || "";
      sendQuery(prompt);
    });
  });

  newThreadBtn.addEventListener("click", () => {
    threadId = "web-" + Math.random().toString(36).slice(2, 8);
    chatLog.replaceChildren();
    appendMessage(`Started new conversation thread (${threadId}).`, "assistant");
  });

  // Knowledge Base Explorer
  const kbSearchForm = document.getElementById("kbSearchForm");
  const kbSearchInput = document.getElementById("kbSearchInput");
  const kbResetBtn = document.getElementById("kbResetBtn");
  const kbTableBody = document.getElementById("kbTableBody");
  const chunkDialogTitle = document.getElementById("chunkDialogTitle");
  const chunkDialogMeta = document.getElementById("chunkDialogMeta");
  const chunkDialogContent = document.getElementById("chunkDialogContent");

  async function loadChunks(query = "") {
    const url = query ? `/chunks?q=${encodeURIComponent(query)}&top_k=10` : "/chunks?limit=100";
    try {
      const res = await fetch(url);
      if (!res.ok) return;
      const data = await res.json();
      kbTableBody.replaceChildren();

      (data.items || []).forEach((item) => {
        const tr = document.createElement("tr");
        tr.className = "clickable";

        const tdId = document.createElement("td");
        tdId.textContent = item.doc_id;

        const tdCat = document.createElement("td");
        tdCat.textContent = item.category;

        const tdSrc = document.createElement("td");
        tdSrc.textContent = item.source;

        const tdScore = document.createElement("td");
        tdScore.textContent =
          data.mode === "search"
            ? `rrf=${item.rrf_score} (bm25=${item.bm25_score}, dense=${item.dense_score})`
            : "indexed";

        const tdPrev = document.createElement("td");
        tdPrev.setAttribute("dir", "auto");
        tdPrev.textContent =
          item.content.length > 90 ? item.content.slice(0, 90) + "…" : item.content;

        tr.appendChild(tdId);
        tr.appendChild(tdCat);
        tr.appendChild(tdSrc);
        tr.appendChild(tdScore);
        tr.appendChild(tdPrev);

        tr.addEventListener("click", () => {
          chunkDialogTitle.textContent = item.doc_id;
          chunkDialogMeta.textContent = `Category: ${item.category} · Source: ${item.source}`;
          chunkDialogContent.textContent = item.content;
          chunkDialog.showModal();
        });

        kbTableBody.appendChild(tr);
      });
    } catch (_err) {
      // ignore transient load failure
    }
  }

  kbSearchForm.addEventListener("submit", (event) => {
    event.preventDefault();
    loadChunks(kbSearchInput.value.trim());
  });

  kbResetBtn.addEventListener("click", () => {
    kbSearchInput.value = "";
    loadChunks("");
  });

  // PII Redaction Preview
  const piiForm = document.getElementById("piiForm");
  const piiInput = document.getElementById("piiInput");
  const piiOutputBox = document.getElementById("piiOutputBox");

  piiForm.addEventListener("submit", async (event) => {
    event.preventDefault();
    const text = piiInput.value.trim();
    if (!text) return;
    try {
      const res = await fetch("/ingest/preview", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text }),
      });
      const data = await res.json();
      piiOutputBox.hidden = false;
      piiOutputBox.textContent = `Redacted (${data.redacted_count} PII tokens masked):\n${data.redacted_text}`;
    } catch (err) {
      piiOutputBox.hidden = false;
      piiOutputBox.textContent = `Error: ${err.message}`;
    }
  });

  // Benchmarks & Graph
  const evalsBadge = document.getElementById("evalsBadge");
  const evalsMetricsBody = document.getElementById("evalsMetricsBody");
  const evalsBreakdown = document.getElementById("evalsBreakdown");

  function fmtPct(val) {
    return typeof val === "number" ? `${(val * 100).toFixed(1)}%` : "—";
  }

  async function loadEvals() {
    try {
      const res = await fetch("/evals");
      if (!res.ok) return;
      const data = await res.json();
      evalsBadge.textContent = `${data.total_cases} cases`;

      evalsMetricsBody.replaceChildren();
      const latest = data.latest_results;
      if (latest && latest.baseline && latest.corrective_rag) {
        const rows = [
          [
            "Retrieval Recall@5",
            fmtPct(latest.baseline.recall_at_k),
            fmtPct(latest.corrective_rag.recall_at_k),
          ],
          [
            "Groundedness / Citation Rate",
            fmtPct(latest.baseline.citation_rate),
            fmtPct(latest.corrective_rag.citation_rate),
          ],
          [
            "Escalation / Abstention Accuracy",
            fmtPct(latest.baseline.escalation_accuracy),
            fmtPct(latest.corrective_rag.escalation_accuracy),
          ],
          [
            "Avg Latency (ms)",
            Number(latest.baseline.avg_latency_ms).toFixed(2),
            Number(latest.corrective_rag.avg_latency_ms).toFixed(2),
          ],
        ];
        rows.forEach(([metric, baseVal, cragVal]) => {
          const tr = document.createElement("tr");
          [metric, baseVal, cragVal].forEach((cell) => {
            const td = document.createElement("td");
            td.textContent = cell;
            tr.appendChild(td);
          });
          evalsMetricsBody.appendChild(tr);
        });
      } else {
        const tr = document.createElement("tr");
        const td = document.createElement("td");
        td.colSpan = 3;
        td.textContent = "Run `python -m evals.runner --provider mock` to generate latest_results.";
        tr.appendChild(td);
        evalsMetricsBody.appendChild(tr);
      }

      evalsBreakdown.replaceChildren();
      const catLine = document.createElement("p");
      catLine.textContent =
        "Categories: " +
        Object.entries(data.categories || {})
          .map(([k, v]) => `${k} (${v})`)
          .join(", ");
      const langLine = document.createElement("p");
      langLine.textContent =
        "Languages: " +
        Object.entries(data.languages || {})
          .map(([k, v]) => `${k} (${v})`)
          .join(", ");
      evalsBreakdown.appendChild(catLine);
      evalsBreakdown.appendChild(langLine);
    } catch (_err) {
      evalsBadge.textContent = "unavailable";
    }
  }

  loadStats();
  loadChunks();
  loadEvals();
})();
