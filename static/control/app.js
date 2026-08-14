"use strict";

const KNOWLEDGE_STATUS_ENDPOINT = "/control/api/knowledge/status";
const KNOWLEDGE_SEARCH_ENDPOINT = "/control/api/knowledge/search";
const HANDOFFS_ENDPOINT = "/control/api/handoffs";

const state = {
  loading: false,
};

function byId(id) {
  return document.getElementById(id);
}

function setStatus(kind, text) {
  const dot = byId("system-status-dot");
  const label = byId("system-status-text");
  dot.className = "status-dot";
  if (kind === "ready") {
    dot.classList.add("status-ready");
  } else if (kind === "error") {
    dot.classList.add("status-error");
  } else {
    dot.classList.add("status-loading");
  }
  label.textContent = text;
}

async function fetchJson(url, options) {
  const response = await fetch(url, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  const payload = await response.json().catch(function () {
    return {};
  });
  if (!response.ok) {
    throw new Error(payload.detail || `HTTP ${response.status}`);
  }
  return payload;
}

function formatDate(value) {
  if (!value) {
    return "—";
  }
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) {
    return value;
  }
  return date.toLocaleString();
}

function renderCategories(categories) {
  const container = byId("knowledge-categories");
  if (!categories || categories.length === 0) {
    container.textContent = "No categories loaded.";
    return;
  }
  container.innerHTML = categories
    .map(function (category) {
      return `<span class="pill">${escapeHtml(category)}</span>`;
    })
    .join("");
}

async function loadKnowledgeStatus() {
  const status = await fetchJson(KNOWLEDGE_STATUS_ENDPOINT);
  byId("knowledge-tenant").textContent = status.organisation_slug || "—";
  byId("knowledge-documents").textContent = String(status.document_count);
  byId("knowledge-chunks").textContent = String(status.chunk_count);
  byId("knowledge-updated").textContent = `Latest update: ${formatDate(status.latest_update)}`;
  renderCategories(status.categories);
  return status;
}

async function testKnowledge() {
  const question = byId("knowledge-question").value.trim();
  const result = byId("knowledge-result");
  if (!question) {
    result.textContent = "Please enter a business-knowledge question.";
    return;
  }
  result.textContent = "Checking approved knowledge…";
  const answer = await fetchJson(KNOWLEDGE_SEARCH_ENDPOINT, {
    method: "POST",
    body: JSON.stringify({ question }),
  });
  const sourceText = answer.sources.length
    ? answer.sources
        .map(function (source) {
          return `• ${source.title} (${source.category}) · score ${source.score}`;
        })
        .join("\n")
    : "No trusted source matched.";
  result.textContent = `${answer.answer}\n\nFallback: ${answer.fallback ? "yes" : "no"}\nTop score: ${answer.top_score}\nSources:\n${sourceText}`;
}

function renderHandoffs(handoffs) {
  const list = byId("handoff-list");
  if (!handoffs || handoffs.length === 0) {
    list.innerHTML = '<div class="empty">No human handoff requests are waiting.</div>';
    return;
  }
  list.innerHTML = handoffs
    .map(function (item) {
      const disabledAck = item.status !== "REQUESTED" ? "disabled" : "";
      const disabledResolve = item.status === "RESOLVED" ? "disabled" : "";
      return `
        <section class="handoff-card" data-handoff-id="${item.id}">
          <h3>${escapeHtml(item.status)} · ${escapeHtml(item.reason)}</h3>
          <div class="handoff-meta">
            <span>Thread: ${escapeHtml(item.thread_id)}</span>
            <span>Channel: ${escapeHtml(item.channel)}</span>
            <span>Requested: ${escapeHtml(formatDate(item.requested_at))}</span>
            <span>Context: ${escapeHtml(item.context_summary || "No customer context captured.")}</span>
          </div>
          <div class="actions">
            <button class="ghost" data-action="acknowledge" ${disabledAck}>Acknowledge</button>
            <button class="primary" data-action="resolve" ${disabledResolve}>Resolve</button>
          </div>
        </section>
      `;
    })
    .join("");
}

async function loadHandoffs() {
  const payload = await fetchJson(HANDOFFS_ENDPOINT);
  renderHandoffs(payload.handoffs);
}

async function mutateHandoff(id, action) {
  await fetchJson(`${HANDOFFS_ENDPOINT}/${id}/${action}`, { method: "POST" });
  await loadHandoffs();
}

function escapeHtml(value) {
  return String(value)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}

async function refreshAll() {
  if (state.loading) {
    return;
  }
  state.loading = true;
  setStatus("loading", "Loading");
  try {
    await Promise.all([loadKnowledgeStatus(), loadHandoffs()]);
    setStatus("ready", "Ready");
  } catch (error) {
    setStatus("error", "Error");
    byId("handoff-list").innerHTML = `<div class="empty">${escapeHtml(error.message)}</div>`;
  } finally {
    state.loading = false;
  }
}

document.addEventListener("DOMContentLoaded", function () {
  byId("btn-refresh-knowledge").addEventListener("click", refreshAll);
  byId("btn-refresh-handoffs").addEventListener("click", refreshAll);
  byId("btn-test-knowledge").addEventListener("click", function () {
    testKnowledge().catch(function (error) {
      setStatus("error", "Error");
      byId("knowledge-result").textContent = error.message;
    });
  });
  byId("handoff-list").addEventListener("click", function (event) {
    const button = event.target.closest("button[data-action]");
    if (!button) {
      return;
    }
    const card = button.closest("[data-handoff-id]");
    mutateHandoff(card.dataset.handoffId, button.dataset.action).catch(function (error) {
      setStatus("error", "Error");
      byId("handoff-list").innerHTML = `<div class="empty">${escapeHtml(error.message)}</div>`;
    });
  });
  refreshAll();
});
