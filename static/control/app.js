"use strict";

const KNOWLEDGE_STATUS_ENDPOINT = "/control/api/knowledge/status";
const KNOWLEDGE_SEARCH_ENDPOINT = "/control/api/knowledge/search";
const HANDOFFS_ENDPOINT = "/control/api/handoffs";
const REMINDER_SUMMARY_ENDPOINT = "/control/api/reminders/summary";
const REMINDER_RECENT_ENDPOINT = "/control/api/reminders/recent";
const CALENDAR_SUMMARY_ENDPOINT = "/control/api/calendar/summary";
const CALENDAR_RECENT_ENDPOINT = "/control/api/calendar/recent";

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
    return "\u2014";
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
  byId("knowledge-tenant").textContent = status.organisation_slug || "\u2014";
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
  result.textContent = "Checking approved knowledge\u2026";
  const answer = await fetchJson(KNOWLEDGE_SEARCH_ENDPOINT, {
    method: "POST",
    body: JSON.stringify({ question }),
  });
  const sourceText = answer.sources.length
    ? answer.sources
        .map(function (source) {
          return `\u2022 ${source.title} (${source.category}) \u00b7 score ${source.score}`;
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
      const actions = item.status === "RESOLVED"
        ? '<div class="actions"><span class="empty">Resolved \u2014 no further actions.</span></div>'
        : `<div class="actions">
            <button class="ghost" data-action="acknowledge" ${disabledAck}>Acknowledge</button>
            <button class="primary" data-action="resolve" ${disabledResolve}>Resolve</button>
          </div>`;
      return `
        <section class="handoff-card" data-handoff-id="${item.id}">
          <h3>${escapeHtml(item.status)} \u00b7 ${escapeHtml(item.reason)}</h3>
          <div class="handoff-meta">
            <span>Thread: ${escapeHtml(item.thread_id)}</span>
            <span>Channel: ${escapeHtml(item.channel)}</span>
            <span>Requested: ${escapeHtml(formatDate(item.requested_at))}</span>
            <span>Context: ${escapeHtml(item.context_summary || "No customer context captured.")}</span>
          </div>
          ${actions}
        </section>
      `;
    })
    .join("");
}

async function loadHandoffs() {
  const payload = await fetchJson(HANDOFFS_ENDPOINT);
  renderHandoffs(payload.handoffs);
}

function statusClass(status) {
  return `status-badge status-${String(status).toLowerCase()}`;
}

function countFor(counts, status) {
  const row = counts.find(function (item) {
    return item.status === status;
  });
  return row ? row.count : 0;
}

async function loadReminderSummary() {
  const payload = await fetchJson(REMINDER_SUMMARY_ENDPOINT);
  byId("reminders-pending").textContent = String(countFor(payload.counts, "PENDING"));
  byId("reminders-sent").textContent = String(countFor(payload.counts, "SENT"));
  byId("reminders-failed").textContent = String(countFor(payload.counts, "FAILED"));
  byId("reminders-skipped").textContent = String(countFor(payload.counts, "SKIPPED"));
  byId("reminders-cancelled").textContent = String(countFor(payload.counts, "CANCELLED"));
  byId("scheduler-mode").textContent = payload.scheduler_integration;
  byId("scheduler-command").textContent = payload.trigger_command;
}

function renderReminders(reminders) {
  const list = byId("reminder-list");
  if (!reminders || reminders.length === 0) {
    list.innerHTML = '<div class="empty">No reminder or notification activity yet.</div>';
    return;
  }
  list.innerHTML = reminders
    .map(function (item) {
      const provider = item.provider || "pending";
      const providerId = item.provider_message_id || "\u2014";
      return `
        <section class="handoff-card reminder-card">
          <h3><span class="${statusClass(item.status)}">${escapeHtml(item.status)}</span> ${escapeHtml(item.appointment_reference || "Appointment")}</h3>
          <div class="handoff-meta">
            <span>Type: ${escapeHtml(item.reminder_type)}</span>
            <span>Channel/provider: ${escapeHtml(item.channel)} / ${escapeHtml(provider)}</span>
            <span>Scheduled: ${escapeHtml(formatDate(item.scheduled_for))}</span>
            <span>Sent: ${escapeHtml(formatDate(item.sent_at))}</span>
            <span>Attempts: ${escapeHtml(item.attempt_count)}</span>
            <span>Provider message: ${escapeHtml(providerId)}</span>
            ${item.failure_reason ? `<span>Error: ${escapeHtml(item.failure_reason)}</span>` : ""}
          </div>
        </section>
      `;
    })
    .join("");
}

async function loadRecentReminders() {
  const payload = await fetchJson(REMINDER_RECENT_ENDPOINT);
  renderReminders(payload.reminders);
}

async function loadCalendarSummary() {
  const payload = await fetchJson(CALENDAR_SUMMARY_ENDPOINT);
  byId("calendar-pending").textContent = String(countFor(payload.counts, "PENDING"));
  byId("calendar-synced").textContent = String(countFor(payload.counts, "SYNCED"));
  byId("calendar-failed").textContent = String(countFor(payload.counts, "FAILED"));
  byId("calendar-provider").textContent = payload.provider;
  byId("calendar-provider-status").textContent = payload.provider_status;
  byId("calendar-trigger").textContent = payload.trigger_command;
}

function renderCalendarSyncs(syncs) {
  const list = byId("calendar-list");
  if (!syncs || syncs.length === 0) {
    list.innerHTML = '<div class="empty">No calendar sync activity yet.</div>';
    return;
  }
  list.innerHTML = syncs
    .map(function (item) {
      return `
        <section class="handoff-card reminder-card">
          <h3><span class="${statusClass(item.status)}">${escapeHtml(item.status)}</span> ${escapeHtml(item.appointment_reference || "Appointment")}</h3>
          <div class="handoff-meta">
            <span>Operation/provider: ${escapeHtml(item.operation)} / ${escapeHtml(item.provider)}</span>
            <span>Requested: ${escapeHtml(formatDate(item.requested_at))}</span>
            <span>Synced: ${escapeHtml(formatDate(item.synced_at))}</span>
            <span>Attempts: ${escapeHtml(item.attempt_count)}</span>
            <span>External event: ${escapeHtml(item.external_event_id || "\u2014")}</span>
            ${item.last_error ? `<span>Error: ${escapeHtml(item.last_error)}</span>` : ""}
          </div>
        </section>
      `;
    })
    .join("");
}

async function loadRecentCalendarSyncs() {
  const payload = await fetchJson(CALENDAR_RECENT_ENDPOINT);
  renderCalendarSyncs(payload.syncs);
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
    await Promise.all([
      loadKnowledgeStatus(),
      loadHandoffs(),
      loadReminderSummary(),
      loadRecentReminders(),
      loadCalendarSummary(),
      loadRecentCalendarSyncs(),
    ]);
    setStatus("ready", "Ready");
  } catch (error) {
    setStatus("error", "Error");
    byId("handoff-list").innerHTML = `<div class="empty">${escapeHtml(error.message)}</div>`;
    byId("reminder-list").innerHTML = `<div class="empty">${escapeHtml(error.message)}</div>`;
    byId("calendar-list").innerHTML = `<div class="empty">${escapeHtml(error.message)}</div>`;
  } finally {
    state.loading = false;
  }
}

document.addEventListener("DOMContentLoaded", function () {
  byId("btn-refresh-knowledge").addEventListener("click", refreshAll);
  byId("btn-refresh-handoffs").addEventListener("click", refreshAll);
  byId("btn-refresh-reminders").addEventListener("click", refreshAll);
  byId("btn-refresh-calendar").addEventListener("click", refreshAll);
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
