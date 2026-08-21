"use strict";

const KNOWLEDGE_STATUS_ENDPOINT = "/control/api/knowledge/status";
const KNOWLEDGE_SEARCH_ENDPOINT = "/control/api/knowledge/search";
const HANDOFFS_ENDPOINT = "/control/api/handoffs";
const REMINDER_SUMMARY_ENDPOINT = "/control/api/reminders/summary";
const REMINDER_RECENT_ENDPOINT = "/control/api/reminders/recent";
const CALENDAR_SUMMARY_ENDPOINT = "/control/api/calendar/summary";
const CALENDAR_RECENT_ENDPOINT = "/control/api/calendar/recent";
const OPERATIONS_SUMMARY_ENDPOINT = "/control/api/operations/summary";
const CONVERSATIONS_RECENT_ENDPOINT = "/control/api/conversations/recent";
const CONVERSATION_DETAIL_ENDPOINT = "/control/api/conversations";
const VOICE_SESSIONS_RECENT_ENDPOINT = "/control/api/voice-sessions/recent";
const VOICE_SESSION_DETAIL_ENDPOINT = "/control/api/voice-sessions";
const FAILURES_ENDPOINT = "/control/api/operations/failures";
const INTEGRATIONS_ENDPOINT = "/control/api/operations/integrations";

const state = {
  loading: false,
  allConversations: [],
  isConversationsExpanded: false,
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

function escapeHtml(value) {
  return String(value)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}

function statusClass(status) {
  const s = String(status).toLowerCase();
  if (s === "booked" || s === "success" || s === "synced" || s === "sent") {
    return "status-badge status-ready";
  }
  if (s === "failed" || s === "cancelled") {
    return "status-badge status-error";
  }
  if (s === "requested" || s === "rescheduled" || s === "pending") {
    return "status-badge status-warn";
  }
  return `status-badge status-${s}`;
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

function countFor(counts, status) {
  const row = counts.find(function (item) {
    return item.status === status;
  });
  return row ? row.count : 0;
}

function renderReminderCounts(counts) {
  byId("reminders-pending").textContent = String(countFor(counts, "PENDING"));
  byId("reminders-sent").textContent = String(countFor(counts, "SENT"));
  byId("reminders-failed").textContent = String(countFor(counts, "FAILED"));
  byId("reminders-skipped").textContent = String(countFor(counts, "SKIPPED"));
  byId("reminders-cancelled").textContent = String(countFor(counts, "CANCELLED"));
}

async function loadReminderSummary() {
  const payload = await fetchJson(REMINDER_SUMMARY_ENDPOINT);
  renderReminderCounts(payload.counts);
  byId("scheduler-mode").textContent = payload.scheduler_integration;
  byId("scheduler-command").textContent = payload.trigger_command;
}

function renderReminders(reminders) {
  const list = byId("reminder-list");
  if (!reminders || reminders.length === 0) {
    list.innerHTML = '<div class="empty">No reminder delivery activity recorded yet.</div>';
    return;
  }
  list.innerHTML = reminders
    .map(function (item) {
      return `
        <section class="handoff-card reminder-card">
          <h3><span class="${statusClass(item.status)}">${escapeHtml(item.status)}</span> ${escapeHtml(item.appointment_reference || "Appointment")} \u00b7 ${escapeHtml(item.reminder_type)}</h3>
          <div class="handoff-meta">
            <span>Channel/provider: ${escapeHtml(item.channel)} / ${escapeHtml(item.provider || "\u2014")}</span>
            <span>Scheduled: ${escapeHtml(formatDate(item.scheduled_for))}</span>
            <span>Processed: ${escapeHtml(formatDate(item.processed_at))}</span>
            <span>Attempts: ${escapeHtml(item.attempt_count)}</span>
            ${item.failure_reason ? `<span>Failure: ${escapeHtml(item.failure_reason)}</span>` : ""}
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

function renderCalendarCounts(counts) {
  byId("calendar-pending").textContent = String(countFor(counts, "PENDING"));
  byId("calendar-synced").textContent = String(countFor(counts, "SYNCED"));
  byId("calendar-failed").textContent = String(countFor(counts, "FAILED"));
}

async function loadCalendarSummary() {
  const payload = await fetchJson(CALENDAR_SUMMARY_ENDPOINT);
  renderCalendarCounts(payload.counts);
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

// ─── Operations Observability & Conversations ─────────────────────────────────

async function loadOperationsSummary() {
  const summary = await fetchJson(OPERATIONS_SUMMARY_ENDPOINT);
  byId("metric-total-convs").textContent = String(summary.total_conversations);
  byId("metric-active-handoffs").textContent = String(summary.active_handoffs);
  byId("metric-booked").textContent = String(summary.booked_count);
  byId("metric-rescheduled").textContent = String(summary.rescheduled_count);
  byId("metric-cancelled").textContent = String(summary.cancelled_count);
  byId("metric-failed-convs").textContent = String(summary.failed_interactions);
}

async function loadIntegrations() {
  const payload = await fetchJson(INTEGRATIONS_ENDPOINT);
  const container = byId("integration-pills");
  if (!payload.integrations || payload.integrations.length === 0) {
    container.innerHTML = '<span class="empty">No integration status available.</span>';
    return;
  }
  container.innerHTML = payload.integrations
    .map(function (item) {
      return `
        <span class="pill">
          ${escapeHtml(item.name)}: <strong class="${statusClass(item.status)}">${escapeHtml(item.status)}</strong>
          \u00b7 <span class="muted">${escapeHtml(item.details)}</span>
        </span>
      `;
    })
    .join("");
}

function renderConversations(conversations) {
  if (Array.isArray(conversations)) {
    state.allConversations = conversations;
  }
  const list = byId("conversation-list");
  const toggleBtn = byId("btn-toggle-conversations");
  const items = state.allConversations || [];

  if (!items || items.length === 0) {
    list.innerHTML = '<div class="empty">No conversations recorded yet.</div>';
    if (toggleBtn) toggleBtn.style.display = "none";
    return;
  }

  if (toggleBtn) {
    if (items.length <= 5) {
      toggleBtn.style.display = "none";
    } else {
      toggleBtn.style.display = "inline-block";
      toggleBtn.textContent = state.isConversationsExpanded
        ? "Show top 5 latest"
        : `View all conversations (${items.length})`;
    }
  }

  const visibleItems = state.isConversationsExpanded ? items : items.slice(0, 5);

  list.innerHTML = visibleItems
    .map(function (item) {
      return `
        <section class="handoff-card clickable-card" data-thread-id="${escapeHtml(item.thread_id)}">
          <h3>
            <span class="${statusClass(item.outcome_type)}">${escapeHtml(item.outcome_type)}</span>
            \u00b7 ${escapeHtml(item.channel)}
            ${item.appointment_reference ? `\u00b7 <strong style="color:var(--accent);">${escapeHtml(item.appointment_reference)}</strong>` : ""}
          </h3>
          <p style="margin: 6px 0; font-size: 0.95rem;">${escapeHtml(item.summary || "General interaction.")}</p>
          <div class="handoff-meta">
            <span>Thread: ${escapeHtml(item.thread_id.substring(0, 8))}\u2026</span>
            <span>Messages: ${escapeHtml(item.message_count)}</span>
            <span>Last activity: ${escapeHtml(formatDate(item.last_activity_at))}</span>
            ${item.customer_phone_masked ? `<span>Customer: ${escapeHtml(item.customer_phone_masked)}</span>` : ""}
          </div>
        </section>
      `;
    })
    .join("");
}

function formatDuration(seconds) {
  if (seconds == null) {
    return "\u2014";
  }
  return `${Number(seconds).toFixed(1)}s`;
}

function renderVoiceSessions(sessions) {
  const list = byId("voice-session-list");
  if (!sessions || sessions.length === 0) {
    list.innerHTML = '<div class="empty">No browser voice sessions recorded yet.</div>';
    return;
  }
  list.innerHTML = sessions
    .map(function (item) {
      const latency = item.latency || {};
      return `
        <section class="handoff-card clickable-card" data-voice-session-id="${escapeHtml(item.voice_session_id)}">
          <h3>
            <span class="${statusClass(item.status)}">${escapeHtml(item.status)}</span>
            \u00b7 ${escapeHtml(item.channel)}
            ${item.outcome_type ? `\u00b7 <span class="${statusClass(item.outcome_status || item.outcome_type)}">${escapeHtml(item.outcome_type)}</span>` : ""}
          </h3>
          <div class="handoff-meta">
            <span>Session: ${escapeHtml(item.voice_session_id.substring(0, 8))}\u2026</span>
            <span>Thread: ${escapeHtml(item.thread_id ? `${item.thread_id.substring(0, 8)}\u2026` : "\u2014")}</span>
            <span>Started: ${escapeHtml(formatDate(item.started_at))}</span>
            <span>Duration: ${escapeHtml(formatDuration(item.duration_seconds))}</span>
            <span>Interruptions: ${escapeHtml(item.interruption_count)}</span>
            <span>Latency total: ${escapeHtml(formatDuration(latency.speech_end_to_first_audio_ms != null ? latency.speech_end_to_first_audio_ms / 1000 : null))}</span>
            ${item.failure_category ? `<span>Failure: ${escapeHtml(item.failure_category)}</span>` : ""}
          </div>
        </section>
      `;
    })
    .join("");
}

async function loadRecentConversations() {
  const payload = await fetchJson(CONVERSATIONS_RECENT_ENDPOINT);
  renderConversations(payload.conversations);
}

async function loadRecentVoiceSessions() {
  const payload = await fetchJson(VOICE_SESSIONS_RECENT_ENDPOINT);
  renderVoiceSessions(payload.sessions);
}

function renderFailures(failures) {
  const list = byId("failure-list");
  if (!failures || failures.length === 0) {
    list.innerHTML = '<div class="empty">No recent operational failures detected.</div>';
    return;
  }
  list.innerHTML = failures
    .map(function (item) {
      return `
        <section class="handoff-card reminder-card">
          <h3><span class="status-badge status-error">${escapeHtml(item.status)}</span> ${escapeHtml(item.component)} \u00b7 ${escapeHtml(item.failure_type)}</h3>
          <div class="handoff-meta">
            <span>Occurred: ${escapeHtml(formatDate(item.occurred_at))}</span>
            ${item.reference ? `<span>Ref: ${escapeHtml(item.reference)}</span>` : ""}
            <span style="color:var(--danger);">Error: ${escapeHtml(item.safe_error_message)}</span>
          </div>
        </section>
      `;
    })
    .join("");
}

async function loadRecentFailures() {
  const payload = await fetchJson(FAILURES_ENDPOINT);
  renderFailures(payload.failures);
}

async function openTranscriptModal(threadId) {
  const modal = byId("transcript-modal");
  const title = byId("modal-thread-title");
  const meta = byId("modal-meta-info");
  const messagesContainer = byId("modal-transcript-messages");

  title.textContent = `Thread: ${threadId.substring(0, 12)}…`;
  meta.innerHTML = '<span class="pill">Loading conversation detail…</span>';
  messagesContainer.innerHTML = '<div class="empty">Loading safe messages…</div>';
  modal.classList.add("active");
  modal.setAttribute("aria-hidden", "false");

  try {
    const detail = await fetchJson(`${CONVERSATION_DETAIL_ENDPOINT}/${threadId}`);
    meta.innerHTML = `
      <span class="pill">Channel: <strong>${escapeHtml(detail.channel)}</strong></span>
      <span class="pill">Outcome: <strong class="${statusClass(detail.outcome_type)}">${escapeHtml(detail.outcome_type)}</strong></span>
      ${detail.appointment_reference ? `<span class="pill">Appointment: <strong>${escapeHtml(detail.appointment_reference)}</strong></span>` : ""}
      ${detail.customer_phone_masked ? `<span class="pill">Customer: <strong>${escapeHtml(detail.customer_phone_masked)}</strong></span>` : ""}
      <span class="pill">Started: <strong>${escapeHtml(formatDate(detail.started_at))}</strong></span>
    `;

    if (!detail.messages || detail.messages.length === 0) {
      messagesContainer.innerHTML = '<div class="empty">No visible messages in this conversation.</div>';
      return;
    }

    messagesContainer.innerHTML = detail.messages
      .map(function (msg) {
        const isUser = msg.role === "user";
        const author = isUser ? "CUSTOMER" : "RECEPTIONIST";
        return `
          <div class="transcript-bubble ${isUser ? "user" : "assistant"}">
            <span class="transcript-author">${author} \u00b7 ${escapeHtml(formatDate(msg.created_at))}</span>
            <div>${escapeHtml(msg.content)}</div>
          </div>
        `;
      })
      .join("");
  } catch (error) {
    messagesContainer.innerHTML = `<div class="empty" style="color:var(--danger);">${escapeHtml(error.message)}</div>`;
  }
}

async function openVoiceSessionModal(voiceSessionId) {
  const modal = byId("voice-session-modal");
  const title = byId("voice-session-modal-title");
  const meta = byId("voice-session-modal-meta");
  const body = byId("voice-session-modal-body");

  title.textContent = `Voice Session: ${voiceSessionId.substring(0, 12)}…`;
  meta.innerHTML = '<span class="pill">Loading voice session detail…</span>';
  body.innerHTML = '<div class="empty">Loading voice session detail…</div>';
  modal.classList.add("active");
  modal.setAttribute("aria-hidden", "false");

  try {
    const detail = await fetchJson(`${VOICE_SESSION_DETAIL_ENDPOINT}/${voiceSessionId}`);
    meta.innerHTML = `
      <span class="pill">Channel: <strong>${escapeHtml(detail.channel)}</strong></span>
      <span class="pill">Status: <strong class="${statusClass(detail.status)}">${escapeHtml(detail.status)}</strong></span>
      ${detail.thread_id ? `<span class="pill">Thread: <strong>${escapeHtml(detail.thread_id)}</strong></span>` : ""}
      <span class="pill">Started: <strong>${escapeHtml(formatDate(detail.started_at))}</strong></span>
      <span class="pill">Duration: <strong>${escapeHtml(formatDuration(detail.duration_seconds))}</strong></span>
      <span class="pill">Interruptions: <strong>${escapeHtml(detail.interruption_count)}</strong></span>
    `;
    const outcome = detail.outcome;
    body.innerHTML = `
      <div class="handoff-meta" style="display:grid; gap:10px;">
        <span>Ended: ${escapeHtml(formatDate(detail.ended_at))}</span>
        <span>Conversation ID: ${escapeHtml(detail.conversation_id == null ? "\u2014" : detail.conversation_id)}</span>
        <span>Latency STT: ${escapeHtml(formatDuration(detail.latency.speech_end_to_transcript_ms != null ? detail.latency.speech_end_to_transcript_ms / 1000 : null))}</span>
        <span>Latency Agent: ${escapeHtml(formatDuration(detail.latency.transcript_to_agent_response_ms != null ? detail.latency.transcript_to_agent_response_ms / 1000 : null))}</span>
        <span>Latency TTS: ${escapeHtml(formatDuration(detail.latency.agent_response_to_first_audio_ms != null ? detail.latency.agent_response_to_first_audio_ms / 1000 : null))}</span>
        <span>Latency Total: ${escapeHtml(formatDuration(detail.latency.speech_end_to_first_audio_ms != null ? detail.latency.speech_end_to_first_audio_ms / 1000 : null))}</span>
        <span>Failure category: ${escapeHtml(detail.failure_category || "\u2014")}</span>
        <span>Failure message: ${escapeHtml(detail.failure_message || "\u2014")}</span>
        <span>Final outcome: ${escapeHtml(outcome ? `${outcome.outcome_type} / ${outcome.status}` : "\u2014")}</span>
        <span>Outcome summary: ${escapeHtml(outcome && outcome.summary ? outcome.summary : "\u2014")}</span>
      </div>
    `;
  } catch (error) {
    body.innerHTML = `<div class="empty" style="color:var(--danger);">${escapeHtml(error.message)}</div>`;
  }
}

function closeTranscriptModal() {
  const modal = byId("transcript-modal");
  modal.classList.remove("active");
  modal.setAttribute("aria-hidden", "true");
}

function closeVoiceSessionModal() {
  const modal = byId("voice-session-modal");
  modal.classList.remove("active");
  modal.setAttribute("aria-hidden", "true");
}

async function mutateHandoff(id, action) {
  await fetchJson(`${HANDOFFS_ENDPOINT}/${id}/${action}`, { method: "POST" });
  await loadHandoffs();
}

async function refreshAll() {
  if (state.loading) {
    return;
  }
  state.loading = true;
  setStatus("loading", "Refreshing…");
  const globalRefreshBtn = byId("btn-global-refresh");
  const refreshLabel = byId("refresh-label");
  if (globalRefreshBtn) {
    globalRefreshBtn.classList.add("loading");
    globalRefreshBtn.disabled = true;
  }
  if (refreshLabel) {
    refreshLabel.textContent = "Refreshing…";
  }

  try {
    await Promise.all([
      loadOperationsSummary(),
      loadIntegrations(),
      loadRecentConversations(),
      loadRecentVoiceSessions(),
      loadRecentFailures(),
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
    byId("conversation-list").innerHTML = `<div class="empty">${escapeHtml(error.message)}</div>`;
    byId("voice-session-list").innerHTML = `<div class="empty">${escapeHtml(error.message)}</div>`;
    byId("failure-list").innerHTML = `<div class="empty">${escapeHtml(error.message)}</div>`;
  } finally {
    state.loading = false;
    if (globalRefreshBtn) {
      globalRefreshBtn.classList.remove("loading");
      globalRefreshBtn.disabled = false;
    }
    if (refreshLabel) {
      refreshLabel.textContent = "Refresh Data";
    }
  }
}

document.addEventListener("DOMContentLoaded", function () {
  const globalRefresh = byId("btn-global-refresh");
  if (globalRefresh) {
    globalRefresh.addEventListener("click", refreshAll);
  }

  const btnToggleConv = byId("btn-toggle-conversations");
  if (btnToggleConv) {
    btnToggleConv.addEventListener("click", function () {
      state.isConversationsExpanded = !state.isConversationsExpanded;
      renderConversations();
    });
  }

  const navLinks = document.querySelectorAll(".nav-link");
  navLinks.forEach(function (link) {
    link.addEventListener("click", function () {
      navLinks.forEach(function (l) {
        l.classList.remove("active");
      });
      link.classList.add("active");
    });
  });

  byId("btn-close-modal").addEventListener("click", closeTranscriptModal);
  byId("btn-close-voice-session-modal").addEventListener("click", closeVoiceSessionModal);
  byId("transcript-modal").addEventListener("click", function (event) {
    if (event.target === this) {
      closeTranscriptModal();
    }
  });
  byId("voice-session-modal").addEventListener("click", function (event) {
    if (event.target === this) {
      closeVoiceSessionModal();
    }
  });

  byId("conversation-list").addEventListener("click", function (event) {
    const card = event.target.closest("[data-thread-id]");
    if (card) {
      openTranscriptModal(card.dataset.threadId);
    }
  });
  byId("voice-session-list").addEventListener("click", function (event) {
    const card = event.target.closest("[data-voice-session-id]");
    if (card) {
      openVoiceSessionModal(card.dataset.voiceSessionId);
    }
  });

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
