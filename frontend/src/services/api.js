const TOKEN_STORAGE_KEY = "jarvis_api_token";

export function getApiToken() {
  return localStorage.getItem(TOKEN_STORAGE_KEY) || "";
}

export function setApiToken(token) {
  if (token && token.trim()) {
    localStorage.setItem(TOKEN_STORAGE_KEY, token.trim());
  } else {
    localStorage.removeItem(TOKEN_STORAGE_KEY);
  }
}

async function apiRequest(path, options = {}) {
  const { timeoutMs = 30000, ...fetchOptions } = options;
  const headers = {
    "Content-Type": "application/json",
    ...(fetchOptions.headers || {}),
  };
  const token = getApiToken();
  if (token) {
    headers["Authorization"] = `Bearer ${token}`;
  }

  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  let resp;
  try {
    resp = await fetch(path, {
      ...fetchOptions,
      headers,
      signal: controller.signal,
    });
  } catch (err) {
    if (err && err.name === "AbortError") {
      throw new Error(`Request timed out after ${Math.round(timeoutMs / 1000)}s`);
    }
    throw err;
  } finally {
    clearTimeout(timer);
  }

  if (!resp.ok) {
    let detail = `HTTP ${resp.status}`;
    try {
      const body = await resp.json();
      detail = body.detail || detail;
    } catch {
      // ignore non-json error body
    }
    throw new Error(detail);
  }
  return resp.json();
}

export const api = {
  health: () => apiRequest("/api/health", { timeoutMs: 10000 }),
  sendChat: (
    message,
    conversationId = null,
    voiceMode = false,
    background = false,
    idempotencyKey = null
  ) =>
    apiRequest("/api/chat", {
      method: "POST",
      timeoutMs: 130000,
      body: JSON.stringify({
        message,
        conversation_id: conversationId,
        voice_mode: voiceMode,
        background,
        idempotency_key: idempotencyKey,
      }),
    }),
  listConversations: () => apiRequest("/api/conversations"),
  getMessages: (conversationId) =>
    apiRequest(`/api/conversations/${encodeURIComponent(conversationId)}/messages`),
  listTasks: () => apiRequest("/api/tasks"),
  getTask: (taskId) => apiRequest(`/api/tasks/${encodeURIComponent(taskId)}`),
  executeTask: (goal, conversationId = null, specialistHint = null, idempotencyKey = null) =>
    apiRequest("/api/tasks/execute", {
      method: "POST",
      body: JSON.stringify({
        goal,
        conversation_id: conversationId,
        specialist_hint: specialistHint,
        idempotency_key: idempotencyKey,
      }),
    }),
  cancelTask: (taskId) =>
    apiRequest(`/api/tasks/${encodeURIComponent(taskId)}/cancel`, { method: "POST" }),
  listApprovals: (status = null) =>
    apiRequest(status ? `/api/approvals?status=${encodeURIComponent(status)}` : "/api/approvals"),
  decideApproval: (approvalId, decision, reason = null) =>
    apiRequest(`/api/approvals/${encodeURIComponent(approvalId)}/decide`, {
      method: "POST",
      body: JSON.stringify({ decision, reason }),
    }),
  listMemories: (includeInactive = false) =>
    apiRequest(`/api/memory?include_inactive=${includeInactive ? "true" : "false"}`),
  createMemory: (category, content) =>
    apiRequest("/api/memory", {
      method: "POST",
      body: JSON.stringify({ category, content, importance: 5 }),
    }),
  restoreMemory: (id) =>
    apiRequest(`/api/memory/${encodeURIComponent(id)}/restore`, { method: "POST" }),
  deleteMemory: (id) =>
    apiRequest(`/api/memory/${encodeURIComponent(id)}`, { method: "DELETE" }),
  getSettings: () => apiRequest("/api/settings"),
  updateSettings: (payload) =>
    apiRequest("/api/settings", {
      method: "PUT",
      body: JSON.stringify(payload),
    }),
  telemetry: () => apiRequest("/api/telemetry"),
  listTools: () => apiRequest("/api/tools"),
  listAudit: () => apiRequest("/api/audit"),
  listKnowledge: () => apiRequest("/api/knowledge"),
  ingestKnowledge: (path = "") =>
    apiRequest("/api/knowledge/ingest", {
      method: "POST",
      body: JSON.stringify({ path }),
    }),
  uploadKnowledge: (payload) =>
    apiRequest("/api/knowledge/upload", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  searchKnowledge: (query, top_k = 5) =>
    apiRequest("/api/knowledge/search", {
      method: "POST",
      body: JSON.stringify({ query, top_k }),
    }),
  deleteKnowledge: (id) =>
    apiRequest(`/api/knowledge/${encodeURIComponent(id)}`, { method: "DELETE" }),
  briefing: () => apiRequest("/api/briefing"),
  listReminders: () => apiRequest("/api/reminders"),
  createReminder: (payload) =>
    apiRequest("/api/reminders", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  completeReminder: (id) =>
    apiRequest(`/api/reminders/${encodeURIComponent(id)}/complete`, { method: "POST" }),
  deleteReminder: (id) =>
    apiRequest(`/api/reminders/${encodeURIComponent(id)}`, { method: "DELETE" }),
  listNotifications: (unreadOnly = false) =>
    apiRequest(`/api/notifications?unread_only=${unreadOnly ? "true" : "false"}`),
  markNotificationRead: (id) =>
    apiRequest(`/api/notifications/${encodeURIComponent(id)}/read`, { method: "POST" }),
  listAutomations: () => apiRequest("/api/automations"),
  createAutomation: (payload) =>
    apiRequest("/api/automations", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  runAutomation: (id) =>
    apiRequest(`/api/automations/${encodeURIComponent(id)}/run`, { method: "POST" }),
  deleteAutomation: (id) =>
    apiRequest(`/api/automations/${encodeURIComponent(id)}`, { method: "DELETE" }),
  listProjects: () => apiRequest("/api/projects"),
  createProject: (payload) =>
    apiRequest("/api/projects", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  getProjectDetails: (projectId) =>
    apiRequest(`/api/projects/${encodeURIComponent(projectId)}`),
  updateProject: (projectId, payload) =>
    apiRequest(`/api/projects/${encodeURIComponent(projectId)}`, {
      method: "PATCH",
      body: JSON.stringify(payload),
    }),
  developProject: (projectId, payload) =>
    apiRequest(`/api/projects/${encodeURIComponent(projectId)}/develop`, {
      method: "POST",
      timeoutMs: 30000,
      body: JSON.stringify(payload),
    }),
  getDevRun: (runId) =>
    apiRequest(`/api/dev-runs/${encodeURIComponent(runId)}`),
  cancelDevRun: (runId) =>
    apiRequest(`/api/dev-runs/${encodeURIComponent(runId)}/cancel`, {
      method: "POST",
    }),
  executionStatus: () => apiRequest("/api/execution/status"),
  routerStatus: () => apiRequest("/api/router/status"),
};
