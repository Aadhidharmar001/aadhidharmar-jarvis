import { api, getApiToken, setApiToken } from "/static/services/api.js";
import { VoiceEngine } from "/static/services/voice.js";
import { CircularWaveform } from "/static/components/waveform.js";

const CONV_STORAGE_KEY = "jarvis_active_conv_id";

const state = {
  conversationId: sessionStorage.getItem(CONV_STORAGE_KEY) || null,
  busy: false,
  thinkingTimer: null,
};

const els = {
  statusPill: document.getElementById("assistantStatusPill"),
  statusText: document.getElementById("assistantStatusText"),
  backendConn: document.getElementById("backendConnPill"),
  llmConn: document.getElementById("llmConnPill"),
  chatMessages: document.getElementById("chatMessages"),
  chatForm: document.getElementById("chatForm"),
  chatInput: document.getElementById("chatInput"),
  bgTaskToggle: document.getElementById("bgTaskToggle"),
  sendBtn: document.getElementById("sendBtn"),
  micBtn: document.getElementById("micBtn"),
  stopSpeakBtn: document.getElementById("stopSpeakBtn"),
  autoSpeak: document.getElementById("autoSpeakToggle"),
  wakeWordToggle: document.getElementById("wakeWordToggle"),
  telCpu: document.getElementById("telCpu"),
  telRam: document.getElementById("telRam"),
  telPower: document.getElementById("telPower"),
  telWindow: document.getElementById("telWindow"),
  toolsList: document.getElementById("toolsList"),
  ragFileInput: document.getElementById("ragFileInput"),
  ragUploadBtn: document.getElementById("ragUploadBtn"),
  ragSyncBtn: document.getElementById("ragSyncBtn"),
  ragSearchForm: document.getElementById("ragSearchForm"),
  ragSearchInput: document.getElementById("ragSearchInput"),
  knowledgeList: document.getElementById("knowledgeList"),
  briefingBtn: document.getElementById("briefingBtn"),
  opsBadge: document.getElementById("opsBadge"),
  reminderForm: document.getElementById("reminderForm"),
  reminderTitle: document.getElementById("reminderTitle"),
  reminderMinutes: document.getElementById("reminderMinutes"),
  reminderRecurrence: document.getElementById("reminderRecurrence"),
  addBriefingJobBtn: document.getElementById("addBriefingJobBtn"),
  addRagSyncJobBtn: document.getElementById("addRagSyncJobBtn"),
  opsList: document.getElementById("opsList"),
  auditList: document.getElementById("auditList"),
  refreshAuditBtn: document.getElementById("refreshAuditBtn"),
  chatPanel: document.querySelector(".chat-panel"),
  conversationList: document.getElementById("conversationList"),
  newChatBtn: document.getElementById("newChatBtn"),
  approvalList: document.getElementById("approvalList"),
  approvalBadge: document.getElementById("approvalBadge"),
  taskList: document.getElementById("taskList"),
  tasksBadge: document.getElementById("tasksBadge"),
  memoryForm: document.getElementById("memoryForm"),
  memoryCategory: document.getElementById("memoryCategory"),
  memoryContent: document.getElementById("memoryContent"),
  showInactiveMemories: document.getElementById("showInactiveMemories"),
  memoryList: document.getElementById("memoryList"),
  settingsModal: document.getElementById("settingsModal"),
  openSettingsBtn: document.getElementById("openSettingsBtn"),
  closeSettingsBtn: document.getElementById("closeSettingsBtn"),
  settingsForm: document.getElementById("settingsForm"),
  settingProvider: document.getElementById("settingProvider"),
  settingModel: document.getElementById("settingModel"),
  settingTemp: document.getElementById("settingTemp"),
  settingRoutingMode: document.getElementById("settingRoutingMode"),
  settingCloudEnabled: document.getElementById("settingCloudEnabled"),
  settingCloudBudget: document.getElementById("settingCloudBudget"),
  routerUsageHint: document.getElementById("routerUsageHint"),
  settingApiToken: document.getElementById("settingApiToken"),
  createProjectForm: document.getElementById("createProjectForm"),
  newProjectName: document.getElementById("newProjectName"),
  newProjectAuto: document.getElementById("newProjectAuto"),
  newProjectPrivate: document.getElementById("newProjectPrivate"),
  devProjectSelect: document.getElementById("devProjectSelect"),
  toggleAutonomyBtn: document.getElementById("toggleAutonomyBtn"),
  developForm: document.getElementById("developForm"),
  developGoal: document.getElementById("developGoal"),
  developBtn: document.getElementById("developBtn"),
  devStatePanel: document.getElementById("devStatePanel"),
  mobileMenuBtn: document.getElementById("mobileMenuBtn"),
  leftSidebar: document.getElementById("leftSidebar"),
  rightSidebar: document.getElementById("rightSidebar"),
};

const waveform = new CircularWaveform(document.getElementById("waveformCanvas"));
waveform.start();

function setAssistantStatus(statusKey, label) {
  els.statusPill.className = `status-pill status-${statusKey}`;
  els.statusText.textContent = label;
  waveform.setMode(statusKey);
}

const voice = new VoiceEngine({
  onTranscript: (text) => {
    els.chatInput.value = text;
    submitMessage(text, true);
  },
  onStateChange: (mode) => {
    if (mode === "listening") {
      setAssistantStatus("listening", "Listening...");
      els.micBtn.textContent = "⏹ Stop Mic";
    } else if (mode === "wake_listening") {
      setAssistantStatus("listening", "Wake: 'JARVIS' Ready");
      els.micBtn.textContent = "⏹ Stop Mic";
    } else if (mode === "speaking") {
      els.stopSpeakBtn.disabled = false;
      waveform.setMode("speaking");
    } else {
      els.micBtn.textContent = "🎙️ Voice Input";
      els.stopSpeakBtn.disabled = true;
      if (!state.busy) {
        setAssistantStatus("idle", "Online");
      }
    }
  },
  onError: (msg) => {
    appendMessage("assistant", msg, { meta: "Voice Engine" });
    setAssistantStatus("failed", "Voice Error");
  },
});

function appendMessage(role, content, extra = {}) {
  const wrap = document.createElement("div");
  wrap.className = `msg msg-${role}`;

  const meta = document.createElement("div");
  meta.className = "msg-meta";
  meta.textContent =
    role === "user"
      ? "You"
      : `JARVIS${extra.meta ? " • " + extra.meta : ""}`;
  wrap.appendChild(meta);

  const body = document.createElement("div");
  body.className = "msg-body";
  body.textContent = content;
  wrap.appendChild(body);

  if (extra.objective) {
    const objDiv = document.createElement("div");
    objDiv.className = "msg-plan";
    objDiv.textContent = "Objective: " + extra.objective;
    wrap.appendChild(objDiv);
  }

  if (extra.plan && extra.plan.length > 0) {
    const planDiv = document.createElement("div");
    planDiv.className = "msg-plan";
    planDiv.textContent = "Plan: " + extra.plan.join(" → ");
    wrap.appendChild(planDiv);
  }

  if (extra.toolCalls && extra.toolCalls.length > 0) {
    const toolsDiv = document.createElement("div");
    toolsDiv.className = "msg-tools";
    toolsDiv.textContent =
      "Tools: " +
      extra.toolCalls
        .map((t) => `${t.tool_name} [${t.status}]`)
        .join(" → ");
    wrap.appendChild(toolsDiv);

    for (const tc of extra.toolCalls) {
      const match = String(tc.output || "").match(/"screenshot_file":\s*"([^"]+\.png)"/);
      if (match) {
        loadScreenshotPreview(match[1], wrap);
      }
    }
  }

  els.chatMessages.appendChild(wrap);
  els.chatMessages.scrollTop = els.chatMessages.scrollHeight;
}

async function loadScreenshotPreview(filename, container) {
  try {
    const headers = {};
    const token = getApiToken();
    if (token) headers["Authorization"] = `Bearer ${token}`;
    const resp = await fetch(`/api/screenshots/${encodeURIComponent(filename)}`, { headers });
    if (!resp.ok) return;
    const blob = await resp.blob();
    const img = document.createElement("img");
    img.className = "msg-screenshot";
    img.alt = filename;
    img.src = URL.createObjectURL(blob);
    container.appendChild(img);
  } catch {
    // ignore preview errors
  }
}

async function submitMessage(text, voiceMode = false) {
  const trimmed = text.trim();
  if (!trimmed || state.busy) return;

  state.busy = true;
  els.sendBtn.disabled = true;
  els.sendBtn.textContent = "Thinking...";
  els.chatInput.readOnly = true;
  els.chatInput.value = "";
  appendMessage("user", trimmed);

  const startedAt = Date.now();
  setAssistantStatus("thinking", "Thinking... (0s)");
  clearInterval(state.thinkingTimer);
  state.thinkingTimer = setInterval(() => {
    const sec = Math.floor((Date.now() - startedAt) / 1000);
    setAssistantStatus("thinking", `Thinking... (${sec}s)`);
  }, 1000);

  try {
    const useBackground = Boolean(els.bgTaskToggle?.checked);
    const res = await api.sendChat(trimmed, state.conversationId, voiceMode, useBackground);
    state.conversationId = res.conversation_id;
    sessionStorage.setItem(CONV_STORAGE_KEY, res.conversation_id);

    const statusLabelMap = {
      queued: "Queued",
      completed: "Completed",
      waiting_for_approval: "Waiting for approval",
      failed: "Failed",
      cancelled: "Cancelled",
      interrupted: "Interrupted",
      executing: "Executing",
      planning: "Planning",
    };
    setAssistantStatus(
      res.status,
      statusLabelMap[res.status] || "Completed"
    );

    const isFailed = res.status === "failed";
    appendMessage("assistant", res.reply || "No reply returned from backend.", {
      meta: isFailed
        ? `LLM / System Error • ${res.provider_used}/${res.model_used}`
        : `${res.specialist || "general"} • ${res.provider_used}/${res.model_used}`,
      objective: res.interpreted_objective,
      plan: res.plan,
      toolCalls: res.tool_calls,
    });

    if (res.queued && res.task_id) {
      trackBackgroundTask(res.task_id, res.provider_used, res.model_used);
    } else if (!isFailed && els.autoSpeak.checked && res.reply) {
      voice.speak(res.reply);
    }

    await Promise.allSettled([
      refreshConversations(),
      refreshTasks(),
      refreshApprovals(),
      refreshMemories(),
      refreshOps(),
      refreshAudit(),
    ]);
  } catch (err) {
    setAssistantStatus("failed", "Failed");
    appendMessage("assistant", `Error: ${err.message}`, { meta: "System Error" });
  } finally {
    clearInterval(state.thinkingTimer);
    state.thinkingTimer = null;
    state.busy = false;
    els.sendBtn.disabled = false;
    els.sendBtn.textContent = "Send";
    els.chatInput.readOnly = false;
  }
}

async function refreshHealth() {
  try {
    const h = await api.health();
    els.backendConn.textContent = h.database_ok ? "Backend: Online" : "Backend: Degraded";
    els.llmConn.textContent = h.llm_reachable
      ? `LLM: ${h.llm_provider}/${h.llm_model} (Ready)`
      : `LLM: ${h.llm_provider} (Offline)`;
    els.llmConn.title = h.llm_detail;
  } catch {
    els.backendConn.textContent = "Backend: Disconnected";
    els.llmConn.textContent = "LLM: Unknown";
  }
}

async function refreshConversations() {
  try {
    const list = await api.listConversations();
    els.conversationList.innerHTML = "";
    for (const c of list) {
      const item = document.createElement("div");
      item.className =
        "card-item clickable" + (c.id === state.conversationId ? " active-conv" : "");
      item.textContent = c.title;
      item.onclick = () => loadConversation(c.id);
      els.conversationList.appendChild(item);
    }
  } catch {
    // ignore when auth token missing
  }
}

async function loadConversation(conversationId) {
  state.conversationId = conversationId;
  sessionStorage.setItem(CONV_STORAGE_KEY, conversationId);
  const msgs = await api.getMessages(conversationId);
  els.chatMessages.innerHTML = "";
  for (const m of msgs) {
    appendMessage(m.role === "user" ? "user" : "assistant", m.content);
  }
  await refreshConversations();
}

async function refreshApprovals() {
  try {
    const pending = await api.listApprovals("pending");
    if (pending.length > 0) {
      els.approvalBadge.textContent = String(pending.length);
      els.approvalBadge.classList.remove("hidden");
    } else {
      els.approvalBadge.classList.add("hidden");
    }

    els.approvalList.innerHTML = "";
    if (pending.length === 0) {
      els.approvalList.innerHTML = `<div class="hint-text">No pending approvals.</div>`;
      return;
    }

    for (const ap of pending) {
      const card = document.createElement("div");
      card.className = "card-item";
      const title = document.createElement("strong");
      title.textContent = ap.tool_name;
      const reason = document.createElement("div");
      reason.className = "hint-text";
      reason.textContent = ap.reason;
      const argsCode = document.createElement("code");
      argsCode.textContent = JSON.stringify(ap.arguments);
      card.appendChild(title);
      card.appendChild(reason);
      card.appendChild(argsCode);
      const actions = document.createElement("div");
      actions.className = "card-actions";

      const approveBtn = document.createElement("button");
      approveBtn.className = "btn-success";
      approveBtn.textContent = "Approve";
      approveBtn.onclick = () => handleApprovalDecision(ap.id, "approve");

      const rejectBtn = document.createElement("button");
      rejectBtn.className = "btn-danger";
      rejectBtn.textContent = "Reject";
      rejectBtn.onclick = () => handleApprovalDecision(ap.id, "reject");

      actions.appendChild(approveBtn);
      actions.appendChild(rejectBtn);
      card.appendChild(actions);
      els.approvalList.appendChild(card);
    }
  } catch {
    // ignore
  }
}

async function handleApprovalDecision(approvalId, decision) {
  try {
    setAssistantStatus("executing", decision === "approve" ? "Executing..." : "Cancelling...");
    const res = await api.decideApproval(approvalId, decision);
    if (res.execution?.reply) {
      appendMessage("assistant", res.execution.reply, {
        meta:
          res.execution?.status === "waiting_for_approval"
            ? "Next Approval Required"
            : "Approved Execution",
      });
      setAssistantStatus(
        res.execution?.status === "waiting_for_approval" ? "waiting_for_approval" : "completed",
        res.execution?.status === "waiting_for_approval" ? "Waiting for approval" : "Completed"
      );
    } else {
      appendMessage("assistant", "Action rejected and cancelled.", { meta: "Security" });
      setAssistantStatus("idle", "Online");
    }
    await Promise.all([refreshApprovals(), refreshTasks(), refreshAudit()]);
  } catch (err) {
    setAssistantStatus("failed", "Failed");
    appendMessage("assistant", `Approval error: ${err.message}`, { meta: "Error" });
  }
}

async function trackBackgroundTask(taskId, providerUsed, modelUsed) {
  const activeStates = new Set(["queued", "thinking", "planning", "executing"]);
  let polls = 0;
  while (polls < 100) {
    polls += 1;
    await new Promise((r) => setTimeout(r, 1200));
    try {
      const t = await api.getTask(taskId);
      await refreshTasks();
      if (activeStates.has(t.status)) {
        setAssistantStatus(t.status, `${t.specialist || "general"} • ${t.status} (${t.progress}%)`);
        continue;
      }
      if (t.status === "waiting_for_approval") {
        setAssistantStatus("waiting_for_approval", "Waiting for approval");
        await refreshApprovals();
        appendMessage(
          "assistant",
          `Task paused for human approval (Approval ID: ${t.approval_id || "pending"}).`,
          { meta: `${t.specialist || "general"} • Approval`, plan: t.plan, toolCalls: t.tool_calls }
        );
        return;
      }
      const replyText =
        (t.result && typeof t.result === "object" && t.result.reply) ||
        (typeof t.result === "string" ? t.result : "") ||
        t.error ||
        `Task ended with status: ${t.status}.`;
      setAssistantStatus(t.status === "completed" ? "idle" : t.status, t.status);
      appendMessage("assistant", replyText, {
        meta: `${t.specialist || "general"} • ${providerUsed}/${modelUsed}`,
        objective: t.interpreted_objective,
        plan: t.plan,
        toolCalls: t.tool_calls,
      });
      await Promise.allSettled([refreshConversations(), refreshApprovals(), refreshAudit()]);
      return;
    } catch {
      return;
    }
  }
}

async function refreshTasks() {
  try {
    const tasks = await api.listTasks();
    const activeStatuses = new Set([
      "queued",
      "thinking",
      "planning",
      "executing",
      "waiting_for_approval",
    ]);
    const activeCount = tasks.filter((t) => activeStatuses.has(t.status)).length;
    if (els.tasksBadge) {
      els.tasksBadge.textContent = String(activeCount);
      els.tasksBadge.classList.toggle("hidden", activeCount === 0);
    }

    els.taskList.innerHTML = "";
    if (tasks.length === 0) {
      els.taskList.innerHTML = `<div class="hint-text">No tasks recorded yet.</div>`;
      return;
    }
    for (const t of tasks) {
      const card = document.createElement("div");
      card.className = "card-item";
      const title = document.createElement("strong");
      title.textContent = t.interpreted_objective || t.description;
      const meta = document.createElement("div");
      meta.className = "hint-text";
      meta.textContent = `[${t.specialist || "general"} • ${t.task_kind || "general"}] Status: ${t.status} (${t.progress}%)`;
      card.appendChild(title);
      card.appendChild(meta);

      if (t.plan && t.plan.length > 0) {
        const planEl = document.createElement("div");
        planEl.className = "hint-text";
        planEl.textContent = `Plan: ${t.plan.join(" → ")}`;
        card.appendChild(planEl);
      }

      if (t.tool_calls && t.tool_calls.length > 0) {
        const toolsEl = document.createElement("div");
        toolsEl.className = "hint-text";
        toolsEl.textContent =
          "Tools: " + t.tool_calls.map((c) => `${c.tool_name} [${c.status}]`).join(", ");
        card.appendChild(toolsEl);
      }

      if (t.error) {
        const errEl = document.createElement("div");
        errEl.className = "hint-text";
        errEl.textContent = `Note: ${t.error}`;
        card.appendChild(errEl);
      }

      if (activeStatuses.has(t.status)) {
        const cancelBtn = document.createElement("button");
        cancelBtn.className = "btn-small";
        cancelBtn.textContent = "Cancel";
        cancelBtn.onclick = async () => {
          await api.cancelTask(t.id);
          await Promise.all([refreshTasks(), refreshApprovals(), refreshAudit()]);
        };
        card.appendChild(cancelBtn);
      }
      els.taskList.appendChild(card);
    }
  } catch {
    // ignore
  }
}

async function refreshMemories() {
  try {
    const includeInactive = Boolean(els.showInactiveMemories?.checked);
    const memories = await api.listMemories(includeInactive);
    els.memoryList.innerHTML = "";
    if (memories.length === 0) {
      els.memoryList.innerHTML = `<div class="hint-text">No memories saved yet.</div>`;
      return;
    }
    for (const m of memories) {
      const card = document.createElement("div");
      card.className = "card-item";
      const top = document.createElement("div");
      const cat = document.createElement("strong");
      cat.textContent = `[${m.category}] `;
      top.appendChild(cat);
      top.appendChild(document.createTextNode(m.content));

      const meta = document.createElement("div");
      meta.className = "hint-text";
      meta.textContent = `Source: ${m.source || "user"} • Status: ${m.status || "active"}${m.conflict_note ? ` • ${m.conflict_note}` : ""}`;

      const actions = document.createElement("div");
      actions.className = "card-actions";
      if (m.status && m.status !== "active") {
        const restoreBtn = document.createElement("button");
        restoreBtn.className = "btn-small";
        restoreBtn.textContent = "Restore";
        restoreBtn.onclick = async () => {
          await api.restoreMemory(m.id);
          await refreshMemories();
        };
        actions.appendChild(restoreBtn);
      }
      const del = document.createElement("button");
      del.className = "btn-small";
      del.textContent = "Delete";
      del.onclick = async () => {
        await api.deleteMemory(m.id);
        await refreshMemories();
      };
      actions.appendChild(del);

      card.appendChild(top);
      card.appendChild(meta);
      card.appendChild(actions);
      els.memoryList.appendChild(card);
    }
  } catch {
    // ignore
  }
}

if (els.showInactiveMemories) {
  els.showInactiveMemories.addEventListener("change", () => refreshMemories());
}

// Event Listeners
els.chatForm.addEventListener("submit", (e) => {
  e.preventDefault();
  submitMessage(els.chatInput.value, false);
});

els.chatInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    submitMessage(els.chatInput.value, false);
  }
});

els.micBtn.addEventListener("click", () => voice.toggleListening());
els.stopSpeakBtn.addEventListener("click", () => voice.stopSpeaking());

if (els.wakeWordToggle) {
  els.wakeWordToggle.addEventListener("change", (e) => {
    const ok = voice.setWakeWordMode(e.target.checked);
    if (!ok) e.target.checked = false;
  });
}

document.querySelectorAll(".chip-btn").forEach((chip) => {
  chip.addEventListener("click", () => {
    const prompt = chip.dataset.prompt;
    if (prompt) submitMessage(prompt, false);
  });
});

els.newChatBtn.addEventListener("click", () => {
  state.conversationId = null;
  sessionStorage.removeItem(CONV_STORAGE_KEY);
  els.chatMessages.innerHTML = "";
  appendMessage("assistant", "New session started. How can I help?");
  refreshConversations();
});

document.querySelectorAll(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".tab-content").forEach((c) => c.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById(`tab-${btn.dataset.tab}`).classList.add("active");
  });
});

els.memoryForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  try {
    await api.createMemory(els.memoryCategory.value, els.memoryContent.value);
    els.memoryContent.value = "";
    await refreshMemories();
  } catch (err) {
    alert(`Memory error: ${err.message}`);
  }
});

els.openSettingsBtn.addEventListener("click", async () => {
  try {
    const [s, rs] = await Promise.all([api.getSettings(), api.routerStatus()]);
    els.settingProvider.value = s.llm_provider;
    els.settingModel.value = s.llm_model;
    els.settingTemp.value = String(s.llm_temperature);
    if (els.settingRoutingMode) {
      els.settingRoutingMode.value = s.model_routing_mode || "local_only";
      els.settingCloudEnabled.checked = Boolean(s.cloud_routing_enabled);
      els.settingCloudBudget.value = String(s.cloud_daily_token_budget || 200000);
      els.routerUsageHint.textContent = `Today's cloud tokens used: ${rs.cloud_tokens_used_today} / ${rs.cloud_daily_token_budget} (Remaining: ${rs.cloud_tokens_remaining})`;
    }
  } catch {
    // ignore
  }
  els.settingApiToken.value = getApiToken();
  els.settingsModal.classList.remove("hidden");
});

els.closeSettingsBtn.addEventListener("click", () => {
  els.settingsModal.classList.add("hidden");
});

els.settingsForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  setApiToken(els.settingApiToken.value);
  try {
    await api.updateSettings({
      llm_provider: els.settingProvider.value,
      llm_model: els.settingModel.value.trim(),
      llm_temperature: parseFloat(els.settingTemp.value || "0.2"),
      voice_stt_mode: "browser",
      voice_tts_mode: "browser",
      wake_word_enabled: false,
      model_routing_mode: els.settingRoutingMode?.value || "local_only",
      cloud_routing_enabled: Boolean(els.settingCloudEnabled?.checked),
      cloud_daily_token_budget: parseInt(els.settingCloudBudget?.value || "200000", 10),
    });
    els.settingsModal.classList.add("hidden");
    await refreshHealth();
  } catch (err) {
    alert(`Failed to save settings: ${err.message}`);
  }
});

els.mobileMenuBtn.addEventListener("click", () => {
  els.leftSidebar.classList.toggle("mobile-open");
  els.rightSidebar.classList.toggle("mobile-open");
});

if ("serviceWorker" in navigator) {
  navigator.serviceWorker.register("/sw.js").catch(() => {});
}

async function refreshTelemetry() {
  if (!els.telCpu) return;
  try {
    const t = await api.telemetry();
    els.telCpu.textContent = `${t.cpu_percent}%`;
    els.telRam.textContent = `${t.ram_percent}%`;
    els.telPower.textContent =
      t.battery_percent !== null && t.battery_percent !== undefined
        ? `${t.battery_percent}%${t.power_plugged ? "⚡" : ""}`
        : "AC";
    els.telWindow.textContent = `Window: ${t.active_window || "Desktop"}`;
    els.telWindow.title = t.active_window || "";
  } catch {
    // ignore when auth token missing
  }
}

async function refreshTools() {
  if (!els.toolsList) return;
  try {
    const tools = await api.listTools();
    els.toolsList.innerHTML = "";
    for (const t of tools) {
      const card = document.createElement("div");
      card.className = "card-item";
      const header = document.createElement("div");
      const name = document.createElement("strong");
      name.textContent = t.name + " ";
      const pill = document.createElement("span");
      pill.className = `tool-level-pill tool-l${t.permission_level}`;
      pill.textContent =
        t.permission_level === 1
          ? "L1 Auto"
          : t.permission_level === 2
          ? "L2 Approval"
          : "L3 Blocked";
      header.appendChild(name);
      header.appendChild(pill);
      const desc = document.createElement("div");
      desc.className = "hint-text";
      desc.textContent = t.description;
      card.appendChild(header);
      card.appendChild(desc);
      els.toolsList.appendChild(card);
    }
  } catch {
    // ignore
  }
}

async function refreshKnowledge() {
  if (!els.knowledgeList) return;
  try {
    const docs = await api.listKnowledge();
    els.knowledgeList.innerHTML = "";
    if (docs.length === 0) {
      els.knowledgeList.innerHTML = `<div class="hint-text">No documents indexed yet. Upload a file or click Sync Approved Docs.</div>`;
      return;
    }
    for (const d of docs) {
      const card = document.createElement("div");
      card.className = "card-item";
      const title = document.createElement("strong");
      title.textContent = d.file_name;
      const meta = document.createElement("div");
      meta.className = "hint-text";
      meta.textContent = `${d.chunk_count} chunks • ${d.embedding_model}`;
      const del = document.createElement("button");
      del.className = "btn-small";
      del.textContent = "Remove";
      del.onclick = async () => {
        await api.deleteKnowledge(d.id);
        await refreshKnowledge();
      };
      card.appendChild(title);
      card.appendChild(meta);
      card.appendChild(del);
      els.knowledgeList.appendChild(card);
    }
  } catch {
    // ignore
  }
}

if (els.ragUploadBtn) {
  els.ragUploadBtn.addEventListener("click", async () => {
    const file = els.ragFileInput?.files?.[0];
    if (!file) {
      alert("Select a file to upload and index first.");
      return;
    }
    try {
      els.ragUploadBtn.disabled = true;
      if (file.name.toLowerCase().endsWith(".pdf")) {
        const buf = await file.arrayBuffer();
        const bytes = new Uint8Array(buf);
        let binary = "";
        for (let i = 0; i < bytes.length; i++) {
          binary += String.fromCharCode(bytes[i]);
        }
        await api.uploadKnowledge({
          filename: file.name,
          content_base64: btoa(binary),
        });
      } else {
        const text = await file.text();
        await api.uploadKnowledge({
          filename: file.name,
          content_text: text,
        });
      }
      els.ragFileInput.value = "";
      await refreshKnowledge();
    } catch (err) {
      alert(`Upload failed: ${err.message}`);
    } finally {
      els.ragUploadBtn.disabled = false;
    }
  });
}

if (els.ragSyncBtn) {
  els.ragSyncBtn.addEventListener("click", async () => {
    try {
      els.ragSyncBtn.disabled = true;
      const res = await api.ingestKnowledge("");
      await refreshKnowledge();
      appendMessage(
        "assistant",
        `Knowledge sync complete: ${res.indexed_count} newly indexed, ${res.unchanged_count} unchanged.`,
        { meta: "Vector RAG" }
      );
    } catch (err) {
      alert(`Sync failed: ${err.message}`);
    } finally {
      els.ragSyncBtn.disabled = false;
    }
  });
}

if (els.ragSearchForm) {
  els.ragSearchForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    const query = (els.ragSearchInput.value || "").trim();
    if (!query) {
      await refreshKnowledge();
      return;
    }
    try {
      const matches = await api.searchKnowledge(query, 5);
      els.knowledgeList.innerHTML = "";
      if (matches.length === 0) {
        els.knowledgeList.innerHTML = `<div class="hint-text">No matching excerpts found for "${query}".</div>`;
        return;
      }
      for (const m of matches) {
        const card = document.createElement("div");
        card.className = "card-item";
        const title = document.createElement("strong");
        title.textContent = `${m.file_name} (#${m.chunk_index}) • score ${m.score}`;
        const snippet = document.createElement("div");
        snippet.className = "hint-text";
        snippet.textContent = m.content.slice(0, 260) + (m.content.length > 260 ? "..." : "");
        card.appendChild(title);
        card.appendChild(snippet);
        els.knowledgeList.appendChild(card);
      }
    } catch (err) {
      alert(`Search failed: ${err.message}`);
    }
  });
}

let _seenNotificationIds = new Set();

async function refreshOps() {
  if (!els.opsList) return;
  try {
    const [notifications, reminders, automations] = await Promise.all([
      api.listNotifications(false),
      api.listReminders(),
      api.listAutomations(),
    ]);

    const unread = notifications.filter((n) => !n.is_read);
    if (els.opsBadge) {
      if (unread.length > 0) {
        els.opsBadge.textContent = String(unread.length);
        els.opsBadge.classList.remove("hidden");
      } else {
        els.opsBadge.classList.add("hidden");
      }
    }

    for (const n of unread) {
      if (!_seenNotificationIds.has(n.id)) {
        _seenNotificationIds.add(n.id);
        if ("Notification" in window && Notification.permission === "granted") {
          new Notification(n.title, { body: n.message.slice(0, 140) });
        }
      }
    }

    els.opsList.innerHTML = "";

    for (const n of unread) {
      const card = document.createElement("div");
      card.className = "card-item active-conv";
      const t = document.createElement("strong");
      t.textContent = `🔔 ${n.title}`;
      const body = document.createElement("div");
      body.className = "hint-text";
      body.textContent = n.message;
      const btn = document.createElement("button");
      btn.className = "btn-small";
      btn.textContent = "Mark Read";
      btn.onclick = async () => {
        await api.markNotificationRead(n.id);
        await refreshOps();
      };
      card.appendChild(t);
      card.appendChild(body);
      card.appendChild(btn);
      els.opsList.appendChild(card);
    }

    for (const r of reminders) {
      const card = document.createElement("div");
      card.className = "card-item";
      const t = document.createElement("strong");
      t.textContent = `⏰ ${r.title} [${r.status}]`;
      const meta = document.createElement("div");
      meta.className = "hint-text";
      meta.textContent = `Due: ${r.due_at.slice(0, 19)}Z (${r.recurrence})`;
      const actions = document.createElement("div");
      actions.className = "card-actions";
      if (r.status !== "completed") {
        const doneBtn = document.createElement("button");
        doneBtn.className = "btn-success";
        doneBtn.textContent = "Complete";
        doneBtn.onclick = async () => {
          await api.completeReminder(r.id);
          await refreshOps();
        };
        actions.appendChild(doneBtn);
      }
      const delBtn = document.createElement("button");
      delBtn.className = "btn-small";
      delBtn.textContent = "Delete";
      delBtn.onclick = async () => {
        await api.deleteReminder(r.id);
        await refreshOps();
      };
      actions.appendChild(delBtn);
      card.appendChild(t);
      card.appendChild(meta);
      card.appendChild(actions);
      els.opsList.appendChild(card);
    }

    for (const j of automations) {
      const card = document.createElement("div");
      card.className = "card-item";
      const t = document.createElement("strong");
      t.textContent = `⚙️ ${j.name} (${j.job_type})`;
      const meta = document.createElement("div");
      meta.className = "hint-text";
      meta.textContent = `Every ${j.interval_minutes}m • Next: ${j.next_run_at.slice(0, 16)}Z`;
      const actions = document.createElement("div");
      actions.className = "card-actions";
      const runBtn = document.createElement("button");
      runBtn.className = "btn-small";
      runBtn.textContent = "Run Now";
      runBtn.onclick = async () => {
        await api.runAutomation(j.id);
        await refreshOps();
      };
      const delBtn = document.createElement("button");
      delBtn.className = "btn-small";
      delBtn.textContent = "Delete";
      delBtn.onclick = async () => {
        await api.deleteAutomation(j.id);
        await refreshOps();
      };
      actions.appendChild(runBtn);
      actions.appendChild(delBtn);
      card.appendChild(t);
      card.appendChild(meta);
      card.appendChild(actions);
      els.opsList.appendChild(card);
    }

    if (unread.length === 0 && reminders.length === 0 && automations.length === 0) {
      els.opsList.innerHTML = `<div class="hint-text">No active reminders, automations, or unread alerts.</div>`;
    }
  } catch {
    // ignore
  }
}

if (els.briefingBtn) {
  els.briefingBtn.addEventListener("click", async () => {
    try {
      els.briefingBtn.disabled = true;
      const b = await api.briefing();
      appendMessage("assistant", b.summary, { meta: "Tactical Briefing" });
      if (els.autoSpeak.checked && b.summary) {
        voice.speak(b.summary);
      }
    } catch (err) {
      appendMessage("assistant", `Briefing failed: ${err.message}`, { meta: "Error" });
    } finally {
      els.briefingBtn.disabled = false;
    }
  });
}

if (els.reminderForm) {
  els.reminderForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    const title = (els.reminderTitle.value || "").trim();
    const mins = parseInt(els.reminderMinutes.value || "15", 10);
    const recurrence = els.reminderRecurrence.value || "none";
    if (!title) return;
    const due = new Date(Date.now() + Math.max(1, mins) * 60000).toISOString();
    try {
      await api.createReminder({ title, due_at: due, recurrence });
      els.reminderTitle.value = "";
      if ("Notification" in window && Notification.permission === "default") {
        Notification.requestPermission().catch(() => {});
      }
      await refreshOps();
    } catch (err) {
      alert(`Failed to create reminder: ${err.message}`);
    }
  });
}

if (els.addBriefingJobBtn) {
  els.addBriefingJobBtn.addEventListener("click", async () => {
    try {
      await api.createAutomation({
        name: "Daily Tactical Briefing",
        job_type: "daily_briefing",
        interval_minutes: 1440,
      });
      await refreshOps();
    } catch (err) {
      alert(`Failed: ${err.message}`);
    }
  });
}

if (els.addRagSyncJobBtn) {
  els.addRagSyncJobBtn.addEventListener("click", async () => {
    try {
      await api.createAutomation({
        name: "Auto Knowledge Sync",
        job_type: "knowledge_sync",
        interval_minutes: 60,
      });
      await refreshOps();
    } catch (err) {
      alert(`Failed: ${err.message}`);
    }
  });
}

async function refreshAudit() {
  if (!els.auditList) return;
  try {
    const logs = await api.listAudit();
    els.auditList.innerHTML = "";
    if (logs.length === 0) {
      els.auditList.innerHTML = `<div class="hint-text">No audit entries recorded yet.</div>`;
      return;
    }
    for (const entry of logs) {
      const card = document.createElement("div");
      card.className = "card-item";
      const header = document.createElement("div");
      const title = document.createElement("strong");
      title.textContent = `${entry.tool_name || entry.action} `;
      const badge = document.createElement("span");
      const pillCls =
        entry.decision === "denied"
          ? "tool-l3"
          : entry.decision === "approval_required"
          ? "tool-l2"
          : "tool-l1";
      badge.className = `tool-level-pill ${pillCls}`;
      badge.textContent = `${entry.decision}/${entry.outcome}`;
      header.appendChild(title);
      header.appendChild(badge);
      const meta = document.createElement("div");
      meta.className = "hint-text";
      meta.textContent = `${entry.timestamp.slice(0, 19)}Z • ${entry.actor}${
        entry.details ? " • " + entry.details : ""
      }`;
      card.appendChild(header);
      card.appendChild(meta);
      els.auditList.appendChild(card);
    }
  } catch {
    // ignore
  }
}

if (els.refreshAuditBtn) {
  els.refreshAuditBtn.addEventListener("click", () => refreshAudit());
}

document.querySelectorAll(".mobile-view-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document
      .querySelectorAll(".mobile-view-btn")
      .forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    const view = btn.dataset.view;
    els.leftSidebar.classList.toggle("mobile-open", view === "hud");
    els.rightSidebar.classList.toggle("mobile-open", view === "panels");
    if (els.chatPanel) {
      els.chatPanel.classList.toggle("mobile-hidden", view !== "chat");
    }
  });
});

function connectLiveEvents() {
  if (!("EventSource" in window) || getApiToken()) return;
  try {
    const es = new EventSource("/api/events");
    let firstMessage = true;
    es.onmessage = (evt) => {
      try {
        const data = JSON.parse(evt.data || "{}");
        if (els.tasksBadge && typeof data.active_tasks_count === "number") {
          els.tasksBadge.textContent = String(data.active_tasks_count);
          els.tasksBadge.classList.toggle("hidden", data.active_tasks_count === 0);
        }
        if (els.approvalBadge && typeof data.pending_approvals === "number") {
          els.approvalBadge.textContent = String(data.pending_approvals);
          els.approvalBadge.classList.toggle("hidden", data.pending_approvals === 0);
        }
      } catch {
        // ignore parse errors on keepalive
      }
      if (firstMessage) {
        firstMessage = false;
        return;
      }
      refreshOps();
      refreshApprovals();
      refreshTasks();
    };
  } catch {
    // fallback polling remains active
  }
}

async function refreshDevProjects() {
  if (!els.devProjectSelect) return;
  try {
    const projects = await api.listProjects();
    const prev = els.devProjectSelect.value;
    els.devProjectSelect.innerHTML = "";
    if (projects.length === 0) {
      const opt = document.createElement("option");
      opt.value = "";
      opt.textContent = "No projects yet — create one above";
      els.devProjectSelect.appendChild(opt);
      els.devStatePanel.innerHTML = `<div class="hint-text">Create a workspace project to start autonomous builds and testing.</div>`;
      return;
    }
    for (const p of projects) {
      const opt = document.createElement("option");
      opt.value = p.id;
      opt.textContent = `${p.name} (${p.autonomy_mode === "authorized_workspace" ? "Autonomous" : "Manual"})`;
      els.devProjectSelect.appendChild(opt);
    }
    if (prev && projects.some((p) => p.id === prev)) {
      els.devProjectSelect.value = prev;
    }
    await refreshSelectedProjectState();
  } catch {
    // ignore
  }
}

async function refreshSelectedProjectState() {
  const pid = els.devProjectSelect?.value;
  if (!pid || !els.devStatePanel) return;
  try {
    const [details, iso] = await Promise.all([
      api.getProjectDetails(pid),
      api.executionStatus().catch(() => null),
    ]);
    const p = details.project;
    const tree = details.tree || [];
    const runs = details.runs || [];

    els.devStatePanel.innerHTML = "";

    const projCard = document.createElement("div");
    projCard.className = "card-item";
    const pTitle = document.createElement("strong");
    pTitle.textContent = `📁 ${p.name} • ${p.autonomy_mode === "authorized_workspace" ? "Authorized Workspace" : "Manual Approval"}`;
    const pMeta = document.createElement("div");
    pMeta.className = "hint-text";
    pMeta.textContent = `${p.private_local_only ? "Private Local-Only" : "Cloud Eligible"} • Last Tests: ${p.last_test_status || "not run"}`;
    projCard.appendChild(pTitle);
    projCard.appendChild(pMeta);
    if (iso) {
      const isoEl = document.createElement("div");
      isoEl.className = "hint-text";
      isoEl.textContent = iso.isolated
        ? `Isolation: ${iso.backend} (network blocked, RAM=${iso.limits?.memory_limit_mb || 512}MB)`
        : "Execution Boundary: Host Approval Required (Win32 Job limits active; no container isolation)";
      projCard.appendChild(isoEl);
    }
    els.devStatePanel.appendChild(projCard);

    if (runs.length > 0) {
      const latest = runs[0];
      const runCard = document.createElement("div");
      runCard.className = "card-item";
      const rTitle = document.createElement("strong");
      rTitle.textContent = `Build: ${latest.status.toUpperCase()} (${latest.phase} • ${latest.progress || 0}%)`;
      const rMeta = document.createElement("div");
      rMeta.className = "hint-text";
      const tr = latest.test_results
        ? `passed=${latest.test_results.passed || 0}, failed=${latest.test_results.failed || 0}`
        : "not run";
      rMeta.textContent = `Debug retries: ${latest.debug_attempts} • Files: ${(latest.files_modified || []).length} • Cmds: ${(latest.commands_executed || []).length} • Tests: ${tr} • App Startup: ${latest.app_verified ? "verified" : "unverified"}`;
      runCard.appendChild(rTitle);
      runCard.appendChild(rMeta);
      if (["queued", "running", "waiting_for_approval", "cancelling"].includes(latest.status)) {
        const cancelBtn = document.createElement("button");
        cancelBtn.type = "button";
        cancelBtn.className = "btn-small";
        cancelBtn.textContent = "Cancel Build";
        cancelBtn.onclick = async () => {
          await api.cancelDevRun(latest.id);
          await refreshSelectedProjectState();
          await refreshTasks();
        };
        runCard.appendChild(cancelBtn);
      }
      if (latest.plan && latest.plan.length > 0) {
        const planEl = document.createElement("div");
        planEl.className = "hint-text";
        planEl.textContent = `Plan: ${latest.plan.join(" → ")}`;
        runCard.appendChild(planEl);
      }
      if (latest.files_modified && latest.files_modified.length > 0) {
        const filesEl = document.createElement("div");
        filesEl.className = "hint-text";
        filesEl.textContent = `Modified: ${latest.files_modified.join(", ")}`;
        runCard.appendChild(filesEl);
      }
      if (latest.errors && latest.errors.length > 0) {
        const errEl = document.createElement("div");
        errEl.className = "hint-text";
        errEl.textContent = `Errors: ${latest.errors[latest.errors.length - 1].slice(0, 220)}`;
        runCard.appendChild(errEl);
      }
      if (latest.summary) {
        const sumEl = document.createElement("div");
        sumEl.className = "hint-text";
        sumEl.textContent = latest.summary.slice(0, 300);
        runCard.appendChild(sumEl);
      }
      els.devStatePanel.appendChild(runCard);
    }

    if (tree.length > 0) {
      const treeCard = document.createElement("div");
      treeCard.className = "card-item";
      const tTitle = document.createElement("strong");
      tTitle.textContent = `Workspace Files (${tree.length})`;
      const tList = document.createElement("div");
      tList.className = "hint-text";
      tList.textContent = tree.slice(0, 25).map((e) => e.path).join(", ");
      treeCard.appendChild(tTitle);
      treeCard.appendChild(tList);
      els.devStatePanel.appendChild(treeCard);
    }
  } catch {
    // ignore
  }
}

if (els.createProjectForm) {
  els.createProjectForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    const name = (els.newProjectName.value || "").trim();
    if (!name) return;
    try {
      const proj = await api.createProject({
        name,
        autonomy_mode: els.newProjectAuto?.checked ? "authorized_workspace" : "manual",
        private_local_only: Boolean(els.newProjectPrivate?.checked),
      });
      els.newProjectName.value = "";
      await refreshDevProjects();
      els.devProjectSelect.value = proj.id;
      await refreshSelectedProjectState();
    } catch (err) {
      alert(`Project creation failed: ${err.message}`);
    }
  });
}

if (els.devProjectSelect) {
  els.devProjectSelect.addEventListener("change", () => refreshSelectedProjectState());
}

if (els.toggleAutonomyBtn) {
  els.toggleAutonomyBtn.addEventListener("click", async () => {
    const pid = els.devProjectSelect?.value;
    if (!pid) return;
    try {
      const details = await api.getProjectDetails(pid);
      const nextMode =
        details.project.autonomy_mode === "authorized_workspace"
          ? "manual"
          : "authorized_workspace";
      await api.updateProject(pid, { autonomy_mode: nextMode });
      await refreshDevProjects();
    } catch (err) {
      alert(`Failed to update autonomy mode: ${err.message}`);
    }
  });
}

if (els.developForm) {
  els.developForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    const pid = els.devProjectSelect?.value;
    const goal = (els.developGoal.value || "").trim();
    if (!pid || !goal) {
      alert("Select or create a project first.");
      return;
    }
    try {
      els.developBtn.disabled = true;
      els.developBtn.textContent = "Queued (Polling Progress)...";
      setAssistantStatus("executing", "Building Project...");
      let run = await api.developProject(pid, { goal, conversation_id: state.conversationId });
      await refreshSelectedProjectState();

      // Poll durable background DevRun independently of HTTP timeout
      while (["queued", "running", "cancelling"].includes(run.status)) {
        await new Promise((r) => setTimeout(r, 1200));
        run = await api.getDevRun(run.id);
        els.developBtn.textContent = `Running (${run.phase} • ${run.progress || 0}%)...`;
        await Promise.allSettled([refreshSelectedProjectState(), refreshApprovals(), refreshTasks()]);
      }

      appendMessage("assistant", run.summary || `Dev run finished: ${run.status}`, {
        meta: `Dev Engine • ${run.status}`,
        plan: run.plan,
      });
      setAssistantStatus(
        run.status === "completed" ? "completed" : run.status === "waiting_for_approval" ? "waiting" : "failed",
        run.status
      );
      await Promise.allSettled([
        refreshSelectedProjectState(),
        refreshTasks(),
        refreshApprovals(),
        refreshAudit(),
      ]);
    } catch (err) {
      setAssistantStatus("failed", "Build Error");
      alert(`Development run error: ${err.message}`);
    } finally {
      els.developBtn.disabled = false;
      els.developBtn.textContent = "Run Autonomous Build";
    }
  });
}

// Initial load & periodic health polling
async function init() {
  await Promise.allSettled([
    refreshHealth(),
    refreshTelemetry(),
    refreshTools(),
    refreshConversations(),
    refreshApprovals(),
    refreshTasks(),
    refreshMemories(),
    refreshKnowledge(),
    refreshOps(),
    refreshAudit(),
    refreshDevProjects(),
  ]);
  if (state.conversationId) {
    loadConversation(state.conversationId).catch(() => {
      state.conversationId = null;
      sessionStorage.removeItem(CONV_STORAGE_KEY);
    });
  }
  connectLiveEvents();
  setInterval(() => {
    if (!document.hidden) refreshHealth();
  }, 30000);
  setInterval(() => {
    if (!document.hidden) refreshTelemetry();
  }, 10000);
  setInterval(() => {
    if (!document.hidden) refreshOps();
  }, 20000);
}

init();
