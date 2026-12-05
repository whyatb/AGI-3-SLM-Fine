"use strict";
import { ChatHistory, getJson, modelContext } from "./history.js";
import { formatAssistantResponse } from "./formatting.js";

let currentChat = { id: crypto.randomUUID(), messages: [] };
let activeRequest = null;
let connected = false;
let modelAvailable = false;
let activeModelId = "baseline"; // the one model this server runs, from /api/models
const MODEL_LABELS = { baseline: "QWEN 3.5 · BASELINE", "fine-tuned": "QWEN 3.5 · FINE-TUNED" };
const MODEL_DESCRIPTIONS = { baseline: "Original released model", "fine-tuned": "LoRA fine-tuned for ChatEMT" };
let serverBusy = false;
let loadingChat = false;
let statusRequestPending = false;
let lastModelsCheck = 0;
let navigationVersion = 0;
let followLatest = true;
let lastScrollTop = 0;
const dirtyChats = new Set();
const messageViews = new Map();

const elements = {
  form: document.getElementById("chat-form"), input: document.getElementById("message-input"),
  send: document.getElementById("send-button"), stop: document.getElementById("stop-button"),
  newChat: document.getElementById("new-chat"), messages: document.getElementById("messages"),
  empty: document.getElementById("empty-state"), scroll: document.getElementById("conversation-scroll"),
  status: document.getElementById("runtime-status"), statusText: document.getElementById("status-text"),
  error: document.getElementById("error-banner"), timing: document.getElementById("response-timing"),
  jump: document.getElementById("jump-to-latest"),
  theme: document.getElementById("theme-toggle"), themeIcon: document.getElementById("theme-icon"),
  themeLabel: document.getElementById("theme-label"), sidebar: document.querySelector(".sidebar"),
  historyToggle: document.getElementById("history-toggle"), list: document.getElementById("chat-list"),
  historyEmpty: document.getElementById("history-empty"), save: document.getElementById("save-chat"),
};
const history = new ChatHistory(() => { renderHistory(); updateControls(); });

function showError(message) {
  elements.error.textContent = message;
  elements.error.hidden = !message;
}
function setStatus(text, state = "ready") {
  elements.statusText.textContent = text;
  elements.status.dataset.state = state;
}
function updateControls() {
  elements.send.disabled = loadingChat || !connected || !modelAvailable || serverBusy || Boolean(activeRequest) || !elements.input.value.trim();
  elements.input.disabled = loadingChat;
  elements.stop.hidden = !activeRequest;
  elements.stop.disabled = Boolean(activeRequest?.cancelRequested);
  elements.stop.lastChild.textContent = activeRequest?.cancelRequested ? " Stopping…" : " Stop";
  elements.form.setAttribute("aria-busy", activeRequest ? "true" : "false");
  const writingHere = activeRequest?.chat.id === currentChat.id;
  elements.save.textContent = history.pending ? "Saving…" : writingHere ? "Writing…" : dirtyChats.has(currentChat.id) ? "Save" : "Saved";
  elements.save.disabled = Boolean(activeRequest) || loadingChat || history.pending > 0 || !dirtyChats.has(currentChat.id);
  for (const view of messageViews.values()) view.remove.disabled = Boolean(activeRequest) || loadingChat || history.pending > 0 || !history.revisions.has(currentChat.id);
  for (const button of elements.list.querySelectorAll(".chat-delete")) button.disabled = history.pending > 0 || loadingChat || activeRequest?.chat.id === button.dataset.chatId;
}
function rememberChat(id) {
  try {
    if (id) localStorage.setItem("chatemt-current-chat", id);
    else localStorage.removeItem("chatemt-current-chat");
  } catch { }
}
function markDirty(chat) {
  dirtyChats.add(chat.id);
  updateControls();
}
async function saveChat(chat) {
  if (!chat.messages.length && !history.revisions.has(chat.id)) return;
  try {
    await history.save(chat);
    dirtyChats.delete(chat.id);
    if (currentChat.id === chat.id) rememberChat(chat.id);
    updateControls();
  } catch (error) {
    showError(`Chat not saved: ${error.message}`);
    throw error;
  }
}
function renderHistory() {
  elements.list.replaceChildren();
  elements.historyEmpty.hidden = history.chats.length > 0;
  for (const chat of history.chats) {
    const row = document.createElement("div");
    row.className = `chat-row${chat.id === currentChat.id ? " selected" : ""}`;
    const open = document.createElement("button");
    open.type = "button";
    open.className = "chat-open";
    open.title = chat.title;
    if (chat.id === currentChat.id) open.setAttribute("aria-current", "true");
    const title = document.createElement("span");
    title.textContent = chat.title;
    const date = document.createElement("small");
    date.textContent = new Date(chat.updated_at).toLocaleString([], { month: "short", day: "numeric", hour: "numeric", minute: "2-digit" });
    open.append(title, date);
    open.addEventListener("click", () => { void openChat(chat.id); });
    const remove = document.createElement("button");
    remove.type = "button";
    remove.className = "chat-delete";
    remove.dataset.chatId = chat.id;
    remove.textContent = "×";
    remove.title = "Delete chat";
    remove.setAttribute("aria-label", `Delete chat: ${chat.title}`);
    remove.disabled = history.pending > 0 || loadingChat || activeRequest?.chat.id === chat.id;
    remove.addEventListener("click", () => { void deleteChat(chat.id, chat.title); });
    row.append(open, remove);
    elements.list.append(row);
  }
}
function closeHistory() {
  elements.sidebar.classList.remove("history-open");
  elements.historyToggle.setAttribute("aria-expanded", "false");
}
function scrollToLatest(force = false) {
  if (force) followLatest = true;
  if (followLatest) {
    elements.scroll.scrollTop = elements.scroll.scrollHeight;
    lastScrollTop = elements.scroll.scrollTop;
  }
  updateJump();
}
function updateJump() {
  const distance = elements.scroll.scrollHeight - elements.scroll.clientHeight - elements.scroll.scrollTop;
  elements.jump.hidden = followLatest || distance < 48;
}
function appendMessage(message) {
  const article = document.createElement("article");
  article.className = `message ${message.role}`;
  const heading = document.createElement("div");
  heading.className = "message-heading";
  const label = document.createElement("span");
  label.className = "message-label";
  // Answers saved before model_id was recorded came from the baseline.
  label.textContent = message.role === "user" ? "YOU" : MODEL_LABELS[message.model_id] || MODEL_LABELS.baseline;
  const remove = document.createElement("button");
  remove.type = "button";
  remove.className = "message-delete";
  remove.textContent = "×";
  remove.title = "Delete message";
  remove.setAttribute("aria-label", `Delete ${message.role === "user" ? "user" : "model"} message`);
  remove.addEventListener("click", () => { void deleteMessage(message.id); });
  heading.append(label, remove);
  const content = document.createElement("div");
  content.className = "message-content";
  const meta = document.createElement("div");
  meta.className = "message-meta";
  article.append(heading, content, meta);
  elements.messages.append(article);
  const view = { article, content, meta, remove };
  messageViews.set(message.id, view);
  displayMessage(message);
  return view;
}
function displayMessage(message) {
  const view = messageViews.get(message.id);
  if (!view) return;
  view.content.classList.remove("pending", "formatted");
  view.meta.classList.remove("warning");
  view.meta.textContent = "";
  if (message.role === "assistant" && message.content && message.status !== "pending") formatAssistantResponse(view.content, message.content);
  else view.content.textContent = message.content || (message.status === "pending" ? "Waiting for the model…" : "No response was saved.");
  if (message.status === "pending") view.content.classList.add("pending");
  if (message.status === "stopped" || message.status === "error") {
    view.meta.textContent = `${message.status === "stopped" ? "Stopped" : "Incomplete"} · not included in future model context`;
    view.meta.classList.add("warning");
  } else if (message.role === "assistant" && message.finish_reason === "length") {
    view.meta.textContent = "Response length limit reached. You can ask to continue.";
    view.meta.classList.add("warning");
  } else if (message.elapsed_seconds != null) view.meta.textContent = `${message.elapsed_seconds.toFixed(1)} s`;
}
function renderChat(preserveScroll = false) {
  const oldTop = elements.scroll.scrollTop;
  elements.messages.replaceChildren();
  messageViews.clear();
  for (const message of currentChat.messages) appendMessage(message);
  elements.empty.hidden = currentChat.messages.length > 0;
  elements.timing.textContent = "";
  const lastReply = [...currentChat.messages].reverse().find(message => message.role === "assistant" && message.elapsed_seconds != null);
  if (lastReply) elements.timing.textContent = `Last response ${lastReply.elapsed_seconds.toFixed(1)} s`;
  if (preserveScroll) {
    followLatest = false;
    elements.scroll.scrollTop = oldTop;
    lastScrollTop = elements.scroll.scrollTop;
    updateJump();
  } else scrollToLatest(true);
  renderHistory();
  updateControls();
}
async function openChat(id) {
  const reloading = id === currentChat.id;
  if (reloading && activeRequest) { closeHistory(); return; }
  if (reloading && !dirtyChats.has(id) && history.chats.find(chat => chat.id === id)?.revision === history.revisions.get(id)) { closeHistory(); return; }
  if (reloading && dirtyChats.has(id)) {
    if (!window.confirm("Reload the saved version? Unsaved changes in this window will be discarded.")) return;
    dirtyChats.delete(id);
  }
  const navigation = ++navigationVersion;
  if (!reloading && dirtyChats.has(currentChat.id) && !activeRequest) {
    try { await saveChat(currentChat); } catch { return; }
  }
  if (navigation !== navigationVersion) return;
  stopGeneration();
  loadingChat = true;
  updateControls();
  try {
    let chat;
    if (activeRequest?.chat.id === id) chat = activeRequest.chat;
    else chat = await history.read(id);
    if (navigation !== navigationVersion) return;
    if (activeRequest?.chat.id === id) chat = activeRequest.chat;
    else if (chat.messages.some(message => message.status === "pending")) {
      // A page closed during generation left a saved pending placeholder.
      // Wait for any final save from this window before marking it interrupted.
      await history.tail;
      chat = await history.read(id);
      for (const message of chat.messages) if (message.status === "pending") message.status = "stopped";
      markDirty(chat);
      await saveChat(chat);
    }
    if (navigation !== navigationVersion) return;
    currentChat = chat;
    rememberChat(id);
    showError("");
    renderChat();
    closeHistory();
  } catch (error) {
    showError(error.message);
    if (error.status === 404) void history.refresh().catch(() => {});
  } finally {
    if (navigation === navigationVersion) { loadingChat = false; updateControls(); }
  }
}
async function newChat() {
  if (dirtyChats.has(currentChat.id) && !activeRequest) {
    try { await saveChat(currentChat); } catch { return; }
  }
  navigationVersion += 1;
  stopGeneration();
  currentChat = { id: crypto.randomUUID(), messages: [] };
  loadingChat = false;
  followLatest = true;
  lastScrollTop = 0;
  rememberChat(null);
  elements.input.value = "";
  elements.input.style.height = "";
  showError("");
  renderChat();
  closeHistory();
  elements.input.focus({ preventScroll: true });
}
async function deleteMessage(id) {
  if (activeRequest || loadingChat || history.pending) return;
  if (!window.confirm("Delete this message? It will no longer be used in future replies.")) return;
  const chatId = currentChat.id;
  try {
    const chat = await history.removeMessage(chatId, id);
    if (currentChat.id === chatId) { currentChat = chat; renderChat(true); }
    dirtyChats.delete(chatId);
    showError("");
  } catch (error) { showError(error.message); }
}
async function deleteChat(id, title) {
  if (activeRequest?.chat.id === id || loadingChat || history.pending) return;
  if (!window.confirm(`Delete the saved chat “${title}” and all its messages?`)) return;
  try {
    await history.removeChat(id);
    dirtyChats.delete(id);
    if (currentChat.id === id) {
      currentChat = { id: crypto.randomUUID(), messages: [] };
      rememberChat(null);
      renderChat();
    }
    showError("");
  } catch (error) { showError(error.message); }
}
async function loadModels() {
  lastModelsCheck = Date.now();
  const data = await getJson("/api/models");
  const active = data.models.find(model => model.available);
  modelAvailable = Boolean(active);
  activeModelId = active ? active.id : "baseline";
  for (const input of document.querySelectorAll('input[name="model"]')) {
    const entry = data.models.find(model => model.id === input.value);
    input.checked = input.value === activeModelId;
    input.disabled = !entry?.available;
    input.closest(".model-choice")?.classList.toggle("unavailable", !entry?.available);
    const description = document.getElementById(`${input.value}-description`);
    if (description) description.textContent = entry?.available ? MODEL_DESCRIPTIONS[input.value] : entry?.reason || "Not available";
  }
  if (!modelAvailable) showError(data.models.find(model => model.id === "baseline")?.reason || "The local model is not installed.");
}
async function refreshStatus() {
  if (statusRequestPending) return;
  statusRequestPending = true;
  try {
    const status = await getJson("/api/status");
    connected = true;
    serverBusy = ["loading", "generating", "cancelling"].includes(status.state);
    if (!activeRequest) {
      const labels = { ready: "Ready", not_loaded: "Ready", loading: "Loading model…", generating: "Writing…", cancelling: "Stopping…", unavailable: "Model unavailable", error: "Model needs attention" };
      setStatus(labels[status.state] || "Ready", status.state);
    } else if (activeRequest.cancelRequested) setStatus("Stopping…", "cancelling");
    else if (status.state === "loading") setStatus("Loading model…", "loading");
    if (!modelAvailable && Date.now() - lastModelsCheck > 15000) {
      try { await loadModels(); } catch { }
    }
  } catch {
    connected = false;
    if (!activeRequest) setStatus("Unable to reach ChatEMT. Start the local server, then refresh.", "error");
  } finally {
    statusRequestPending = false;
    updateControls();
  }
}
async function sendCancellation(request) {
  if (!request.started) return;
  try {
    await getJson("/api/cancel", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ request_id: request.id }) });
  } catch (error) { showError(`Could not confirm cancellation: ${error.message}`); }
}
function stopGeneration() {
  if (!activeRequest || activeRequest.cancelRequested) return;
  activeRequest.cancelRequested = true;
  setStatus("Stopping…", "cancelling");
  void sendCancellation(activeRequest);
  updateControls();
}
function handleEvent(event, request) {
  if (event.type === "start") {
    request.started = true;
    if (request.cancelRequested) void sendCancellation(request);
    else setStatus("Writing…", "generating");
    return;
  }
  if (event.type === "error") throw new Error(event.message || "The model could not generate a response.");
  if (event.type === "token") {
    request.answer.content += event.text || "";
    markDirty(request.chat);
    if (currentChat.id === request.chat.id) {
      const view = messageViews.get(request.answer.id);
      if (view) {
        view.content.classList.remove("pending");
        view.content.textContent = request.answer.content;
        scrollToLatest();
      }
    }
  }
  if (event.type === "complete") {
    request.completed = true;
    request.answer.content = typeof event.text === "string" ? event.text : request.answer.content;
    const stopped = event.stopped || request.cancelRequested || event.finish_reason === "cancelled";
    request.answer.status = stopped ? "stopped" : request.answer.content.trim() ? "complete" : "error";
    request.answer.finish_reason = event.finish_reason || (stopped ? "cancelled" : "stop");
    request.answer.elapsed_seconds = Number.isFinite(event.elapsed_seconds) ? event.elapsed_seconds : null;
    request.answer.system_prompt_version = typeof event.system_prompt_version === "string" ? event.system_prompt_version : null;
    request.answer.scope_prompt_version = typeof event.scope_prompt_version === "string" ? event.scope_prompt_version : null;
    request.answer.scope = ["medical", "other"].includes(event.scope) ? event.scope : null;
    request.answer.response_source = ["model", "scope_filter"].includes(event.response_source) ? event.response_source : null;
    markDirty(request.chat);
    if (currentChat.id === request.chat.id) {
      elements.timing.textContent = request.answer.elapsed_seconds != null ? `Last response ${request.answer.elapsed_seconds.toFixed(1)} s` : "";
      scrollToLatest();
    }
  }
}
async function readResponse(response, request) {
  if (!response.body) throw new Error("This browser could not read the response stream.");
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  try {
    while (true) {
      const { value, done } = await reader.read();
      buffer += decoder.decode(value, { stream: !done });
      const lines = buffer.split("\n");
      buffer = lines.pop();
      for (const line of lines) if (line.trim()) handleEvent(JSON.parse(line), request);
      if (done) break;
    }
    if (buffer.trim()) handleEvent(JSON.parse(buffer), request);
  } finally { reader.releaseLock(); }
}
async function submitMessage(event) {
  event.preventDefault();
  const prompt = elements.input.value.trim();
  if (!prompt || activeRequest || loadingChat || serverBusy || !connected || !modelAvailable) return;
  showError("");
  followLatest = true;
  const chat = currentChat;
  const context = modelContext(chat.messages);
  const question = { id: crypto.randomUUID(), role: "user", content: prompt, status: "complete", reply_to: null };
  const answer = { id: crypto.randomUUID(), role: "assistant", content: "", status: "pending", reply_to: question.id, elapsed_seconds: null, finish_reason: null, model_id: activeModelId };
  chat.messages.push(question, answer);
  const request = { id: crypto.randomUUID(), chat, question, answer, cancelRequested: false, completed: false, started: false };
  activeRequest = request;
  markDirty(chat);
  appendMessage(question);
  appendMessage(answer);
  elements.empty.hidden = true;
  elements.input.value = "";
  elements.input.style.height = "";
  scrollToLatest(true);
  updateControls();
  setStatus("Preparing your message…", "generating");
  try {
    // Save the question before inference, so a refresh cannot silently lose it.
    await saveChat(chat);
    if (request.cancelRequested) {
      answer.status = "stopped";
      answer.finish_reason = "cancelled";
      request.completed = true;
    } else {
      request.started = true;
      const response = await fetch("/api/chat", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ request_id: request.id, model_id: activeModelId, messages: [...context, { role: "user", content: prompt }] }),
      });
      if (!response.ok) {
        let body;
        try { body = await response.json(); } catch { body = {}; }
        const detail = Array.isArray(body.detail) ? body.detail.map(item => item.msg).join(". ") : body.detail;
        throw new Error(detail || `The server returned HTTP ${response.status}.`);
      }
      await readResponse(response, request);
      if (!request.completed) throw new Error("The response ended unexpectedly.");
    }
  } catch (error) {
    await sendCancellation(request);
    answer.status = "error";
    markDirty(chat);
    showError(error.message || "The request failed.");
  } finally {
    markDirty(chat);
    try { await saveChat(chat); } catch { /* Save button remains available for retry. */ }
    if (activeRequest === request) activeRequest = null;
    if (currentChat.id === chat.id) {
      try { displayMessage(answer); scrollToLatest(); }
      catch { showError("The reply could not be formatted. Reopen this chat to read the saved text."); }
    }
    renderHistory();
    await refreshStatus();
    updateControls();
    if (currentChat.id === chat.id && followLatest) elements.input.focus({ preventScroll: true });
  }
}

// Respect a reader who scrolls upward while text is arriving.
elements.scroll.addEventListener("scroll", () => {
  const distance = elements.scroll.scrollHeight - elements.scroll.clientHeight - elements.scroll.scrollTop;
  if (elements.scroll.scrollTop < lastScrollTop - 2) followLatest = false;
  else if (distance <= 4) followLatest = true;
  lastScrollTop = elements.scroll.scrollTop;
  updateJump();
}, { passive: true });
elements.scroll.addEventListener("wheel", event => { if (event.deltaY < 0) followLatest = false; }, { passive: true });
elements.scroll.addEventListener("keydown", event => { if (["ArrowUp", "PageUp", "Home"].includes(event.key)) followLatest = false; });
elements.jump.addEventListener("click", () => scrollToLatest(true));

function applyTheme(theme) {
  // Migrate old palette names to the new two-mode choice.
  const selected = ["light", "ivory"].includes(theme) ? "light" : "dark";
  document.documentElement.dataset.theme = selected;
  document.querySelector('meta[name="color-scheme"]').content = selected;
  elements.themeIcon.textContent = selected === "dark" ? "☀" : "☾";
  elements.themeLabel.textContent = selected === "dark" ? "Light mode" : "Dark mode";
  elements.theme.setAttribute("aria-label", `Switch to ${selected === "dark" ? "light" : "dark"} mode`);
  try { localStorage.setItem("chatemt-theme", selected); } catch { }
}
let savedTheme = "dark";
try { savedTheme = localStorage.getItem("chatemt-theme") || "dark"; } catch { }
applyTheme(new URLSearchParams(window.location.search).get("theme") || savedTheme);
elements.theme.addEventListener("click", () => applyTheme(document.documentElement.dataset.theme === "dark" ? "light" : "dark"));
elements.form.addEventListener("submit", submitMessage);
elements.stop.addEventListener("click", stopGeneration);
elements.newChat.addEventListener("click", () => { void newChat(); });
elements.save.addEventListener("click", () => { void saveChat(currentChat).catch(() => {}); });
elements.historyToggle.addEventListener("click", () => {
  const open = elements.sidebar.classList.toggle("history-open");
  elements.historyToggle.setAttribute("aria-expanded", String(open));
  if (open) void history.refresh().catch(error => showError(error.message));
});
document.addEventListener("click", event => { if (!event.target.closest(".sidebar")) closeHistory(); });
document.addEventListener("keydown", event => { if (event.key === "Escape") closeHistory(); });
elements.input.addEventListener("input", () => {
  elements.input.style.height = "auto";
  elements.input.style.height = `${Math.min(elements.input.scrollHeight, 180)}px`;
  updateControls();
});
elements.input.addEventListener("keydown", event => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    if (!elements.send.disabled) elements.form.requestSubmit();
  }
});

async function initialize() {
  loadingChat = true;
  updateControls();
  try {
    await history.refresh();
    let lastId;
    try { lastId = localStorage.getItem("chatemt-current-chat"); } catch { }
    if (lastId && history.chats.some(chat => chat.id === lastId)) {
      loadingChat = false;
      await openChat(lastId);
    }
  } catch (error) { showError(`Saved chats could not be loaded: ${error.message}`); }
  finally { loadingChat = false; updateControls(); }
  try { await loadModels(); } catch { showError("Unable to load model information. Start the local ChatEMT server, then refresh."); }
  await refreshStatus();
  window.setInterval(() => { if (!document.hidden) void refreshStatus(); }, 3000);
  window.setInterval(() => { if (!document.hidden && !history.pending) void history.refresh().catch(() => {}); }, 15000);
}
void initialize();
