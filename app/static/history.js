"use strict";

// Retain only coherent completed exchanges for inference. A deleted prompt,
// deleted answer, interrupted reply, or orphan response never goes to Qwen.
export function modelContext(messages) {
  const context = [];
  for (const message of messages) {
    if (message.role !== "user") continue;
    const reply = messages.find(item => item.role === "assistant" && item.reply_to === message.id && item.status === "complete" && item.content.trim());
    if (reply) context.push({ role: "user", content: message.content }, { role: "assistant", content: reply.content });
  }
  return context;
}

export async function getJson(url, options = {}) {
  const response = await fetch(url, { ...options, signal: AbortSignal.timeout(10000) });
  let body;
  try { body = await response.json(); } catch { body = { detail: "The server returned an unreadable response." }; }
  if (!response.ok) {
    const detail = Array.isArray(body.detail) ? body.detail.map(item => item.msg).join(". ") : body.detail;
    const error = new Error(detail || "The local server could not complete this request.");
    error.status = response.status;
    throw error;
  }
  return body;
}

// File writes are serialized. A revision prevents a stale browser tab from
// overwriting a newer edit or bringing back a deleted conversation.
export class ChatHistory {
  constructor(onChange) {
    this.chats = [];
    this.revisions = new Map();
    this.deleted = new Set();
    this.pending = 0;
    this.tail = Promise.resolve();
    this.epoch = 0;
    this.onChange = onChange;
  }

  update(chat) {
    this.epoch += 1;
    const { id, title, created_at, updated_at, revision } = chat;
    const summary = { id, title, created_at, updated_at, revision, message_count: chat.messages.length };
    this.chats = [summary, ...this.chats.filter(item => item.id !== id)].sort((a, b) => b.updated_at.localeCompare(a.updated_at));
    this.onChange();
  }

  enqueue(operation) {
    this.pending += 1;
    this.onChange();
    const result = this.tail.then(operation).finally(() => {
      this.pending -= 1;
      this.onChange();
    });
    this.tail = result.catch(() => {});
    return result;
  }

  async refresh() {
    const epoch = ++this.epoch;
    const result = await getJson("/api/chats");
    if (epoch === this.epoch) {
      this.chats = result.chats;
      this.onChange();
    }
  }

  async read(id) {
    await this.tail;
    const chat = await getJson(`/api/chats/${id}`);
    this.revisions.set(id, chat.revision);
    this.update(chat);
    return chat;
  }

  save(chat) {
    const id = chat.id;
    const messages = structuredClone(chat.messages);
    return this.enqueue(async () => {
      if (this.deleted.has(id)) throw new Error("This chat was deleted and cannot be saved again.");
      const result = await getJson(`/api/chats/${id}`, {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ expected_revision: this.revisions.get(id) || 0, messages }),
      });
      this.revisions.set(id, result.revision);
      this.update(result);
      return result;
    });
  }

  removeMessage(chatId, messageId) {
    return this.enqueue(async () => {
      const revision = this.revisions.get(chatId);
      const result = await getJson(`/api/chats/${chatId}/messages/${messageId}?revision=${revision}`, { method: "DELETE" });
      this.revisions.set(chatId, result.revision);
      this.update(result);
      return result;
    });
  }

  removeChat(id) {
    return this.enqueue(async () => {
      const revision = this.revisions.get(id) || this.chats.find(chat => chat.id === id)?.revision;
      await getJson(`/api/chats/${id}?revision=${revision}`, { method: "DELETE" });
      this.deleted.add(id);
      this.epoch += 1;
      this.chats = this.chats.filter(chat => chat.id !== id);
      this.onChange();
    });
  }
}
