import test from "node:test";
import assert from "node:assert/strict";
import { modelContext } from "../app/static/history.js";

const question = { id: "q1", role: "user", content: "Remember this example.", status: "complete" };
const answer = { id: "a1", role: "assistant", content: "Example remembered.", status: "complete", reply_to: "q1" };

test("completed saved exchanges retain their context in order", () => {
  assert.deepEqual(modelContext([question, answer]), [
    { role: "user", content: question.content }, { role: "assistant", content: answer.content },
  ]);
});

test("deleting either side removes that exchange from future context", () => {
  assert.deepEqual(modelContext([answer]), []);
  assert.deepEqual(modelContext([question]), []);
});

test("stopped, failed, and pending answers are not silently treated as complete", () => {
  for (const status of ["pending", "stopped", "error"]) assert.deepEqual(modelContext([question, { ...answer, status }]), []);
});

test("deletion does not discard other intact exchanges", () => {
  const q2 = { ...question, id: "q2", content: "Another question." };
  const a2 = { ...answer, id: "a2", reply_to: "q2", content: "Another answer." };
  assert.deepEqual(modelContext([answer, q2, a2]), [
    { role: "user", content: q2.content }, { role: "assistant", content: a2.content },
  ]);
});
