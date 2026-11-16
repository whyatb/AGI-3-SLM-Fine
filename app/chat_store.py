"""Small local JSON store. Atomic writes and revisions protect saved conversations."""

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import threading
from uuid import UUID

from app.schemas import SaveChatRequest


class ChatNotFound(Exception):
    pass


class ChatConflict(Exception):
    pass


class ChatStore:
    def __init__(self, directory: Path):
        self.directory = Path(directory)
        self._lock = threading.RLock()

    def _path(self, chat_id):
        # A UUID is a filename, never an arbitrary user-controlled path.
        return self.directory / f"{UUID(str(chat_id))}.json"

    def _read(self, chat_id):
        path = self._path(chat_id)
        if path.with_suffix(".deleted").exists():
            raise ChatNotFound("This chat was deleted.")
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError as exc:
            raise ChatNotFound("This chat was deleted or could not be found.") from exc

    @staticmethod
    def _summary(chat):
        return {key: chat[key] for key in ("id", "title", "created_at", "updated_at", "revision")} | {"message_count": len(chat["messages"])}

    def list(self):
        with self._lock:
            if not self.directory.exists():
                return []
            chats = [self._summary(self._read(path.stem)) for path in self.directory.glob("*.json")]
            return sorted(chats, key=lambda chat: chat["updated_at"], reverse=True)

    def get(self, chat_id):
        with self._lock:
            return self._read(chat_id)

    def _write(self, chat):
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self._path(chat["id"])
        temporary = path.with_suffix(".tmp")
        try:
            with temporary.open("w", encoding="utf-8") as file:
                json.dump(chat, file, ensure_ascii=False, indent=2)
                file.write("\n")
                file.flush()
                os.fsync(file.fileno())
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)

    def save(self, chat_id, body: SaveChatRequest):
        with self._lock:
            if self._path(chat_id).with_suffix(".deleted").exists():
                raise ChatConflict("This chat was deleted. A stale window cannot restore it.")
            try:
                prior = self._read(chat_id)
            except ChatNotFound:
                if body.expected_revision != 0:
                    raise ChatConflict("This chat was deleted in another window. Its deleted data was not restored.")
                prior = None
            if prior and prior["revision"] != body.expected_revision:
                raise ChatConflict("This chat changed in another window. Reopen it before saving more changes.")
            now = datetime.now(timezone.utc).isoformat()
            messages = [message.model_dump(mode="json") for message in body.messages]
            first_user = next((message["content"] for message in messages if message["role"] == "user"), "New conversation")
            chat = {
                "id": str(UUID(str(chat_id))),
                "title": " ".join(first_user.split())[:70] or "New conversation",
                "created_at": prior["created_at"] if prior else now,
                "updated_at": now,
                "revision": (prior["revision"] if prior else 0) + 1,
                "messages": messages,
            }
            self._write(chat)
            return chat

    def delete(self, chat_id, expected_revision):
        with self._lock:
            prior = self._read(chat_id)
            if prior["revision"] != expected_revision:
                raise ChatConflict("This chat changed in another window. Reopen it before deleting it.")
            path = self._path(chat_id)
            # Retain only an opaque ID marker, never message text. This prevents
            # a delayed first save from recreating deleted content after a restart.
            path.with_suffix(".deleted").write_text(datetime.now(timezone.utc).isoformat(), encoding="utf-8")
            path.unlink()

    def delete_message(self, chat_id, message_id, expected_revision):
        with self._lock:
            prior = self._read(chat_id)
            if prior["revision"] != expected_revision:
                raise ChatConflict("This chat changed in another window. Reopen it before deleting a message.")
            messages = [message for message in prior["messages"] if message["id"] != str(message_id)]
            if len(messages) == len(prior["messages"]):
                raise ChatNotFound("This message was already deleted.")
            # Delete only the selected message. The browser omits incomplete
            # user/answer pairs from future model context without erasing them.
            return self.save(chat_id, SaveChatRequest(expected_revision=expected_revision, messages=messages))
