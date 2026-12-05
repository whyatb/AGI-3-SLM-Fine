"""The small JSON contract between browser and Python."""

from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class Message(BaseModel):
    model_config = ConfigDict(extra="forbid")
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=12000)

    @field_validator("content")
    @classmethod
    def strip_content(cls, value):
        if not value.strip():
            raise ValueError("Messages cannot be blank.")
        return value.strip()


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    request_id: UUID
    model_id: Literal["baseline", "fine-tuned"] = "baseline"
    messages: list[Message] = Field(min_length=1, max_length=80)

    @model_validator(mode="after")
    def check_conversation(self):
        if self.messages[-1].role != "user":
            raise ValueError("The last message must be the new user message.")
        # A bounded request also prevents very large histories from exhausting RAM.
        if sum(len(m.content) for m in self.messages) > 100000:
            raise ValueError("This conversation is too long. Please start a new chat.")
        return self


class CancelRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    request_id: UUID


class SavedMessage(BaseModel):
    """Display history includes incomplete replies, but only complete pairs are model context."""

    model_config = ConfigDict(extra="forbid")
    id: UUID
    role: Literal["user", "assistant"]
    content: str = Field(max_length=20000)
    status: Literal["complete", "pending", "stopped", "error"] = "complete"
    reply_to: UUID | None = None
    elapsed_seconds: float | None = Field(default=None, ge=0, le=86400)
    finish_reason: Literal["stop", "length", "cancelled"] | None = None
    system_prompt_version: str | None = Field(default=None, max_length=80)
    scope_prompt_version: str | None = Field(default=None, max_length=80)
    scope: Literal["medical", "other"] | None = None
    response_source: Literal["model", "scope_filter"] | None = None
    model_id: Literal["baseline", "fine-tuned"] | None = None

    @model_validator(mode="after")
    def check_message(self):
        if self.role == "user" and (not self.content.strip() or self.reply_to is not None or self.status != "complete"):
            raise ValueError("User messages need text, complete status, and no reply_to.")
        if self.role == "assistant" and self.reply_to is None:
            raise ValueError("Assistant messages must identify their original user message.")
        if self.status == "complete" and not self.content.strip():
            raise ValueError("Complete messages cannot be blank.")
        return self


class SaveChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    expected_revision: int = Field(ge=0)
    messages: list[SavedMessage] = Field(max_length=400)

    @model_validator(mode="after")
    def check_history(self):
        ids = [message.id for message in self.messages]
        if len(set(ids)) != len(ids):
            raise ValueError("Message IDs must be unique.")
        if sum(len(message.content) for message in self.messages) > 300000:
            raise ValueError("This saved chat is too large. Start a new chat.")
        return self

