"""Small, explicit settings; paths resolve relative to this project."""

from dataclasses import dataclass
import json
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Settings:
    model_path: Path = PROJECT_ROOT / "models" / "Qwen3.5-2B"
    history_path: Path = PROJECT_ROOT / ".runtime" / "chats"
    device: str = "cuda:0"
    max_context_tokens: int = 4096
    max_new_tokens: int = 512
    max_message_chars: int = 12000

    @classmethod
    def load(cls):
        values = {}
        config_path = PROJECT_ROOT / "config.local.json"
        if config_path.exists():
            values = json.loads(config_path.read_text(encoding="utf-8"))
        if os.environ.get("CHATEMT_MODEL_PATH"):
            values["model_path"] = os.environ["CHATEMT_MODEL_PATH"]
        for field in ("model_path", "history_path"):
            if field in values:
                path = Path(values[field]).expanduser()
                values[field] = path if path.is_absolute() else PROJECT_ROOT / path
        result = cls(**values)
        if not 32 <= result.max_new_tokens < result.max_context_tokens <= 32768:
            raise ValueError("Use 32 <= max_new_tokens < max_context_tokens <= 32768.")
        if not 1 <= result.max_message_chars <= 12000:
            raise ValueError("Use 1 <= max_message_chars <= 12000.")
        return result


def configure_offline_environment():
    """Call before importing Transformers. Runtime may never fetch a model."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["DO_NOT_TRACK"] = "1"
    os.environ.setdefault("HF_HOME", str(PROJECT_ROOT / ".runtime" / "huggingface"))
    os.environ.setdefault("TORCH_HOME", str(PROJECT_ROOT / ".runtime" / "torch"))

