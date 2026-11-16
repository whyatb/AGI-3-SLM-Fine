"""One-time online setup. Runtime model loading is always local-only."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

BASELINE_REVISION = "15852e8c16360a2fea060d615a32b45270f8a8fc"


def main():
    parser = argparse.ArgumentParser(description="Download the released Qwen baseline, without fine-tuning or quantization.")
    parser.add_argument("--revision", help="Optional model commit; existing installs retain their recorded revision.")
    args = parser.parse_args()
    # This script is the explicit online setup path, separate from the offline app.
    os.environ.pop("HF_HUB_OFFLINE", None)
    os.environ.pop("TRANSFORMERS_OFFLINE", None)
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["HF_HOME"] = str(PROJECT_ROOT / ".runtime" / "huggingface")
    os.environ["HF_XET_CACHE"] = str(PROJECT_ROOT / ".runtime" / "xet")
    from huggingface_hub import snapshot_download
    from app.settings import Settings

    destination = Settings.load().model_path
    destination.mkdir(parents=True, exist_ok=True)
    manifest_path = destination / "chatemt-model.json"
    prior = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    revision = args.revision or prior.get("revision") or BASELINE_REVISION
    print(f"Downloading Qwen/Qwen3.5-2B at {revision}", flush=True)
    print(f"Local destination: {destination}", flush=True)
    snapshot_download(
        repo_id="Qwen/Qwen3.5-2B",
        revision=revision,
        local_dir=str(destination),
        allow_patterns=["*.json", "*.safetensors", "*.jinja", "*.txt", "*.model", "README.md", "LICENSE*"],
        max_workers=4,
    )
    manifest_path.write_text(json.dumps({
        "repository": "Qwen/Qwen3.5-2B",
        "revision": revision,
        "downloaded_at": datetime.now(timezone.utc).isoformat(),
        "project_fine_tuned": False,
        "runtime_quantization": None,
    }, indent=2) + "\n", encoding="utf-8")
    print("Model download complete. Normal ChatEMT use needs no internet.", flush=True)


if __name__ == "__main__":
    main()

