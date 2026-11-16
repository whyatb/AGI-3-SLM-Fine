"""Check a recipient's local install without fetching files or loading the model."""

import argparse
import importlib.metadata
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from scripts.python_runtime import runtime_info, validate_runtime


def check_model_files(directory):
    """Validate the selected local checkpoint's required files and shard inventory."""
    required = ["config.json", "tokenizer_config.json", "tokenizer.json"]
    missing = [name for name in required if not (directory / name).is_file()]
    if missing:
        raise RuntimeError(f"Missing model files in {directory}: {', '.join(missing)}. Rerun setup online.")
    index = directory / "model.safetensors.index.json"
    shards = set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values()) if index.exists() else {path.name for path in directory.glob("*.safetensors")}
    if not shards:
        raise RuntimeError("No local model weights. Rerun setup online.")
    for name in shards:
        shard = (directory / name).resolve()
        if not shard.is_relative_to(directory.resolve()) or not shard.is_file() or shard.stat().st_size == 0:
            raise RuntimeError(f"Missing or empty model shard: {name}. Rerun setup online.")
    if not (directory / "chat_template.jinja").exists():
        config = json.loads((directory / "tokenizer_config.json").read_text(encoding="utf-8"))
        if not config.get("chat_template"):
            raise RuntimeError("The local tokenizer has no chat template. Rerun setup online.")
    print(f"Model files: OK ({sum((directory / name).stat().st_size for name in shards) / 1e9:.2f} GB of weights)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-model", action="store_true", help="Check Python/packages/GPU before downloading the model.")
    args = parser.parse_args()
    runtime = validate_runtime(runtime_info())
    print(f"Python: {runtime['version']} x64")
    from app.settings import Settings, configure_offline_environment
    configure_offline_environment()
    for name in ("torch", "transformers", "accelerate", "fastapi", "uvicorn", "huggingface_hub"):
        print(f"{name}: {importlib.metadata.version(name)}")
    try:
        import torch
        import regex
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except (ImportError, OSError) as error:
        if "application control" in str(error).lower():
            raise RuntimeError(f"Windows Application Control blocked a dependency. Rerun the current package's setup to obtain its verified dependency versions. Original error: {error}") from error
        raise
    print("Model-library imports: OK (including native regex)")
    settings = Settings.load()
    if not settings.device.startswith("cuda"):
        raise RuntimeError("This distribution targets NVIDIA GPUs; configure a CUDA device, such as cuda:0.")
    if not torch.cuda.is_available():
        raise RuntimeError("NVIDIA CUDA is unavailable. Check the NVIDIA driver and rerun setup with the CUDA PyTorch wheel.")
    with torch.cuda.device(settings.device):
        if not torch.cuda.is_bf16_supported(including_emulation=False):
            raise RuntimeError("This baseline needs a GPU with native bfloat16 support. Older GPUs require a separately tested configuration.")
        value = (torch.ones(2, device=settings.device, dtype=torch.bfloat16) + 1).sum().item()
        if value != 4:
            raise RuntimeError("The GPU execution check returned an unexpected result.")
        properties = torch.cuda.get_device_properties(settings.device)
        print(f"GPU: {properties.name}; {properties.total_memory / 2**30:.1f} GiB VRAM; bfloat16 operation OK")
    if not args.skip_model:
        check_model_files(settings.model_path)
    print("Local checks passed. First-use model loading and a real reply still need to be verified.")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"CHECK FAILED: {error}", file=sys.stderr)
        sys.exit(1)
