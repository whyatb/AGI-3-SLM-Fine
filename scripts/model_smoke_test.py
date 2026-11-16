"""Prove real inference using the same harness as the web application."""

import argparse
from dataclasses import replace
import importlib.metadata
import json
from pathlib import Path
from queue import Empty
import sys
import time
from uuid import uuid4

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from app.settings import Settings, configure_offline_environment


def exchange(harness, messages, cancel_after=None):
    task = harness.start(str(uuid4()), messages)
    started = time.perf_counter()
    while True:
        if cancel_after is not None and time.perf_counter() - started >= cancel_after:
            harness.cancel(task.request_id)
        try:
            event = task.events.get(timeout=0.25)
        except Empty:
            if time.perf_counter() - started > 300:
                harness.cancel(task.request_id)
                raise TimeoutError("Model smoke test exceeded five minutes.")
            continue
        if event["type"] == "token":
            print(event["text"], end="", flush=True)
        if event["type"] == "error":
            raise RuntimeError(event["message"])
        if event["type"] == "complete":
            print("\n", flush=True)
            return event


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--output", default=".runtime/smoke-test.json")
    parser.add_argument("--check-cancel", action="store_true")
    args = parser.parse_args()
    configure_offline_environment()
    import torch
    from app.model_harness import ModelHarness

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available; the GPU setup is not verified.")
    # Run an actual operation, not only a driver/device discovery check.
    assert (torch.ones(2, device="cuda") + 1).sum().item() == 4
    print("CUDA verified:", torch.cuda.get_device_name(0), flush=True)
    harness = ModelHarness(replace(Settings.load(), max_new_tokens=args.max_new_tokens))
    messages = [{"role": "user", "content": "This is a fictional research case. I twisted my right ankle yesterday and it is mildly swollen. What information would help you discuss possible causes? Keep the answer brief."}]
    print("\nFIRST RESPONSE", flush=True)
    first = exchange(harness, messages)
    messages.extend([
        {"role": "assistant", "content": first["text"]},
        {"role": "user", "content": "Which ankle did I say was affected, and when did it happen? Answer only that question."},
    ])
    print("FOLLOW-UP RESPONSE", flush=True)
    second = exchange(harness, messages)
    results = {
        "device": torch.cuda.get_device_name(0),
        "packages": {name: importlib.metadata.version(name) for name in ("torch", "transformers", "fastapi", "huggingface_hub")},
        "offline_environment": True,
        "first": first,
        "follow_up": second,
    }
    if args.check_cancel:
        print("CANCELLATION CHECK", flush=True)
        cancelled = exchange(harness, [{"role": "user", "content": "Explain the history of anatomy in great detail."}], cancel_after=0.25)
        assert cancelled["stopped"], "Generation did not acknowledge cancellation."
        assert harness.status()["active_request_id"] is None
        results["cancellation"] = cancelled
    output = PROJECT_ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    harness.shutdown()
    print("Evidence saved to", output, flush=True)


if __name__ == "__main__":
    main()

