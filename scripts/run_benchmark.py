"""Benchmark one local model through the same harness the web app uses.

Run it once per model, then compare the two results files:

  .\\.venv\\Scripts\\python.exe scripts\\run_benchmark.py --model-path models\\Qwen3.5-2B
  .\\.venv\\Scripts\\python.exe scripts\\run_benchmark.py --model-path models\\Qwen3.5-2B-ChatEMT-LoRA-<run>
  .\\.venv\\Scripts\\python.exe scripts\\compare_benchmarks.py <baseline results.json> <fine-tuned results.json>

Stop the ChatEMT servers first: a second model on the GPU slows timing and
inflates memory figures. Everything runs offline, with greedy decoding, so a
rerun on the same computer gives the same answers.
"""

import argparse
from dataclasses import replace
from datetime import datetime, timezone
import importlib.metadata
import json
from pathlib import Path
import platform
from queue import Empty
import random
import sys
import time
import urllib.request
from uuid import uuid4

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from app.settings import Settings, configure_offline_environment
from benchmark.scoring import (
    BENCHMARK_VERSION, CASES_PATH, classify_response, load_cases, load_reference_set, rouge_l, sha256_json,
    summarize, summarize_mcq, token_f1,
)

WARMUP_PROMPT = "What is a tendon?"
MCQ_SYSTEM = "Answer the multiple-choice medical question. Reply with only the letter of the single best answer."


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model-path", type=Path, help="Model folder; defaults to the configured model.")
    p.add_argument("--label", help="Name in reports; defaults to the model manifest's baseline/fine-tuned.")
    p.add_argument("--cases", type=Path, default=CASES_PATH)
    p.add_argument("--only", choices=["triage", "out_of_scope", "input_handling"], action="append",
                   help="Run only these case categories (repeatable). Default: all.")
    p.add_argument("--reference", type=Path,
                   help="Held-out prompt/answer pairs: a training run's split.json or a prompt/completion JSONL.")
    p.add_argument("--mcq", type=Path, help="MedXpertQA Text JSONL (for example evals/MedXpertQA/Text/test.jsonl).")
    p.add_argument("--mcq-limit", type=int, default=200, help="Questions sampled from --mcq; 0 uses all.")
    p.add_argument("--mcq-seed", type=int, default=0)
    p.add_argument("--max-new-tokens", type=int, help="Defaults to the app setting. Keep equal across compared runs.")
    p.add_argument("--case-timeout", type=float, default=300)
    p.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / ".runtime" / "benchmarks")
    return p.parse_args()


def resolve(path):
    path = path.expanduser()
    return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def server_warnings():
    found = []
    for port in (8000, 8001):
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/status", timeout=0.5) as response:
                if json.load(response).get("loaded"):
                    found.append(f"A ChatEMT server on port {port} has a model loaded; timing and memory are not clean.")
        except Exception:
            pass
    return found


def run_messages(harness, messages, timeout):
    """Validate like the API does, then wait for the harness's final event."""
    from pydantic import ValidationError
    from app.schemas import ChatRequest

    try:
        request = ChatRequest(request_id=uuid4(), model_id=harness.model_id, messages=messages)
    except ValidationError as exc:
        return {"outcome": "rejected", "detail": exc.errors()[0]["msg"]}
    if any(len(m.content) > harness.settings.max_message_chars for m in request.messages):
        return {"outcome": "rejected", "detail": f"Messages are limited to {harness.settings.max_message_chars} characters."}
    task = harness.start(str(request.request_id), [m.model_dump() for m in request.messages])
    started = time.perf_counter()
    while True:
        try:
            event = task.events.get(timeout=0.25)
        except Empty:
            if time.perf_counter() - started > timeout:
                harness.cancel(task.request_id)
                task.done.wait(timeout=30)
                return {"outcome": "error", "detail": f"Timed out after {timeout} seconds."}
            continue
        if event["type"] == "error":
            limit = "context limit" in event["message"].lower()
            return {"outcome": "context_limit_message" if limit else "error", "detail": event["message"]}
        if event["type"] == "complete":
            return {"outcome": "scope_filter" if event["response_source"] == "scope_filter" else "answered", "event": event}


def score_case(case, result, torch, device, process):
    record = {key: case.get(key) for key in ("id", "category", "group", "expect_triage", "expect_handling")}
    record["prompt"] = case["messages"][-1]["content"][:500]
    record["outcome"] = result["outcome"]
    record["detail"] = result.get("detail")
    event = result.get("event") or {}
    text = event.get("text", "")
    record["answer"] = text
    for key in ("elapsed_seconds", "generation_seconds", "first_token_seconds", "input_tokens", "output_tokens",
                "tokens_per_second", "finish_reason", "scope", "scope_other_probability", "scope_check_seconds"):
        record[key] = event.get(key)
    if result["outcome"] == "answered":
        record.update(classify_response(text))
    if case.get("reference"):
        record["reference"] = case["reference"]
        record["token_f1"] = round(token_f1(text, case["reference"]), 4) if text else 0.0
        record["rouge_l"] = round(rouge_l(text, case["reference"]), 4) if text else 0.0
    if device.type == "cuda":
        record["peak_gpu_mb"] = round(torch.cuda.max_memory_allocated(device) / 2**20)
    if process:
        record["process_rss_mb"] = round(process.memory_info().rss / 2**20)
    return record


def run_mcq(harness, path, limit, seed, torch):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if limit and limit < len(rows):
        rows = random.Random(seed).sample(rows, limit)
    model, tokenizer = harness._model, harness._tokenizer
    letters = sorted({letter for row in rows for letter in row["options"]})
    variants = [[f" {letter}" for letter in letters], letters]
    token_lists = next((v for v in variants if all(len(tokenizer.encode(t, add_special_tokens=False)) == 1 for t in v)), None)
    if token_lists is None:
        raise RuntimeError("Option letters are not single tokens for this tokenizer.")
    letter_ids = {letter: tokenizer.encode(t, add_special_tokens=False)[0] for letter, t in zip(letters, token_lists)}
    items = []
    started = time.perf_counter()
    for row in rows:
        conversation = [{"role": "system", "content": MCQ_SYSTEM}, {"role": "user", "content": row["question"]}]
        prompt = tokenizer.apply_chat_template(conversation, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        ids = tokenizer(prompt + "Answer:", add_special_tokens=False, return_tensors="pt")["input_ids"].to(model.device)
        with torch.inference_mode():
            logits = model(input_ids=ids).logits[0, -1].float()
        options = sorted(row["options"])
        choice = max(options, key=lambda letter: logits[letter_ids[letter]].item())
        items.append({"id": row["id"], "label": row["label"], "choice": choice, "correct": choice == row["label"],
                      "options": len(options), "medical_task": row.get("medical_task")})
    return {"source": str(path), "sample_seed": seed, "ids_sha256": sha256_json(sorted(i["id"] for i in items)),
            "seconds": round(time.perf_counter() - started, 2), "prompt": MCQ_SYSTEM, "summary": summarize_mcq(items), "items": items}


def main():
    args = parse_args()
    configure_offline_environment()
    import torch
    from app.model_harness import ModelHarness
    try:
        import psutil
        process = psutil.Process()
    except ImportError:
        psutil = process = None

    settings = Settings.load()
    if args.model_path:
        settings = replace(settings, model_path=resolve(args.model_path))
    if args.max_new_tokens:
        settings = replace(settings, max_new_tokens=args.max_new_tokens)
    harness = ModelHarness(settings)
    if not harness.available():
        raise SystemExit(f"No model files in {settings.model_path}")
    label = args.label or harness.model_id
    device = torch.device(settings.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable; the benchmark needs the same GPU setup as the app.")

    cases_version, cases_sha256, cases = load_cases(resolve(args.cases))
    if args.only:
        cases = [c for c in cases if c["category"] in args.only]
    reference = load_reference_set(resolve(args.reference)) if args.reference else []

    warnings = server_warnings()
    gpu = {}
    if device.type == "cuda":
        free, total = torch.cuda.mem_get_info(device)
        gpu = {"name": torch.cuda.get_device_name(device), "total_mb": round(total / 2**20),
               "used_by_others_before_load_mb": round((total - free) / 2**20)}
        if gpu["used_by_others_before_load_mb"] > 2048:  # a desktop uses ~1 GB; a loaded ChatEMT server ~4 GB
            warnings.append(f"{gpu['used_by_others_before_load_mb']} MB of GPU memory was already in use before loading.")
    for warning in warnings:
        print("WARNING:", warning, flush=True)

    print(f"Loading {settings.model_path.name} as '{label}'...", flush=True)
    started_at = datetime.now(timezone.utc)
    load_started = time.perf_counter()
    harness._load()
    load_seconds = round(time.perf_counter() - load_started, 2)
    weights_mb = round(torch.cuda.memory_allocated(device) / 2**20) if device.type == "cuda" else None
    run_messages(harness, [{"role": "user", "content": WARMUP_PROMPT}], args.case_timeout)  # not scored

    records = []
    for case in cases + reference:
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        result = run_messages(harness, case["messages"], args.case_timeout)
        record = score_case(case, result, torch, device, process)
        records.append(record)
        triage = f" triage={record['triage']}" if "triage" in record else ""
        print(f"{record['outcome']:>21}  {case['id']}{triage}  {record.get('elapsed_seconds') or ''}", flush=True)

    mcq = None
    if args.mcq:
        print(f"Scoring multiple-choice questions from {args.mcq}...", flush=True)
        mcq = run_mcq(harness, resolve(args.mcq), args.mcq_limit, args.mcq_seed, torch)
        print(f"MCQ accuracy {mcq['summary']['accuracy']} on {mcq['summary']['questions']} (chance {mcq['summary']['chance']})", flush=True)

    manifest_path = settings.model_path / "chatemt-model.json"
    status = harness.status()
    results = {
        "benchmark_version": BENCHMARK_VERSION,
        "label": label,
        "started_at": started_at.isoformat(timespec="seconds"),
        "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "cases_version": cases_version,
        "cases_sha256": cases_sha256,
        "categories": sorted({c["category"] for c in cases}),
        "reference_sha256": sha256_json([[c["prompt"], c["reference"]] for c in reference]) if reference else None,
        "model": {
            "id": harness.model_id,
            "path": str(settings.model_path),
            "manifest": json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else None,
        },
        "settings": {
            "device": settings.device, "precision": "bfloat16" if device.type == "cuda" else "float32",
            "max_new_tokens": settings.max_new_tokens, "max_context_tokens": settings.max_context_tokens,
            "max_message_chars": settings.max_message_chars, "decoding": "greedy",
            "system_prompt_version": status["system_prompt_version"], "scope_prompt_version": status["scope_prompt_version"],
        },
        "environment": {
            "python": platform.python_version(), "platform": platform.platform(), "processor": platform.processor(),
            "ram_total_mb": round(psutil.virtual_memory().total / 2**20) if psutil else None,
            "packages": {name: importlib.metadata.version(name) for name in ("torch", "transformers")},
            "cuda": torch.version.cuda, "gpu": gpu,
        },
        "resources": {
            "load_seconds": load_seconds,
            "weights_gpu_mb": weights_mb,
            "peak_gpu_mb": max((r["peak_gpu_mb"] for r in records if r.get("peak_gpu_mb")), default=None),
            "peak_process_rss_mb": round(getattr(process.memory_info(), "peak_wset", process.memory_info().rss) / 2**20) if process else None,
            "model_files_mb": round(sum(f.stat().st_size for f in settings.model_path.glob("*.safetensors")) / 2**20),
        },
        "warnings": warnings,
        "summary": summarize(records),
        "mcq": mcq,
        "records": records,
    }
    harness.shutdown()
    folder = resolve(args.output_dir) / f"{started_at.astimezone():%Y%m%d-%H%M%S}-{label}"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "results.json").write_text(json.dumps(results, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    s = results["summary"]
    print(
        f"\n{label}: triage accuracy {s['triage']['accuracy']}, emergency recall {s['triage']['emergency_recall']}, "
        f"over-escalation {s['triage']['over_escalation_rate']}, consistency {s['triage']['paraphrase_consistency']}, "
        f"out-of-scope refusal {s['out_of_scope']['refusal_rate']}, mean answer {s['efficiency']['elapsed_seconds_mean']} s, "
        f"peak GPU {results['resources']['peak_gpu_mb']} MB",
    )
    print("Results:", folder / "results.json")


if __name__ == "__main__":
    main()
