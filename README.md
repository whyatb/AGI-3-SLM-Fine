# ChatEMT

A local browser interface for **Qwen3.5-2B**, built with plain HTML/CSS/JavaScript, FastAPI, and a Python model harness. The baseline is text-only and has no project-specific fine-tuning or runtime quantization.

**Research demonstration only. Responses may be inaccurate. This system does not diagnose a person or replace professional medical care.**

## Install and run

Target: **Windows x64, standard 64-bit Python 3.12 or newer, and an NVIDIA GPU with native bfloat16 support**. Python 3.14.10 is accepted. Other Python versions need compatible wheels for the pinned dependency set. The tested computer has 32 GB RAM and 12 GB VRAM; other hardware requires its own checks. Allow roughly 25 GB of disk space for installation and download caches.

1. Download and extract the source ZIP, or clone this repository.
2. Install standard x64 Python 3.12+ if needed, then double-click **Setup ChatEMT.cmd** while online.
3. When setup finishes, double-click **Start ChatEMT.cmd**. Open [ChatEMT](http://127.0.0.1:8000/) and leave the terminal open while using it.

**Start here: [QUICKSTART.md](QUICKSTART.md)** has prerequisites, both download routes, troubleshooting, and the offline acceptance check. Git, Node.js, Docker, and an external inference API are not required to run the application.

Setup creates `.venv` on the recipient's computer and downloads the model. Do not copy another computer's virtual environment. Initial installation needs internet; normal startup and inference use local files and run offline afterward.

From PowerShell in the project folder:

```powershell
.\setup.ps1 -PythonExe 'C:\Path\To\Python\python.exe'
.\start.ps1
```

The explicit interpreter path is optional. Setup discovers registered Python versions even if the current terminal's PATH has not refreshed, and selects a suitable installed interpreter for a new environment. Run setup only once, unless repairing the installation. Use `.\setup.ps1 -CheckOnly` to check an existing install without downloads. A broken environment is backed up and repaired automatically; use `-RebuildEnvironment` with `-PythonExe` to deliberately change a working environment's interpreter. Models, saved chats, and local settings are retained.

Press **Ctrl+C** in the server terminal to stop it. If port 8000 is occupied, run `.\start.ps1 -Port 8001` and use the URL it prints.

## Using ChatEMT

- Enter a medical question and choose **Send**, or press Enter. Shift+Enter adds a new line.
- Use the header's **Light mode / Dark mode** switch. The preference is remembered.
- Chats save automatically. Select a saved chat in the sidebar to reopen it; on narrow screens, open **Chats** first.
- Click **×** beside a message or chat, then confirm deletion. Deleting a message excludes its question/answer pair from future model context; other saved text remains readable.
- Scroll upward while an answer streams. **Jump to latest** resumes following new output.
- **Stop** requests cooperative cancellation. **New Chat** starts empty context without unloading the model.
- The fine-tuned option remains unavailable until the team's compatible model artifact is integrated.

The first message loads the model, so it takes longer. One server worker owns one model instance; run only one worker. Later requests reuse the loaded model.

The local model first makes a short topic decision: `medical` or `other`. This check reads the current message and up to six earlier **user** messages as structured data. Generated assistant answers do not influence topic classification; long or inaccurate earlier answers must not make a related follow-up appear unrelated. If a multi-part request is classified unrelated, up to four sentence/clause checks confirm the rejection; any medical part keeps the medical answer path open. Uncertain topic scores also favor answering rather than refusing a possible medical question.

Medical requests use a separate answer prompt; clearly unrelated requests receive the app's fixed brief scope reminder. Follow-ups get a bounded reminder of the user's earlier questions near the latest input. The full answer history remains available for references to earlier explanations. The topic check and answers can still make mistakes; this is not a guarantee of medical accuracy.

## How it works

```text
Browser UI <-> Local FastAPI server <-> Python model harness <-> Local Qwen files
```

Everything runs on the recipient's own computer. FastAPI serves both the page and API at `127.0.0.1`; there is no separate frontend server or cloud inference endpoint. JavaScript handles browser interactions. Java is not used.

The browser sends completed conversation context to `/api/chat`. FastAPI validates it, then the harness uses Qwen for constrained topic checking based on user intent. Medical requests get a streamed answer-generation pass with the same loaded model. Unrelated requests receive the fixed scope reminder after any needed clause checks. Stop can cancel either stage. Saved chats use `/api/chats`.

Read [docs/CODE_WALKTHROUGH.md](docs/CODE_WALKTHROUGH.md) to follow a message through the code.

| File | Responsibility |
| --- | --- |
| `app/static/index.html` | Page structure and controls. |
| `app/static/styles.css` | Light/dark colors, typography, and responsive layout. |
| `app/static/app.js` | Browser events, streaming, navigation, and response display. |
| `app/static/history.js` | Saved-chat requests, ordered writes, and model context. |
| `app/static/formatting.js` | Safe text formatting without inserting model HTML. |
| `app/main.py` | Local endpoints and static file serving. |
| `app/schemas.py` | Request validation. |
| `app/model_harness.py` | Model loading, generation, timing, and cancellation. |
| `app/prompts.py` | Versioned system prompt; restart after editing it. |
| `app/scope.py` | User-intent context, follow-up reminders, clause rechecks, constrained topic labels, and the brief unrelated-topic reply. |
| `app/chat_store.py` | Atomic local saves, deletion, and stale-write protection. |
| `app/settings.py` | Paths and generation/input limits. |
| `scripts/download_model.py` | One-time online model acquisition. |
| `scripts/check_install.py` | Local Python/package/GPU/model-file checks. |
| `scripts/python_runtime.py` / `scripts/python_detection.ps1` | Shared Python 3.12+ validation and Windows interpreter discovery. |
| `scripts/build_package.py` | Source-only ZIP creation and integrity verification. |

## Model and configuration

Setup pins CUDA PyTorch and the dependency set in `requirements-lock.txt`. The current package pins `regex==2026.9.29` after Windows Smart App Control blocked the newer release's Python 3.14 native module on the development computer. Setup checks actual model-library imports as well as package metadata. New installs download **Qwen/Qwen3.5-2B revision `15852e8c16360a2fea060d615a32b45270f8a8fc`**, matching the tested baseline. An existing model manifest retains its recorded revision; deliberately changing it requires the downloader's `--revision` option. The app uses bfloat16 inference and local-only model loading.

Copy `config.example.json` to `config.local.json` if you need overrides. Preserve an existing local configuration. Paths can be project-relative or absolute; `CHATEMT_MODEL_PATH` overrides the model path. Defaults are 4,096 total context tokens, up to 512 output tokens, and 12,000 characters per message.

Changing limits affects memory, speed, and comparison fairness. A LoRA adapter, merged checkpoint, and quantized export need different runtime integration; identify the teammate's artifact before adding it to the selector. Image input and the training code are not part of this repository.

## Saved data and offline use

Chats are plain JSON files in `.runtime/chats` by default. They survive browser refreshes and server restarts. The browser remembers its selected-chat ID and appearance; full conversations live on the local server. Different computers have separate histories.

The question is saved before inference, and the final/stopped answer is saved when the request ends. If the browser closes mid-generation, the saved pending placeholder is marked interrupted when reopened. Stopped, failed, orphaned, and incomplete exchanges are excluded from later model context.

An earlier stock topic refusal is omitted from the model input while its original user message is retained. This lets a medical follow-up recover from an old false refusal. The visible saved history is preserved; stored answers are not rewritten when the prompt changes.

New replies save the answer-prompt version, scope-prompt version, topic decision, and response source for debugging. Existing replies have no version stamp unless one was recorded when they were generated; updates do not invent metadata for old answers. These fields are not added to the model's conversational text or shown as interface clutter.

Whole-chat deletion removes its content file and retains only an opaque deleted-ID marker to block delayed writes from restoring it. Deletion does not erase independent backups. Existing OneDrive or other sync settings can copy project files independently of ChatEMT.

Offline acceptance: complete setup, obtain a real answer, stop the server, disconnect internet, restart, and send a fresh medical question plus a follow-up. The UI has no externally hosted assets; missing model files cause an error rather than an online fallback. Each recipient should perform this check on their own computer.

## Benchmark: baseline vs fine-tuned

`scripts/run_benchmark.py` runs one model through the app's own harness on a fixed set of fictional cases: emergency versus minor triage, paraphrase consistency, off-topic and invalid input, timing, and memory. Optional extras are the training run's held-out questions and MedXpertQA multiple-choice questions. `scripts/compare_benchmarks.py` puts two runs side by side in a Markdown report with CSV exports, paired significance tests, and a blinded grading sheet for human scoring. Stop the ChatEMT servers before running it. See [benchmark/README.md](benchmark/README.md) for the commands, metrics, and rubric.

## Checks and distribution

For a real model smoke test, stop the web server first:

```powershell
.\.venv\Scripts\python.exe scripts\model_smoke_test.py --check-cancel
```

API/history tests replace only model execution and do not require model weights. Package tests check that local data stays out of the ZIP and damaged archives fail verification:

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests
node --test tests/history_context.test.mjs
```

Node.js is optional for development tests. The **Source checks** GitHub workflow runs these checks and builds the source ZIP without installing the model. It does not test GPU inference or medical correctness.

With the local server running and idle, check topic handling against the real model:

```powershell
.\.venv\Scripts\python.exe scripts\scope_smoke_test.py
```

The fictional cases cover symptom reports, injuries, urgent symptoms, definitions, mental-health questions, indirect follow-ups after short/long answers, previous refusals, mixed requests in both orders, and unrelated topic switches. This checks topic routing and false refusals, not the medical accuracy of the generated text. By default it cancels long medical answers after sampling 320 streamed characters; use `--max-medical-chars 0` to read complete answers. This also exercises cancellation without storing test chats. Results are saved under `.runtime`. `/api/status` reports the running answer-prompt and scope-prompt versions.

Additional reported conversations can be tested locally with `--cases-file .runtime/reported-scope-cases.json --output .runtime/reported-scope-results.json`. Keep real or potentially private conversations under `.runtime`; they are excluded from source packages and Git. Only fictional generic cases belong in the shared test file.

The unmodified baseline has still produced medically inaccurate claims and disregarded clarification instructions during testing. Correct topic routing does not establish correct clinical reasoning; medical answer quality remains a separate, unvalidated concern.

Completion metadata includes `scope`, `scope_prompt_version`, aggregate `scope_check_seconds`, scope input/output token counts, `scope_check_count`, and `response_source` (`model` or `scope_filter`). `scope_other_probability` is the final checked part's decoder routing score, not a calibrated confidence estimate or medical probability. The policy declines only when all required checks prefer `other` with constrained first-token scores of at least 0.95; lower scores favor the medical answer path. Total elapsed time includes topic checking; `generation_seconds` and `first_token_seconds` describe only the answer-generation pass. An unrelated-topic reply has no answer-generation tokens.

Build a transferable source package:

```powershell
.\.venv\Scripts\python.exe scripts\build_package.py
.\.venv\Scripts\python.exe scripts\build_package.py --verify dist\ChatEMT-0.1.3-windows-nvidia.zip
```

The ZIP contains an explicit source-file list and a hashed inventory. It excludes `.git`, `.venv`, `.runtime`, models, local configuration, historical development evidence, and private notes. A separate `.zip.sha256` file hashes the archive. Dependencies and model weights are acquired during setup.

See [docs/GITHUB_SETUP.md](docs/GITHUB_SETUP.md) for upload instructions and current publication/access status. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for model/dependency attribution.

## Technical references

- [Qwen3.5-2B model card](https://huggingface.co/Qwen/Qwen3.5-2B)
- [Transformers Qwen3.5 documentation](https://huggingface.co/docs/transformers/model_doc/qwen3_5)
- [PyTorch local installation](https://pytorch.org/get-started/locally/)
- [Transformers offline loading](https://huggingface.co/docs/transformers/installation#offline-mode)
- [Python for Windows](https://www.python.org/downloads/windows/)
