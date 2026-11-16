# Run ChatEMT on your own computer

This package targets **Windows x64 with an NVIDIA GPU**. Initial setup downloads Python packages and the Qwen3.5-2B model. After setup, the web page and model run locally without internet.

Research demonstration only. Responses may be inaccurate; this is not a diagnosis or a replacement for professional medical care.

## 1. Prepare the computer

- Install **standard 64-bit Python 3.12 or newer** from [Python.org](https://www.python.org/downloads/windows/). Python 3.14.10 is accepted; you do not need a separate 3.12 installation. Setup checks the interpreter before installing packages. Future Python versions also need compatible wheels for the pinned dependencies; setup reports any missing wheels instead of trying to compile them.
- Use a current NVIDIA driver compatible with the pinned CUDA 12.8 PyTorch build. The GPU must support native bfloat16 operations; setup checks a real GPU operation.
- Allow **about 25 GB free disk space** for model weights, installed packages, and download caches. This is a planning estimate.
- The tested computer has **32 GB RAM and 12 GB GPU VRAM**. This is the tested configuration, not a proven minimum. Other hardware must pass the checks and produce a real response; less memory may require a separately tested configuration.

Git, Node.js, Docker, a separate frontend server, and a paid API account are not required for ordinary use.

## 2. Obtain the files

**Download package:** extract the entire ZIP to a folder you can write to, for example `C:\ChatEMT`. Do not run it inside the ZIP, in Program Files, or from someone else's `.venv` folder. If Windows marks the trusted download as blocked, use the ZIP's Properties > Unblock before extracting it, after reviewing its source.

**GitHub:** if the project has been published to the team repository, clone it or use Code > Download ZIP:

```powershell
git clone https://github.com/whyatb/AGI-3-SLM-Fine.git ChatEMT
cd ChatEMT
```

If the repository is private, sign in with an account the owner has granted access. Repository publication status and owner setup are described in [docs/GITHUB_SETUP.md](docs/GITHUB_SETUP.md).

Both routes use the same source and the same setup steps below. A fresh package contains no previous user's chats, local settings, environment, or model weights.

## 3. Run setup once, while online

Double-click **Setup ChatEMT.cmd**. Keep the window open until it says setup is complete. Downloads can take a while; the model alone is about 4.6 GB.

If automatic Python discovery fails, open PowerShell in the extracted folder and specify your own interpreter:

```powershell
.\setup.ps1 -PythonExe 'C:\Path\To\Python\python.exe'
```

Setup creates a new `.venv` on this computer, installs pinned packages, checks the GPU, downloads the pinned model revision, and checks its required files. It preserves an existing `config.local.json` and recorded model revision. If a download is interrupted, rerun setup to resume it.

Setup discovers installed Python versions through Windows registration, the Python launcher, and executable paths, so a newly installed Python can be found even before a terminal picks up PATH changes. It selects the newest suitable standard x64 interpreter for a new environment and reuses a working project environment. A broken environment is renamed to `.venv.backup-...` before a replacement is created; model files and saved chats are preserved.

To deliberately change the Python version of a working environment, stop ChatEMT and run:

```powershell
.\setup.ps1 -PythonExe 'C:\Path\To\Python\python.exe' -RebuildEnvironment
```

Use a standard CPython build for this package. Free-threaded, ARM64, and alternative-interpreter builds require a separately tested set of CUDA dependencies.

The launchers select `RemoteSigned` for their own PowerShell process only. They do not change the machine's execution policy or require administrator access. Organization-managed policy can still prevent scripts from running; use your organization's approved procedure in that case.

## 4. Start and check the app

Double-click **Start ChatEMT.cmd**. Your browser opens [ChatEMT](http://127.0.0.1:8000/). Leave the terminal open while using it. Press Ctrl+C there to stop the server.

1. Ask a short medical question, such as "What is a tendon?"
2. Wait for a real answer. The first request loads the model and takes longer.
3. Ask a follow-up, then refresh the page and reopen the saved conversation.
4. Stop the server, disconnect from internet, restart it, and repeat a short exchange to verify offline operation on this computer.

If updating an existing installation, stop its server, copy the new package's source contents into the existing project folder, and preserve `.venv`, `models`, `.runtime`, and `config.local.json`. These local folders/settings are not included in the source ZIP. Run setup if needed, then start the new version, refresh the page, and resend your question. Saved answers do not regenerate automatically.

Version 0.1.3 classifies follow-ups using earlier user intent rather than generated assistant text, adds bounded checks for mixed requests, and records prompt versions with new saved replies. This addresses additional false refusals after long medical answers. Routing checks do not validate the medical accuracy of the baseline's answers.

Each person runs their own server and has their own local chat files. `127.0.0.1` means the computer you are using, not the original developer's computer.

## Troubleshooting

| Problem | What to do |
| --- | --- |
| Python missing or wrong version | Install standard x64 Python 3.12+, or pass `-PythonExe` as shown above. No exact 3.12 minor-version pin is required. |
| No matching package distribution | The pinned package has no compatible wheel for that interpreter/platform, or the package index could not be reached. Check the pip error; select another installed supported Python if needed. |
| CUDA unavailable or DLL load error | Check the NVIDIA driver, the CUDA PyTorch installation, and any Windows runtime dependency named in the error. Rerun setup. Use the official [PyTorch installation guidance](https://pytorch.org/get-started/locally/) for compatibility details. |
| Windows Application Control blocks a dependency | Use the current package and its pinned versions, then rerun setup. The Python 3.14 configuration uses `regex==2026.9.29`, verified on the development computer with Smart App Control enabled. Setup checks the real model-library imports. Other machines can have different policies; report the blocked filename rather than assuming a Python-version problem. |
| GPU lacks bfloat16 support or runs out of memory | This baseline configuration is not verified for that hardware. Do not treat a successful package installation as a successful model run. |
| Model files missing | Rerun setup with internet access. Runtime never downloads missing files. |
| `ERR_CONNECTION_REFUSED` | Start the server and leave its terminal open, then refresh the exact local URL. |
| Port 8000 is occupied | Run `.\start.ps1 -Port 8001`, then open `http://127.0.0.1:8001/`. |
| App was moved or its Python installation removed | Rerun Setup ChatEMT.cmd with a stable installed Python 3.12+. Setup preserves the broken `.venv` as a backup and recreates it. Model/chat folders are retained. Virtual environments are not portable. |

To recheck an existing installation without downloading anything:

```powershell
.\setup.ps1 -CheckOnly
```

For a deeper check, stop the web server and run a real model exchange:

```powershell
.\.venv\Scripts\python.exe scripts\model_smoke_test.py
```

## Data and customization

Saved chats live in `.runtime/chats` by default. They remain after a restart and can be deleted in the interface. These are plain local JSON files; choose a folder consistent with your storage needs. An existing OneDrive or other backup service may copy files independently of this app.

For overrides, copy `config.example.json` to `config.local.json` and edit that local copy. Never overwrite an existing configuration without reviewing it. Source files, not `.venv`, `.runtime`, models, or local configuration, belong in GitHub or shared source packages.

See [README.md](README.md) for development and [docs/CODE_WALKTHROUGH.md](docs/CODE_WALKTHROUGH.md) for the browser-to-model request path.
