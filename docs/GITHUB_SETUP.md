# Publish and install the ChatEMT source

Team repository: [whyatb/AGI-3-SLM-Fine](https://github.com/whyatb/AGI-3-SLM-Fine).

On November 14, 2026, the GitHub connector reported an empty **public** repository and read-only access for the connected account (`Murttraz`). No application source was published by this packaging task. If the team expects a private repository, the owner should review visibility before uploading source. This document does not change repository visibility or permissions.

## Repository owner: initial upload

Use an account with write access. To let the connected contributor publish later, the repository owner can invite `Murttraz` with write access; any required invitation must be accepted. The GitHub connection also needs access to this repository.

The download ZIP contains the reviewed source to upload. Extract it, then use a **fresh clone** of the repository. Do not reuse another project's Git directory.

```powershell
git clone https://github.com/whyatb/AGI-3-SLM-Fine.git ChatEMT-repo
```

Copy the **contents** of the extracted `ChatEMT` folder into `ChatEMT-repo`, including `.gitignore` and `.github`. Do not copy a `.git` directory. Leave the clone's `.git` directory intact. The generated `PACKAGE_MANIFEST.json` can remain as the downloadable package's inventory, but need not be committed to GitHub.

In the cloned repository:

```powershell
cd ChatEMT-repo
git status --short
git add .gitignore .github VERSION README.md QUICKSTART.md THIRD_PARTY_NOTICES.md
git add app scripts tests docs config.example.json requirements*.txt setup.ps1 start.ps1
git add 'Setup ChatEMT.cmd' 'Start ChatEMT.cmd'
git diff --cached --stat
git diff --cached --check
git commit -m "Add ChatEMT local NVIDIA setup and application"
git branch -M main
git push -u origin main
```

These initial-upload commands assume the repository is still empty. If teammates have since added files, review their changes and submit your source on a `codex/` branch through a pull request instead of replacing their work. Never force-push to solve a permission or history conflict.

The package builder uses an explicit file list. Do not upload saved chat files, `config.local.json`, downloaded weights, `.venv`, caches, API credentials, or the entire development folder. Review the staged file list before committing.

## After upload

1. Review the README and [QUICKSTART.md](../QUICKSTART.md) from GitHub.
2. Check the **Source checks** workflow. It tests API/history contracts, JavaScript context behavior, and ZIP packaging without downloading the model. It does not certify GPU inference or medical accuracy.
3. Run the setup on a recipient's Windows/NVIDIA machine and verify a real response and offline restart.
4. Optionally create a `v0.1.3` release and attach the ZIP and its SHA-256 file. Weights and Python packages are downloaded during setup, not attached to the source release.

## Build another download

From a source checkout, using Python 3.12 or newer:

```powershell
python scripts\build_package.py
python scripts\build_package.py --verify dist\ChatEMT-0.1.3-windows-nvidia.zip
```

Use the interpreter from `.venv` instead if `python` is not the intended Python installation. The builder uses only Python's standard library, excludes local data by an explicit source-file list, and creates a ZIP plus a checksum file under `dist`.

The ZIP has a file inventory with SHA-256 hashes. The external `.sha256` file verifies the complete archive:

```powershell
Get-FileHash .\dist\ChatEMT-0.1.3-windows-nvidia.zip -Algorithm SHA256
```

Compare that hash with the provided `.sha256` file. A matching checksum confirms the downloaded bytes match the package; it does not prove the publisher's identity.
