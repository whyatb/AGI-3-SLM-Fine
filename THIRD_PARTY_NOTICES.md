# Third-party components

ChatEMT setup downloads third-party packages and the released Qwen model from their original sources. It does not include model weights or preinstalled Python packages in the source ZIP.

- **Qwen/Qwen3.5-2B:** [model card](https://huggingface.co/Qwen/Qwen3.5-2B), [license](https://huggingface.co/Qwen/Qwen3.5-2B/blob/main/LICENSE). The model card identifies Apache-2.0 licensing. The default baseline is pinned to revision `15852e8c16360a2fea060d615a32b45270f8a8fc`; its original license is downloaded with the model. This project has not fine-tuned or quantized that baseline.
- **PyTorch:** [project](https://pytorch.org/), [license](https://github.com/pytorch/pytorch/blob/main/LICENSE). Setup obtains the CUDA wheel from PyTorch's own package index.
- **Transformers, Accelerate, Hugging Face Hub, FastAPI, Uvicorn, and other dependencies:** see the installed distributions' license metadata and their original projects. Exact package versions are recorded in `requirements-lock.txt`.
- **Python:** installed separately by the recipient; see [Python's license](https://docs.python.org/3/license.html).

Third-party component licenses do not assign a license to the team's own source code. The repository owner should choose the project's source-code license before an unrestricted public release. This packaging task does not choose one on the team's behalf.
