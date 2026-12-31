# Environment

The reference uses **Python 3.11.9** and the package versions in `requirements.txt`. Run commands from the repository root. The commands for installing dependencies and checking input hashes are in [README.md](README.md).

| Workflow | Runtime requirements |
| --- | --- |
| Input integrity, unit tests, and OOF verification | The pinned Python environment and the applicable local input or OOF files |
| Reference prediction replay | The pinned environment, competition input files, and the complete local `baseline/` package |
| Configured CatBoost training | A CUDA-capable NVIDIA GPU with a compatible driver |
| Autoencoder experiments | PyTorch with CUDA support, installed in the same Python environment |

The autoencoder loads PyTorch from `runtime/torch_gpu/` when the bundled runtime is present. On a checkout without that folder, install PyTorch in the Python environment. The completed runs used PyTorch 2.5.1 with CUDA 12.4. [Official PyTorch installation commands](https://pytorch.org/get-started/previous-versions/#v251)

```powershell
.\.venv\Scripts\python.exe -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124
```

Save new experiment output under `runs/` and preserve the three original CSV files under `input/`.

On Windows, if numerical libraries create too many worker threads during local checks, set the limits before starting Python.

```powershell
$env:OMP_NUM_THREADS = "2"
$env:OPENBLAS_NUM_THREADS = "2"
$env:MKL_NUM_THREADS = "2"
```
