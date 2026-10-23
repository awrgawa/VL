# Runbook: InsLen reproduction on the shared GPU server

Authorized GPUs: physical **2 and 3** (48 GB each). Nothing below has been executed by the
person who prepared it; run it yourself, step by step.

## 1. Install (CUDA PyTorch)

On Linux the `pyproject.toml` now resolves `torch`/`torchvision` from the CUDA 12.6 index
(Mac/Windows use PyPI wheels), so a plain `uv sync` cannot produce a CPU build on the server.
The lock file must be regenerated once because `pyproject.toml` changed (needs network):

```bash
cd <repo>
uv lock          # updates uv.lock for the new torch source markers
uv sync --frozen # installs exactly what uv.lock says
uv run --frozen python -c "import torch; print(torch.__version__, torch.version.cuda)"
```

Expected: `2.8.0+cu126 12.6`. If it prints a version without `+cu126` or `None`, stop.
(CUDA *availability* is checked later through the GPU launcher; do not call
`torch.cuda.is_available()` outside it, because it would see all four GPUs.)

Fallback without uv (original instructions, also CUDA 12.6):

```bash
conda create -n VL python=3.11 pip && conda activate VL
python -m pip install -r requirements.txt
```

NLTK tokenizer data (once per environment, needs network):

```bash
uv run --frozen python -m nltk.downloader -d .venv/nltk_data punkt_tab
```

`evaluate.py` checks this before loading any model and prints the same command if it is missing.

## 2. Pin the GPUs by UUID (once)

```bash
scripts/inslen_gpu.sh init     # writes scripts/gpu_uuids.env for physical GPUs 2 and 3
cat scripts/gpu_uuids.env      # compare with `nvidia-smi -L`
```

`scripts/inslen_gpu.sh run <0|1|both> -- <command>` sets `CUDA_DEVICE_ORDER=PCI_BUS_ID` and
`CUDA_VISIBLE_DEVICES=<uuid>` after checking that each UUID is at physical index 2 or 3.
Slot 0 = GPU 2, slot 1 = GPU 3. Inside the process the visible card is always `cuda:0`
(CUDA renumbers); `evaluate.py` only uses `cuda:0`, so run one process per GPU.

## 3. Prepare data and preflight (no GPU, no model)

```bash
source data_paths.env          # written by scripts/reproduce/setup_data.py
cd external/InsLen
uv run --frozen python evaluate.py --dataset MSCOCO --lvlm llava-1.5-7b-hf --num_data 20 --seed 0 --preflight_only
```

On first use the shipped `chair.pkl` is converted to `chair.json` through an allow-list
loader pinned to its SHA-256 (it is not `pickle.load`ed). Delete `chair.pkl` afterwards if you like.

## 4. Small first experiment (20 images, GPU 2)

```bash
cd external/InsLen
../../scripts/inslen_gpu.sh run 0 -- uv run --frozen python evaluate.py \
    --dataset MSCOCO --lvlm llava-1.5-7b-hf --num_data 20 --seed 0
```

Check `outputs/MSCOCO/llava-1.5-7b-hf/seed0_n20/<run>/summary.json`: `status` should be
`completed`, `counts.processed` should equal 20, `counts.failed` and `skipped_*` should be 0.
With only 20 images the metrics may be undefined (no hallucinated words); that is reported
explicitly and exits with code 1. Use `--num_data 100` if so.

Two seeds in parallel, one per GPU:

```bash
../../scripts/inslen_gpu.sh run 0 -- uv run --frozen python evaluate.py --num_data 100 --seed 0 &
../../scripts/inslen_gpu.sh run 1 -- uv run --frozen python evaluate.py --num_data 100 --seed 1 &
wait
```

## 5. Reading results

`metrics.txt` (table + sample counts), `summary.json` (status, requested / selected /
processed / skipped / failed, word and alignment counts), `config.json` (effective settings,
GPU, command), `storage/*.npz` (`np.load(path)`; no pickle needed), `figures/`.
Exit codes: 0 ok, 1 nothing evaluated / metrics undefined / aborted, 3 some samples failed.
