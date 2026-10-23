"""Run-time safety helpers: GPU restriction, NLTK preflight, unique run dirs.

Nothing here touches CUDA or the network at import time.
"""

import json
import os
import re
import socket
import sys
import time
from pathlib import Path

# The shared server has four GPUs but only two may be used (physical GPUs 2 and 3).
# The launcher (scripts/inslen_gpu.sh) exposes them through CUDA_VISIBLE_DEVICES;
# this guard refuses to start when that restriction is missing.
MAX_VISIBLE_GPUS = 2


def _hex_only(text):
    return re.sub(r"[^0-9a-f]", "", str(text).lower().replace("gpu-", ""))


def require_authorized_gpus():
    """Abort unless CUDA_VISIBLE_DEVICES restricts this process to <= 2 GPUs.

    CUDA renumbers visible devices from 0, so with ``CUDA_VISIBLE_DEVICES=A,B``
    logical ``cuda:0`` is A and ``cuda:1`` is B. The wrappers only use logical
    device 0 (``.to(0)``); nothing here enables multi-GPU execution.

    Returns a dict describing the device that will actually be used.
    """
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cvd is None or not cvd.strip():
        raise SystemExit(
            "CUDA_VISIBLE_DEVICES is not set. Refusing to start: this program must only run on the "
            "authorized GPUs. Launch through scripts/inslen_gpu.sh (see RUNBOOK.md)."
        )
    entries = [e.strip() for e in cvd.split(",") if e.strip()]
    if not entries or len(entries) > MAX_VISIBLE_GPUS:
        raise SystemExit(
            f"CUDA_VISIBLE_DEVICES={cvd!r} exposes {len(entries)} devices; at most {MAX_VISIBLE_GPUS} are allowed."
        )
    by_index = all(e.isdigit() for e in entries)
    if by_index and os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID":
        raise SystemExit(
            "CUDA_VISIBLE_DEVICES uses integer indices but CUDA_DEVICE_ORDER is not PCI_BUS_ID, so the "
            "indices may not match nvidia-smi numbering. Set CUDA_DEVICE_ORDER=PCI_BUS_ID (or use GPU UUIDs)."
        )

    import torch

    if torch.version.cuda is None:
        raise SystemExit(
            "This PyTorch build is CPU-only (torch.version.cuda is None). Reinstall the CUDA build; see RUNBOOK.md."
        )
    if not torch.cuda.is_available():
        raise SystemExit(f"CUDA is not available with CUDA_VISIBLE_DEVICES={cvd!r}.")
    count = torch.cuda.device_count()
    if count != len(entries):
        # An invalid entry makes CUDA silently hide it and every entry after it.
        raise SystemExit(
            f"CUDA_VISIBLE_DEVICES={cvd!r} lists {len(entries)} devices but CUDA sees {count}; "
            "check the GPU IDs/UUIDs."
        )

    torch.cuda.set_device(0)
    props = torch.cuda.get_device_properties(0)
    visible_uuid = getattr(props, "uuid", None)
    if not by_index and visible_uuid is not None and _hex_only(visible_uuid):
        if _hex_only(visible_uuid) != _hex_only(entries[0]):
            raise SystemExit(
                f"Logical cuda:0 has UUID {visible_uuid} but CUDA_VISIBLE_DEVICES starts with {entries[0]}."
            )
    if count > 1:
        print(f"[gpu] {count} GPUs visible; this process uses logical cuda:0 only ({entries[0]}).")
    info = {
        "cuda_visible_devices": cvd,
        "cuda_device_order": os.environ.get("CUDA_DEVICE_ORDER"),
        "logical_device": 0,
        "name": props.name,
        "total_memory_gib": round(props.total_memory / 2**30, 1),
        "uuid": str(visible_uuid) if visible_uuid is not None else None,
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
    }
    print(f"[gpu] cuda:0 -> {info['name']} ({info['total_memory_gib']} GiB), CUDA_VISIBLE_DEVICES={cvd}")
    return info


def check_nltk_resources():
    """Fail fast (before any model is loaded) if NLTK's tokenizer data is missing."""
    try:
        import nltk
    except ImportError as exc:
        raise SystemExit(f"nltk is not installed: {exc}")
    try:
        nltk.word_tokenize("A dog sits on a bench.")
    except LookupError:
        raise SystemExit(
            "NLTK resource 'punkt_tab' is missing. Install it once (needs network access):\n"
            f'  {sys.executable} -m nltk.downloader -d "{sys.prefix}/nltk_data" punkt_tab\n'
            "Or copy an existing nltk_data/tokenizers/punkt_tab directory into one of NLTK's search paths."
        )


def atomic_write_text(path, text):
    """Write ``text`` to ``path`` via a unique temp file + rename (never half-written)."""
    path = Path(path)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def atomic_write_json(path, obj):
    atomic_write_text(path, json.dumps(obj, indent=2, ensure_ascii=False, default=str) + "\n")


def make_run_dir(output_root, dataset, lvlm, seed, num_data):
    """Create ``<root>/<dataset>/<lvlm>/seed<S>_n<N>/<time>_<host>_pid<P>`` exclusively.

    ``mkdir(exist_ok=False)`` is atomic, so two processes can never share a directory.
    """
    base = Path(output_root) / dataset / lvlm / f"seed{seed}_n{num_data}"
    host = re.sub(r"[^A-Za-z0-9_-]", "", socket.gethostname().split(".")[0]) or "host"
    stamp = time.strftime("%Y%m%d_%H%M%S")
    for attempt in range(1000):
        suffix = f"_{attempt}" if attempt else ""
        run_dir = base / f"{stamp}_{host}_pid{os.getpid()}{suffix}"
        try:
            run_dir.mkdir(parents=True, exist_ok=False)
        except FileExistsError:
            continue
        return run_dir
    raise RuntimeError(f"could not create a unique run directory under {base}")
