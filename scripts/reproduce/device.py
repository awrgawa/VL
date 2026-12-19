"""Resolve the single GPU selected for an inference run."""

from functools import cache
import os
import re
import subprocess


@cache
def gpu_uuid():
    """Accept one physical nvidia-smi index or UUID and pass its UUID to workers."""
    device = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if not re.fullmatch(r"[0-9]+|GPU-[a-fA-F0-9-]+", device):
        raise RuntimeError("Set CUDA_VISIBLE_DEVICES to a single GPU index or full UUID.")
    uuid = subprocess.check_output(
        ["nvidia-smi", "-i", device, "--query-gpu=uuid", "--format=csv,noheader"],
        text=True,
        timeout=10,
    ).strip()
    if not re.fullmatch(r"GPU-[a-fA-F0-9-]{36}", uuid):
        raise RuntimeError("Expected exactly one GPU from nvidia-smi.")
    return uuid
