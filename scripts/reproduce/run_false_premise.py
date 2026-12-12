"""Run the complete false-premise pipeline on physical GPU 3.

This is the entry point for a long run. It runs natural generation on POPE,
Objects365, and MSCOCO for every backbone before starting the proposal's
fixed-answer runs on POPE and MSCOCO. Both phases read the same image-disjoint
manifest, which defaults to 64 validation and 250 test images per dataset.

The child commands write token and score checkpoints. Repeat this command
with the same output directory to resume. A directory lock prevents two
pipeline instances from writing the same run. ``status.json`` tracks stages.
``report.json`` points to each validated result after all stages finish.
``--preflight-only`` checks the sample and checkpoint paths and prints the
commands before CUDA is initialized.
"""

import argparse
import fcntl
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

from false_premise_common import (
    DATASETS, NATURAL_CONDITIONS, TEACHER_CONDITIONS, load_manifest, prepare_manifest,
)
from false_premise_natural import GPU3_UUID
from sweep_caption import MODELS, PROJECT_ROOT, default_model_path
from sweep_pope import write_report


DEFAULT_OUTPUT = PROJECT_ROOT / "results/false_premise_9173"
PROPOSAL_DATASETS = ("pope", "mscoco")
MODULE_CACHE = Path("/tmp/inslen-onevision-reviewed-modules")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--val-images", type=int, default=64)
    parser.add_argument("--test-images", type=int, default=250)
    parser.add_argument("--manifest-seed", type=int, default=9173)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--replay-batch-size", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--teacher-objects365", action="store_true",
                        help="Add Objects365 to the proposal's POPE and MSCOCO fixed-response runs")
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args(argv)
    if min(args.val_images, args.test_images, args.batch_size, args.replay_batch_size,
           args.max_new_tokens) < 1 or args.manifest_seed < 0:
        parser.error("Image counts, batch sizes, and token cap must be positive; seed must be nonnegative")
    args.output_dir = args.output_dir.resolve()
    return args


def prepare(args):
    manifest_path = args.output_dir / "manifest.json"
    if not manifest_path.is_file():
        write_report(manifest_path, prepare_manifest(args.manifest_seed, args.val_images, args.test_images))
    manifest = load_manifest(manifest_path)
    if (manifest["seed"], manifest["validation_images"], manifest["test_images"]) != (
        args.manifest_seed, args.val_images, args.test_images,
    ):
        raise ValueError(f"Different image sample in {manifest_path}; choose a new output directory")
    if set(manifest["datasets"]) != set(DATASETS):
        raise ValueError(f"Expected {', '.join(DATASETS)} in {manifest_path}")
    for model in MODELS:
        if not (default_model_path(model) / "config.json").is_file():
            raise FileNotFoundError(f"Checkpoint for {model}: {default_model_path(model)}")
    return manifest_path


def _path_argument(path):
    return str(path.relative_to(PROJECT_ROOT) if path.is_relative_to(PROJECT_ROOT) else path)


def commands(args, manifest):
    """Build natural stages first and fixed-answer stages second."""
    teacher_data = DATASETS if args.teacher_objects365 else PROPOSAL_DATASETS
    manifest_arg = _path_argument(manifest)
    result = {}
    for kind in ("natural", "teacher"):
        for model in MODELS:
            destination = args.output_dir / kind / model
            command = [
                sys.executable, "-u", f"scripts/reproduce/false_premise_{kind}.py",
                "--lvlm", model, "--manifest", manifest_arg, "--output-dir", _path_argument(destination),
            ]
            if kind == "natural":
                command += [
                    "--dataset", ",".join(DATASETS),
                    "--val-pairs", str(2 * args.val_images), "--test-pairs", str(2 * args.test_images),
                    "--batch-size", str(args.batch_size), "--replay-batch-size", str(args.replay_batch_size),
                    "--max-tokens", str(args.max_new_tokens), "--temperature", "0.1", "--seed", "0",
                ]
            else:
                command += ["--dataset", ",".join(teacher_data), "--image-prefix-cache"]
            result[kind, model] = command, destination
    return result


def completed_result(kind, destination, args):
    """Check the stage covers the requested cohorts before advancing."""
    counts = {"validation": args.val_images, "test": args.test_images}
    if kind == "natural":
        source = destination / "summary.json"
        data = json.loads(source.read_text(encoding="utf-8"))
        for dataset in DATASETS:
            for split, images in counts.items():
                coverage = data[dataset][split]["coverage"]
                for condition in (*NATURAL_CONDITIONS, "generic"):
                    counts_by_label = coverage[condition]["by_label"]
                    if any(counts_by_label[label]["responses"] != images for label in ("0", "1")):
                        raise ValueError(f"Incomplete natural responses in {source} for {dataset}/{split}/{condition}")
    else:
        source = destination / "metrics.json"
        data = json.loads(source.read_text(encoding="utf-8"))
        datasets = DATASETS if args.teacher_objects365 else PROPOSAL_DATASETS
        expected_rows = {split: 2 * images * len(TEACHER_CONDITIONS) * len(datasets)
                         for split, images in counts.items()}
        if (data["state"] != "complete" or data["rows"] != expected_rows
                or set(data["test"]["fixed"]) != set(datasets)):
            raise ValueError(f"Incomplete teacher-forcing results in {source}")
    return str(source)


def run(args):
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / ".pipeline.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise SystemExit(f"A pipeline is already running in {args.output_dir}") from error
        manifest = prepare(args)
        stages = commands(args, manifest)
        status = {
            "physical_gpu": 3, "manifest": str(manifest),
            "images_per_dataset": {"validation": args.val_images, "test": args.test_images},
            "stages": {f"{kind}/{model}": {"state": "pending", "command": shlex.join(command)}
                       for (kind, model), (command, _) in stages.items()},
        }
        if args.preflight_only:
            print(json.dumps(status, indent=2), flush=True)
            return

        env = {**os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": GPU3_UUID,
               "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "PYTHONDONTWRITEBYTECODE": "1",
               "TOKENIZERS_PARALLELISM": "false"}
        env.setdefault("HF_MODULES_CACHE", str(MODULE_CACHE))
        env.setdefault("OMP_NUM_THREADS", "3")
        status_path = args.output_dir / "status.json"
        for (kind, model), (command, destination) in stages.items():
            entry = status["stages"][f"{kind}/{model}"]
            started = time.monotonic()
            print(f"Starting {kind} {model}", flush=True)
            entry["state"] = "running"
            write_report(status_path, status)
            try:
                subprocess.run(command, cwd=PROJECT_ROOT, env=env, check=True)
                entry["result"] = completed_result(kind, destination, args)
            except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
                entry.update(state="failed", error=str(error))
                write_report(status_path, status)
                raise
            entry.update(state="complete", seconds=round(time.monotonic() - started, 1))
            write_report(status_path, status)
            print(f"Completed {kind} {model} in {entry['seconds']:.1f}s", flush=True)
        write_report(args.output_dir / "report.json", status)


if __name__ == "__main__":
    run(parse_args())
