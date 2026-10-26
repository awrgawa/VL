"""Run a caption evaluation over several seeds and report mean and std (InsLen Sec. 5.1).

Each seed is a separate child process of the chosen entry script, so it inherits
the environment (e.g. a pinned CUDA_VISIBLE_DEVICES). Seeds run one after
another, and ``--aggregate_only`` skips running and summarizes existing runs.

Applies to MSCOCO / Objects365. POPE takes no random sample, so seeds do not
change its questions.
"""

import json
import re
import subprocess
import sys
import time
from argparse import ArgumentParser
from datetime import datetime
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ENTRY = Path(__file__).resolve().parent / "evaluate_llava_ov.py"
ROW = re.compile(r"^(?P<name>[^|]+?)\s*\|\s*(?P<auroc>[\d.]+)\s*\|\s*(?P<aupr>[\d.]+)\s*\|\s*(?P<fpr>[\d.]+)\s*$")


def find_run_dir(base, seed, not_before):
    runs = [path for path in base.glob(f"seed{seed}_*")
            if path.is_dir() and path.stat().st_mtime >= not_before]
    if not runs:
        raise FileNotFoundError(f"No seed{seed} run under {base}")
    return max(runs, key=lambda path: path.stat().st_mtime)


def read_metrics(run_dir):
    logs = sorted((run_dir / "log").glob("*.txt"))
    if not logs:
        raise FileNotFoundError(f"No metric log in {run_dir}")
    metrics = {}
    for line in logs[-1].read_text(encoding="utf-8").splitlines():
        match = ROW.match(line)
        if match:
            metrics[match["name"]] = {key: float(match[key]) for key in ("auroc", "aupr", "fpr")}
    if not metrics:
        raise ValueError(f"No final metric rows in {logs[-1]} (run unfinished?)")
    return metrics


def summarize(per_seed):
    names = list(next(iter(per_seed.values())))
    summary = {}
    for name in names:
        summary[name] = {}
        for key in ("auroc", "aupr", "fpr"):
            values = [metrics[name][key] for metrics in per_seed.values()]
            # Sample std (ddof=1); undefined for a single seed.
            summary[name][key] = {
                "mean": float(np.mean(values)),
                "std": float(np.std(values, ddof=1)) if len(values) > 1 else None,
            }
    return summary


def parse_args():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--entry", type=Path, default=DEFAULT_ENTRY,
                        help="Script that runs one evaluation (accepts --lvlm/--dataset/--seed/--output_dir)")
    parser.add_argument("--lvlm", default="llava-one-version1.5")
    parser.add_argument("--dataset", default="MSCOCO")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--output_dir", type=Path, default=PROJECT_ROOT / "results")
    parser.add_argument("--aggregate_only", action="store_true",
                        help="Summarize the newest existing run of each seed instead of running")
    parser.add_argument("extra", nargs="*", help="Arguments passed to the entry script, after '--'")
    return parser.parse_args()


def main():
    args = parse_args()
    base = args.output_dir / args.lvlm / args.dataset
    per_seed = {}
    for seed in args.seeds:
        started = 0.0
        if not args.aggregate_only:
            started = time.time()
            command = [sys.executable, str(args.entry), "--lvlm", args.lvlm, "--dataset", args.dataset,
                       "--seed", str(seed), "--output_dir", str(args.output_dir), *args.extra]
            print(f"[seed {seed}] {' '.join(command)}", flush=True)
            subprocess.run(command, check=True)
        run_dir = find_run_dir(base, seed, started)
        per_seed[seed] = read_metrics(run_dir)
        print(f"[seed {seed}] {run_dir}", flush=True)

    summary = summarize(per_seed)
    print(f"\n{args.lvlm} / {args.dataset} / seeds {args.seeds}")
    print(f"{'metric':<24} | {'AUROC':>16} | {'AUPR':>16} | {'FPR@95%TPR':>16}")
    for name, values in summary.items():
        cells = [
            f"{values[key]['mean']:.4f}" + (f" ± {values[key]['std']:.4f}" if values[key]["std"] is not None else "")
            for key in ("auroc", "aupr", "fpr")
        ]
        print(f"{name:<24} | {cells[0]:>16} | {cells[1]:>16} | {cells[2]:>16}")

    out_path = base / f"seed_summary_{datetime.now():%Y%m%d_%H%M%S}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"lvlm": args.lvlm, "dataset": args.dataset, "per_seed": per_seed, "summary": summary},
                  f, indent=2)
    print(f"[done] summary -> {out_path}")


if __name__ == "__main__":
    main()
