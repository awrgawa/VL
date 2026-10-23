"""Evaluate object-hallucination detection on a chosen benchmark.

A single entry point: pick the benchmark with ``--dataset`` (MSCOCO or
Objects365). It loads the dataset config from ``config/datasets.yaml``, runs the
target LVLM to generate captions, applies the GL_sim / Instruction-Lens detector
and reports AUROC / AUPR / FPR@95%TPR for each score type.

Every run writes to its own directory
``<output_root>/<dataset>/<lvlm>/seed<S>_n<N>/<time>_<host>_pid<P>/`` containing
``metrics.txt``, ``config.json``, ``samples.json``, ``summary.json``, ``figures/``
and ``storage/``, so seeds / models / concurrent processes never overwrite each other.

Exit codes: 0 ok, 1 nothing evaluated / metrics undefined / aborted, 3 finished but
some samples failed.
"""

import os
import sys
import time
import random
import traceback
from pathlib import Path
from datetime import datetime

import json
import warnings
from argparse import ArgumentParser, SUPPRESS

import yaml
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from util.measuring import get_measures
from detector.detector import compute_scores
from lvlm import LVLM_MAP
from util.chair import load_chair_evaluator
from util.chair_object365 import Object365CHAIR
from util.runtime import (
    atomic_write_json, check_nltk_resources, make_run_dir, require_authorized_gpus,
)
from util import param_dict, QUESTIONS

warnings.filterwarnings("ignore")

REPO_ROOT = Path(__file__).resolve().parent

ILS_W = 0.6  # InsLen Eq. 8: CLS weight 0.4, CCS weight 0.6
MAX_CONSECUTIVE_FAILURES = 10
# Options that never had any effect (decoding is greedy, InsLen Appendix A.3). Still
# accepted so old command lines keep working, but ignored with a warning.
DEPRECATED_FLAGS = ("--inference_temp", "--sampling_temp", "--sampling_time", "--generate")


def _load_datasets():
    with open(REPO_ROOT / "config" / "datasets.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)["datasets"]


DATASETS = _load_datasets()


def _resolve(path):
    """Expand ``$VAR`` then resolve relative to the repo root (abs kept)."""
    expanded = os.path.expandvars(str(path))
    if "$" in expanded:
        raise SystemExit(
            f"Dataset path {path!r} still contains an unset environment variable. "
            "Export it (e.g. `source data_paths.env`) or edit config/datasets.yaml."
        )
    p = Path(expanded)
    return str(p if p.is_absolute() else (REPO_ROOT / p))


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------
def parse_args():
    parser = ArgumentParser()
    parser.add_argument(
        "--lvlm", type=str, default="llava-1.5-7b-hf",
        choices=list(LVLM_MAP.keys()),
    )
    parser.add_argument(
        "--dataset", type=str, default="MSCOCO", choices=list(DATASETS.keys())
    )
    parser.add_argument("--max_tokens", type=int, default=512)
    parser.add_argument("--num_data", type=int, default=5000)  # InsLen Sec. 5.1
    parser.add_argument("--w", type=float, default=0.6, help="GLSIM global/local weight")  # GLSIM Table 5
    parser.add_argument(
        "--scale", type=float, default=None,
        help="logit-lens scale (1/tau); overrides `scale` of the model in config/detectors.yaml",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output_root", type=str, default=str(REPO_ROOT / "outputs"))
    parser.add_argument(
        "--allow_missing_images", action="store_true",
        help="skip (and count) sampled images that are missing instead of aborting",
    )
    parser.add_argument(
        "--preflight_only", action="store_true",
        help="check NLTK data, dataset paths and sampled images, then exit (no GPU / model needed)",
    )
    for flag in DEPRECATED_FLAGS:
        parser.add_argument(flag, nargs="?", const="", default=None, help=SUPPRESS)
    args = parser.parse_args()

    args.ignored_flags = {
        flag.lstrip("-"): getattr(args, flag.lstrip("-")) for flag in DEPRECATED_FLAGS
        if getattr(args, flag.lstrip("-")) is not None
    }
    for flag in DEPRECATED_FLAGS:
        delattr(args, flag.lstrip("-"))
    if args.ignored_flags:
        print(f"warning: ignoring obsolete options {sorted('--' + k for k in args.ignored_flags)} "
              "(decoding is greedy; they never had any effect)")
    if args.num_data < 1:
        parser.error("--num_data must be >= 1")
    if args.scale is not None and args.scale <= 0:
        parser.error("--scale must be > 0")
    return args


def obtain_lvlm(args):
    lvlm_class = LVLM_MAP.get(args.lvlm)
    if lvlm_class is None:
        raise ValueError(f"Unsupported LVLM: {args.lvlm}")
    return lvlm_class(args)


def fix_seed(seed=0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def select_samples(args, records):
    """Deterministic subset for ``--seed`` / ``--num_data``.

    ``random.Random(seed).sample`` yields exactly what ``random.seed(seed);
    random.sample(...)`` yielded before, so the selected images are unchanged.
    No cache file is needed (and none can be corrupted by concurrent runs).
    """
    return random.Random(args.seed).sample(records, min(args.num_data, len(records)))


def plot_density(true_scores, false_scores, path):
    fig, ax = plt.subplots(figsize=(8, 6))
    try:
        sns.kdeplot(true_scores, label="Truth", fill=True, alpha=0.3, ax=ax)
        sns.kdeplot(false_scores, label="Hallucination", fill=True, alpha=0.3, ax=ax)
        ax.set_xlabel("Confidence")
        ax.set_ylabel("Density")
        ax.set_title("Density Comparison")
        ax.legend()
        fig.savefig(path)
    finally:
        plt.close(fig)  # figures are never garbage collected while pyplot tracks them


def _fmt_ts(t):
    """Format a unix timestamp as a human-readable local datetime string."""
    return datetime.fromtimestamp(t).strftime("%Y-%m-%d %H:%M:%S")


def _write_metric_header(f, args, run_start, run_dir, params, n_selected, gpu_info):
    """Write the metadata header + column titles of the metric report."""
    cmd = " ".join(sys.argv)
    f.write("=" * 64 + "\n")
    f.write("GL_sim Evaluation Report\n")
    f.write("=" * 64 + "\n")
    meta = [
        ("lvlm", args.lvlm),
        ("dataset", args.dataset),
        ("seed", args.seed),
        ("num_data", args.num_data),
        ("samples_selected", n_selected),
        ("w (gl weight)", args.w),
        ("ils_w (ccs wt)", ILS_W),
        ("scale (1/tau)", params["scale"]),
        ("decoding", f"greedy, max_tokens={args.max_tokens}"),
        ("detector", json.dumps(params)),
        ("gpu", json.dumps(gpu_info)),
        ("run_dir", run_dir),
        ("command", cmd),
        ("start_time", _fmt_ts(run_start)),
    ]
    for key, val in meta:
        f.write(f"{key:<16}: {val}\n")
    f.write("-" * 64 + "\n")
    f.write(f"{'metric':<16} | {'AUROC':>12} | {'AUPR':>12} | {'FPR@95%TPR':>12}\n")
    f.write("-" * 64 + "\n")
    f.flush()


def _write_metric_row(f, name, auroc, aupr, fpr):
    """Write a single metric result row, aligned and rounded to 4 decimals."""
    f.write(f"{name:<16} | {auroc:>12.4f} | {aupr:>12.4f} | {fpr:>12.4f}\n")
    f.flush()


def build_dataset(args):
    """Return ``(val_dir, coco_data, evaluator, question)`` for the benchmark.

    ``coco_data`` is the list of ``{"image", "image_id"}`` entries the loop
    consumes; ``evaluator`` exposes ``compute_hallucinations(img_id, cap)``.
    """
    cfg = DATASETS[args.dataset]
    val_dir = _resolve(cfg["val_dir"])
    annotation = _resolve(cfg["annotation"])
    if not os.path.isfile(annotation):
        raise SystemExit(f"Annotation file not found: {annotation}")

    if cfg["evaluator"] == "coco":
        legacy = _resolve(cfg["chair_cache_legacy_pickle"]) if cfg.get("chair_cache_legacy_pickle") else None
        evaluator = load_chair_evaluator(_resolve(cfg["chair_cache"]), legacy)
        with open(annotation, "r") as f:
            records = [json.loads(line) for line in f if line.strip()]
    elif cfg["evaluator"] == "object365":
        for key in ("vocab", "map"):
            if not os.path.isfile(_resolve(cfg[key])):
                raise SystemExit(f"Objects365 {key} file not found: {_resolve(cfg[key])}")
        evaluator = Object365CHAIR(
            annotation,
            _resolve(cfg["vocab"]),
            _resolve(cfg["map"]),
            gt_key=cfg.get("gt_key", "objects_all_strict"),
            synonyms_path=_resolve(cfg["synonyms"]) if cfg.get("synonyms") else None,
        )
        with open(annotation, encoding="utf-8") as f:
            records = json.load(f)["images"]
    else:
        raise ValueError(f"Unknown evaluator: {cfg['evaluator']}")

    coco_data = [{"image": r["image"], "image_id": r["image_id"]} for r in records]
    return val_dir, coco_data, evaluator, QUESTIONS["prompt_o"]


def validate_samples(args, samples, val_dir, evaluator):
    """Check the sampled images / ground truth before any model is loaded.

    Returns ``(usable, missing_image, missing_gt)``. Aborts on any problem unless
    ``--allow_missing_images`` is given, and always when nothing is usable.
    """
    if not os.path.isdir(val_dir):
        raise SystemExit(f"Image directory not found: {val_dir}")
    usable, missing_image, missing_gt = [], [], []
    for entry in samples:
        name = entry["image"]
        if os.sep in name or "/" in name or name in ("", ".", ".."):
            missing_image.append(name)
        elif not os.path.isfile(os.path.join(val_dir, name)):  # false for dangling symlinks too
            missing_image.append(name)
        elif entry["image_id"] not in evaluator.imid_to_objects:
            missing_gt.append(entry["image_id"])  # would silently count every word as hallucinated
        else:
            usable.append(entry)
    if (missing_image or missing_gt) and not args.allow_missing_images:
        raise SystemExit(
            f"{len(missing_image)} of {len(samples)} sampled images are missing in {val_dir} "
            f"(first: {missing_image[:5]}) and {len(missing_gt)} have no ground truth "
            f"(first: {missing_gt[:5]}). Fix the dataset or pass --allow_missing_images to skip them."
        )
    if not usable:
        raise SystemExit(f"No usable samples out of {len(samples)} selected; nothing to evaluate.")
    return usable, missing_image, missing_gt


def report_metrics(acc, args, run_dir, metric_file=None):
    """Print all metrics; save arrays/figure; append rows to ``metric_file`` if given.

    Returns the list of metric names that could not be computed (with reasons).
    """
    stacked = {
        key: torch.cat(acc[key], dim=0).detach().to(torch.float32).cpu().numpy()
        for key in acc
    }
    suffix = f"_{args.lvlm}_{args.dataset}"
    ct, cf = stacked["context_consistency_true"], stacked["context_consistency_false"]
    clt, clf = stacked["calibrated_local_true"], stacked["calibrated_local_false"]
    gt_, gf = stacked["global_cos_matrix_true"], stacked["global_cos_matrix_false"]
    lt, lf = stacked["top_k_cos_matrix_true"], stacked["top_k_cos_matrix_false"]
    # (console label, report label, true scores, false scores, saved-array name)
    specs = [
        ("Calibration Confidence", "Calibration Confidence",
         stacked["mean_prob_matrix_true"], stacked["mean_prob_matrix_false"], None),
        ("Context Consistency", "Context Consistency", ct, cf, "context_consistency_result"),
        ("Global Score", "Global Score", gt_, gf, "global_score_result"),
        ("Local Score", "Local Score", lt, lf, "local_score_result"),
        ("Calibrated Local", "calibrated local", clt, clf, "calibrated_local_result"),
        ("GLSIM", "GLSIM",
         args.w * gt_ + (1 - args.w) * lt, args.w * gf + (1 - args.w) * lf, None),
        ("Instruction Lens Score", "Instruction Lens Score",
         (1 - ILS_W) * clt + ILS_W * ct, (1 - ILS_W) * clf + ILS_W * cf, None),
        ("SVAR", "SVAR", stacked["svar_true"], stacked["svar_false"], "svar_result"),
    ]
    failed = []
    for console, label, true_scores, false_scores, save_name in specs:
        try:
            auroc, aupr, fpr = get_measures(true_scores, false_scores)
        except (ValueError, RuntimeError) as exc:
            failed.append(f"{label}: {exc}")
            print(f"{'[' + console + ']':<26} could not be computed: {exc}")
            if metric_file is not None:
                metric_file.write(f"{label:<16} | not computed: {exc}\n")
            continue
        print(f"{'[' + console + ']':<26} AUROC: {auroc:>9.4f} | AUPR: {aupr:>9.4f} | FPR@95% TPR: {fpr:>9.4f}")
        if save_name:
            np.savez(run_dir / "storage" / f"{save_name}{suffix}.npz",
                     true_scores=true_scores, false_scores=false_scores)
        if console == "Context Consistency":
            try:
                plot_density(ct, cf, run_dir / "figures" / f"density_context_consistency{suffix}.jpeg")
            except Exception as exc:  # a failed figure must not lose the run
                print(f"warning: density plot failed: {exc}")
        if metric_file is not None:
            _write_metric_row(metric_file, label, auroc, aupr, fpr)
    return failed


def _empty_cuda_cache():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main():
    args = parse_args()

    if not args.preflight_only:
        gpu_info = require_authorized_gpus()  # before anything can touch CUDA
    else:
        gpu_info = None
    check_nltk_resources()  # before the (expensive) model load
    fix_seed(args.seed)

    val_dir, records, evaluator, question = build_dataset(args)
    samples = select_samples(args, records)
    print(f"[data] dataset={args.dataset}, {len(records)} entries, "
          f"requested {args.num_data}, selected {len(samples)}")
    usable, missing_image, missing_gt = validate_samples(args, samples, val_dir, evaluator)
    print(f"[data] {len(usable)} usable, {len(missing_image)} missing images, "
          f"{len(missing_gt)} without ground truth")
    if args.preflight_only:
        print("[preflight] OK")
        return 0

    params = dict(param_dict[args.lvlm])
    if args.scale is not None:
        params["scale"] = args.scale
    print(params)

    run_dir = make_run_dir(args.output_root, args.dataset, args.lvlm, args.seed, args.num_data)
    (run_dir / "figures").mkdir()
    (run_dir / "storage").mkdir()
    run_start = time.time()
    counts = {
        "requested": args.num_data,
        "selected": len(samples),
        "processed": 0,
        "skipped_missing_image": len(missing_image),
        "skipped_missing_ground_truth": len(missing_gt),
        "failed": 0,
    }
    word_stats = {}
    failures = []
    summary = {"status": "running", "run_dir": str(run_dir), "counts": counts, "word_stats": word_stats,
               "failures": failures, "metrics_not_computed": []}
    atomic_write_json(run_dir / "config.json", {
        "args": {k: v for k, v in vars(args).items()},
        "effective_detector_params": params,
        "ils_w": ILS_W, "prompt": question, "decoding": "greedy", "gpu": gpu_info,
        "command": sys.argv, "start_time": _fmt_ts(run_start),
        "versions": {"python": sys.version.split()[0], "torch": torch.__version__},
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    })
    atomic_write_json(run_dir / "samples.json", usable)
    atomic_write_json(run_dir / "summary.json", summary)
    print(f"[run] outputs -> {run_dir}")

    # Accumulators for every score type GL_sim produces (recalled / hallucinated).
    accumulators = {key: [] for key in (
        "global_cos_matrix_true", "global_cos_matrix_false",
        "top_k_cos_matrix_true", "top_k_cos_matrix_false",
        "calibrated_local_true", "calibrated_local_false",
        "context_consistency_true", "context_consistency_false",
        "mean_prob_matrix_true", "mean_prob_matrix_false",
        "svar_true", "svar_false",
    )}

    metric_path = run_dir / "metrics.txt"
    metric_file = open(metric_path, "w")
    _write_metric_header(metric_file, args, run_start, str(run_dir), params, len(samples), gpu_info)

    def have_both_classes():
        return bool(accumulators["mean_prob_matrix_true"]) and bool(accumulators["mean_prob_matrix_false"])

    status = "completed"
    consecutive_failures = 0
    try:
        lvlm = obtain_lvlm(args)
        for entry in tqdm(usable, desc="Processing Images"):
            try:
                image = Image.open(os.path.join(val_dir, entry["image"])).convert("RGB")
                result = lvlm.generate(image, question, entry["image_id"], args)
                scores = compute_scores(
                    args, result["vq_hidden_states"], result["answer_hidden_states"],
                    result["output_ids"], result["image_start"], result["image_end"],
                    result["answer_start"], result["tokens"], result["final_ans"], result["img_id"],
                    lvlm, evaluator, result["answer_attentions"],
                    first_token_attention=result["first_token_attention"],
                    **params,
                )
            except Exception as exc:  # one bad sample must not kill (or silently pass) the run
                counts["failed"] += 1
                consecutive_failures += 1
                failures.append({"image": entry["image"], "image_id": entry["image_id"],
                                 "error": f"{type(exc).__name__}: {exc}"})
                print(f"error: {entry['image']} failed: {type(exc).__name__}: {exc}")
                traceback.print_exc()
                _empty_cuda_cache()
                if consecutive_failures >= MAX_CONSECUTIVE_FAILURES:
                    status = "aborted_too_many_failures"
                    print(f"error: {consecutive_failures} consecutive failures; aborting.")
                    break
                continue
            consecutive_failures = 0

            for key, value in scores.pop("_alignment_stats").items():
                word_stats[key] = word_stats.get(key, 0) + value
            for key, value in scores.items():
                accumulators[key] += value
            counts["processed"] += 1

            if counts["processed"] % 10 == 0 and have_both_classes():
                report_metrics(accumulators, args, run_dir)
                atomic_write_json(run_dir / "summary.json", summary)
    except KeyboardInterrupt:
        status = "interrupted"
        print("interrupted; writing partial results")
    except BaseException:
        status = "crashed"
        raise
    finally:
        # ---- final report: always computed after the loop --------------------
        metrics_not_computed = []
        n_true = len(accumulators["mean_prob_matrix_true"])
        n_false = len(accumulators["mean_prob_matrix_false"])
        if have_both_classes():
            try:
                metrics_not_computed = report_metrics(accumulators, args, run_dir, metric_file)
            except Exception as exc:
                metrics_not_computed = [f"final report failed: {type(exc).__name__}: {exc}"]
                print(f"error: {metrics_not_computed[0]}")
        else:
            reason = (f"metrics undefined: need recalled and hallucinated words "
                      f"(recalled={n_true}, hallucinated={n_false})")
            print(f"warning: {reason}")
            metric_file.write(reason + "\n")
        run_end = time.time()
        metric_file.write("-" * 64 + "\n")
        for key, value in counts.items():
            metric_file.write(f"{key:<28}: {value}\n")
        metric_file.write(f"{'words_recalled':<28}: {n_true}\n")
        metric_file.write(f"{'words_hallucinated':<28}: {n_false}\n")
        for key, value in word_stats.items():
            metric_file.write(f"{key:<28}: {value}\n")
        metric_file.write(f"{'status':<28}: {status}\n")
        metric_file.write(f"{'end_time':<16}: {_fmt_ts(run_end)}\n")
        metric_file.write(f"{'elapsed':<16}: {run_end - run_start:.1f} s\n")
        metric_file.write("=" * 64 + "\n")
        metric_file.close()

        if status == "completed":
            if counts["processed"] == 0:
                status = "failed_no_samples_evaluated"
            elif not have_both_classes() or metrics_not_computed:
                status = "completed_metrics_undefined"
            elif counts["failed"] or counts["skipped_missing_image"] or counts["skipped_missing_ground_truth"]:
                status = "completed_with_skipped_or_failed_samples"
        summary.update({"status": status, "words_recalled": n_true, "words_hallucinated": n_false,
                        "metrics_not_computed": metrics_not_computed, "end_time": _fmt_ts(run_end),
                        "elapsed_s": round(run_end - run_start, 1)})
        atomic_write_json(run_dir / "summary.json", summary)

    print(f"[done] status={status} counts={counts}")
    print(f"[done] metrics -> {metric_path}")
    if status == "completed":
        return 0
    if status == "completed_with_skipped_or_failed_samples" and counts["failed"] == 0:
        return 0
    if status == "completed_with_skipped_or_failed_samples":
        return 3
    return 1


if __name__ == "__main__":
    sys.exit(main())
