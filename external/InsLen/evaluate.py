"""Evaluate object-hallucination detection on a chosen benchmark.

A single entry point: pick the benchmark with ``--dataset`` (MSCOCO or
Objects365). It loads the dataset config from ``config/datasets.yaml``, runs the
target LVLM to generate captions, applies the GL_sim / Instruction-Lens detector
and reports AUROC / AUPR / FPR@95%TPR for each score type.
"""

import os
import sys
import time
import random
from pathlib import Path
from datetime import datetime

import json
import pickle
import warnings
from argparse import ArgumentParser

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
from util.chair import CHAIR
from util.chair_object365 import Object365CHAIR
from util import param_dict, QUESTIONS, glsim_sweep

warnings.filterwarnings("ignore")

REPO_ROOT = Path(__file__).resolve().parent


def _load_datasets():
    with open(REPO_ROOT / "config" / "datasets.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)["datasets"]


DATASETS = _load_datasets()


def _resolve(path):
    """Expand ``$VAR`` then resolve relative to the repo root (abs kept)."""
    p = Path(os.path.expandvars(str(path)))
    return str(p if p.is_absolute() else (REPO_ROOT / p))


class _CHAIRUnpickler(pickle.Unpickler):
    """Load a CHAIR instance regardless of the module it was pickled from."""

    def find_class(self, module, name):
        if name == "CHAIR":
            return CHAIR
        return super().find_class(module, name)


def load_chair_evaluator(path):
    with open(path, "rb") as f:
        return _CHAIRUnpickler(f).load()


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
    parser.add_argument("--inference_temp", type=float, default=0.1)
    parser.add_argument("--sampling_temp", type=float, default=1.0)
    parser.add_argument("--sampling_time", type=int, default=5)
    parser.add_argument("--max_tokens", type=int, default=512)
    parser.add_argument("--generate", type=bool, default=True)
    parser.add_argument("--num_data", type=int, default=5000)  # InsLen Sec. 5.1
    parser.add_argument("--w", type=float, default=0.5)
    parser.add_argument("--scale", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output_dir", type=Path, default=REPO_ROOT.parents[1] / "results",
                        help="Root directory for evaluation results")
    return parser.parse_args()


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


def read_or_save_pkl(args, path, coco_data):
    path = Path(path)
    if path.exists():
        with open(path, "rb") as f:
            return pickle.load(f)
    coco_gt = random.sample(coco_data, min(args.num_data, len(coco_data)))
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(coco_gt, f)
    return coco_gt


def plot_density(true_scores, false_scores, path):
    plt.clf()
    plt.figure(figsize=(8, 6))
    sns.kdeplot(true_scores, label="Truth", fill=True, alpha=0.3)
    sns.kdeplot(false_scores, label="Hallucination", fill=True, alpha=0.3)
    plt.xlabel("Confidence")
    plt.ylabel("Density")
    plt.title("Density Comparison")
    plt.legend()
    plt.savefig(path)


def _fmt_ts(t):
    """Format a unix timestamp as a human-readable local datetime string."""
    return datetime.fromtimestamp(t).strftime("%Y-%m-%d %H:%M:%S")


def _write_metric_header(f, args, run_start):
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
        ("w (gl weight)", args.w),
        ("temperature", 0.01),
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


def _report_lens_ablation(stacked, storage_dir, suffix, metric_file, glsim_w, inslen_w, scale):
    """Save the lens-ablation scores and, on the last image, log their metrics.

    Variant arrays are aligned with the baseline ones (same objects, same
    order). GLSIM and InsLen are rebuilt from the variant LSS / CLS / CCS with
    the baseline weights; Global does not use the lens.
    """
    variants = sorted({key.split("@")[1] for key in stacked if key.startswith("lens@")})
    if not variants:
        return
    reference = f"patch-raw_instr-raw_s{scale:g}"
    for variant in variants:
        scores = {
            name: (stacked[f"lens@{variant}@{name}_true"], stacked[f"lens@{variant}@{name}_false"])
            for name in ("LSS", "Cafe", "CLS", "CCS", "MeanProb")
        }
        scores["GLSIM"] = tuple(glsim_w * stacked[f"global_cos_matrix_{label}"] + (1 - glsim_w) * lss
                                for label, lss in zip(("true", "false"), scores["LSS"]))
        scores["InsLen"] = tuple((1 - inslen_w) * cls + inslen_w * ccs
                                 for cls, ccs in zip(scores["CLS"], scores["CCS"]))
        np.save(storage_dir / f"lens_ablation_{variant}{suffix}.npy",
                {name: {"true_scores": true, "false_scores": false} for name, (true, false) in scores.items()})
        if metric_file is None:
            continue
        metric_file.write(f"[lens {variant}]\n")
        for name in ("LSS", "GLSIM", "Cafe", "CLS", "CCS", "MeanProb", "InsLen"):
            _write_metric_row(metric_file, name, *get_measures(*scores[name]))

    # Sanity check: the raw lens at the configured scale must match the baseline.
    if metric_file is not None and reference in variants:
        diff = max(
            np.abs(stacked[f"lens@{reference}@{name}_{label}"] - stacked[f"{baseline}_{label}"]).max()
            for name, baseline in (("LSS", "top_k_cos_matrix"), ("CLS", "calibrated_local"),
                                   ("CCS", "context_consistency"), ("MeanProb", "mean_prob_matrix"))
            for label in ("true", "false")
        )
        print(f"[lens ablation] max |{reference} - baseline| = {diff:.2e}")
        metric_file.write(f"lens check: max |{reference} - baseline| = {diff:.2e}\n")


def _report_glsim_sweep(accumulators, stacked, run_dir, suffix, metric_file, params, glsim_w):
    """Save the GLSIM sweep terms and, on the last image, run the sweep."""
    layers = params.get("glsim_sweep_layers")
    path = run_dir / "storage" / f"glsim_sweep{suffix}.npz"
    if not layers or not glsim_sweep.save(path, accumulators, list(layers), params["k"]):
        return
    if metric_file is None:
        return
    data = glsim_sweep.load([path])
    current = (params["glsim_text_layer"], params["glsim_image_layer"], glsim_w)

    # Sanity check: at the current layers, the sweep's own code must give back
    # the Global and LSS computed by the original detector code.
    lines = []
    if current[0] in data["layers"] and current[1] in data["layers"]:
        t, i = data["layers"].index(current[0]), data["layers"].index(current[1])
        reference_global = np.concatenate([stacked["global_cos_matrix_true"], stacked["global_cos_matrix_false"]])
        reference_local = np.concatenate([stacked["top_k_cos_matrix_true"], stacked["top_k_cos_matrix_false"]])
        diff = max(np.abs(data["G"][:, t, i] - reference_global.ravel()).max(),
                   np.abs(data["L"][:, t, i] - reference_local.ravel()).max())
        lines.append(f"glsim sweep check: max |sweep - reference| at the current layers = {diff:.2e}")

    lines += glsim_sweep.report(data, current, run_dir / "figures" / f"glsim_sweep{suffix}.png")
    print("\n".join(lines))
    metric_file.write("\n".join(lines) + "\n")


def build_dataset(args):
    """Return ``(val_dir, coco_data, evaluator, question)`` for the benchmark.

    ``coco_data`` is the list of ``{"image", "image_id"}`` entries the loop
    consumes; ``evaluator`` exposes ``compute_hallucinations(img_id, cap)``.
    """
    cfg = DATASETS[args.dataset]
    val_dir = _resolve(cfg["val_dir"])
    annotation = _resolve(cfg["annotation"])

    if cfg["evaluator"] == "coco":
        evaluator = load_chair_evaluator(_resolve(cfg["chair_cache"]))
        with open(annotation, "r") as f:
            records = [json.loads(line) for line in f]
    elif cfg["evaluator"] == "object365":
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


def main():
    args = parse_args()
    fix_seed(args.seed)

    val_dir, coco_data, evaluator, question = build_dataset(args)
    args.evaluator = evaluator
    print(f"[data] dataset={args.dataset}, {len(coco_data)} entries")

    coco_gt = read_or_save_pkl(
        args, REPO_ROOT / "data" / f"{args.dataset}_data_{args.num_data}_{args.seed}.pkl", coco_data
    )

    lvlm = obtain_lvlm(args)

    # Accumulators for every score type GL_sim produces (recalled / hallucinated).
    accumulators = {key: [] for key in (
        "global_cos_matrix_true", "global_cos_matrix_false",
        "top_k_cos_matrix_true", "top_k_cos_matrix_false",
        "calibrated_local_true", "calibrated_local_false",
        "context_consistency_true", "context_consistency_false",
        "mean_prob_matrix_true", "mean_prob_matrix_false",
        "svar_true", "svar_false",
    )}

    print(param_dict[args.lvlm])

    # ---- metric log setup -------------------------------------------------
    run_stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run_dir = args.output_dir / args.lvlm / args.dataset / f"seed{args.seed}_{run_stamp}"
    run_dir.mkdir(parents=True, exist_ok=False)
    for name in ("log", "figures", "storage"):
        (run_dir / name).mkdir()
    print(f"Results: {run_dir}", flush=True)
    metric_path = run_dir / "log" / f"{args.dataset}_{args.lvlm}_{args.seed}_{run_stamp}.txt"
    run_start = time.time()
    metric_file = open(metric_path, "w")
    _write_metric_header(metric_file, args, run_start)

    for i, entry in enumerate(tqdm(coco_gt, desc="Processing Images")):
        args.current_id = entry["image"]
        image_filename = entry["image"]
        image_path = os.path.join(val_dir, image_filename)

        if not os.path.exists(image_path):
            print(f"Warning: Image {image_filename} not found. Skipping.")
            continue

        image = Image.open(image_path).convert("RGB")

        result = lvlm.generate(image, question, entry["image_id"], args)

        scores = compute_scores(
            args, result["vq_hidden_states"], result["answer_hidden_states"],
            result["output_ids"], result["image_start"], result["image_end"],
            result["answer_start"], result["tokens"], result["final_ans"], result["img_id"],
            lvlm, args.evaluator, result["answer_attentions"],
            **param_dict[args.lvlm],
        )

        for key, value in scores.items():
            accumulators.setdefault(key, []).extend(value)  # lens@* keys appear on first use

        suffix = f"_temp_0.01_{args.lvlm}_{args.dataset}_seed{args.seed}_{run_stamp}"
        if (i + 1) % 10 == 0 or (i + 1) == len(coco_gt):
            if not accumulators["mean_prob_matrix_true"] or not accumulators["mean_prob_matrix_false"]:
                continue

            stacked = {
                key: torch.cat(accumulators[key], dim=0).detach().to(torch.float32).cpu().numpy()
                for key in accumulators if not key.startswith("glsim_sweep")  # saved as .npz below
            }

            auroc, aupr, fpr = get_measures(stacked["mean_prob_matrix_true"], stacked["mean_prob_matrix_false"])
            print(f"{'[Calibration Confidence]':<26} AUROC: {auroc:>9.4f} | AUPR: {aupr:>9.4f} | FPR@95% TPR: {fpr:>9.4f}")
            if (i + 1) == len(coco_gt):
                _write_metric_row(metric_file, "Calibration Confidence", auroc, aupr, fpr)

            auroc, aupr, fpr = get_measures(stacked["context_consistency_true"], stacked["context_consistency_false"])
            print(f"{'[Context Consistency]':<26} AUROC: {auroc:>9.4f} | AUPR: {aupr:>9.4f} | FPR@95% TPR: {fpr:>9.4f}")
            plot_density(stacked["context_consistency_true"], stacked["context_consistency_false"], run_dir / "figures" / f"density_context_consistency{suffix}.jpeg")
            np.save(run_dir / "storage" / f"context_consistency_result{suffix}.npy",
                    {"true_scores": stacked["context_consistency_true"], "false_scores": stacked["context_consistency_false"]})
            if (i + 1) == len(coco_gt):
                _write_metric_row(metric_file, "Context Consistency", auroc, aupr, fpr)

            auroc, aupr, fpr = get_measures(stacked["global_cos_matrix_true"], stacked["global_cos_matrix_false"])
            print(f"{'[Global Score]':<26} AUROC: {auroc:>9.4f} | AUPR: {aupr:>9.4f} | FPR@95% TPR: {fpr:>9.4f}")
            np.save(run_dir / "storage" / f"global_score_result{suffix}.npy",
                    {"true_scores": stacked["global_cos_matrix_true"], "false_scores": stacked["global_cos_matrix_false"]})
            if (i + 1) == len(coco_gt):
                _write_metric_row(metric_file, "Global Score", auroc, aupr, fpr)

            auroc, aupr, fpr = get_measures(stacked["top_k_cos_matrix_true"], stacked["top_k_cos_matrix_false"])
            print(f"{'[Local Score]':<26} AUROC: {auroc:>9.4f} | AUPR: {aupr:>9.4f} | FPR@95% TPR: {fpr:>9.4f}")
            np.save(run_dir / "storage" / f"local_score_result{suffix}.npy",
                    {"true_scores": stacked["top_k_cos_matrix_true"], "false_scores": stacked["top_k_cos_matrix_false"]})
            if (i + 1) == len(coco_gt):
                _write_metric_row(metric_file, "Local Score", auroc, aupr, fpr)

            auroc, aupr, fpr = get_measures(
                stacked["calibrated_local_true"], stacked["calibrated_local_false"])
            print(f"{'[Calibrated Local]':<26} AUROC: {auroc:>9.4f} | AUPR: {aupr:>9.4f} | FPR@95% TPR: {fpr:>9.4f}")
            np.save(run_dir / "storage" / f"calibrated_local_result{suffix}.npy",
                    {"true_scores": stacked["calibrated_local_true"],
                     "false_scores": stacked["calibrated_local_false"]})
            if (i + 1) == len(coco_gt):
                _write_metric_row(metric_file, "calibrated local", auroc, aupr, fpr)

            auroc, aupr, fpr = get_measures(
                args.w * stacked["global_cos_matrix_true"] + (1 - args.w) * stacked["top_k_cos_matrix_true"],
                args.w * stacked["global_cos_matrix_false"] + (1 - args.w) * stacked["top_k_cos_matrix_false"],
            )
            print(f"{'[GLSIM]':<26} AUROC: {auroc:>9.4f} | AUPR: {aupr:>9.4f} | FPR@95% TPR: {fpr:>9.4f}")
            if (i + 1) == len(coco_gt):
                _write_metric_row(metric_file, "GLSIM", auroc, aupr, fpr)

            w = 0.4
            auroc, aupr, fpr = get_measures(
                (1 - w) * stacked["calibrated_local_true"] + w * stacked["context_consistency_true"],
                (1 - w) * stacked["calibrated_local_false"] + w * stacked["context_consistency_false"],
            )
            print(f"{'[Instruction Lens Score]':<26} AUROC: {auroc:>9.4f} | AUPR: {aupr:>9.4f} | FPR@95% TPR: {fpr:>9.4f}")
            if (i + 1) == len(coco_gt):
                _write_metric_row(metric_file, "Instruction Lens Score", auroc, aupr, fpr)

            auroc, aupr, fpr = get_measures(stacked["svar_true"], stacked["svar_false"])
            print(f"{'[SVAR]':<26} AUROC: {auroc:>9.4f} | AUPR: {aupr:>9.4f} | FPR@95% TPR: {fpr:>9.4f}")
            np.save(run_dir / "storage" / f"svar_result{suffix}.npy",
                    {"true_scores": stacked["svar_true"], "false_scores": stacked["svar_false"]})
            if (i + 1) == len(coco_gt):
                _write_metric_row(metric_file, "SVAR", auroc, aupr, fpr)

            _report_lens_ablation(stacked, run_dir / "storage", suffix,
                                  metric_file if (i + 1) == len(coco_gt) else None,
                                  args.w, w, param_dict[args.lvlm].get("scale", 0.1))

            if (i + 1) % 500 == 0 or (i + 1) == len(coco_gt):
                _report_glsim_sweep(accumulators, stacked, run_dir, suffix,
                                    metric_file if (i + 1) == len(coco_gt) else None,
                                    param_dict[args.lvlm], args.w)

    # ---- metric log footer (timing) --------------------------------------
    run_end = time.time()
    metric_file.write("-" * 64 + "\n")
    metric_file.write(f"{'end_time':<16}: {_fmt_ts(run_end)}\n")
    metric_file.write(f"{'elapsed':<16}: {run_end - run_start:.1f} s\n")
    metric_file.write("=" * 64 + "\n")
    metric_file.close()
    print(f"[done] metrics -> {metric_path}")


if __name__ == "__main__":
    main()
