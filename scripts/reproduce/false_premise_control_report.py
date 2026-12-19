"""Measure how wording and image swaps affect generic confidence."""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from report_io import write_report

import numpy as np
from sklearn.metrics import roc_auc_score

from false_premise_common import GENERIC_PROMPT, _dataset_sha256
import false_premise_final_report as base


PERMUTATIONS = 32
DONORS = {
    "own": GENERIC_PROMPT,
    "list": "List the objects visible in this image.",
    "question": "What objects can you see in this image?",
    "permuted": GENERIC_PROMPT,
}
RECORDED = ("InsLen", "GenericCAFe", "V1", "V2")
TIMINGS = ("original", "cached_generic", "uncached_generic")
LEVELS = (*base.PROMPTS, "mean", "worst")


def read_controls(path, images):
    """Require a single complete control record per fresh image."""
    controls, times = {}, []
    with path.open() as stream:
        for row in map(json.loads, stream):
            image = row["image"]
            if image in controls or image not in images:
                raise ValueError(f"Duplicate or unknown image {image} in {path}")
            controls[image] = row
            if row["timings_ms"] is not None:
                values = [row["timings_ms"][k] for k in TIMINGS]
                if not all(math.isfinite(t) and t > 0 for t in values):
                    raise ValueError(f"Invalid timing in {path} for {image}")
                times.append(values)
    if controls.keys() != images:
        raise ValueError(f"Missing {len(images - controls.keys())} images in {path}")
    summary = {"samples": len(times)}
    for j, k in enumerate(TIMINGS):
        summary[k] = (
            dict(zip(("median", "p90"), np.percentile(np.asarray(times)[:, j], [50, 90])))
            if times
            else None
        )
    return controls, summary


def read_scores(path, pairs):
    """Keep only fresh rows, retaining token IDs needed by the controls."""
    blocks = defaultdict(dict)
    with path.open() as stream:
        for row in map(json.loads, stream):
            if row["cohort"] != "fresh":
                continue
            mode, prompt, key = row["mode"], row["condition"], row["pair_id"]
            pair = pairs.get(key)
            if (
                not pair
                or mode not in base.MODES
                or prompt not in base.PROMPTS
                or key in blocks[mode, prompt]
                or any(row[k] != pair[k] for k in ("image", "label", "dataset"))
                or row["question"] != pair["natural_questions"][prompt]
            ):
                raise ValueError(f"Unmatched or duplicate {mode}/{prompt}/{key} in {path}")
            scores = row["scores"]
            if scores is None:
                if mode != "natural":
                    raise ValueError(f"Missing fixed score for {key}")
                blocks[mode, prompt][key] = None
                continue
            token = row["target_token_id"]
            if (
                not isinstance(token, int)
                or token < 0
                or scores["GenericCAFe"] <= 0
                or not all(math.isfinite(scores[m]) for m in (*RECORDED, "LSS"))
                or not math.isclose(
                    scores["V2"], scores["LSS"] * scores["GenericCAFe"], rel_tol=1e-6, abs_tol=1e-12
                )
            ):
                raise ValueError(f"Inconsistent score for {mode}/{prompt}/{key} in {path}")
            blocks[mode, prompt][key] = (str(token), scores)
    for mode in base.MODES:
        for prompt in base.PROMPTS:
            if blocks[mode, prompt].keys() != pairs.keys():
                raise ValueError(f"Incomplete {mode}/{prompt} in {path}")
    return blocks


def prompt_result(pairs, block, controls, comparisons):
    """Use the same eligible labels for all arms, including donor permutations."""
    labels, scores = [], []
    factors = {k: [] for k in DONORS}
    for key, record in block.items():
        if record is None:
            continue
        token, s = record
        image = pairs[key]["image"]
        labels.append(pairs[key]["label"])
        scores.append(s)
        for arm in factors:
            factors[arm].append(controls[image][arm][token])
        # Multiple prompts can query one vocabulary ID in one image. Count
        # this numerical check only once per unique image and token.
        check = (s["GenericCAFe"], factors["own"][-1])
        if comparisons.setdefault((image, token), check) != check:
            raise ValueError(f"Inconsistent generic scores for {image}/{token}")
    if len(set(labels)) < 2:
        raise ValueError("Both labels required for AUROC")
    y = np.asarray(labels)
    lss = np.asarray([s["LSS"] for s in scores])
    auc = {m: 100 * roc_auc_score(y, [s[m] for s in scores]) for m in RECORDED}
    per_permutation = {}
    for arm, rows in factors.items():
        x = np.asarray(rows, dtype=float)
        is_perm = arm == "permuted"
        shape = (len(y), PERMUTATIONS) if is_perm else (len(y),)
        if x.shape != shape or not np.isfinite(x).all() or (x < 0).any() or (x > 1).any():
            raise ValueError(f"Invalid control factor for {arm}")
        columns = x.T if is_perm else x[None, :]
        for method, matrix in (("GenericCAFe", columns), ("V2", columns * lss)):
            name = f"{method}_{arm}"
            values = [100 * roc_auc_score(y, col) for col in matrix]
            auc[name] = float(np.mean(values))
            if is_perm:
                per_permutation[name] = values
    return dict(
        AUROC=auc,
        per_permutation=per_permutation,
        pairs=len(y),
        present=int(y.sum()),
        absent=int(len(y) - y.sum()),
    )


def contrasts(auc):
    """Use replayed own-image factors as the reference for image substitution."""
    differences = {"V2_minus_GenericCAFe": auc["V2"] - auc["GenericCAFe"]}
    for arm in DONORS:
        differences[f"V2_minus_GenericCAFe_{arm}"] = auc[f"V2_{arm}"] - auc[f"GenericCAFe_{arm}"]
    for method in ("GenericCAFe", "V2"):
        differences[f"{method}_own_minus_recorded"] = auc[f"{method}_own"] - auc[method]
        differences[f"{method}_own_minus_permuted"] = auc[f"{method}_own"] - auc[f"{method}_permuted"]
        for arm in ("list", "question"):
            differences[f"{method}_{arm}_minus_own"] = auc[f"{method}_{arm}"] - auc[f"{method}_own"]
    return differences


def aggregate(views, reduce):
    names = views[0]["AUROC"].keys()
    return {"AUROC": {m: float(reduce([v["AUROC"][m] for v in views])) for m in names}}


def analyze(root):
    cells, _, digest = base.read_manifest(root)
    pairs = cells["fresh", "mscoco"]
    images = {pair["image"] for pair in pairs.values()}
    if len(images) != 1000:
        raise ValueError("This control analysis requires all 1,000 fresh images")
    report = dict(
        manifest_sha256=digest,
        images=len(images),
        donor_prompts=DONORS,
        permutations=PERMUTATIONS,
        timing_unit="milliseconds",
        units="AUROC in percent and paired differences in percentage points",
        modes={mode: {"models": {}} for mode in base.MODES},
        checks={},
        timings_ms={},
    )
    design_path = root / "controls" / "design.json"
    if design_path.exists():
        design = json.loads(design_path.read_text())
        shifts = design["shifts"]
        if (
            design["manifest_sha256"] != digest
            or set(design["images"]) != images
            or len(design["images"]) != len(images)
            or len(shifts) != PERMUTATIONS
            or len(set(shifts)) != PERMUTATIONS
            or not all(0 < x < len(images) for x in shifts)
            or any(design["prompts"][k] != DONORS[k] for k in ("own", "list", "question"))
        ):
            raise ValueError("Saved donor design does not match the score cohort or prompt controls")
        report["design_sha256"] = _dataset_sha256(design_path)
        report["permutation_seed"] = design["seed"]
    for model in base.MODELS:
        score_path = root / "scores" / model / "scores.jsonl"
        config_path = root / "controls" / f"{model}.config.json"
        if config_path.exists():
            cfg = json.loads(config_path.read_text())
            if (
                cfg["model"] != model
                or cfg["score_sha256"] != _dataset_sha256(score_path)
                or cfg["design_sha256"] != report.get("design_sha256")
            ):
                raise ValueError(f"The saved controls use different scores or assignments for {model}")
        controls, times = read_controls(root / "controls" / f"{model}.jsonl", images)
        if design_path.exists() and times["samples"] != design["timed"]:
            raise ValueError(f"Incomplete timing sample for {model}")
        report["timings_ms"][model] = times
        blocks = read_scores(score_path, pairs)
        comparisons = {}
        for mode in base.MODES:
            views = {
                c: prompt_result(pairs, blocks[mode, c], controls, comparisons) for c in base.PROMPTS
            }
            entries = list(views.values())
            # For permuted controls, the worst condition is the minimum of
            # six prompt-level means over permutations. Every prompt's full
            # vector of 32 AUROCs remains in the JSON for inspection.
            views["mean"] = aggregate(entries, np.mean)
            views["worst"] = aggregate(entries, np.min)
            for v in views.values():
                v["delta_pp"] = contrasts(v["AUROC"])
            report["modes"][mode]["models"][model] = views
        original, own = np.asarray(list(comparisons.values())).T
        errors = np.abs(own - original)
        drift = {
            m: max(
                abs(g["models"][model][c]["delta_pp"][f"{m}_own_minus_recorded"])
                for g in report["modes"].values()
                for c in base.PROMPTS
            )
            for m in ("GenericCAFe", "V2")
        }
        report["checks"][model] = dict(
            unique_image_tokens=len(original),
            max_abs=float(errors.max()),
            median_abs_relative=float(np.median(errors / original)),
            max_abs_auroc_drift_pp=drift,
        )
        print(f"Checked {model}", flush=True)
    for group in report["modes"].values():
        group["macro"] = {}
        for level in LEVELS:
            v = aggregate([s[level] for s in group["models"].values()], np.mean)
            v["delta_pp"] = contrasts(v["AUROC"])
            group["macro"][level] = v
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=base.DEFAULT_ROOT)
    args = parser.parse_args()
    result = analyze(args.root)
    write_report(args.root / "controls/report.json", result)
    print(f"Saved reports in {args.root / 'controls'}", flush=True)


if __name__ == "__main__":
    main()
