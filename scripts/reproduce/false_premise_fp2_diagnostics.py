"""Analyze InsLen confidence substitution and robustness on completed FP2 runs.

The inputs are the scale runner's unmodified per-pair test scores. Nothing is
trained. The interim swap uses the recipient's LSS and context consistency
with the donor's two instruction probabilities. The original context positions
are retained. These swaps require a second prompt on the same image and are
post-hoc diagnostics. Intervals use a common image bootstrap within a dataset.
"""
from pathlib import Path
import argparse
from collections import defaultdict
import json

import numpy as np
from sklearn.metrics import roc_auc_score
from false_premise_scale_report import read_manifest, bootstrap_weights, distribution
from false_premise_common import _weighted_auc_draws

C, P, X, T, G = "conditional", "presupposing", "false_premise_2", "please_find", "generic"
MODELS = ("llava-1.5-7b-hf", "QwenVL3", "llava-one-version1.5")
METHODS = ("InsLen", "GLSIM", "SVAR", "LSS")
DATA = ("pope", "mscoco", "objects365")


def records(root, model, run):
    """Require identical targets, labels and fixed response tokens across prompts."""
    by_pair = defaultdict(dict)
    token_info = {}
    for stage, wanted in [("teacher", (G,)), ("extra_teacher", (C, P, X, T))]:
        folder = root / stage / model
        config = json.loads((folder / "config.json").read_text())
        if config["manifest_sha256"] != run["digest"] or config["model"] != model:
            raise ValueError("Mismatched score source")
        if stage == "teacher":
            settings = config["settings"]
        elif settings != config["settings"]:
            raise ValueError("Detector configuration changed")
        with (folder / "test_scores.jsonl").open() as stream:
            for line in stream:
                row = json.loads(line)
                cond, key, ds = row["condition"], row["pair_id"], row["dataset"]
                if cond not in wanted:
                    continue
                pair = run["datasets"][ds][key]
                identity = (row["response_token_ids"], row["target_token_index"])
                if (any(row[f] != pair[f] for f in ("image", "target", "label", "fixed_answer"))
                        or identity != token_info.setdefault(key, identity) or cond in by_pair[key]):
                    raise ValueError(f"Inconsistent pair for {key}")
                row_scores = row["scores"].copy()
                trace = row["instruction_trace"]
                row_scores["length"] = len(trace)
                if cond == X:
                    predecessors = [i for i, pos in enumerate(trace) if pos["precedes_target"]]
                    if len(predecessors) != 2:
                        raise ValueError(f"Expected repeated target for {key}")
                    values = np.array([pos["p_target"] for pos in trace])
                    row_scores["peak_second"] = int(values.argmax() == predecessors[1] and
                                                    (values == values.max()).sum() == 1)
                    row_scores["mask"] = row["weighting"]["0.0"]["InsLen"]
                by_pair[key][cond] = row_scores
    return by_pair, settings["InsLen"]["weight"]


def same_name(y, names, a, b):
    """Average within-name AUROCs only over names occurring with both labels."""
    values = []
    for name in np.unique(names):
        mask = names == name
        if np.unique(y[mask]).size == 2:
            values.append([100 * roc_auc_score(y[mask], s[mask]) for s in (a, b)])
    av = np.mean(values, axis=0)
    return dict(names=len(values), conditional=float(av[0]), fp2=float(av[1]), delta=float(av[1]-av[0]))


def evaluate(pairs, by_pair, w, weights):
    keys = sorted(pairs)
    labels = np.array([pairs[k]["label"] for k in keys])
    names = np.array([pairs[k]["target"] for k in keys])
    _, index = np.unique([pairs[k]["image"] for k in keys], return_inverse=True)

    def col(c, field):
        return np.array([by_pair[k][c][field] for k in keys])

    def swap(recipient, donor):
        mean = col(recipient, "InstructionConfidence")
        if np.any(mean <= 0):
            raise ValueError("Cannot recover context consistency with zero confidence")
        context = col(recipient, "CCS") / mean
        return (w * col(recipient, "LSS") * col(donor, "CAFe")
                + (1 - w) * context * col(donor, "InstructionConfidence"))

    def auc(x):
        draws = [np.asarray([roc_auc_score(labels, x)])]
        for start in range(0, len(weights), 128):
            draws.append(_weighted_auc_draws(labels, x, weights[start:start+128, index]))
        return 100 * np.concatenate(draws)

    for c in (P, X, C, T, G):
        np.testing.assert_allclose(swap(c, c), col(c, "InsLen"), rtol=4e-5, atol=1e-7)
    a = {c: auc(col(c, "InsLen")) for c in (P, X, C, T, G)}
    a["mask"] = auc(col(X, "mask"))
    # Apply the identical generic donor to all four prompts to check whether
    # the change in discrimination is specific to FP2 or carries across prompts.
    for recipient, donor in [(X, C), (C, X), (X, P), (P, X), (T, P), (P, T),
                             (X, G), (C, G), (P, G), (T, G)]:
        a[recipient + "_from_" + donor] = auc(swap(recipient, donor))
    for key in list(a):
        if "_from_" in key:
            recipient, donor = key.split("_from_")
            a[key + "_gain"] = a[key] - a[recipient]
            a[key + "_vs_donor"] = a[key] - a[donor]
    a["mask_gain"] = a["mask"] - a[X]
    a["fp2_delta"] = a[X] - a[C]
    a["please_delta"] = a[T] - a[P]
    a["fp2_delta_generic"] = a[X + "_from_generic"] - a[C + "_from_generic"]
    a["please_delta_generic"] = a[T + "_from_generic"] - a[P + "_from_generic"]
    notes = {"pairs": len(keys), "peak_second": int(col(X, "peak_second").sum()),
             "where_please_equal_tokens": int((col(P, "length") == col(T, "length")).sum()),
             "same_name": {m: same_name(labels, names, col(C, m), col(X, m)) for m in METHODS}}
    return a, notes


def summary(groups):
    return {k: distribution(np.mean([g[k] for g in groups], axis=0)) for k in groups[0]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/false_premise_scale_9174"))
    parser.add_argument("--bootstrap", type=int, default=2000)
    args = parser.parse_args()
    run = read_manifest(args.root)
    draws = bootstrap_weights(run, args.bootstrap)
    result = {"bootstrap": args.bootstrap, "seed": run["seed"], "cells": {}, "models": {},
              "manifest_sha256": run["digest"], "units": "AUROC percent and percentage points"}
    groups = []
    for m in MODELS:
        rows, w = records(args.root, m, run)
        parts = []
        for ds in DATA:
            a, notes = evaluate(run["datasets"][ds], rows, w, draws[ds])
            parts.append(a)
            result["cells"][m+"/"+ds] = dict(notes, auroc=summary([a]))
        result["models"][m] = summary(parts)
        groups.extend(parts)
        print(m, "finished", flush=True)
    result["macro"] = summary(groups)
    out = args.root / "fp2_diagnostics.json"
    out.with_suffix(".tmp").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    out.with_suffix(".tmp").replace(out)
    for k, v in result["macro"].items():
        print(k, round(v["estimate"], 2), np.round(v["ci95"], 2) if v["ci95"] else "")


if __name__ == "__main__":
    main()

