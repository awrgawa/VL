"""Extract the early study tables from the original experiment directory."""

import argparse
import json
from bisect import bisect_left, bisect_right
from collections import defaultdict
from math import isclose
from pathlib import Path
from statistics import mean


MODELS = {"LLaVA": "llava-1.5-7b-hf", "Qwen": "QwenVL3", "OneVision": "llava-one-version1.5"}
METHODS = ("InsLen", "GLSIM", "SVAR")
DATASETS = ("POPE", "MSCOCO", "Objects365")
C, WHERE, REPEATED = "conditional", "presupposing", "false_premise_2"

# Reference pairs are AUROC / AUPR in percent, in model order then method order.
# Lai et al., Instruction Lens Score, Tables 1 and 2 (arXiv v1).
PAPER = {
    "MSCOCO": (
        ("86.93/96.38", "83.24/93.81", "73.97/91.33"),
        ("81.02/96.70", "73.32/93.41", "75.36/93.44"),
        ("82.41/96.99", "68.03/93.24", "73.08/95.13"),
    ),
    "Objects365": (
        ("76.32/78.49", "72.16/76.04", "68.18/76.82"),
        ("77.44/80.12", "69.33/72.61", "70.84/78.63"),
        ("72.66/81.73", "67.56/70.91", "67.86/80.13"),
    ),
    "POPE": (
        ("83.94/96.14", "70.13/87.32", "51.62/85.21"),
        ("75.42/93.70", "68.24/88.44", "61.47/88.23"),
        ("76.50/95.90", "60.60/87.89", "63.62/85.00"),
    ),
}

# Team Sitamo interim report, Table 1 and midterm slides 22–23.
MIDTERM = {
    "MSCOCO": (
        ("86.26/95.61", "82.31/93.37", "75.27/92.05"),
        ("77.00/93.43", "52.24/82.07", "73.47/91.79"),
        ("81.01/95.22", "67.18/89.55", "72.71/92.82"),
    ),
    "Objects365": (
        ("74.26/87.42", "71.04/84.04", "68.49/83.83"),
        ("54.23/73.98", "41.97/61.82", "60.71/75.59"),
        ("63.79/84.82", "63.05/81.45", "67.69/85.85"),
    ),
    "POPE": (
        ("60.25/90.95", "39.66/81.73", "39.53/83.46"),
        ("53.59/89.08", "51.74/89.72", "49.92/89.15"),
        ("80.8/96.9", "48.9/88.4", "43.6/87.3"),
    ),
    "Yes-only": (
        ("78.8/95.0", "38.2/84.3", "41.0/84.9"),
        ("69.7/95.5", "55.4/93.1", "50.2/92.1"),
        ("84.7/98.9", "35.5/91.6", "48.5/93.9"),
    ),
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def percent(items):
    return [100 * value for value in items]


def pair(metrics):
    return percent(metrics[k] if k in metrics else metrics[k.upper()] for k in ("auroc", "aupr"))


def reference(table, dataset, model, method):
    text = table[dataset][list(MODELS).index(model)][METHODS.index(method)]
    return [float(value) for value in text.split("/")]


def reproduction(root):
    """Look up each test score using its validation selection, including both POPE filters."""
    report = read(root / "report.json")["models"] if (root / "report.json").exists() else None
    rows, yes_rows = [], []
    for dataset in PAPER:
        for model, key in MODELS.items():
            run = report[key][dataset] if report else None
            if dataset == "POPE":
                folder = root / "pope" / key
                raw = read(folder / "metrics.json")
                intervals = read(folder / "image_bootstrap.json")["protocol"]
                methods = run["protocols"]["pooled"]["methods"] if run else None
                selected = raw["selected"]["pooled"]
                val, test = [raw[s]["pooled"]["macro_mean"] for s in ("validation", "test")]
                yes_val, yes_test = [raw[s]["yes-only"]["macro_mean"] for s in ("validation", "test")]
            else:
                raw = read(root / "caption" / key / dataset / "summary.json")
                methods = run["methods"] if run else None
                selected = raw["selected"]
                val, test = raw["validation"]["metrics"], raw["test"]["metrics"]

            for method in METHODS:
                result, setting = methods[method] if methods else None, selected[method]
                paper = reference(PAPER, dataset, model, method)
                if result and (
                    result["selected_name"] != setting
                    or not isclose(100 * result["paper_auroc"], paper[0])
                    or pair(val[setting]) != pair(result["validation"])
                    or pair(test[setting]) != pair(result["held_out"])
                ):
                    raise ValueError(f"Conflicting results for {dataset} {model} {method}")
                ci = (
                    intervals["pooled"][method]["auroc_ci95"]
                    if dataset == "POPE"
                    else test[setting]["auroc_ci95_image_bootstrap"]
                )
                rows.append(
                    dict(
                        dataset=dataset,
                        model=model,
                        method=method,
                        setting=setting,
                        paper=paper,
                        midterm=reference(MIDTERM, dataset, model, method),
                        validation=pair(val[setting]),
                        test=pair(test[setting]),
                        test_auroc_ci95=percent(ci),
                    )
                )

                if dataset == "POPE":
                    yes = raw["selected"]["yes-only"][method]
                    yes_rows.append(
                        dict(
                            model=model,
                            method=method,
                            yes_setting=yes,
                            midterm=reference(MIDTERM, "Yes-only", model, method),
                            filter_only=pair(yes_test[setting]),
                            validation=pair(yes_val[yes]),
                            test=pair(yes_test[yes]),
                            test_auroc_ci95=percent(intervals["yes-only"][method]["auroc_ci95"]),
                        )
                    )
    return rows, yes_rows


def find_components(path):
    """Recover Find's individual factors, giving each POPE category equal weight."""
    grouped = defaultdict(list)
    with path.open(encoding="utf-8") as responses:
        for line in responses:
            row = json.loads(line)
            if row.get("components"):
                for source in row["source"]:
                    grouped[source.get("category", "all")].append((row["label"], row["components"]))

    def auroc(rows, key):
        negatives = sorted(values[key] for label, values in rows if label == 0)
        positives = (values[key] for label, values in rows if label == 1)
        # Average the two insertion ranks to assign ties half credit.
        return mean(
            (bisect_left(negatives, p) + bisect_right(negatives, p)) / (2 * len(negatives))
            for p in positives
        )

    fields = ("LocalVisualSimilarity", "S_cafe", "InstructionConfidence", "ContextConsistency")
    return {key: 100 * mean(auroc(rows, key) for rows in grouped.values()) for key in fields}


def midterm(root):
    studies = read(root / "llava_components_20261027_141303_KST/analysis/analysis.json")["datasets"]
    find = root / "llava_find_only_20261027_205852_KST"
    trace = read(find / "instruction_subset/analysis.json")
    output = {}
    for dataset, study in studies.items():
        scores = {}
        for prompt, row in study["conditions"].items():
            scores[prompt] = {
                k: 100 * v["AUROC"] for k, v in row["metrics"].items() if k not in ("LSS", "Global")
            }
        summary = read(find / dataset / "summary.json")
        metrics = (
            summary["category_mean"]["find_only"]
            if dataset == "pope"
            else summary["overall"]["conditions"]["find_only"]["metrics"]
        )
        scores["find_only"] = {k: 100 * metrics[k]["AUROC"] for k in (*METHODS, "CLS", "CCS")}
        scores["find_only"].update(find_components(find / dataset / "responses.jsonl"))
        if not isclose(scores["find_only"]["InstructionConfidence"], 100 * metrics["MeanProb"]["AUROC"]):
            raise ValueError(f"Inconsistent Find confidence on {dataset}")

        sample = trace["summary"][dataset]["stratified_random"][REPEATED]
        peaks = [
            row["max_before_second"]
            for row in trace["records"]
            if row["dataset"] == dataset
            and row["condition"] == REPEATED
            and row["reason"] == "stratified_random"
        ]
        if (sum(peaks), len(peaks)) != (sample["max_before_second"], sample["n"]):
            raise ValueError(f"Inconsistent peak counts on {dataset}")
        swap = next(
            x["AUROC"] for x in study["substitutions"] if x["base"] == REPEATED and x["donor"] == WHERE
        )
        output[dataset] = dict(
            pairs=study["pairs"],
            find_scored=summary["overall"]["paired_scored"],
            auroc=scores,
            repeated_with_where_confidence=100 * swap["replace_both_confidences"],
            repeated_peak_before_second=sum(peaks),
            stratified_sample=len(peaks),
        )
    return output


def initial(root):
    output = {}
    for model, key in MODELS.items():
        natural = read(root / "natural" / key / "summary.json")
        fixed = read(root / "teacher" / key / "metrics.json")["test"]["fixed"]
        for dataset in DATASETS:
            cell = natural[dataset.lower()]
            test = cell["test"]
            caption = test["coverage"]["generic"]["all_scored_metrics"]["InsLen"]
            validation = test["generic_threshold_analysis"]["generic_validation"]["InsLen"]
            matched = test["paired_against_conditional"][REPEATED]
            row = dict(
                validation_mentions=[validation["present"], validation["absent"]],
                test_mentions=[caption["present"], caption["absent"]],
                test_caption=pair(caption),
                natural_pairs=matched["scored_pairs"],
                natural_C_Repeated=percent(matched[q]["InsLen"]["AUROC"] for q in (C, REPEATED)),
            )
            if dataset.lower() in fixed:
                study = fixed[dataset.lower()]["contrasts"]
                for variant, contrast in study.items():
                    suffix = "_paraphrase" if variant == "paraphrase" else ""
                    scores = contrast["AUROC"]
                    row[variant] = {
                        k: percent(scores[q + suffix][k]["AUROC"] for q in (C, WHERE))
                        for k in ("InsLen", "LSS")
                    }
                    row[variant]["delta_G_ci95"] = percent(contrast["ci95"])
            output[f"{model}/{dataset}"] = row
    return output


def discovery(root):
    study = read(root / "analysis.json")
    fp = read(root / "fp2_diagnostics.json")
    if study["manifest_sha256"] != fp["manifest_sha256"]:
        raise ValueError("Discovery and substitution runs used different samples")
    output = {}
    for mode, source in (("fixed", "extra_teacher"), ("natural", "natural")):
        run = study["test"][source]
        cells = {}
        for model, key in MODELS.items():
            for dataset in DATASETS:
                name = f"{key}/{dataset.lower()}"
                result = run["cells"][name]
                matched = result["matched"]["C→FP2"]
                row = dict(
                    pairs=matched["pairs"],
                    C=matched[C]["InsLen"]["AUROC"],
                    Repeated=matched[REPEATED]["InsLen"]["AUROC"],
                    change_ci95=result["effects"]["C→FP2"]["methods"]["InsLen"]["ci95"],
                )
                if mode == "fixed":
                    cell = fp["cells"][name]
                    row.update(
                        peak_before_second=cell["peak_second"],
                        Repeated_from_C=cell["auroc"]["false_premise_2_from_conditional"]["estimate"],
                        C_from_Repeated=cell["auroc"]["conditional_from_false_premise_2"]["estimate"],
                    )
                cells[f"{model}/{dataset}"] = row
        effects = run["macro"]["effects"]
        contrasts = {
            q.replace("FP2", "Repeated"): {m: v["estimate"] for m, v in effects[q]["methods"].items()}
            for q in ("C→Where", "C→Find", "C→FP2", "Where→Please")
            if q in effects
        }
        output[mode] = dict(
            cells=cells, changes=contrasts, change_ci95=effects["C→FP2"]["methods"]["InsLen"]["ci95"]
        )
    output["swap_ci95"] = {
        label: {
            "gain": fp["macro"][name + "_gain"]["ci95"],
            "vs_donor": fp["macro"][name + "_vs_donor"]["ci95"],
        }
        for label, name in (
            ("Repeated_from_C", "false_premise_2_from_conditional"),
            ("C_from_Repeated", "conditional_from_false_premise_2"),
        )
    }
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "results", type=Path, help="Original results/ tree with summaries and Find responses"
    )
    root = parser.parse_args().results
    reproduction_rows, yes_only = reproduction(root / "reproduction_9173")
    data = {
        "units": "Percent and percentage points. Metric pairs are [AUROC, AP]. Mentions are [present, absent].",
        "reproduction": reproduction_rows,
        "yes_only": yes_only,
        "midterm": midterm(root / "extension"),
        "initial": initial(root / "false_premise_9173"),
        "discovery": discovery(root / "false_premise_scale_9174"),
    }
    print(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
