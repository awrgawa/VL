"""Compare scoring rules with a paired image bootstrap."""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

import false_premise_final_report as base
from report_io import write_report, write_text


ROOT = Path("results/s1s2_wide_9175")
PROMPTS = base.PROMPTS
LEVELS = (*PROMPTS, "mean", "worst")
TITLES = ("Conditional", "Neutral", "Where", "Find", "Repeated", "Activity", "Mean", "Worst")
GROUPS = {"fresh": "New MSCOCO", "old": "Reused images", "9173": "Reused 9173", "9174": "Reused 9174"}
BASELINES = ("InsLen", "LSS", "CLS", "GLSIM", "SVAR", "GenericCAFe")
REFERENCES = {**{m: m for m in BASELINES}, "Generic_CLS": "V2", "Generic_Conf": "V1"}
CONTEXTS = ("Generic", "Inventory", "MC_object", "MC_item", "Prefix")
METHODS = (
    *BASELINES,
    *(f"{s}_{r}" for s in CONTEXTS for r in ("CLS", "Conf", "Full")),
    "Blend_CLS",
    "Routed_CLS",
)
COMPARISONS = (
    ("Generic_CLS", "InsLen"),
    ("Prefix_CLS", "Generic_CLS"),
    ("Prefix_Conf", "Generic_Conf"),
    ("Prefix_Full", "Generic_Full"),
    ("Prefix_Full", "InsLen"),
    ("Prefix_Full", "Inventory_Conf"),
    ("Prefix_Full", "Inventory_Full"),
    ("Blend_CLS", "Generic_CLS"),
    ("Routed_CLS", "Generic_CLS"),
)
PAIRED = tuple(dict.fromkeys(m for pair in COMPARISONS for m in pair))


def read_blocks(root, source, model, cells, partial, timing=None):
    """Reject duplicate keys, changed populations, token drift or missing scores."""
    blocks, diagnostics = defaultdict(dict), {}
    path = root / "scores" / model / "scores.jsonl"
    if partial and not path.is_file():
        return blocks, diagnostics
    anchors = {}
    with (source / "scores" / model / "scores.jsonl").open("rb") as stream:
        for row in map(json.loads, stream):
            k = row["mode"], row["condition"], row["pair_id"]
            if k in anchors:
                raise ValueError(f"Duplicate archived key {model}/{k}")
            scores = row["scores"]
            values = None if scores is None else tuple(scores[m] for m in REFERENCES.values())
            anchors[k] = row["target_token_id"], values
    with path.open("rb") as stream:
        for line_no, line in enumerate(stream, 1):
            if partial and not line.endswith(b"\n"):
                break
            r = json.loads(line)
            mode, c, key = r["mode"], r["condition"], r["pair_id"]
            group = "fresh" if r["cohort"] == "fresh" else "old"
            ds = r["dataset"]
            p = cells.get((group, ds), {}).get(key)
            where = f"{path}:{line_no}"
            if (
                mode not in base.MODES
                or c not in PROMPTS
                or p is None
                or r.get("model", model) != model
                or (mode, c, key) not in anchors
                or any(r[field] != p[field] for field in ("image", "target", "label", "cohort"))
            ):
                raise ValueError(f"Invalid or duplicate score record at {where}")
            token, ref = anchors.pop((mode, c, key))
            s = r["scores"]
            if (
                token != r["target_token_id"]
                or (s is None) != (ref is None)
                or (s is None and mode == "fixed")
            ):
                raise ValueError(f"Target token or coverage changed at {where}")
            if s is not None:
                if not all(isinstance(s.get(m), (int, float)) and math.isfinite(s[m]) for m in METHODS):
                    raise ValueError(f"Missing or nonfinite score at {where}")
                if tuple(s[m] for m in REFERENCES) != ref:
                    raise ValueError(f"Archived reference differs at {where}")
                if timing is not None and "context_ms" in r:
                    times = r["context_ms"]
                    if (
                        mode != "fixed"
                        or group != "fresh"
                        or c != base.C
                        or r["image"] in timing
                        or set(times) != set(CONTEXTS)
                        or not all(math.isfinite(t) and t > 0 for t in times.values())
                    ):
                        raise ValueError(f"Unexpected timing sample at {where}")
                    timing[r["image"]] = times
                if "words_before_name" in r:
                    generic = r["words_before_name"] < 3
                    if s["Routed_CLS"] != s["Generic_CLS" if generic else "Prefix_CLS"]:
                        raise ValueError(f"Inconsistent routing at {where}")
                    diagnostics[mode, c, key] = generic, r.get("generic_rel_error")
            blocks[group, ds, mode][c, key] = None if s is None else tuple(s[m] for m in METHODS)
    return blocks, diagnostics


def routing(pairs, mode, diagnostics):
    """Count single-query and cached generic lookups implied by the score rule."""
    rows = [
        (pair["image"], *diagnostics[mode, c, k])
        for k, pair in pairs.items()
        for c in PROMPTS
        if (mode, c, k) in diagnostics
    ]
    if rows:
        return dict(
            queries=len(rows),
            generic_queries=sum(use for _, use, _ in rows),
            images=len({name for name, _, _ in rows}),
            generic_images=len({name for name, use, _ in rows if use}),
            max_generic_relative_error=max((e for _, _, e in rows if e is not None), default=None),
        )


def evaluate(pairs, block, samples):
    """Use all scorable pairs per prompt and intersections for wording contrasts."""
    positions, weights = samples
    keys = sorted(pairs)
    y = np.array([pairs[k]["label"] for k in keys])
    image = np.array([positions[pairs[k]["image"]] for k in keys])
    masks = {c: np.array([block[c, k] is not None for k in keys]) for c in PROMPTS}
    cache = {}

    def coverage(mask):
        present = int(y[mask].sum())
        return dict(
            pairs=int(mask.sum()),
            images=int(np.unique(image[mask]).size),
            present=present,
            absent=int(mask.sum()) - present,
        )

    def score(c, mask):
        ident = c, mask.tobytes()
        if ident not in cache:
            labels = y[mask]
            if np.unique(labels).size != 2:
                raise ValueError(f"Need both labels to score {c}")
            x = np.array([block[c, keys[i]] for i in np.flatnonzero(mask)]).T
            auc = np.array([100 * roc_auc_score(labels, v) for v in x])
            ap = np.array([100 * average_precision_score(labels, v) for v in x])
            draws = (
                np.array(
                    [base.auc_draws(labels, x[METHODS.index(m)], image[mask], weights) for m in PAIRED]
                )
                if len(weights)
                else np.empty((len(PAIRED), 0))
            )
            cache[ident] = auc, ap, draws
        return cache[ident]

    views = {c: score(c, masks[c]) for c in PROMPTS}
    for name, reduce in (("mean", np.mean), ("worst", np.min)):
        views[name] = tuple(reduce([views[c][i] for c in PROMPTS], axis=0) for i in range(3))
    matched = {}
    for name, right in base.CONTRASTS.items():
        shared = masks[base.C] & masks[right]
        a, b = score(base.C, shared), score(right, shared)
        views[name] = tuple(v - u for u, v in zip(a, b))
        matched[name] = coverage(shared)
    detail = dict(
        images=len(positions),
        pairs=len(keys),
        coverage={c: coverage(mask) for c, mask in masks.items()},
        matched=matched,
        summary=describe(views),
    )
    return detail, views


def describe(views):
    result = {}
    for level, (auc, ap, draws) in views.items():
        estimates = {m: np.r_[auc[METHODS.index(m)], draws[i]] for i, m in enumerate(PAIRED)}
        entry = {"AUROC": dict(zip(METHODS, map(float, auc))), "AP": dict(zip(METHODS, map(float, ap)))}
        if level in base.CONTRASTS:
            entry["changes"] = {m: base.interval(x) for m, x in estimates.items()}
        else:
            entry["differences"] = {
                f"{a} - {b}": base.interval(estimates[a] - estimates[b]) for a, b in COMPARISONS
            }
        result[level] = entry
    return result


def analyze(root, source, draws, partial):
    cells, seed, digest = base.read_manifest(source)
    groups = dict(cells)
    for (group, ds), pairs in cells.items():
        if group == "old":
            for cohort in ("9173", "9174"):
                groups[cohort, ds] = {k: p for k, p in pairs.items() if p["cohort"] == cohort}
    children = np.random.SeedSequence(seed).spawn(len(cells))
    samples = {
        k: base.image_weights(cells[k], child, draws) for k, child in zip(sorted(cells), children)
    }
    for k in groups.keys() - cells.keys():
        samples[k] = base.image_weights(groups[k], seed, 0)
    report = dict(
        manifest_sha256=digest,
        bootstrap=draws,
        seed=seed,
        partial=partial,
        methods=METHODS,
        prompts=PROMPTS,
        units="AUROC and AP in percent, changes in percentage points",
        groups={},
        progress=[],
        pending=[],
        context_timing_ms={},
    )
    matrices = defaultdict(list)
    for model in base.MODELS:
        timing = {}
        blocks, diagnostics = read_blocks(root, source, model, cells, partial, timing)
        if timing:
            report["context_timing_ms"][model] = dict(
                images=len(timing),
                values={
                    k: np.percentile([r[k] for r in timing.values()], [50, 90]).tolist()
                    for k in CONTEXTS
                },
            )
        for (group, ds), pairs in groups.items():
            parent = "fresh" if group == "fresh" else "old"
            for mode in base.MODES:
                block = blocks[parent, ds, mode]
                count = (
                    len(block)
                    if group == parent
                    else sum((c, k) in block for c in PROMPTS for k in pairs)
                )
                status = dict(
                    model=model,
                    group=group,
                    dataset=ds,
                    mode=mode,
                    rows=count,
                    expected=len(pairs) * len(PROMPTS),
                )
                if group == parent:
                    report["progress"].append(status)
                if count != status["expected"]:
                    if not partial:
                        raise ValueError(f"Incomplete scores {status}. Use --partial for a snapshot.")
                    if group == parent:
                        report["pending"].append(status)
                    continue
                key = f"{model}/{ds}"
                detail, matrix = evaluate(pairs, block, samples[group, ds])
                detail["routing"] = routing(pairs, mode, diagnostics)
                section = report["groups"].setdefault(group, {}).setdefault(mode, {"cells": {}})
                section["cells"][key] = detail
                matrices[group, mode].append(matrix)
                print(f"Scored {group}/{mode}/{key}", flush=True)
    for (group, mode), blocks in matrices.items():
        if len(blocks) == len(base.MODELS) * sum(g == group for g, _ in groups):
            averaged = {
                k: tuple(np.mean([b[k][i] for b in blocks], axis=0) for i in range(3)) for k in blocks[0]
            }
            report["groups"][group][mode]["macro"] = describe(averaged)
    return report


def markdown(report):
    stage = "Progress" if report["partial"] else "Results"
    n = sum(p["rows"] for p in report["progress"])
    total = sum(p["expected"] for p in report["progress"])
    parts = [
        f"# S1 and S2 · {stage}",
        f"{n:,} of {total:,} answer slots recorded, including unscorable answers.",
        "The positive label is annotated object presence. Each method uses the same scorable targets per prompt. "
        "The tables show AUROC / average precision (%). Within each model and dataset, Mean and Worst give "
        "the average and minimum over six questions separately for each method and metric. Macro results "
        "weight complete model–dataset cells equally. New MSCOCO and reused images remain separate.",
        "Generic_CLS is the prespecified comparison. Inventory_CLS is S1 and Prefix_Full is S2. "
        "The 9173 and 9174 breakdowns use subsets of the reused group. FP2 denotes Repeated.",
        "Blend_CLS and Routed_CLS are exploratory. Blend uses the geometric mean of the Generic and Prefix "
        "maxima times local similarity. Routed uses Generic_CLS for fewer than three words before the first "
        "target name and Prefix_CLS otherwise. The routing counts estimate demand for the generic pass, "
        "per scorable query or per image with caching across questions. They do not measure latency.",
    ]
    if report["bootstrap"]:
        parts.append(
            f"Intervals for AUROC differences use {report['bootstrap']:,} paired image bootstrap draws "
            "within each dataset and cohort. Each draw recomputes minima. Intervals are pointwise. "
            "The separate 9173 and 9174 breakdowns show point estimates only."
        )
    if report["partial"]:
        parts.extend(
            [
                "Only completed blocks have metrics. Macro summaries require every cell in the group.",
                base.table(
                    ["Model", "Group", "Dataset", "Mode", "Recorded", "Expected"],
                    [list(map(str, row.values())) for row in report["progress"]],
                ),
            ]
        )
    if report.get("context_timing_ms"):
        parts.append("## Time to extract scoring context on the shared GPU")
        parts.append(
            "Median / p90 milliseconds for one token on fixed Conditional answers, "
            "using the image prefix cache. S1 includes one auxiliary forward. "
            "Prefix reads the original hidden states. Generation, the original forward, "
            "local similarity and final recombination are excluded. "
            "Other jobs on the GPU affect elapsed times."
        )
        parts.append(
            base.table(
                ["Model", "Images", *CONTEXTS],
                [
                    [
                        model,
                        str(t["images"]),
                        *(f"{t['values'][k][0]:.2f} / {t['values'][k][1]:.2f}" for k in CONTEXTS),
                    ]
                    for model, t in report["context_timing_ms"].items()
                ],
            )
        )
    for group, title in GROUPS.items():
        for mode, data in report["groups"].get(group, {}).items():
            parts.append(f"## {title} · {mode}")
            if "macro" in data:
                scores = data["macro"]
                parts.append(
                    base.table(
                        ["Method", *TITLES],
                        [
                            [
                                m,
                                *(
                                    f"{scores[k]['AUROC'][m]:.2f} / {scores[k]['AP'][m]:.2f}"
                                    for k in LEVELS
                                ),
                            ]
                            for m in METHODS
                        ],
                    )
                )
                parts.append(
                    base.table(
                        ["AUROC difference (points)", "Mean", "Worst"],
                        [
                            [k, base.ci(v), base.ci(scores["worst"]["differences"][k])]
                            for k, v in scores["mean"]["differences"].items()
                        ],
                    )
                )
                parts.append(
                    base.table(
                        ["Matched AUROC change (points)", *base.CONTRASTS],
                        [
                            [m, *(base.ci(scores[k]["changes"][m]) for k in base.CONTRASTS)]
                            for m in PAIRED
                        ],
                    )
                )
            counts, rows, routes = [], [], []
            for key, cell in data["cells"].items():
                counts.append(
                    [
                        key,
                        str(cell["images"]),
                        *(
                            f"{x['present']} / {x['absent']}"
                            for x in (*cell["coverage"].values(), *cell["matched"].values())
                        ),
                    ]
                )
                if route := cell["routing"]:
                    routes.append(
                        [
                            key,
                            *(
                                f"{route['generic_' + name]} / {route[name]}"
                                for name in ("queries", "images")
                            ),
                        ]
                    )
                s = cell["summary"]
                for m in METHODS:
                    rows.append(
                        [key, m, *(f"{s[k]['AUROC'][m]:.2f} / {s[k]['AP'][m]:.2f}" for k in LEVELS)]
                    )
            if routes:
                parts.append(
                    base.table(["Cell", "Generic queries / scored", "Generic images / scored"], routes)
                )
            parts.extend(
                [
                    "Scored targets, present / absent. Each contrast uses the intersection of its two prompts.",
                    base.table(["Cell", "Images", *TITLES[:6], *base.CONTRASTS], counts),
                    "<details><summary>Scores by model and dataset</summary>",
                    base.table(["Cell", "Method", *TITLES], rows),
                    "</details>",
                ]
            )
    return "\n\n".join(parts) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--source", type=Path, default=base.DEFAULT_ROOT)
    parser.add_argument("--partial", action="store_true")
    parser.add_argument(
        "--bootstrap", type=int, help="Defaults to 2,000 for final and 0 for partial reports"
    )
    args = parser.parse_args()
    if args.root.resolve() == args.source.resolve() or not args.root.is_dir():
        parser.error("Use the separate wide run directory for --root")
    draws = args.bootstrap if args.bootstrap is not None else (0 if args.partial else 2000)
    if draws < 0:
        parser.error("--bootstrap must be nonnegative")
    report = analyze(args.root, args.source, draws, args.partial)
    stem = "partial_report" if args.partial else "final_report"
    write_report(args.root / f"{stem}.json", report)
    write_text(args.root / f"{stem}.md", markdown(report))
    print(f"Wrote {stem}.md and {stem}.json under {args.root}", flush=True)


if __name__ == "__main__":
    main()
