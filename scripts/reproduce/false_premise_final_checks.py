"""Check which answers mention the target under all six prompts."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from report_io import write_report

import numpy as np

import false_premise_final_report as base


FIRST = 256
FRESH = ("fresh", "mscoco")
POPULATIONS = ("available", "common")


def make_groups(root, cells, digest):
    """Use the time-limited experiment's original image order, never score order."""
    fresh = cells[FRESH]
    images = list(dict.fromkeys(pair["image"] for pair in fresh.values()))
    if len(images) not in (FIRST, 1000):
        raise ValueError("Expected the 1,000-image final COCO cohort or its 256-image subset")
    prefix = set(images[:FIRST])
    first = {k: p for k, p in fresh.items() if p["image"] in prefix}
    later = {k: p for k, p in fresh.items() if p["image"] not in prefix}
    ref = root.parent / "false_premise_hour_9175" / "manifest.json"
    if ref.exists():
        hour = json.loads(ref.read_text())
        if later and hour["parent_sha256"] != digest:
            raise ValueError("The hour report was built on a different parent manifest")
        saved = {p["pair_id"]: p for p in hour["datasets"]["mscoco"]["test"] if p["cohort"] == "fresh"}
        if saved != first:
            raise ValueError("First 256 differ from the frozen time-limited sample")
    groups = dict(cells)
    if later:
        groups["first", "mscoco"] = first
        groups["later", "mscoco"] = later
    return groups


def coverage(pairs, common):
    """Keep the original denominators, including images with two missing labels."""
    n = len(pairs) // 2
    pos = sum(pairs[k]["label"] for k in common)
    neg = len(common) - pos
    if min(pos, neg) == 0:
        raise ValueError("Six-way intersection lacks a class")
    return dict(
        eligible_pairs=len(pairs),
        retained_pairs=len(common),
        retained_images=len({pairs[k]["image"] for k in common}),
        present=pos,
        absent=neg,
        present_pct=100 * pos / n,
        absent_pct=100 * neg / n,
    )


def analyze(root, draws):
    cells, seed, digest = base.read_manifest(root)
    groups = make_groups(root, cells, digest)
    output = dict(
        manifest_sha256=digest,
        bootstrap=draws,
        seed=seed,
        units="AUROC and AP in percent, paired differences in percentage points",
        first_fresh_images=FIRST,
        groups={},
    )
    # Keep the original 9175 group seeds. Extra groups receive new child seeds.
    order = sorted(cells) + sorted(set(groups) - set(cells))
    seeds = np.random.SeedSequence(seed).spawn(len(order))
    resampling = {
        k: base.image_weights(groups[k], child, draws) for k, child in zip(order, seeds, strict=True)
    }
    views = defaultdict(list)
    for model in base.MODELS:
        records = base.read_scores(root, model, cells, partial=False)
        for group, ds in order:
            pairs = groups[group, ds]
            source = ("old" if group == "old" else "fresh", ds)
            blocks = {m: records[(*source, m)] for m in base.MODES}
            if any(len(block) != len(cells[source]) * len(base.PROMPTS) for block in blocks.values()):
                raise ValueError(f"Incomplete 9175 scores for {model}/{source}")
            common = {i for i in pairs if all(blocks["natural"][c, i] is not None for c in base.PROMPTS)}
            age = Counter(p["cohort"] for p in pairs.values())
            entry = dict(
                coverage=coverage(pairs, common), cohort_images={k: n // 2 for k, n in age.items()}
            )
            section = output["groups"].setdefault(group, {"cells": {}, "macro": {}})
            section["cells"][f"{model}/{ds}"] = entry
            for pop in POPULATIONS:
                entry[pop] = {}
                for mode, block in blocks.items():
                    # Keep the original paired bootstrap draws even for excluded
                    # targets. In particular, do not split the two labels of an image.
                    if pop == "common":
                        block = {
                            (c, k): block[c, k] if k in common else None
                            for c in base.PROMPTS
                            for k in pairs
                        }
                    detail, matrix = base.evaluate(pairs, block, resampling[group, ds])
                    entry[pop][mode] = detail["summary"]
                    if mode == "natural" and pop == "available":
                        entry["per_prompt_coverage"] = detail["coverage"]
                    views[group, pop, mode].append(matrix)
            print(model, group, ds, f"{len(common)}/{len(pairs)} common pairs", flush=True)
    for (group, pop, mode), matrices in views.items():
        output["groups"][group]["macro"].setdefault(pop, {})[mode] = base.macro(matrices)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=base.DEFAULT_ROOT)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--bootstrap", type=int, default=2000)
    args = parser.parse_args()
    if args.bootstrap < 0:
        parser.error("Expected a nonnegative bootstrap count")
    result = analyze(args.root, args.bootstrap)
    out = args.out or args.root
    out.mkdir(exist_ok=True, parents=True)
    write_report(out / "checks.json", result)
    print(f"Saved checks.json under {out}")


if __name__ == "__main__":
    main()
