"""Combine all fixed answers with a time-limited natural response sample.

Run from VL with the VL Python environment. The 9175 score files and both
manifests are read only. --fixed-only prepares a validated cache of the full
fixed-answer bootstrap. With no flags, score the subset's natural rows and
publish final_report.{md,json}. --partial --bootstrap 0 produces faster
partial_report snapshots for completed blocks. Fresh MSCOCO remains separate
throughout. The two modes have different populations, with no paired contrast
between modes.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
from collections import defaultdict

import numpy as np

import false_premise_final_report as base

ROOT = Path("results/false_premise_hour_9175")
FULL = Path("results/false_premise_final_9175")


def write(root, stem, report, md):
    for ext, contents in (("md", md),
                          ("json", json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2)+"\n")):
        with tempfile.NamedTemporaryFile("w", dir=root, encoding="utf-8", delete=False) as f:
            f.write(contents)
        Path(f.name).replace(root / f"{stem}.{ext}")


def fixed_key(full, draws):
    """Fingerprint the completed fixed score prefix, allowing later natural appends."""
    hashes = {}
    for model in base.MODELS:
        folder = full / "scores" / model
        marker = json.loads((folder / "fixed_complete.json").read_text())
        digest = hashlib.sha256()
        with (folder / "scores.jsonl").open("rb") as f:
            for _ in range(marker["total"]):
                row = f.readline()
                if not row.endswith(b"\n") or b'"mode": "fixed"' not in row:
                    raise ValueError(f"Expected complete fixed prefix for {model}")
                digest.update(row)
        hashes[model] = digest.hexdigest()
    return {"sha256": hashes, "manifest": hashlib.sha256((full / "manifest.json").read_bytes()).hexdigest(),
            "report_code": hashlib.sha256(Path(base.__file__).read_bytes()).hexdigest(),
            "draws": draws}


def analyze_mode(root, draws, mode, partial):
    """Use the full report's shared random draws and metrics for one mode."""
    cells, seed, digest = base.read_manifest(root)
    out = dict(manifest_sha256=digest, seed=seed, bootstrap=draws, partial=partial,
               units="AUROC and average precision in percent, changes in percentage points",
               methods=base.METHODS, prompts=base.PROMPTS, groups={}, pending=[])
    children = np.random.SeedSequence(seed).spawn(len(cells))
    samples = {k: base.image_weights(cells[k], s, draws) for k,s in zip(sorted(cells),children)}
    views = defaultdict(list)
    for model in base.MODELS:
        scores = base.read_scores(root, model, cells, partial)
        for (group, ds), pairs in cells.items():
            block = scores[group, ds, mode]
            expected = len(pairs)*len(base.PROMPTS)
            if len(block) != expected:
                missing = dict(model=model, dataset=ds, mode=mode, group=group, rows=len(block), expected=expected)
                if not partial:
                    raise ValueError(f"Incomplete scores {missing}. Use --partial while active.")
                out["pending"].append(missing)
                continue
            section = out["groups"].setdefault(group, {}).setdefault(mode, {"cells": {}})
            cell, matrices = base.evaluate(pairs, block, samples[group,ds])
            section["cells"][f"{model}/{ds}"] = cell
            views[group].append(matrices)
    for group, blocks in views.items():
        out["groups"][group][mode]["macro"] = base.macro(blocks)
    return out


def clear_intervals(obj):
    """Strip uncertainty from a validated cache for a point-only snapshot."""
    if isinstance(obj, dict):
        if "ci95" in obj:
            obj.update(draws=0, ci95=None)
        for value in obj.values():
            clear_intervals(value)


def fixed_report(full, root, draws):
    key = fixed_key(full, draws)
    cache = root / "fixed_report.json"
    if cache.exists() and (root / "fixed_report.md").exists():
        data = json.loads(cache.read_text())
        old = data.get("fixed_cache_key")
        if draws == 0 and old == dict(key, draws=2000):
            clear_intervals(data["groups"])
            data.update(bootstrap=0, fixed_cache_key=key)
        if data.get("fixed_cache_key") == key:
            print("Using verified fixed-response report", flush=True)
            return data
    data = analyze_mode(full, draws, "fixed", False)
    if data["pending"] or len(data["groups"]) != 2 or data["manifest_sha256"] != key["manifest"]:
        raise ValueError("Full fixed-response data incomplete")
    data["fixed_cache_key"] = key
    if draws == 2000:
        body = base.markdown(data).replace("최종 집계", "전체 고정 응답 집계", 1)
        body = body.replace("final_report.json", "fixed_report.json")
        body = body.replace("](manifest.json)", "](" + os.path.relpath(full/"manifest.json", root) + ")")
        write(root, "fixed_report", data, body)
    return data


def populations(full, root):
    """Enforce identical images, labels, target names and wording on the subset."""
    full_cells, _, _ = base.read_manifest(full)
    reduced, _, _ = base.read_manifest(root)
    if set(full_cells) != set(reduced):
        raise ValueError("Missing or unexpected natural dataset")
    for k, subset in reduced.items():
        for key, row in subset.items():
            source = full_cells[k].get(key)
            if source is None or any(row[f] != source[f] for f in
                    ("image", "cohort", "dataset", "label", "target", "natural_questions")):
                raise ValueError(f"Changed test example {key} in the natural subset")
    sizes = {}
    for mode, cells in (("fixed", full_cells), ("natural", reduced)):
        sizes[mode] = {}
        for (group, ds), pairs in cells.items():
            sizes[mode].setdefault(group, {})[ds] = len(pairs)//2
    return sizes


def combined_report(full, root, fixed, draws, partial):
    sizes = populations(full, root)
    natural = analyze_mode(root, draws, "natural", partial)
    natural.update(fixed_manifest_sha256=fixed["manifest_sha256"], fixed_seed=fixed["seed"],
                   natural_manifest_sha256=natural["manifest_sha256"], images_by_mode=sizes)
    for group, modes in fixed["groups"].items():
        natural["groups"].setdefault(group, {})["fixed"] = modes["fixed"]
    body = base.markdown(natural)
    rows = []
    for mode, mode_name in base.MODES.items():
        old = sizes[mode]["old"]
        fresh = sizes[mode]["fresh"]["mscoco"]
        counts = [old[k] for k in ("pope", "mscoco", "objects365")] + [fresh]
        rows.append([mode_name, *(f"{n:,}" for n in counts), f"{sum(counts):,}"])
    title, body = body.split("\n\n", 1)
    note = base.table(["평가 방식", "POPE", "기존 MSCOCO", "Objects365", "신규 MSCOCO", "합계(장)"],rows)
    info = ("고정 응답은 전체 이미지를 사용했다. 시간 제약으로 자연 생성만 동일한 세 백본과 여섯 문구를 유지한 채 "
            "이미지 수를 줄였다. 두 방식의 표본이 달라 수치 차이를 응답 방식의 효과로 해석하기 어렵다. "
            "각 방식 안에서 문구별 평균과 최저 AUROC, 중립 문구의 성능을 비교한다. "
            "표의 이미지 수는 예정된 전체 표본을 가리킨다.")
    body = body.replace("## 기존 표본 (9173·9174) · 자연 생성", "## 기존 표본 일부 · 자연 생성")
    body = body.replace("[평가 표본](manifest.json)", "[자연 생성 표본](manifest.json) · "
                        "[고정 응답 표본](" + os.path.relpath(full/"manifest.json", root) + ")")
    return natural, "\n\n".join((title, info, note, body))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--full", type=Path, default=FULL)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--partial", action="store_true")
    parser.add_argument("--fixed-only", action="store_true")
    args = parser.parse_args()
    if args.bootstrap < 0 or (args.fixed_only and args.bootstrap != 2000):
        parser.error("Use non-negative bootstrap counts and 2000 for --fixed-only")
    if args.root.resolve() == args.full.resolve():
        parser.error("Keep full and reduced result folders separate")
    args.root.mkdir(parents=True, exist_ok=True)
    fixed = fixed_report(args.full, args.root, args.bootstrap)
    if args.fixed_only:
        return
    data, body = combined_report(args.full, args.root, fixed, args.bootstrap, args.partial)
    stem = "partial_report" if args.partial else "final_report"
    write(args.root, stem, data, body)
    print(f"{stem}.md and {stem}.json saved in {args.root}. {len(data['pending'])} blocks pending.")


if __name__ == "__main__":
    main()

