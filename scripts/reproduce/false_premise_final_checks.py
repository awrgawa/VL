"""Audit missing mentions and the second part of the 9175 natural evaluation.

Run from VL after all three score journals are complete. This CPU-only script
never changes a detector, a prompt or a test split. It compares the ordinary
prompt-specific evaluation with a stricter population: within a backbone and
dataset, retain only image-target pairs scored on all six natural responses
and use those very pairs for fixed responses too.

Preserve the frozen manifest order when separating the first 256 fresh COCO
images from the remaining 744. The latter were excluded from the short natural
report, but were included in its fixed-answer results. Resample images jointly
across prompts, detectors, modes and models. Write checks.md and checks.json
to --out (default --root). An hour-run input only contains the first segment.
"""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import tempfile

import numpy as np

import false_premise_final_report as base


FIRST = 256
FRESH = ("fresh", "mscoco")
VIEWS = ("mean", "worst", base.N, base.X)
BASELINES = ("InsLen", "GenericCAFe", "V1")
POPULATIONS = {"available": "문구별 채점 대상", "common": "여섯 문구 공통 대상"}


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
    return dict(eligible_pairs=len(pairs), retained_pairs=len(common), retained_images=len(
        {pairs[k]["image"] for k in common}), present=pos, absent=neg,
        present_pct=100 * pos / n, absent_pct=100 * neg / n)


def analyze(root, draws):
    cells, seed, digest = base.read_manifest(root)
    groups = make_groups(root, cells, digest)
    output = dict(manifest_sha256=digest, bootstrap=draws, seed=seed,
                  units="AUROC and AP in percent, paired differences in percentage points",
                  first_fresh_images=FIRST, groups={})
    # Keep the original 9175 group seeds. Extra groups receive new child seeds.
    order = sorted(cells) + sorted(set(groups) - set(cells))
    seeds = np.random.SeedSequence(seed).spawn(len(order))
    resampling = {k: base.image_weights(groups[k], child, draws)
                  for k, child in zip(order, seeds, strict=True)}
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
            entry = dict(coverage=coverage(pairs, common),
                         cohort_images={k: n // 2 for k, n in age.items()})
            section = output["groups"].setdefault(group, {"cells": {}, "macro": {}})
            section["cells"][f"{model}/{ds}"] = entry
            for pop in POPULATIONS:
                entry[pop] = {}
                for mode, block in blocks.items():
                    # Keep the original paired bootstrap draws even for excluded
                    # targets. In particular, do not split the two labels of an image.
                    if pop == "common":
                        block = {(c, k): block[c, k] if k in common else None
                                 for c in base.PROMPTS for k in pairs}
                    detail, matrix = base.evaluate(pairs, block, resampling[group, ds])
                    entry[pop][mode] = detail["summary"]
                    if mode == "natural" and pop == "available":
                        entry["per_prompt_coverage"] = detail["coverage"]
                    views[group, pop, mode].append(matrix)
            print(model, group, ds, f"{len(common)}/{len(pairs)} common pairs", flush=True)
    for (group, pop, mode), matrices in views.items():
        output["groups"][group]["macro"].setdefault(pop, {})[mode] = base.macro(matrices)
    return output


def title(key):
    model, ds = key.split("/")
    return f"{base.MODELS_K[model]} · {base.DATASETS[ds]}"


def audit(section):
    """Show the selection effect alongside class-specific retained fractions."""
    rows = []
    for key, cell in section["cells"].items():
        c = cell["coverage"]
        row = [title(key), f"{c['retained_pairs']:,}/{c['eligible_pairs']:,}",
               f"{c['present_pct']:.1f}%", f"{c['absent_pct']:.1f}%"]
        for mode in ("natural", "fixed"):
            for pop in POPULATIONS:
                means = cell[pop][mode]["mean"]["AUROC"]
                row.append(" / ".join(base.fmt(means[m]) for m in ("InsLen", "V2")))
        rows.append(row)
    return base.table(["백본 · 데이터", "공통 쌍", "존재 유지율", "부재 유지율",
                       "자연 문구별", "자연 공통", "고정 전체", "고정 공통"], rows)


def levels(section, detailed):
    rows = []
    for mode, name in base.MODES.items():
        for pop, population in POPULATIONS.items():
            for k in VIEWS if detailed else ("mean", "worst"):
                row = section["macro"][pop][mode][k]
                rows.append([name, population, base.SHORT[k],
                             *(base.fmt(row["AUROC"][m]) for m in ("InsLen", "GenericCAFe", "V1", "V2")),
                             *(base.ci(row["V2_minus"][m]) for m in BASELINES)])
    return base.table(["응답", "표본", "지표", "InsLen", "GenericCAFe", "V1", "V2",
                       "V2 − InsLen", "V2 − GenericCAFe", "V2 − V1"], rows)


def markdown(report):
    groups = report["groups"]
    extension = "later" in groups
    parts = [
        "# 채점 대상과 자연 생성 표본 확대에 따른 결과 점검",
        "자연 생성에서 여섯 문구를 모두 채점할 수 있는 이미지·객체 쌍만 백본과 데이터셋별로 골랐다. "
        "고정 응답도 같은 쌍으로 다시 계산했다. 문구별 집계는 각 문구에서 채점 가능한 쌍을 사용한다. "
        "대상 객체를 언급하지 않거나 자동으로 찾지 못한 경우가 있어 공통 쌍에도 선택 편향이 남을 수 있다. "
        "백본 간 공통 쌍은 서로 다를 수 있다. 라벨은 이미지 속 객체의 존재 여부다.",
        "각 백본·데이터 조합에서 여섯 문구의 평균과 방법별 최저 AUROC(%)를 구한 후 조합별로 동일한 가중치를 줬다. "
        "차이의 단위는 %p다. 유지율 표의 성능 칸은 InsLen / V2 순서다.",
    ]
    if report["bootstrap"]:
        parts.append(f"대괄호는 이미지 단위 대응 부트스트랩 {report['bootstrap']:,}회의 95% 신뢰구간이다. "
                     "매번 최저 문구를 다시 구했다. 문구와 모델은 고정했고 다중 비교 보정은 하지 않았다.")
    if extension:
        parts.append("신규 MSCOCO 1,000장의 무작위 순서는 평가 전에 고정했다. 첫 256장은 축소 자연 생성 집계에 들어갔다. "
                     "나머지 744장은 이번에 자연 생성 집계에 추가한 부분이다. 고정 응답은 앞서 1,000장 모두 집계했고 "
                     "일부 자연 응답도 이미 생성돼 있었다. 744장과 첫 256장 결과는 1,000장 집계에 포함된다.")
    else:
        parts.append("축소 실행의 점수 파일만 사용했다. 신규 MSCOCO는 첫 256장이며 고정 응답도 같은 256장에 한정했다. "
                     "744장 추가 집계는 전체 실행 후에 계산한다.")
    labels = {"later": "자연 생성에 추가한 MSCOCO 744장", "first": "축소 실행의 MSCOCO 첫 256장",
              "fresh": "신규 MSCOCO 1,000장" if extension else "신규 MSCOCO 첫 256장",
              "old": "기존 표본"}
    for group, label in labels.items():
        if group not in groups:
            continue
        section = groups[group]
        parts.append(f"## {label}")
        if group == "old":
            counts = Counter()
            for key, cell in section["cells"].items():
                if key.startswith(base.MODELS[0] + "/"):
                    counts.update(cell["cohort_images"])
            parts.append("이전에 평가한 이미지다. " + ", ".join(
                f"{cohort} 실험 {n:,}장" for cohort, n in sorted(counts.items())) + "을 포함한다.")
        parts.extend([audit(section), levels(section, group in ("fresh", "later"))])
    parts.append("[문구별 채점률과 백본별 수치 및 신뢰구간](checks.json)")
    return "\n\n".join(parts) + "\n"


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
    for ext, text in (("json", json.dumps(result, allow_nan=False, ensure_ascii=False, indent=2) + "\n"),
                      ("md", markdown(result))):
        with tempfile.NamedTemporaryFile("w", dir=out, encoding="utf-8", delete=False) as stream:
            stream.write(text)
        Path(stream.name).replace(out / ("checks." + ext))
    print(f"Saved checks.md and checks.json under {out}")


if __name__ == "__main__":
    main()
