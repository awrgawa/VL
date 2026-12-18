"""Report the six-prompt detector comparison from saved scores, using CPU only.

Run from VL. The default is a strict final report, with 2,000 paired image
bootstrap draws, for every model, mode, dataset, and prompt in the manifest.
Use --partial --bootstrap 0 for a fast snapshot of finished blocks while
scores are appended. Snapshots never overwrite the final report.

The fresh MSCOCO test stays separate from reused 9173/9174 examples. AUROC
and average precision use each prompt's scorable pairs. Prompt contrasts
use the same pairs on both sides. We recompute each detector's worst prompt
in every bootstrap replicate, before averaging across model/dataset cells.
No detector selection, inference, or changes to score files happen here.
"""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from false_premise_common import NATURAL_CONDITIONS as PROMPTS
from sweep_caption import MODELS


DEFAULT_ROOT = Path("results/false_premise_final_9175")
METHODS = ("InsLen", "CLS", "LSS", "GLSIM", "SVAR", "GenericCAFe", "V1", "V2")
COMPARATORS = ("InsLen", "GenericCAFe", "V1", "GLSIM")
C, N, P, F, X, R = PROMPTS
SHORT = dict(zip(PROMPTS, ("Conditional", "Neutral", "Where", "Find only", "FP2", "Real FP")))
SHORT.update(mean="평균", worst="최저")
CONTRASTS = {"C→FP2": X, "C→Where": P}
MODES = {"fixed": "고정 응답", "natural": "자연 생성"}
GROUPS = {"fresh": "신규 MSCOCO", "old": "기존 표본 (9173·9174)"}
MODELS_K = dict(zip(MODELS, ("LLaVA-1.5", "Qwen3-VL", "OneVision-1.5")))
DATASETS = {"pope": "POPE", "mscoco": "MSCOCO", "objects365": "Objects365"}


def read_manifest(root):
    raw = (root / "manifest.json").read_bytes()
    data = json.loads(raw)
    digest = hashlib.sha256(raw).hexdigest()
    protocol = root / "protocol.json"
    if protocol.is_file() and json.loads(protocol.read_text())["manifest_sha256"] != digest:
        raise ValueError("Manifest differs from the frozen protocol")
    cells, image_groups, ids = defaultdict(dict), {}, set()
    for ds, split in data["datasets"].items():
        for pair in split["test"]:
            key, cohort = pair["pair_id"], pair["cohort"]
            group = "fresh" if cohort == "fresh" else "old"
            if (key in ids or ds != pair["dataset"] or cohort not in ("fresh", "9173", "9174")
                    or (group == "fresh" and ds != "mscoco")):
                raise ValueError(f"Unexpected pair in {ds}: {key}/{cohort}")
            name = Path(pair["image"]).name
            if image_groups.setdefault(name, (cohort, ds)) != (cohort, ds):
                raise ValueError(f"Image shared across datasets or cohorts: {name}")
            ids.add(key)
            cells[group, ds][key] = pair
    for key, pairs in cells.items():
        labels = defaultdict(list)
        for pair in pairs.values():
            labels[pair["image"]].append(pair["label"])
        if any(sorted(v) != [0, 1] for v in labels.values()):
            raise ValueError(f"Need one present and one absent object per image in {key}")
    if not cells:
        raise ValueError("No test examples in the manifest")
    return dict(cells), int(data["seed"]), digest


def read_scores(root, model, cells, partial):
    """Only an incomplete final line in an active append-only file is skipped."""
    folder = root / "scores" / model
    path = folder / "scores.jsonl"
    by_block = defaultdict(dict)
    fixed_answers = {}
    if not path.is_file():
        return by_block
    with path.open("rb") as stream:
        for line_num, line in enumerate(stream, 1):
            if partial and not line.endswith(b"\n"):
                break
            row = json.loads(line)
            group = "fresh" if row["cohort"] == "fresh" else "old"
            ds, mode, c, key = (row[f] for f in ("dataset", "mode", "condition", "pair_id"))
            pair = cells.get((group, ds), {}).get(key)
            block = by_block[group, ds, mode]
            if (mode not in MODES or c not in PROMPTS or pair is None or (c, key) in block
                    or any(pair[k] != row[k] for k in ("image", "label", "cohort"))
                    or ("target" in row and row["target"] != pair["target"])
                    or ("question" in row and row["question"] != pair["natural_questions"][c])
                    or row.get("model", model) != model):
                raise ValueError(f"Unexpected or duplicate record at {path}:{line_num}")
            if mode == "fixed" and "response_token_ids" in row:
                tokens, idx = row["response_token_ids"], row["target_token_index"]
                if (not 0 <= idx < len(tokens) or tokens[idx] != row["target_token_id"]
                        or fixed_answers.setdefault(key, (tokens, idx)) != (tokens, idx)):
                    raise ValueError(f"Inconsistent fixed answer at {path}:{line_num}")
            scores = row["scores"]
            if scores is None and mode == "natural":
                block[c, key] = None
            else:
                if not isinstance(scores, dict) or not all(
                        isinstance(scores.get(m), (int, float)) and np.isfinite(scores[m]) for m in METHODS):
                    raise ValueError(f"Missing or nonfinite score at {path}:{line_num}")
                block[c, key] = tuple(scores[m] for m in METHODS)
    return by_block


def image_weights(pairs, seed, draws):
    """Stratify by original cohort and share draws across all models and modes."""
    images = sorted({p["image"] for p in pairs.values()})
    positions = {name: i for i, name in enumerate(images)}
    strata = defaultdict(set)
    for pair in pairs.values():
        strata[pair["cohort"]].add(positions[pair["image"]])
    rng = np.random.default_rng(seed)
    weights = np.zeros((draws, len(images)), dtype=np.int32)
    for ids in strata.values():
        idx = sorted(ids)
        for row in weights:
            row[idx] = np.bincount(rng.integers(len(idx), size=len(idx)), minlength=len(idx))
    return positions, weights


def auc_draws(y, x, image_idx, weights):
    """Weighted Mann–Whitney concordance. Negatives tied with a positive earn 1/2.

    Sorted negative ranks depend on the scores alone. Reweighting cumulative
    counts in chunks avoids repeatedly sorting or materializing every pair.
    A replicate without both labels remains undefined.
    """
    result = np.full(len(weights), np.nan)
    neg = np.flatnonzero(y == 0)
    pos = np.flatnonzero(y == 1)
    neg = neg[np.argsort(x[neg])]
    lo = np.searchsorted(x[neg], x[pos], side="left")
    hi = np.searchsorted(x[neg], x[pos], side="right")
    for start in range(0, len(weights), 128):
        w = weights[start:start + 128]
        prefix = np.zeros((len(w), len(neg) + 1), dtype=np.int32)
        np.cumsum(w[:, image_idx[neg]], axis=1, out=prefix[:, 1:])
        positive = w[:, image_idx[pos]]
        wins2 = (positive * (prefix[:, lo] + prefix[:, hi])).sum(axis=1, dtype=float)
        denom = 2 * positive.sum(axis=1) * prefix[:, -1]
        np.divide(100 * wins2, denom, where=denom > 0, out=result[start:start + len(w)])
    return result


def number(x):
    return float(x) if np.isfinite(x) else None


def interval(values):
    draws = values[1:][np.isfinite(values[1:])]
    return dict(estimate=number(values[0]), draws=len(draws),
                ci95=np.quantile(draws, [0.025, 0.975]).tolist() if len(draws) else None)


def describe(views):
    """Each entry is (methods × [estimate, resamples...], method AP levels)."""
    summary = {}
    for name, (a, ap) in views.items():
        entry = {"AUROC": {m: number(a[i, 0]) for i, m in enumerate(METHODS)}}
        if name in CONTRASTS:
            entry["changes"] = {m: interval(a[i]) for i, m in enumerate(METHODS)}
            entry["delta_g"] = interval(a[METHODS.index("InsLen")] - a[METHODS.index("LSS")])
        else:
            entry["AUPR"] = dict(zip(METHODS, map(number, ap)))
            entry["V2_minus"] = {m: interval(a[-1] - a[i]) for i, m in enumerate(METHODS[:-1])}
        summary[name] = entry
    return summary


def evaluate(pairs, block, resampling):
    positions, weights = resampling
    keys = sorted(pairs)
    labels = np.array([pairs[k]["label"] for k in keys])
    index = np.array([positions[pairs[k]["image"]] for k in keys])
    available = {c: np.array([block[c, k] is not None for k in keys]) for c in PROMPTS}
    cache = {}

    def coverage(mask):
        present = int(labels[mask].sum())
        absent = int(mask.sum()) - present
        return dict(pairs=int(mask.sum()), images=len(np.unique(index[mask])), present=present, absent=absent,
                    present_pct=100 * present / len(positions), absent_pct=100 * absent / len(positions))

    def score(c, keep):
        key = c, keep.tobytes()
        if key not in cache:
            y = labels[keep]
            a = np.full((len(METHODS), len(weights) + 1), np.nan)
            ap = np.full(len(METHODS), np.nan)
            if len(np.unique(y)) == 2:
                columns = np.asarray([block[c, keys[i]] for i in np.flatnonzero(keep)]).T
                for i, x in enumerate(columns):
                    a[i, 0] = 100 * roc_auc_score(y, x)
                    ap[i] = 100 * average_precision_score(y, x)
                    if len(weights):
                        a[i, 1:] = auc_draws(y, x, index[keep], weights)
            cache[key] = a, ap
        return cache[key]

    views = {c: score(c, available[c]) for c in PROMPTS}
    for key, reduce in (("mean", np.mean), ("worst", np.min)):
        views[key] = tuple(reduce([views[c][i] for c in PROMPTS], axis=0) for i in (0, 1))
    matched = {}
    for name, right in CONTRASTS.items():
        keep = available[C] & available[right]
        left_auc = score(C, keep)[0]
        right_auc = score(right, keep)[0]
        views[name] = right_auc - left_auc, None
        matched[name] = {**coverage(keep), C: dict(zip(METHODS, map(number, left_auc[:, 0]))),
                         right: dict(zip(METHODS, map(number, right_auc[:, 0])))}
    details = describe(views)
    worst = {m: [c for c in PROMPTS if details[c]["AUROC"][m] is not None
                 and details[c]["AUROC"][m] == details["worst"]["AUROC"][m]] for m in METHODS}
    cell = {"images": len(positions), "pairs": len(keys), "coverage": {c: coverage(available[c]) for c in PROMPTS},
            "matched": matched, "worst_prompts": worst, "summary": details}
    return cell, views


def macro(views):
    """Macro worst is the average of within-cell minima, not a global minimum."""
    return describe({
        k: (np.mean([v[k][0] for v in views], axis=0),
            None if k in CONTRASTS else np.mean([v[k][1] for v in views], axis=0))
        for k in views[0]
    })


def analyze(root, draws, partial):
    cells, seed, digest = read_manifest(root)
    report = dict(manifest_sha256=digest, seed=seed, bootstrap=draws, partial=partial,
                  units="AUROC and average precision in percent, changes in percentage points",
                  methods=METHODS, prompts=PROMPTS, groups={}, pending=[])
    resampling = {key: image_weights(cells[key], child, draws)
                  for key, child in zip(sorted(cells), np.random.SeedSequence(seed).spawn(len(cells)))}
    views = defaultdict(list)
    for model in MODELS:
        rows = read_scores(root, model, cells, partial)
        for (group, ds), pairs in cells.items():
            for mode in MODES:
                block = rows[group, ds, mode]
                expected = len(pairs) * len(PROMPTS)
                if len(block) != expected:
                    missing = dict(model=model, dataset=ds, mode=mode, group=group, rows=len(block), expected=expected)
                    if not partial:
                        raise ValueError(f"Incomplete score block {missing}. Use --partial for a snapshot.")
                    report["pending"].append(missing)
                    continue
                key = f"{model}/{ds}"
                section = report["groups"].setdefault(group, {}).setdefault(mode, {"cells": {}})
                section["cells"][key], matrices = evaluate(pairs, block, resampling[group, ds])
                views[group, mode].append(matrices)
                print(f"Scored {group}/{mode}/{key}", flush=True)
    for (group, mode), blocks in views.items():
        report["groups"][group][mode]["macro"] = macro(blocks)
    return report


def fmt(x, signed=False):
    if x is None:
        return "—"
    return f"{x:+.2f}" if signed else f"{x:.2f}"


def ci(item):
    bounds = item["ci95"]
    suffix = f" [{bounds[0]:+.2f}, {bounds[1]:+.2f}]" if bounds else ""
    return fmt(item["estimate"], True) + suffix


def table(header, rows):
    def line(items):
        return "| " + " | ".join(items) + " |"
    return "\n".join([line(header), line(["---"] * len(header)), *(line(r) for r in rows)])


def section_markdown(data):
    cells = data["cells"]
    macro_scores = data["macro"]
    parts = [f"완료된 {len(cells)}개 조합의 평균이다. 각 칸에 AUROC / AUPR(%)을 표시했다."]

    def levels(entry):
        return [fmt(entry["AUROC"][m]) + " / " + fmt(entry["AUPR"][m]) for m in METHODS]

    parts.append(table(["문구", *METHODS], [[short, *levels(macro_scores[k])] for k, short in SHORT.items()]))
    parts.append("**V2의 AUROC에서 각 비교 방법의 AUROC를 뺀 값(%p)**")
    parts.append(table(["문구", *COMPARATORS], [
        [short, *(ci(macro_scores[k]["V2_minus"][m]) for m in COMPARATORS)] for k, short in SHORT.items()
    ]))
    parts.append("**같은 대상에서 질문을 바꿨을 때의 AUROC 변화(%p)**")
    parts.append(table(["비교", "InsLen", "LSS", "ΔG", "V1", "V2"], [
        [k, ci(macro_scores[k]["changes"]["InsLen"]), ci(macro_scores[k]["changes"]["LSS"]),
         ci(macro_scores[k]["delta_g"]), ci(macro_scores[k]["changes"]["V1"]),
         ci(macro_scores[k]["changes"]["V2"])] for k in CONTRASTS
    ]))

    overview, by_prompt, paired = [], [], []
    for key, cell in cells.items():
        m, ds = key.split("/")
        title = f"{MODELS_K[m]} · {DATASETS[ds]}"
        scores = cell["summary"]

        def gain(name, baseline="InsLen"):
            return fmt(scores[name]["V2_minus"][baseline]["estimate"], True)

        failures = [SHORT[c] for c in PROMPTS if (scores[c]["V2_minus"]["InsLen"]["estimate"] or 0) < 0]
        overview.append([title, str(cell["images"]), gain("mean"), gain("worst"),
                         gain("worst", "GenericCAFe"), gain(C), gain(N), ", ".join(failures) or "—"])
        for k, short in SHORT.items():
            coverage = cell["coverage"].get(k, {})
            counts = [f"{coverage[x]} ({coverage[x + '_pct']:.1f}%)" if coverage else "—"
                      for x in ("present", "absent")]
            by_prompt.append([title, short, *counts, *levels(scores[k]), gain(k), gain(k, "GenericCAFe")])
        for k in CONTRASTS:
            effects = scores[k]["changes"]
            paired.append([title, k, str(cell["matched"][k]["pairs"]), ci(effects["InsLen"]),
                           ci(effects["LSS"]), ci(scores[k]["delta_g"]), ci(effects["V2"])])
    parts.append("**조합별 V2의 개선폭(%p)**\n\n기준은 InsLen이다. 최저 점수는 GenericCAFe와의 차이도 함께 표시했다.")
    parts.append(table(["조합", "이미지", "평균", "최저", "최저 V2 − 최저 GenericCAFe", "Conditional", "Neutral",
                        "V2가 InsLen보다 낮은 문구"], overview))
    parts.extend(["<details>\n<summary>조합별 채점 수와 채점률, AUROC / AUPR, V2 개선폭</summary>",
                  table(["조합", "문구", "존재", "부재", *METHODS, "V2 − InsLen", "V2 − GenericCAFe"], by_prompt),
                  table(["조합", "비교", "공통 쌍", "InsLen", "LSS", "ΔG", "V2"], paired),
                  "</details>"])
    return parts


def markdown(report):
    prefix = "중간" if report["partial"] else "최종"
    n = report["bootstrap"]
    parts = [f"# 여섯 문구의 객체 존재 판별 실험 · {prefix} 집계",
             "신규 MSCOCO와 기존 표본의 결과를 분리했다. 라벨은 이미지 속 객체 존재 여부다. "
             "GenericCAFe는 객체명을 넣지 않은 일반 지시문의 CAFe다. V1은 두 신뢰도 항을 일반 지시문에서 가져온다. "
             "V2는 원래 지시문에서 구한 LSS와 GenericCAFe의 곱이다.",
             "각 문구에서 채점 가능한 동일한 대상에 대해 모든 방법을 비교했다. "
             "AUPR은 평균 정밀도로 계산했다. 평균과 최저는 조합별로 각 방법의 여섯 문구에 대해 먼저 구한다. "
             "이후 백본·데이터셋 조합에 같은 가중치를 준다. 자연 생성은 문구별 채점 대상이 다를 수 있다.",
             "C는 Conditional이다. C→FP2와 C→Where에서는 두 문구 모두 채점된 대상만 사용한다. "
             "ΔG는 InsLen 변화량에서 LSS 변화량을 뺀 값이다. 계산할 수 없는 지표는 —로 표시한다."]
    if n:
        parts.append(f"대괄호는 원래 표본과 데이터셋별로 이미지를 {n:,}회 대응 재표집한 95% 구간이다. "
                     "재표집마다 최저 문구를 다시 구했다. 다중 비교 보정은 하지 않았다.")
    else:
        parts.append("재표집 없이 점 추정치만 계산했다.")
    if report["partial"]:
        parts.append(f"미완료 조합은 {len(report['pending'])}개다. 여섯 문구가 모두 기록된 조합만 집계했다.")
    for group, group_label in GROUPS.items():
        for mode, mode_label in MODES.items():
            data = report["groups"].get(group, {}).get(mode)
            if data:
                parts.append(f"## {group_label} · {mode_label}")
                parts.extend(section_markdown(data))
    stem = "partial" if report["partial"] else "final"
    parts.append(f"[수치와 미완료 목록]({stem}_report.json) · [평가 표본](manifest.json)")
    return "\n\n".join(parts) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--partial", action="store_true", help="Only summarize complete blocks")
    args = parser.parse_args()
    if args.bootstrap < 0:
        parser.error("--bootstrap must be nonnegative")
    report = analyze(args.root, args.bootstrap, args.partial)
    stem = "partial_report" if args.partial else "final_report"
    outputs = {"json": json.dumps(report, allow_nan=False, ensure_ascii=False, indent=2) + "\n",
               "md": markdown(report)}
    for ext, contents in outputs.items():
        with tempfile.NamedTemporaryFile("w", dir=args.root, encoding="utf-8", delete=False) as f:
            f.write(contents)
        Path(f.name).replace(args.root / f"{stem}.{ext}")
    print(f"Wrote {stem}.json and {stem}.md under {args.root}, {len(report['pending'])} blocks pending.")


if __name__ == "__main__":
    main()
