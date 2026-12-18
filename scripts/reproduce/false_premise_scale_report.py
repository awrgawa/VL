"""Summarize completed test cohorts from the enlarged false-premise study.

Run with --root results/false_premise_scale_9174. Add --previous
results/false_premise_9173 to compute separate pooled estimates for tests
present in both runs. This CPU-only report never trains, chooses detector
settings, changes the sample, or writes into the experiment checkpoints.

Raw AUROC and AUPR use each condition's scorable rows. Every contrast uses
the intersection of the two prompts and all four detectors. Whole-image
bootstrap draws are shared across prompts, methods and backbones within a
dataset. Across datasets the draws are independent. Macro estimates give
each included model-dataset cell equal weight, and the JSON lists the cells.
All levels are percentages, all changes are percentage points. The paired
intervals only cover the new sample. With --bootstrap 0 only estimates run.

The loader ignores incomplete cohorts in still-growing JSONL files, rejects
mismatched test labels and duplicate rows, and checks fixed token IDs. Each
run atomically refreshes analysis.json and analysis.md inside --root.
"""

import argparse
import hashlib
import json
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from false_premise_common import TEACHER_CONDITIONS, _weighted_auc_draws
from false_premise_extra_teacher import CONDITIONS as EXTRA_CONDITIONS, questions as extra_questions
from sweep_caption import MODELS


C, P = "conditional", "presupposing"
CP, PP = "conditional_paraphrase", "presupposing_paraphrase"
F, FP = "find_only", "false_premise_2"
PLEASE, PRONOUN, LOCATED = "please_find", "find_where_pronoun", "find_where_located"
CORE = (C, P, F, FP)
METHODS = ("InsLen", "GLSIM", "SVAR", "LSS")
COMPONENTS = ("CLS", "CCS", "CAFe", "InstructionConfidence")
STAGES = {"teacher": "고정 응답", "natural": "자연 생성", "extra_teacher": "고정 응답과 추가 대조 문구"}
MODEL_NAMES = dict(zip(MODELS, ("LLaVA-1.5", "Qwen3-VL", "OneVision-1.5"), strict=True))
DATA_NAMES = {"pope": "POPE", "mscoco": "MSCOCO", "objects365": "Objects365"}
TERMS = {C: "C", P: "Where", CP: "C′", PP: "Where′", F: "Find", FP: "FP2",
         PLEASE: "Please", PRONOUN: "Pronoun", LOCATED: "Located", "generic": "Generic"}
CONTRASTS = ((C, P), (CP, PP), (C, FP), (P, FP), (C, F), (P, F), (F, FP),
             (P, PLEASE), (F, PLEASE), (PRONOUN, FP), (LOCATED, FP), (PRONOUN, LOCATED))


def read_manifest(root):
    contents = (root / "manifest.json").read_bytes()
    manifest = json.loads(contents)
    datasets = {}
    files = set()
    for name, split in manifest["datasets"].items():
        pairs = {p["pair_id"]: p for p in split["test"]}
        images = defaultdict(list)
        for row in pairs.values():
            images[row["image"]].append(row["label"])
        if (not pairs or len(pairs) != len(split["test"])
                or any(sorted(v) != [0, 1] for v in images.values())):
            raise ValueError(f"Unbalanced or duplicate test pairs in {name} at {root}")
        names = {Path(image).name for image in images}
        if files & names or names & {Path(v["image"]).name for v in split.get("validation", [])}:
            raise ValueError(f"Overlapping test images at {root} in {name}")
        files.update(names)
        datasets[name] = pairs
    return {"root": root, "digest": hashlib.sha256(contents).hexdigest(), "previous": manifest.get("previous_sha256"),
            "datasets": datasets, "files": files, "seed": int(manifest["seed"])}


def read_cells(run, stage, model):
    """Read compact scores once per stage, with strict checks on fixed answers."""
    folder = run["root"] / stage / model
    cfg_path = folder / "config.json"
    cfg = json.loads(cfg_path.read_text()) if cfg_path.is_file() else {}
    if cfg.get("manifest_sha256", run["digest"]) != run["digest"]:
        raise ValueError(f"Wrong manifest in {cfg_path}")
    if cfg.get("model", cfg.get("args", {}).get("lvlm", model)) != model:
        raise ValueError(f"Wrong model in {cfg_path}")
    natural = stage == "natural"
    conditions = CORE if natural else TEACHER_CONDITIONS
    if stage == "extra_teacher":
        conditions = tuple(cfg.get("conditions", EXTRA_CONDITIONS))
        if not set(CORE) <= set(conditions):
            raise ValueError(f"Expected FP2 conditions in {cfg_path}")
    cohorts = {ds: {c: {} for c in conditions} for ds in run["datasets"]}
    sources = {ds: folder / ds / "test" / "responses.jsonl" for ds in cohorts} if natural else {
        None: folder / "test_scores.jsonl"}
    fixed = {}
    for expected, path in sources.items():
        if not path.is_file():
            continue
        with path.open("rb") as stream:
            for line in stream:
                if not line.endswith(b"\n"):
                    break  # Concurrent append can leave a partially written row.
                row = json.loads(line)
                dataset, key, c = row["dataset"], row["pair_id"], row["condition"]
                if expected is not None and expected != dataset:
                    raise ValueError(f"Unexpected dataset in {path}")
                if c not in conditions and natural:
                    continue  # Previous natural runs also included generic and other prompts.
                if c not in conditions or dataset not in cohorts:
                    raise ValueError(f"Unknown {dataset}/{c} in {path}")
                pair = run["datasets"][dataset].get(key)
                target = cohorts[dataset][c]
                if (key in target or pair is None or row.get("split", "test") != "test"
                        or any(pair[k] != row[k] for k in ("image", "label", "target"))):
                    raise ValueError(f"Unexpected or duplicate pair {key}/{c} in {path}")
                questions = (extra_questions(pair) if stage == "extra_teacher"
                             else pair["natural_questions"] if natural else pair["questions"])
                if row["question"] != questions[c]:
                    raise ValueError(f"Unexpected question for {key}/{c} in {path}")
                if not natural:
                    tokens = row["response_token_ids"]
                    index = row["target_token_index"]
                    token_record = (tokens, index)
                    if (row["fixed_answer"] != pair["fixed_answer"]
                            or fixed.setdefault((dataset, key), token_record) != token_record
                            or not 0 <= index < len(tokens) or tokens[index] != row["target_token_id"]):
                        raise ValueError(f"Inconsistent teacher response for {key}/{c} in {path}")
                values = row["scores"]
                if values is None and not natural:
                    raise ValueError(f"Unscored fixed response for {key}/{c} in {path}")
                if values is not None:
                    required = METHODS[:3] if natural else METHODS
                    if any(values.get(k) is None for k in required) or any(
                            not np.isfinite(val) for val in values.values() if val is not None):
                        raise ValueError(f"Missing or nonfinite score for {key}/{c} in {path}")
                target[key] = values or {}
    ready = {ds: values for ds, values in cohorts.items()
             if all(len(rows) == len(run["datasets"][ds]) for rows in values.values())}
    return ready, cfg.get("score_settings", cfg.get("settings"))


def bootstrap_weights(run, n_draws):
    """Each row is a shared resample of the sorted images in one dataset."""
    rng = np.random.default_rng(run["seed"])
    weights = {}
    # Keep the reference POPE/MSCOCO draws stable if Objects365 is added.
    for ds in DATA_NAMES:
        if ds not in run["datasets"]:
            continue
        pairs = run["datasets"][ds]
        count = len(pairs) // 2
        a = np.empty((n_draws, count), dtype=np.int32)
        for draw in a:
            draw[:] = np.bincount(rng.integers(count, size=count), minlength=count)
        weights[ds] = a
    return weights


def metrics(y, x):
    if len(np.unique(y)) < 2:
        return {"AUROC": None, "AUPR": None}
    return {"AUROC": 100 * roc_auc_score(y, x), "AUPR": 100 * average_precision_score(y, x)}


def distribution(values):
    """The first value is the point estimate. Further values are bootstrap draws."""
    draws = values[1:][np.isfinite(values[1:])]
    return {"estimate": float(values[0]), "draws": len(draws),
            "ci95": np.quantile(draws, [0.025, 0.975]).tolist() if len(draws) else None}


def describe(views):
    """For each contrast, compare InsLen with each detector on identical draws."""
    result = {}
    for key, matrix in views.items():
        result[key] = {
            "methods": {m: distribution(x) for m, x in zip(METHODS, matrix, strict=True)},
            "inslen_minus": {m: distribution(matrix[0] - matrix[i])
                             for i, m in enumerate(METHODS) if i},
        }
    return result


def evaluate(pairs, rows, weights):
    """Calculate raw metrics, matched score changes and question-type sensitivity."""
    keys = sorted(pairs)
    labels = np.array([pairs[k]["label"] for k in keys])
    images, index = np.unique([pairs[k]["image"] for k in keys], return_inverse=True)
    raw = {}
    scores = {}
    for c, group in rows.items():
        methods = {}
        for method in (*METHODS, *COMPONENTS):
            x = np.asarray([group[k].get(method) for k in keys], dtype=float)
            keep = np.isfinite(x)
            y = labels[keep]
            methods[method] = {"present": int(y.sum()), "absent": int(len(y) - y.sum()),
                               "present_coverage_pct": float(100 * y.sum() / labels.sum()),
                               "absent_coverage_pct": float(100 * (len(y) - y.sum()) / (len(labels) - labels.sum())),
                               **metrics(y, x[keep])}
            if method in METHODS:
                scores[c, method] = x
        raw[c] = methods

    # The fixed-answer contrasts all share the same rows. Cache the bootstrap
    # AUROCs by mask to avoid redoing them for each contrast in that case.
    cache = {}

    def matched(c, keep):
        key = c, keep.tobytes()
        if key in cache:
            return cache[key]
        y = labels[keep]
        order = index[keep]
        levels = {}
        values = np.full((len(METHODS), len(weights) + 1), np.nan)
        for i, method in enumerate(METHODS):
            x = scores[c, method][keep]
            levels[method] = metrics(y, x)
            values[i, 0] = levels[method]["AUROC"]
            for start in range(0, len(weights), 128):
                block = weights[start:start + 128, order]
                valid = ((block[:, y == 0].sum(1) > 0) & (block[:, y == 1].sum(1) > 0))
                target = values[i, start + 1:start + 1 + len(block)]
                target[valid] = 100 * _weighted_auc_draws(y, x, block[valid])
        cache[key] = levels, values
        return levels, values

    views = {}
    matched_levels = {}
    for left, right in CONTRASTS:
        if left not in rows or right not in rows:
            continue
        keep = np.all([np.isfinite(scores[c, m]) for c in (left, right) for m in METHODS], axis=0)
        key = f"{TERMS[left]}→{TERMS[right]}"
        matched_levels[key] = {"pairs": int(keep.sum()), "present": int(labels[keep].sum()),
                               "images": int(len(np.unique(index[keep])))}
        if len(np.unique(labels[keep])) < 2:
            continue
        first, a = matched(left, keep)
        last, b = matched(right, keep)
        matched_levels[key].update({left: first, right: last})
        views[key] = b - a

    if CP in rows and PP in rows:
        mask = np.ones(len(labels), dtype=bool)
        c, p, cp, pp = (matched(q, mask)[1] for q in (C, P, CP, PP))
        views["signed"] = ((p - c) + (pp - cp)) / 2
        views["within"] = (abs(cp - c) + abs(pp - p)) / 2
        views["between"] = (abs(p - c) + abs(pp - cp)) / 2
        views["excess"] = views["between"] - views["within"]
    return {"images": len(images), "pairs": len(keys), "raw": raw,
            "matched": matched_levels, "effects": describe(views)}, views


def macro(cells):
    """Average signed effects or absolute sensitivities, preserving paired draws."""
    if not cells:
        return {}
    shared = [k for k in next(iter(cells.values())) if all(k in v for v in cells.values())]
    return {"cells": list(cells), "effects": describe({
        k: np.mean([v[k] for v in cells.values()], axis=0) for k in shared
    })}


def analyze(run, previous, n_draws):
    report = {"manifest_sha256": run["digest"], "seed": run["seed"], "bootstrap": n_draws,
              "units": "AUROC/AUPR percent and differences in percentage points",
              "test": {}, "pending": []}
    if previous:
        if run["previous"] and run["previous"] != previous["digest"]:
            raise ValueError("--previous does not match the manifest reference")
        if previous["files"] & run["files"]:
            raise ValueError("Previous and enlarged test sets share images")
        report.update(previous_manifest_sha256=previous["digest"], pooled={})
    weights = bootstrap_weights(run, n_draws)
    for stage in STAGES:
        cells, pooled = {}, {}
        views, pooled_views = {}, {}
        for model in MODELS:
            data, settings = read_cells(run, stage, model)
            before = {}
            if data and previous and stage != "extra_teacher":
                before, previous_settings = read_cells(previous, stage, model)
                if previous_settings is not None and settings is not None and previous_settings != settings:
                    raise ValueError(f"Cannot pool incompatible settings for {stage}/{model}")
            for ds, pairs in run["datasets"].items():
                key = f"{model}/{ds}"
                if ds not in data:
                    report["pending"].append(f"{stage}/{key}")
                    continue
                cells[key], views[key] = evaluate(pairs, data[ds], weights[ds])
                if ds in before:
                    earlier = previous["datasets"][ds]
                    if earlier.keys() & pairs.keys():
                        raise ValueError(f"Shared pair identifiers for {key}")
                    joined = {c: before[ds][c] | v for c, v in data[ds].items()}
                    pooled[key], pooled_views[key] = evaluate(earlier | pairs, joined, ())
        if cells:
            proposal = {k: v for k, v in views.items() if k.split("/")[-1] in ("pope", "mscoco")}
            report["test"][stage] = {"cells": cells, "macro": macro(views), "pope_mscoco": macro(proposal)}
        if pooled:
            report["pooled"][stage] = {"cells": pooled, "macro": macro(pooled_views)}
    return report


def table(header, rows):
    def line(items):
        return "| " + " | ".join(items) + " |"

    return "\n".join([line(header), line(["---"] * len(header)), *(line(r) for r in rows)])


def estimate(item, interval=False):
    value = f'{item["estimate"]:+.2f}'
    if interval and item["ci95"]:
        lo, hi = item["ci95"]
        return f"{value} [{lo:+.2f}, {hi:+.2f}]"
    return value


def cell_label(key):
    model, ds = key.split("/")
    return MODEL_NAMES[model], DATA_NAMES.get(ds, ds)


def stage_markdown(stage, data, pooled=False):
    blocks = [f"### {STAGES[stage]}"]
    cells = data["cells"]
    macro_effects = data["macro"]["effects"]
    rows = []
    for name, effect in macro_effects.items():
        rows.append([name, *(estimate(effect["methods"][m]) for m in METHODS),
                     *(estimate(effect["inslen_minus"][m], True) for m in METHODS[1:])])
    blocks.append(f"완료된 {len(cells)}개 백본·데이터셋 조합을 동일 가중치로 평균했다.")
    blocks.append(table(["비교", *METHODS, "InsLen − GLSIM", "InsLen − SVAR", "InsLen − LSS"], rows))
    if stage == "teacher":
        subset = data.get("pope_mscoco")
        if subset and len(subset["cells"]) < len(cells):
            blocks.append(f'기존 고정 응답 실험과 같은 POPE와 MSCOCO만 집계한 값이다. '
                          f'완료된 {len(subset["cells"])}개 조합을 포함한다.')
            blocks.append(table(["비교", *METHODS], [
                [name, *(estimate(effect["methods"][m], True) for m in METHODS)]
                for name, effect in subset["effects"].items()]))
        rows = []
        for key, cell in cells.items():
            values = cell["effects"]
            rows.append([*cell_label(key), *(f'{values["within"]["methods"][m]["estimate"]:.2f} / '
                                             f'{values["between"]["methods"][m]["estimate"]:.2f}'
                                             for m in METHODS)])
        blocks.append("각 열은 같은 유형 내 변화폭과 유형 간 변화폭을 순서대로 표기한다.")
        blocks.append(table(["백본", "데이터", *METHODS], rows))
    if pooled:
        return blocks
    rows = []
    for key, cell in cells.items():
        for name in ("C→Where", "C′→Where′", "C→FP2", "Where→FP2"):
            if name not in cell["effects"]:
                continue
            effect = cell["effects"][name]
            rows.append([*cell_label(key), name, f'{cell["matched"][name]["pairs"]}/{cell["pairs"]}',
                         *(estimate(effect["methods"][m], m == "InsLen") for m in METHODS),
                         estimate(effect["inslen_minus"]["LSS"], True)])
    blocks.append(table(["백본", "데이터", "비교", "공통 쌍", *METHODS, "ΔG"], rows))
    if stage == "extra_teacher":
        component_rows = []
        for key, cell in cells.items():
            for a, b in ((C, FP), (P, FP), (PRONOUN, FP), (LOCATED, FP)):
                if a not in cell["raw"] or b not in cell["raw"]:
                    continue
                # Every fixed answer is scored, so both raw AUROCs here
                # refer to the same complete set of image-object pairs.
                delta = [f'{cell["raw"][b][m]["AUROC"] - cell["raw"][a][m]["AUROC"]:+.2f}'
                         for m in ("InsLen", "LSS", *COMPONENTS)]
                component_rows.append([*cell_label(key), f"{TERMS[a]}→{TERMS[b]}", *delta])
        blocks.append("<details>\n<summary>고정 응답에서의 성분별 AUROC 변화량(%p)</summary>\n\n"
                      + table(["백본", "데이터", "비교", "InsLen", "LSS", *COMPONENTS], component_rows)
                      + "\n\n</details>")
    levels = []
    for key, cell in cells.items():
        for condition, methods in cell["raw"].items():
            inslen = methods["InsLen"]
            values = ["—" if a["AUROC"] is None else f'{a["AUROC"]:.2f} / {a["AUPR"]:.2f}'
                      for a in (methods[m] for m in METHODS)]
            coverage = (f'{inslen["present"]} ({inslen["present_coverage_pct"]:.1f}%) / '
                        f'{inslen["absent"]} ({inslen["absent_coverage_pct"]:.1f}%)')
            levels.append([*cell_label(key), TERMS.get(condition, condition), coverage, *values])
    blocks.append("<details>\n<summary>문구별 AUROC / AUPR 및 채점된 객체 수</summary>\n\n"
                  + table(["백본", "데이터", "문구", "존재 / 부재", *METHODS], levels) + "\n\n</details>")
    return blocks


def markdown(report):
    blocks = ["# False-premise 확대 실험", "## 추가 테스트 표본",
              "C는 조건형, Where는 위치를 묻는 전제형, FP2는 Find 명령 뒤에 같은 객체의 위치를 다시 묻는 문구다. "
              "′ 표시는 같은 유형 안에서 바꿔 쓴 문구다. Please는 Find 앞에 Please를 추가한다. "
              "Pronoun은 FP2의 두 번째 객체명을 대명사로 바꾸며 Located는 여기에 located를 덧붙인다.",
              "화살표는 뒤 문구에서 앞 문구를 뺀 AUROC 변화량(%p)을 뜻한다. "
              "ΔG는 InsLen의 변화에서 LSS의 변화를 뺀 값이다. signed는 C→Where와 C′→Where′의 부호 있는 평균 변화다. "
              "within은 C와 C′, Where와 Where′의 평균 절대 변화폭이고 "
              "between은 C와 Where, C′와 Where′의 평균 절대 변화폭이다. excess는 between에서 within을 뺀 값이다.",
              "라벨은 실제 객체 존재 여부다. 문구별 원점수는 각 문구에서 채점 가능한 대상 전체를 반영한다. "
              "각 비교에서는 두 문구와 네 방법 모두에서 채점된 같은 대상만 사용한다. "
              "자연 생성은 응답과 채점 가능 비율도 달라질 수 있다. AUPR은 평균 정밀도로 계산했다.",
              "LLaVA-1.5의 POPE와 Objects365 자연 생성 결과는 중간발표에 사용된 기록을 재활용했다. "
              "기존 9173 표본과 이미지는 겹치지 않지만 이 두 조합의 전체 자료는 과거 분석에 사용됐다. "
              "기존 다섯 문구의 고정 응답 실험에 Objects365를 추가했으므로 원래 두 데이터셋의 결과도 분리했다."]
    if report["bootstrap"]:
        blocks.append(f'대괄호는 이미지 단위 대응 부트스트랩 {report["bootstrap"]:,}회로 계산한 95% 신뢰구간이다. '
                      "문구와 백본을 고정한 이미지 표집 오차만 반영하며 다중 비교 보정은 하지 않았다.")
    if report["pending"]:
        blocks.append(f'**중간 집계** · 미완료 조합 {len(report["pending"])}개는 제외했다. '
                      "단계별로 집계에 포함된 백본과 데이터셋이 다를 수 있다.")
    for stage, data in report["test"].items():
        blocks += stage_markdown(stage, data)
    if report.get("pooled"):
        blocks += ["## 기존 테스트와 추가 테스트 합산", "두 실행에서 모두 완료된 조합의 테스트 행을 합쳐 AUROC를 다시 계산했다. "
                   "추가 표본 단독 결과와 구분하며 합산 구간은 계산하지 않았다."]
        for stage, data in report["pooled"].items():
            blocks += stage_markdown(stage, data, pooled=True)
    blocks.append("[세부 수치와 미완료 목록](analysis.json) · [표본](manifest.json)")
    return "\n\n".join(blocks) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--previous", type=Path, help="Earlier run for separate pooled point estimates")
    parser.add_argument("--bootstrap", type=int, default=2000, help="Zero for a quick report")
    args = parser.parse_args()
    if args.bootstrap < 0:
        parser.error("--bootstrap must be nonnegative")
    run = read_manifest(args.root)
    previous = read_manifest(args.previous) if args.previous else None
    report = analyze(run, previous, args.bootstrap)
    outputs = {"analysis.json": json.dumps(report, allow_nan=False, ensure_ascii=False, indent=2) + "\n",
               "analysis.md": markdown(report)}
    for name, content in outputs.items():
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=args.root, delete=False) as f:
            f.write(content)
        Path(f.name).replace(args.root / name)
    print(f'Wrote analysis.json and analysis.md under {args.root}, {len(report["pending"])} cohorts pending.')


if __name__ == "__main__":
    main()
