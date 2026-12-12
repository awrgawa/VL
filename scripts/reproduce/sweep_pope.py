"""Run a small POPE sweep and provide shared POPE evaluation helpers.

The per-backbone CLI reads the local POPE images and question files, creates
image-disjoint validation and test splits, and writes a fresh output directory.
Use ``--preflight-only`` to inspect the split without loading a checkpoint.
``reproduce_pope.py`` reuses the prompt, splitting, candidate selection,
metric aggregation, and report writer for the larger resumable run.

The pooled protocol combines scored Yes and No answers within each of the
Random, Popular, and Adversarial categories. Correctness against the question
label defines the positive class. Report macro AUROC and average precision
across categories, and retain coverage for answers without a matched token.
Select settings by validation AUROC before evaluating the frozen candidates
and baselines on test.

Each direct run writes per-category JSONL files for validation and test and a
``metrics.json`` report with the split, selected settings, and scores.
"""

import json
import random
from argparse import ArgumentParser
from pathlib import Path
from statistics import mean

from sweep_caption import MODELS, PROJECT_ROOT, build_model, default_model_path

CATEGORIES = ("random", "popular", "adversarial")
DETECTORS = ("InsLen", "GLSIM", "SVAR")
POPE_PROMPT = "Q: {question}\n\nA:"
POPE_PROTOCOL = "pooled"
PAPER_AUROC = {
    "llava-1.5-7b-hf": {"InsLen": .8394, "GLSIM": .7013, "SVAR": .5162},
    "QwenVL3": {"InsLen": .7542, "GLSIM": .6824, "SVAR": .6147},
    "llava-one-version1.5": {"InsLen": .7650, "GLSIM": .6060, "SVAR": .6362},
}


def make_splits(data_root, val_images, test_images, seed):
    """Assign shared POPE images and all their questions to disjoint splits."""
    by_category = {}
    for category in CATEGORIES:
        source = data_root / f"coco_pope_{category}.json"
        with source.open(encoding="utf-8") as handle:
            rows = [json.loads(line) for line in handle if line.strip()]
        if not rows or len({row["question_id"] for row in rows}) != len(rows):
            raise ValueError(f"Missing or duplicate POPE questions in {source}")
        if any(row["label"] not in {"yes", "no"} for row in rows):
            raise ValueError(f"Invalid POPE labels in {source}")
        by_category[category] = rows

    # All categories use the same image split, including questions shared across categories.
    shared = sorted(set.intersection(*({row["image"] for row in rows}
                                       for rows in by_category.values())))
    if val_images + test_images > len(shared):
        raise ValueError(f"Requested {val_images + test_images} images, only {len(shared)} shared")
    rng = random.Random(seed)
    rng.shuffle(shared)
    manifest = {
        "validation": shared[:val_images],
        "test": shared[val_images:val_images + test_images],
    }
    splits = {}
    for split, images in manifest.items():
        selected = set(images)
        for image in images:
            path = data_root / "images" / image
            if not path.is_file():
                raise FileNotFoundError(path)
        splits[split] = {category: [row for row in rows if row["image"] in selected]
                         for category, rows in by_category.items()}
    return manifest, splits


def summarize(rows, candidates):
    """Compute per-category correctness metrics and record token coverage."""
    from sklearn.metrics import average_precision_score, roc_auc_score

    scored = [row for row in rows if row["scores"]]
    labels = [row["prediction"] == row["label"] for row in scored]
    positive = sum(labels)
    metrics = {}
    for name in candidates:
        values = [row["scores"][name] for row in scored]
        metrics[name] = {"AUROC": None, "AUPR": None}
        if 0 < positive < len(labels):
            metrics[name] = {"AUROC": float(roc_auc_score(labels, values)),
                             "AUPR": float(average_precision_score(labels, values))}
    return {
        "questions": len(rows), "eligible": len(rows), "scored": len(scored),
        "correct_scored": positive, "incorrect_scored": len(scored) - positive,
        "accuracy": mean(row["prediction"] == row["label"] for row in rows),
        "first_token_scored": sum(row["answer_index"] == 0 for row in scored),
        "metrics": metrics,
    }


def summarize_pope(rows, candidates):
    """Macro-average metrics when defined in all three POPE categories."""
    categories = {name: summarize(rows[name], candidates) for name in CATEGORIES}
    metrics = {}
    for candidate in candidates:
        metrics[candidate] = {}
        for metric in ("AUROC", "AUPR"):
            values = [categories[name]["metrics"][candidate][metric] for name in CATEGORIES]
            metrics[candidate][metric] = mean(values) if None not in values else None
    return {"categories": categories, "macro_mean": metrics}


def choose_candidates(candidates, validation_metrics):
    selected = {}
    for detector in DETECTORS:
        options = [name for name, setting in candidates.items()
                   if setting["detector"] == detector
                   and validation_metrics[name]["AUROC"] is not None]
        if not options:
            raise ValueError(f"No defined {detector} validation AUROC in all three categories")
        # Stable tie-break by candidate declaration order.
        selected[detector] = max(options, key=lambda name: validation_metrics[name]["AUROC"])
    return selected


def evaluate_split(args, model, split, candidates, dest):
    from evaluate_pope import find_answer_token, parse_answer
    from sweep_common import generate_image, score_candidates
    from tqdm import tqdm

    # Same question and image can occur in multiple POPE categories.
    keys = list(dict.fromkeys((row["image"], row["text"])
                              for rows in split.values() for row in rows))
    evaluated = {}
    for image, question in tqdm(keys, desc=dest.name):
        generated = generate_image(
            model, str(args.data_root / "images" / image), POPE_PROMPT.format(question=question),
            max_tokens=args.max_tokens, decoding=args.decoding, temperature=args.temperature,
        )
        answer = generated.answer
        prediction = parse_answer(answer)
        index = find_answer_token(model.processor.tokenizer, generated.ids, answer, prediction)
        scores = {}
        if index is not None:
            matches = [(index, generated.ids[index])]
            values = score_candidates(model, generated, matches, candidates)
            scores = {name: value[0] for name, value in values.items()}
        evaluated[(image, question)] = dict(answer=answer, prediction=prediction,
                                             answer_index=index, scores=scores)
        del generated

    records = {}
    for category, rows in split.items():
        records[category] = [{**row, **evaluated[(row["image"], row["text"])]} for row in rows]
    dest.mkdir()
    for category, rows in records.items():
        with (dest / f"{category}.jsonl").open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    return records


def write_report(path, report):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def parse_args(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--lvlm", choices=MODELS, required=True)
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--data-root", type=Path, default=PROJECT_ROOT / "data" / "pope")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--val-images", type=int, default=32)
    parser.add_argument("--test-images", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-tokens", type=int, default=12)
    parser.add_argument("--decoding", choices=("greedy", "sample"), default="greedy")
    parser.add_argument("--temperature", type=float, default=.1)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args(argv)
    if min(args.val_images, args.test_images, args.max_tokens, args.temperature) <= 0 or args.seed < 0:
        parser.error("Image counts, max tokens and temperature must be positive, and seed nonnegative")
    if args.model_path is None:
        args.model_path = default_model_path(args.lvlm)
    return args


def main(args=None, model=None):
    if args is None:
        args = parse_args()
    args.model_path = Path(args.model_path)
    manifest, splits = make_splits(args.data_root, args.val_images, args.test_images, args.seed)
    report = {
        "state": "preflight", "model": args.lvlm,
        "model_path": str(args.model_path.resolve()),
        "checkpoint_config_exists": (args.model_path / "config.json").is_file(),
        "data_root": str(args.data_root.resolve()), "seed": args.seed,
        "images": manifest, "generation": {"decoding": args.decoding,
            "max_tokens": args.max_tokens, "temperature": args.temperature,
            "prompt": POPE_PROMPT},
        "protocol": POPE_PROTOCOL,
        "validation_target": "Macro-average AUROC across all three POPE categories",
        "positive_label": "correct answer", "paper_auroc": PAPER_AUROC[args.lvlm],
        "questions": {split: {name: len(rows) for name, rows in groups.items()}
                      for split, groups in splits.items()},
    }
    if args.preflight_only:
        print(json.dumps(report, indent=2))
        return
    if not report["checkpoint_config_exists"]:
        raise SystemExit(f"Missing checkpoint config: {args.model_path / 'config.json'}")

    import torch
    from sweep_common import detector_candidates

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable. Run preflight-only to verify the dataset split.")
    torch.manual_seed(args.seed)
    candidates = detector_candidates(args.lvlm)
    candidates.update({f"{name}_emitted": {**candidate, "state_source": "emitted"}
                       for name, candidate in list(candidates.items())
                       if candidate.get("state_source") != "emitted"})
    args.output_dir.mkdir(parents=True, exist_ok=False)
    report.update(state="validation", candidates=candidates)
    destination = args.output_dir / "metrics.json"
    write_report(destination, report)
    if model is None:
        model = build_model(args)
    report["image_processor_size"] = model.processor.image_processor.size
    write_report(destination, report)

    val_rows = evaluate_split(args, model, splits["validation"], candidates,
                              args.output_dir / "validation")
    validation = summarize_pope(val_rows, candidates)
    selected = choose_candidates(candidates, validation["macro_mean"])
    baseline = {detector: next(name for name, setting in candidates.items()
                               if setting["detector"] == detector)
                for detector in DETECTORS}
    report.update(state="test", selected=selected, baseline=baseline, validation=validation)
    write_report(destination, report)

    frozen = {name: candidates[name] for name in (*selected.values(), *baseline.values())}
    test_rows = evaluate_split(args, model, splits["test"], frozen, args.output_dir / "test")
    report["test"] = {POPE_PROTOCOL: summarize_pope(test_rows, frozen)}
    report["state"] = "complete"
    write_report(destination, report)
    print(json.dumps({"protocol": POPE_PROTOCOL, "selected": selected,
                      "test": report["test"][POPE_PROTOCOL]["macro_mean"]}, indent=2))
    return report


if __name__ == "__main__":
    main()
