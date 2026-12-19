"""Select POPE detector settings on an image-disjoint validation split."""

import json
import random
from statistics import mean


CATEGORIES = ("random", "popular", "adversarial")
DETECTORS = ("InsLen", "GLSIM", "SVAR")
POPE_PROMPT = "Q: {question}\n\nA:"
POPE_PROTOCOL = "pooled"
PAPER_AUROC = {
    "llava-1.5-7b-hf": {"InsLen": 0.8394, "GLSIM": 0.7013, "SVAR": 0.5162},
    "QwenVL3": {"InsLen": 0.7542, "GLSIM": 0.6824, "SVAR": 0.6147},
    "llava-one-version1.5": {"InsLen": 0.7650, "GLSIM": 0.6060, "SVAR": 0.6362},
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
    shared = sorted(set.intersection(*({row["image"] for row in rows} for rows in by_category.values())))
    if val_images + test_images > len(shared):
        raise ValueError(f"Requested {val_images + test_images} images, only {len(shared)} shared")
    rng = random.Random(seed)
    rng.shuffle(shared)
    manifest = {
        "validation": shared[:val_images],
        "test": shared[val_images : val_images + test_images],
    }
    splits = {}
    for split, images in manifest.items():
        selected = set(images)
        for image in images:
            path = data_root / "images" / image
            if not path.is_file():
                raise FileNotFoundError(path)
        splits[split] = {
            category: [row for row in rows if row["image"] in selected]
            for category, rows in by_category.items()
        }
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
            metrics[name] = {
                "AUROC": float(roc_auc_score(labels, values)),
                "AUPR": float(average_precision_score(labels, values)),
            }
    return {
        "questions": len(rows),
        "eligible": len(rows),
        "scored": len(scored),
        "correct_scored": positive,
        "incorrect_scored": len(scored) - positive,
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
        options = [
            name
            for name, setting in candidates.items()
            if setting["detector"] == detector and validation_metrics[name]["AUROC"] is not None
        ]
        if not options:
            raise ValueError(f"No defined {detector} validation AUROC in all three categories")
        # Stable tie-break by candidate declaration order.
        selected[detector] = max(options, key=lambda name: validation_metrics[name]["AUROC"])
    return selected
