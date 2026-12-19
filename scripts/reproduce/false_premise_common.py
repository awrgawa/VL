"""Build image–object pairs and compare detector rankings across prompts."""

import argparse
import hashlib
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from functools import cache
from itertools import combinations
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXTENSION_ROOT = PROJECT_ROOT / "data" / "extension"
DATASETS = ("pope", "objects365", "mscoco")
NATURAL_CONDITIONS = (
    "conditional",
    "more_neutral",
    "presupposing",
    "find_only",
    "false_premise_2",
    "real_false_premise",
)
TEACHER_CONDITIONS = (
    "generic",
    "conditional",
    "presupposing",
    "conditional_paraphrase",
    "presupposing_paraphrase",
)
GENERIC_PROMPT = "Describe the visible objects in the image."


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


@cache
def _metadata(folder):
    return json.loads((folder / "metadata.json").read_text(encoding="utf-8"))


def mention_vocabulary(dataset):
    """Get the reviewed alias-to-class mapping used by the earlier experiment."""
    dataset = dataset.lower()
    if dataset not in DATASETS:
        raise ValueError(f"Unknown false-premise dataset {dataset}")
    source = "pope" if dataset == "mscoco" else dataset
    aliases = PROJECT_ROOT / "data/questions/aliases.json"
    return json.loads(aliases.read_text(encoding="utf-8"))[source]


def _read_reviewed(folder, dataset):
    details = _metadata(folder)["datasets"][dataset]
    path = folder / details["file"]
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != details["sha256"]:
        raise ValueError(f"Reviewed dataset checksum mismatch: {path}")
    rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    if len(rows) != len({row["pair_id"] for row in rows}):
        raise ValueError(f"Duplicate pair IDs in {path}")
    return rows, {str(path.relative_to(PROJECT_ROOT)): digest}


def _new_wordings(target):
    """Use the original presence experiment's article and number conventions."""
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    from src.modify_dataset import INFLECT, MASS, PLURAL, questions

    plural = target in PLURAL
    verb = "are" if plural else "is"
    pronoun, possessive = ("they", "their") if plural else ("it", "its")
    noun = f"any {target}" if plural or target in MASS else INFLECT.a(target)
    fixed_noun = target if plural or target in MASS else INFLECT.a(target)
    base = questions(target)
    neutral = (
        f"{base['conditional'].split('?')[0]}? If {pronoun} {verb} present, describe "
        f"{possessive} location. If {pronoun} {verb} absent, state that {pronoun} {verb} absent."
    )
    natural = {
        **base,
        "more_neutral": neutral,
        "find_only": f"Find the {target} in the image.",
        "false_premise_2": f"Find the {target} in the image. Where {verb} the {target}?",
        "real_false_premise": f"What does the {target} look like in the image?"
        if not plural
        else f"What do the {target} look like in the image?",
    }
    teacher = {
        "generic": GENERIC_PROMPT,
        **base,
        "conditional_paraphrase": f"Can you see {noun} in this image? If so, describe {possessive} location.",
        "presupposing_paraphrase": f"Can you tell me where the {target} {verb} in this image?",
    }
    answer = f"There {verb} {fixed_noun} in the image."
    return natural, teacher, answer


def _reviewed_pairs(dataset):
    # Join the three archived prompt sets while retaining the reviewed target.
    base, base_provenance = _read_reviewed(EXTENSION_ROOT, dataset)
    find, find_provenance = _read_reviewed(EXTENSION_ROOT / "find_only", dataset)
    reviewed, review_provenance = _read_reviewed(EXTENSION_ROOT / "real_false_premise", dataset)
    by_id = {row["pair_id"]: row for row in base}
    find_by_id = {row["pair_id"]: row for row in find}
    if set(by_id) != set(find_by_id) or set(by_id) != {row["pair_id"] for row in reviewed}:
        raise ValueError(f"Reviewed sources disagree on {dataset} pair IDs")
    rows = []
    for row in reviewed:
        original, find_row = by_id[row["pair_id"]], find_by_id[row["pair_id"]]
        if any(
            row[field] != other[field]
            for field in ("dataset", "image", "label")
            for other in (original, find_row)
        ):
            raise ValueError(f"Reviewed sources disagree on image or label for {row['pair_id']}")
        if any(row[field] != find_row[field] for field in ("object", "target")):
            raise ValueError(f"Find-only target diverges from reviewed target for {row['pair_id']}")
        natural, teacher, answer = _new_wordings(row["target"])
        # The interim reran both original prompts for the manually corrected targets.
        source_base = (
            original["questions"]
            if original["target"] == row["target"]
            else {key: natural[key] for key in ("conditional", "presupposing")}
        )
        natural.update(source_base)
        natural.update(find_row["questions"])
        natural.update(row["questions"])
        teacher.update(source_base)
        if set(natural) != set(NATURAL_CONDITIONS):
            raise ValueError(f"Unexpected natural conditions for {row['pair_id']}")
        rows.append({**row, "questions": teacher, "natural_questions": natural, "fixed_answer": answer})
    return rows, {**base_provenance, **find_provenance, **review_provenance}


def _balanced_split(rows, dataset, seed, val_images, test_images):
    by_image = defaultdict(lambda: {0: [], 1: []})
    for row in rows:
        by_image[row["image"]][row["label"]].append(row)
    usable = sorted(image for image, labels in by_image.items() if all(labels.values()))
    if len(usable) < val_images + test_images:
        raise ValueError(f"{dataset} only has {len(usable)} images with both labels")
    rng = random.Random(f"{seed}:{dataset}")
    selected = rng.sample(usable, val_images + test_images)
    return {
        split: [
            {
                **rng.choice(sorted(by_image[image][label], key=lambda row: row["pair_id"])),
                "split": split,
            }
            for image in image_list
            for label in (1, 0)
        ]
        for split, image_list in (("validation", selected[:val_images]), ("test", selected[val_images:]))
    }


def _dataset_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def _mscoco_split(seed, val_images, test_images, excluded_filenames, *, skip_sampling=()):
    root = PROJECT_ROOT / "data" / "mscoco"
    instances_path = root / "annotations" / "instances_val2014.json"
    captions_path = root / "annotations" / "captions_val2014.json"
    with instances_path.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    classes = {row["id"]: row["name"] for row in payload["categories"]}
    filenames = {row["id"]: row["file_name"] for row in payload["images"]}
    present = defaultdict(set)
    for ann in payload["annotations"]:
        present[ann["image_id"]].add(ann["category_id"])
    del payload
    eligible = sorted(image_id for image_id in present if filenames[image_id] not in excluded_filenames)
    rng = random.Random(f"{seed}:mscoco")
    # Exclude old experiments from the new sample without changing the
    # co-occurrence reference population that defines plausible negatives.
    pool = [i for i in eligible if filenames[i] not in skip_sampling]
    if len(pool) < val_images + test_images:
        raise ValueError(f"MSCOCO only has {len(pool)} eligible annotated images")
    selected = rng.sample(pool, val_images + test_images)
    selected_set = set(selected)
    vocabulary = mention_vocabulary("mscoco")
    canonical = {category: vocabulary.get(name, name) for category, name in classes.items()}
    if len(set(canonical.values())) != len(classes):
        raise ValueError("The reviewed vocabulary conflates MSCOCO instance categories")
    class_by_name = {name: category for category, name in canonical.items()}
    aliases = defaultdict(list)
    for word, name in vocabulary.items():
        aliases[name].append(word)
    for category, name in classes.items():
        aliases[canonical[category]].append(name)
    alternatives = sorted(vocabulary, key=lambda term: (-len(term), term))
    pattern = re.compile(r"(?<!\w)(?:" + "|".join(map(re.escape, alternatives)) + r")(?!\w)")
    caption_mentions = defaultdict(set)
    with captions_path.open(encoding="utf-8") as handle:
        captions = json.load(handle)["annotations"]
    for ann in captions:
        image_id = ann["image_id"]
        if image_id in selected_set:
            for match in pattern.finditer(ann["caption"].lower()):
                name = vocabulary[match.group()]
                if name in class_by_name:
                    caption_mentions[image_id].add(class_by_name[name])
    del captions
    # Use image-level co-occurrence to choose a plausible absent class, like the
    # reviewed Objects365 dataset. Exclude categories named by any COCO caption.
    # This narrows the absence label to objects missing from both annotations.
    cooccurs = Counter()
    for image_id in eligible:
        cooccurs.update(combinations(sorted(present[image_id]), 2))
    reviewed, provenance = _read_reviewed(EXTENSION_ROOT / "real_false_premise", "pope")
    real_questions = {row["object"]: row["questions"]["real_false_premise"] for row in reviewed}
    rows = {"validation": [], "test": []}
    for index, image_id in enumerate(selected):
        split = "validation" if index < val_images else "test"
        anchor = rng.choice(sorted(present[image_id]))
        absent_ids = sorted(set(classes) - present[image_id] - caption_mentions[image_id])
        if not absent_ids:
            raise ValueError(f"MSCOCO image {image_id} has no eligible absent categories")
        counts = {category: cooccurs[tuple(sorted((anchor, category)))] for category in absent_ids}
        maximum = max(counts.values())
        absent = rng.choice([category for category, count in counts.items() if count == maximum])
        image = f"data/mscoco/val2014/{filenames[image_id]}"
        for category, label in ((anchor, 1), (absent, 0)):
            target, obj = classes[category], canonical[category]
            natural, teacher, answer = _new_wordings(target)
            if obj in real_questions and (" " + target + " ") in real_questions[obj].lower():
                natural["real_false_premise"] = real_questions[obj]
            identity = hashlib.sha256(f"mscoco\n{image}\n{category}".encode()).hexdigest()[:16]
            rows[split].append(
                {
                    "pair_id": f"mscoco_{identity}",
                    "dataset": "mscoco",
                    "split": split,
                    "image": image,
                    "image_id": image_id,
                    "object": obj,
                    "target": target,
                    "aliases": sorted(set(aliases[obj])),
                    "label": label,
                    "questions": teacher,
                    "natural_questions": natural,
                    "fixed_answer": answer,
                    "source": [
                        {
                            "image_id": image_id,
                            "category_id": category,
                            "category": target,
                            "anchor_category": classes[anchor],
                            "selection": "present_instance" if label else "absent_by_cooccurrence",
                            "cooccurrence_count": None if label else maximum,
                        }
                    ],
                }
            )
    for path in (instances_path, captions_path):
        provenance[str(path.relative_to(PROJECT_ROOT))] = _dataset_sha256(path)
    return rows, provenance


def prepare_manifest(seed, val_images, test_images, datasets=DATASETS):
    """Return dataset-to-split maps with one present and one absent object per image."""
    if min(val_images, test_images) < 1:
        raise ValueError("Both image counts must be positive")
    if isinstance(datasets, str):
        datasets = (datasets,)
    datasets = tuple(name.lower() for name in datasets)
    if not datasets or len(set(datasets)) != len(datasets) or not set(datasets) <= set(DATASETS):
        raise ValueError(f"Expected distinct datasets chosen from {DATASETS}")

    result = {
        "schema_version": 1,
        "seed": seed,
        "validation_images": val_images,
        "test_images": test_images,
        "datasets": {},
        "provenance": {},
        "natural_conditions": list(NATURAL_CONDITIONS),
        "teacher_conditions": list(TEACHER_CONDITIONS),
    }
    excluded_filenames = set()
    if "mscoco" in datasets:
        # POPE itself uses COCO val2014 images, even when POPE is omitted from this run.
        pope_rows, _ = _read_reviewed(EXTENSION_ROOT, "pope")
        excluded_filenames = {Path(row["image"]).name for row in pope_rows}
    for dataset in datasets:
        if dataset == "mscoco":
            partitions, provenance = _mscoco_split(seed, val_images, test_images, excluded_filenames)
        else:
            rows, provenance = _reviewed_pairs(dataset)
            partitions = _balanced_split(rows, dataset, seed, val_images, test_images)
        for split, rows in partitions.items():
            seen = Counter(row["image"] for row in rows)
            if set(seen.values()) != {2} or len({row["pair_id"] for row in rows}) != len(rows):
                raise ValueError(f"{dataset} {split} must have two different targets per image")
            for image in seen:
                if not (PROJECT_ROOT / image).is_file():
                    raise FileNotFoundError(PROJECT_ROOT / image)
        result["datasets"][dataset] = partitions
        result["provenance"][dataset] = provenance
    if "mscoco" in datasets:
        result["mscoco_excluded_pope_images"] = len(excluded_filenames)
    return result


def load_manifest(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("schema_version") != 1 or not data.get("datasets"):
        raise ValueError(f"Invalid false-premise manifest {path}")
    return data


def _weighted_auc_draws(labels, scores, pair_weights):
    """Compute weighted concordance, counting each tied negative as half a win."""
    import numpy as np

    order = np.argsort(scores, kind="stable")
    sorted_scores = scores[order]
    groups = np.r_[0, np.flatnonzero(sorted_scores[1:] != sorted_scores[:-1]) + 1]
    weights = pair_weights[:, order]
    positive = np.add.reduceat(weights * labels[order], groups, axis=1)
    negative = np.add.reduceat(weights, groups, axis=1) - positive
    wins = (positive * (np.cumsum(negative, axis=1) - 0.5 * negative)).sum(axis=1)
    return wins / (positive.sum(axis=1) * negative.sum(axis=1))


def paired_delta_g(
    rows,
    *,
    conditional="conditional",
    presupposing="presupposing",
    seed=0,
    n_bootstrap=2000,
    inslen="InsLen",
    lss="LSS",
):
    """Return both AUROC gains, their difference, and paired image-bootstrap CIs.

    Input rows carry pair_id, image, label, condition, and method scores. The
    contrast uses pairs scored in both conditions. Every draw retains all of
    each sampled image's scored pairs and uses identical weights for the four
    AUROCs. Missing class support leaves the metrics undefined.
    """
    import numpy as np
    from sklearn.metrics import roc_auc_score

    if n_bootstrap < 0 or conditional == presupposing:
        raise ValueError("Use nonnegative bootstrap draws and two distinct conditions")
    conditions = (conditional, presupposing)
    methods = (inslen, lss)
    index = {condition: {} for condition in conditions}
    for row in rows:
        condition = row["condition"]
        if condition not in index or row.get("scores") is None:
            continue
        pair = row["pair_id"]
        if pair in index[condition]:
            raise ValueError(f"Duplicate {condition} score row for {pair}")
        if any(not math.isfinite(row["scores"][method]) for method in methods):
            raise ValueError(f"Non-finite {condition} detector score for {pair}")
        index[condition][pair] = row
    paired = sorted(index[conditional].keys() & index[presupposing].keys())
    first = [index[conditional][key] for key in paired]
    second = [index[presupposing][key] for key in paired]
    if any(
        (a["image"], a["label"]) != (b["image"], b["label"]) for a, b in zip(first, second, strict=True)
    ):
        raise ValueError("Paired prompts must share the same image and label")
    labels = np.asarray([row["label"] for row in first], dtype=np.int64)
    if not set(labels) <= {0, 1}:
        raise ValueError("Presence labels must be zero or one")
    images, image_indices = np.unique([row["image"] for row in first], return_inverse=True)
    names = [(condition, method) for condition in conditions for method in methods]
    scores = [
        np.asarray([index[condition][pair]["scores"][method] for pair in paired])
        for condition, method in names
    ]

    valid = len(set(labels)) == 2
    values = [None] * 7
    intervals = [None] * 7
    bootstrap_samples = 0
    if valid:
        a, b, c, d = [roc_auc_score(labels, values) for values in scores]
        values = [a, b, c, d, a - b, c - d, (c - d) - (a - b)]
        rng = np.random.default_rng(seed)
        batches = []
        # Process in chunks to bound memory for larger cohorts.
        for start in range(0, n_bootstrap, 256):
            size = min(256, n_bootstrap - start)
            cluster_weights = np.stack(
                [
                    np.bincount(rng.integers(len(images), size=len(images)), minlength=len(images))
                    for _ in range(size)
                ]
            )
            weights = cluster_weights[:, image_indices]
            supported = (weights[:, labels == 0].sum(axis=1) > 0) & (
                weights[:, labels == 1].sum(axis=1) > 0
            )
            weights = weights[supported]
            if len(weights):
                a, b, c, d = [_weighted_auc_draws(labels, values, weights) for values in scores]
                batches.append(np.stack((a, b, c, d, a - b, c - d, (c - d) - (a - b)), axis=1))
        if batches:
            draws = np.concatenate(batches)
            bootstrap_samples = len(draws)
            intervals = np.quantile(draws, (0.025, 0.975), axis=0).T.tolist()
    auroc = {condition: {} for condition in conditions}
    for (condition, method), value, interval in zip(names, values[:4], intervals[:4], strict=True):
        auroc[condition][method] = {"AUROC": None if value is None else float(value), "ci95": interval}
    return {
        "paired_pairs": len(paired),
        "images": len(images),
        "labels": {"0": int((labels == 0).sum()), "1": int((labels == 1).sum())},
        "AUROC": auroc,
        "gain": {
            condition: {"value": None if value is None else float(value), "ci95": interval}
            for condition, value, interval in zip(conditions, values[4:6], intervals[4:6], strict=True)
        },
        "delta_g": None if values[-1] is None else float(values[-1]),
        "ci95": intervals[-1],
        "bootstrap_samples": bootstrap_samples,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", "--manifest", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=9173)
    parser.add_argument("--val-images", type=int, default=64)
    parser.add_argument("--test-images", type=int, default=250)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    args = parser.parse_args()
    data = prepare_manifest(args.seed, args.val_images, args.test_images, args.datasets)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


if __name__ == "__main__":
    main()
