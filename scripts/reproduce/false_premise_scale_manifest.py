"""Freeze additional test images for three false-premise experiments.

Reuse the original validation pairs and take no original test or validation
images in the new test split. POPE uses the remaining 186 images with the
same target selection as the archive cross-check. MSCOCO excludes all POPE
images and previous caption subsets. Objects365 excludes the earlier 9173
caption/calibration images, but archived LLaVA generations exist throughout
its entire pool. All models, detectors and stages share this manifest.

The manifest records the four natural prompts used here and the same five
teacher prompts as the original experiment. Extra controlled prompts are
derived from these targets by false_premise_extra_teacher.py.
"""
from collections import defaultdict
import json
from pathlib import Path

from false_premise_common import (
    PROJECT_ROOT, TEACHER_CONDITIONS, _balanced_split, _dataset_sha256,
    _mscoco_split, _reviewed_pairs, load_manifest,
)
from sweep_pope import write_report

SEED = 9174
COUNTS = {"pope": 186, "mscoco": 1000, "objects365": 1000}
PROMPTS = ("conditional", "presupposing", "find_only", "false_premise_2")
PREVIOUS = PROJECT_ROOT / "results/false_premise_9173"
ROOT = PROJECT_ROOT / "results/false_premise_scale_9174"


def caption_exclusions():
    """Return image filenames reserved for earlier caption experiments."""
    result = defaultdict(set)
    for name in ("caption", "calibration"):
        path = PROJECT_ROOT / f"results/reproduction_9173/{name}_manifest.json"
        for ds, data in json.loads(path.read_text())["datasets"].items():
            for split in ("validation", "test"):
                result[ds.lower()].update(Path(r["image"]).name for r in data[split])
    for index in range(3):
        path = PROJECT_ROOT / f"data/mscoco/seed_{index}/coco_ground_truth.json"
        with path.open() as f:
            result["mscoco"].update(json.loads(line)["image"] for line in f if line.strip())
    return result


def filenames(rows):
    return {Path(r["image"]).name for r in rows}


def validate(data, previous, blocked):
    if data["seed"] != SEED or data["previous_sha256"] != _dataset_sha256(PREVIOUS / "manifest.json"):
        raise ValueError("Unexpected original split or extension seed")
    pope = filenames(data["datasets"]["pope"]["test"]) | blocked["pope"]
    if len(pope) != 500:
        raise ValueError("Expected full 500-image POPE pool")
    for ds, size in COUNTS.items():
        split = data["datasets"][ds]
        if split["validation"] != previous["datasets"][ds]["validation"]:
            raise ValueError(f"{ds} validation sample changed")
        test = split["test"]
        names = filenames(test)
        if (len(names) != size or len({r["pair_id"] for r in test}) != size*2
                or names & blocked[ds] or (ds == "mscoco" and names & pope)):
            raise ValueError(f"Overlapping or incomplete {ds} test split")
        labels = defaultdict(list)
        for row in test:
            if (row["dataset"] != ds or row["split"] != "test"
                    or set(row["natural_questions"]) != set(PROMPTS)
                    or set(row["questions"]) != set(TEACHER_CONDITIONS)
                    or not (PROJECT_ROOT / row["image"]).is_file()):
                raise ValueError(f"Invalid pair {row['pair_id']}")
            labels[row["image"]].append(row["label"])
        if any(sorted(group) != [0, 1] for group in labels.values()):
            raise ValueError(f"Unbalanced {ds} test split")
    archive = PREVIOUS / "scale_check.json"
    if archive.exists():
        expected = json.loads(archive.read_text())["datasets"]["pope"]["additional_pair_ids"]
        if {r["pair_id"] for r in data["datasets"]["pope"]["test"]} != set(expected):
            raise ValueError("POPE target selection differs from archive check")


def prepare(root=ROOT):
    root.mkdir(parents=True, exist_ok=True)
    path = root / "manifest.json"
    base = PREVIOUS / "manifest.json"
    original = load_manifest(base)
    blocked = caption_exclusions()
    for ds, old in original["datasets"].items():
        blocked[ds].update(filenames(old["validation"] + old["test"]))
    if path.is_file():
        validate(load_manifest(path), original, blocked)
        return path
    data = dict(schema_version=1, seed=SEED, validation_images=64, test_images=COUNTS,
                previous_sha256=_dataset_sha256(base), datasets={}, provenance={},
                natural_conditions=PROMPTS, teacher_conditions=TEACHER_CONDITIONS,
                sampling_seeds={"pope": 9173, "mscoco": SEED, "objects365": SEED},
                excluded_filenames={k: len(v) for k, v in blocked.items()})
    for ds in ("pope", "objects365", "mscoco"):
        if ds == "mscoco":
            sample, sources = _mscoco_split(SEED, 0, COUNTS[ds], all_pope, skip_sampling=blocked[ds])
            data["mscoco_excluded_pope_images"] = len(all_pope)
        else:
            rows, sources = _reviewed_pairs(ds)
            if ds == "pope":
                all_pope = filenames(rows)
            rest = [row for row in rows if Path(row["image"]).name not in blocked[ds]]
            sample = _balanced_split(rest, ds, data["sampling_seeds"][ds], 0, COUNTS[ds])
        for row in sample["test"]:
            row["natural_questions"] = {c: row["natural_questions"][c] for c in PROMPTS}
        data["datasets"][ds] = {"validation": original["datasets"][ds]["validation"], "test": sample["test"]}
        data["provenance"][ds] = sources
    validate(data, original, blocked)
    write_report(path, data)
    return path


if __name__ == "__main__":
    print(prepare())
