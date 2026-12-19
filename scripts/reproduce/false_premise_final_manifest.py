"""Prepare the final split of 1,000 new MSCOCO images and 2,838 reused images."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from false_premise_common import (
    DATASETS,
    NATURAL_CONDITIONS,
    PROJECT_ROOT,
    TEACHER_CONDITIONS,
    _dataset_sha256,
    _mscoco_split,
    _reviewed_pairs,
    load_manifest,
)
from false_premise_scale_manifest import caption_exclusions, filenames
from manifests import check_images, install, reference
from report_io import write_report

SEED = 9175
RESULTS = PROJECT_ROOT / "results"
ROOT = RESULTS / "false_premise_final_9175"
HISTORY = {
    "9173": RESULTS / "false_premise_9173/manifest.json",
    "9174": RESULTS / "false_premise_scale_9174/manifest.json",
}
COUNTS = {
    "pope": {"9173": 200, "9174": 148},
    "objects365": {"9173": 242, "9174": 1000},
    "mscoco": {"9173": 248, "9174": 1000, "fresh": 1000},
}


def exclusions(history):
    """Apply stricter exclusions to the independent sample than to reuse."""
    rep = RESULTS / "reproduction_9173"
    val, prior, sources = set(), set(), {}

    def source(path):
        sources[str(path.relative_to(PROJECT_ROOT))] = _dataset_sha256(path)
        return json.loads(path.read_text(encoding="utf-8"))

    for data in history.values():
        for split in data["datasets"].values():
            val.update(filenames(split["validation"]))
            prior.update(filenames(split["test"]))
    pope = set().union(
        *(
            filenames(data["datasets"]["pope"][s])
            for data in history.values()
            for s in ("validation", "test")
        )
    )
    if len(pope) != 500:
        raise ValueError("Missing part of the original POPE pool")
    for model in ("llava-1.5-7b-hf", "QwenVL3", "llava-one-version1.5"):
        record = source(rep / "pope" / model / "manifest.json")
        val.update(record["images"]["validation"])
        prior.update(record["images"]["test"])
        prior.update(record["excluded_pilot_images"])
    for name in (
        "caption_manifest.json",
        "calibration_manifest.json",
        "qwen_prompt_probe/manifest.json",
    ):
        for split in source(rep / name)["datasets"].values():
            val.update(filenames(split["validation"]))
            prior.update(filenames(split["test"]))
    for path in sorted((RESULTS / "subsets").glob("caption*/MSCOCO/split.json")):
        split = source(path)
        prior.update(filenames(split["validation"] + split["test"]))
    for path in sorted((RESULTS / "launches").glob("*/mscoco_seed*/images.json")):
        prior.update(filenames(source(path)))
    for seed in range(3):
        path = PROJECT_ROOT / f"data/mscoco/seed_{seed}/coco_ground_truth.json"
        sources[str(path.relative_to(PROJECT_ROOT))] = _dataset_sha256(path)
        with path.open(encoding="utf-8") as stream:
            prior.update(Path(json.loads(line)["image"]).name for line in stream if line.strip())
    prior = {name for name in prior | pope | val if name.startswith("COCO_val2014_")}
    if len(prior) != 14828:
        raise ValueError("COCO exclusion pool changed. Audit the historical splits before sampling.")
    return val, prior, pope, sources


def restored_questions(ds, history, pope):
    """Rebuild the 9174 prompts that were omitted from the four-prompt run."""
    if ds == "mscoco":
        previous = history["9173"]["datasets"][ds]
        skip = caption_exclusions()[ds] | filenames(previous["test"] + previous["validation"])
        split, sources = _mscoco_split(9174, 0, 1000, pope, skip_sampling=skip)
        rows = split["test"]
    else:
        rows, sources = _reviewed_pairs(ds)
    return {row["pair_id"]: row for row in rows}, sources


def validate(data, history, val, prior):
    """Check exclusivity globally, pair identities, labels and six prompt keys."""
    seen_images, seen_ids = set(), set()
    for ds in DATASETS:
        split = data["datasets"][ds]
        if split["validation"]:
            raise ValueError("This evaluation has no tuning split")
        check_images(split["test"])
        old = {
            (cohort, row["pair_id"]): row
            for cohort, obj in history.items()
            for row in obj["datasets"][ds]["test"]
            if Path(row["image"]).name not in val
        }
        groups = defaultdict(list)
        counts = Counter()
        for row in split["test"]:
            cohort, key = row["cohort"], row["pair_id"]
            name = Path(row["image"]).name
            if (
                row["dataset"] != ds
                or row["split"] != "test"
                or name in val
                or key in seen_ids
                or name in seen_images
                or set(row["natural_questions"]) != set(NATURAL_CONDITIONS)
                or set(row["questions"]) != set(TEACHER_CONDITIONS)
                or any(
                    row["natural_questions"][c] != row["questions"][c]
                    for c in ("conditional", "presupposing")
                )
            ):
                raise ValueError(f"Invalid row {ds}/{key}")
            if cohort == "fresh":
                if ds != "mscoco" or name in prior:
                    raise ValueError(f"Invalid fresh sample {name}")
            else:
                original = old.pop((cohort, key))
                if any(row[k] != v for k, v in original.items() if k != "natural_questions") or any(
                    row["natural_questions"][k] != v for k, v in original["natural_questions"].items()
                ):
                    raise ValueError(f"Historical pair changed: {key}")
            groups[name].append(row)
            seen_ids.add(key)
        for name, rows in groups.items():
            if (
                sorted(r["label"] for r in rows) != [0, 1]
                or len({r["target"] for r in rows}) != 2
                or len({r["cohort"] for r in rows}) != 1
            ):
                raise ValueError(f"Invalid pair grouping: {name}")
            counts[rows[0]["cohort"]] += 1
        if counts != COUNTS[ds] or old:
            raise ValueError(f"Unexpected {ds} cohorts: {counts}, unmatched pairs: {len(old)}")
        seen_images.update(groups)


def prepare(root=ROOT, *, from_history=False):
    """Use the published split or reconstruct exclusions from all prior runs."""
    path = root / "manifest.json"
    inputs = HISTORY if from_history else {key: reference(int(key)) for key in HISTORY}
    history = {key: load_manifest(src) for key, src in inputs.items()}
    hashes = {key: _dataset_sha256(src) for key, src in inputs.items()}
    if not from_history:
        source = reference(SEED)
        data = load_manifest(source)
        if (
            data["seed"] != SEED
            or data["history_sha256"] != hashes
            or data["cohort_images"] != COUNTS
            or data["fresh_excluded_coco_images"] != 14828
        ):
            raise ValueError("Unexpected source splits or cohort counts")
        # Recheck overlap with both studies. The pinned digest also covers the
        # remaining exclusions from the original caption and POPE pilot runs.
        prior = set()
        for study in history.values():
            for split in study["datasets"].values():
                prior.update(filenames(split["validation"] + split["test"]))
        validate(data, history, set(data["validation_filenames"]), prior)
        return install(source, path)

    root.mkdir(parents=True, exist_ok=True)
    val, prior, pope, sources = exclusions(history)
    if path.exists():
        data = load_manifest(path)
        if (
            data["seed"] != SEED
            or data["history_sha256"] != hashes
            or data["exclusion_sources_sha256"] != sources
        ):
            raise ValueError("Frozen manifest inputs changed")
        validate(data, history, val, prior)
        return path

    data = dict(
        schema_version=1,
        seed=SEED,
        validation_images=0,
        cohort_images=COUNTS,
        test_images={ds: sum(counts.values()) for ds, counts in COUNTS.items()},
        natural_conditions=NATURAL_CONDITIONS,
        teacher_conditions=TEACHER_CONDITIONS,
        history_sha256=hashes,
        exclusion_sources_sha256=sources,
        validation_filenames=sorted(val),
        fresh_excluded_coco_images=len(prior),
        cohort_policy={
            "9173": "Reused after validation exclusion",
            "9174": "Reused after validation exclusion, six prompts restored",
            "fresh": "Separate MSCOCO sample, never pool with reused images",
        },
        provenance={},
        datasets={},
    )
    for ds in DATASETS:
        lookup, provenance = restored_questions(ds, history, pope)
        rows = []
        for cohort, original in history.items():
            for row in original["datasets"][ds]["test"]:
                if Path(row["image"]).name in val:
                    continue
                if cohort == "9174":
                    restored = lookup[row["pair_id"]]
                    if any(restored[k] != row[k] for k in ("image", "label", "target", "fixed_answer")):
                        raise ValueError(f"Prompt lookup mismatch: {row['pair_id']}")
                    row = {**row, "natural_questions": restored["natural_questions"]}
                rows.append({**row, "cohort": cohort})
        if ds == "mscoco":
            fresh, source = _mscoco_split(SEED, 0, COUNTS[ds]["fresh"], pope, skip_sampling=prior)
            provenance.update(source)
            rows.extend({**row, "cohort": "fresh"} for row in fresh["test"])
        data["datasets"][ds] = {"validation": [], "test": rows}
        data["provenance"][ds] = provenance
    validate(data, history, val, prior)
    write_report(path, data)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--from-history",
        action="store_true",
        help="Use the original historical runs to check or build the split",
    )
    print(prepare(from_history=parser.parse_args().from_history))
