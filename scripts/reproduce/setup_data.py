"""Prepare available evaluation subsets in data/; skip datasets that are not ready."""

import argparse
import json
import os
from pathlib import Path
import random


SEEDS = (0, 1, 2)
SAMPLE_SIZE = 5000


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def prepare_dataset(project, benchmark, root, coco):
    data = project / "data"
    refined = data / "objects365_refined"
    if root is None:
        raise ValueError("dataset root was not provided")
    if not root.is_dir():
        raise ValueError(f"Dataset directory is missing: {root}")
    if benchmark == "POPE" and coco is None:
        raise ValueError("--mscoco-root is needed for POPE images")
    roots = (root, coco) if benchmark == "POPE" else (root,)
    if any(path.is_relative_to(data) for path in roots):
        raise ValueError("Dataset roots must point to originals outside the generated data/ directory")
    required_dirs = {
        "MSCOCO": (root / "val2014", root / "annotations"),
        "Objects365": (root / "val/images",),
        "CLEVR": (root / "images/val",),
        "POPE": (coco / "val2014",) if coco is not None else (),
    }
    for folder in required_dirs[benchmark]:
        if not folder.is_dir():
            raise ValueError(f"Required dataset directory is missing: {folder}")

    links = {}
    files = {}
    image_dirs = {}
    summaries = []

    def add_images(folder, sources):
        image_dirs[folder] = set(sources)
        links.update({folder / name: source for name, source in sources.items()})

    def add_json(path, content):
        files[path] = json.dumps(content, ensure_ascii=False) + "\n"

    if benchmark == "MSCOCO":
        links[data / "mscoco/val2014"] = root / "val2014"
        links[data / "mscoco/annotations"] = root / "annotations"
        # Preserve the official evaluator's input order so its seed selects the same images.
        coco_records = read_jsonl(project / "external/InsLen/coco_ground_truth.json")
        for seed in SEEDS:
            records = random.Random(seed).sample(coco_records, SAMPLE_SIZE)
            folder = data / "mscoco" / f"seed_{seed}"
            sources = {r["image"]: root / "val2014" / r["image"] for r in records}
            if len(sources) != SAMPLE_SIZE:
                raise ValueError("MSCOCO selection contains duplicate images")
            add_images(folder / "images", sources)
            files[folder / "coco_ground_truth.json"] = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records)
            summaries.append(f"MSCOCO seed {seed}: {len(records)} images")

    if benchmark == "Objects365":
        records = read_json(refined / "val_refined/annotations_refined.json")["images"]
        needed = {record["image"] for record in records}
        if len(records) != SAMPLE_SIZE or len(needed) != SAMPLE_SIZE:
            raise ValueError("The author-refined Objects365 annotation must contain 5,000 unique images")
        for name in ("object_list_refined.txt", "object_list_refined_map.tsv"):
            if not (refined / name).is_file():
                raise ValueError(f"Missing author-provided file: {refined / name}")
        sources = {}
        for path in (root / "val/images").rglob("*.jpg"):
            if path.name in needed:
                if path.name in sources:
                    raise ValueError(f"Multiple source images have the same filename: {path.name}")
                sources[path.name] = path
        missing = needed - sources.keys()
        if missing:
            raise ValueError(f"Missing {len(missing)} Objects365 images; first: {min(missing)}")
        add_images(refined / "val_refined/images", sources)
        summaries.append(f"Objects365: {len(records)} images, one fixed set")

    if benchmark == "CLEVR":
        questions = read_json(root / "questions/CLEVR_val_questions.json")
        scenes = read_json(root / "scenes/CLEVR_val_scenes.json")
        scene_by_image = {s["image_filename"]: s for s in scenes["scenes"]}
        question_types = {q["program"][-1]["function"] for q in questions["questions"]}
        for seed in SEEDS:
            selected = random.Random(seed).sample(questions["questions"], SAMPLE_SIZE)
            if len({q["question_index"] for q in selected}) != SAMPLE_SIZE:
                raise ValueError("CLEVR selection contains duplicate question IDs")
            if {q["program"][-1]["function"] for q in selected} != question_types:
                raise ValueError(f"CLEVR seed {seed} does not cover every question type")
            folder = data / "clevr" / f"seed_{seed}"
            names = sorted({q["image_filename"] for q in selected})
            add_images(folder / "images", {name: root / "images/val" / name for name in names})
            add_json(folder / "questions.json", {"info": questions["info"], "questions": selected})
            add_json(folder / "scenes.json", {"info": scenes["info"], "scenes": [scene_by_image[name] for name in names]})
            summaries.append(f"CLEVR seed {seed}: {len(selected)} questions, {len(names)} images")

    pope_files = set()
    if benchmark == "POPE":
        pope_images = set()
        for category in ("random", "popular", "adversarial"):
            source = root / f"coco_pope_{category}.json"
            records = read_jsonl(source)
            if len(records) != 3000 or len({r["question_id"] for r in records}) != 3000:
                raise ValueError(f"POPE {category} must contain 3,000 unique questions")
            pope_images.update(r["image"] for r in records)
            destination = data / "pope" / source.name
            pope_files.add(destination)
            links[destination] = source
            summaries.append(f"POPE {category}: {len(records)} questions")
        add_images(data / "pope/images", {name: coco / "val2014" / name for name in sorted(pope_images)})

    # Validate this benchmark before changing any of its existing outputs.
    directories = set()
    for path in (*links, *files):
        parent = path.parent
        while parent != project:
            directories.add(parent)
            parent = parent.parent
    legacy_dirs = {folder for folder in (data / "clevr", data / "pope/images")
                   if folder in directories and folder.is_symlink()}

    def under_legacy_link(path):
        return any(folder in path.parents for folder in legacy_dirs)

    for folder in sorted(directories, key=lambda p: len(p.parts)):
        if under_legacy_link(folder):
            continue
        if folder.is_symlink():
            if folder not in legacy_dirs:
                raise ValueError(f"Refusing to write through a directory symlink: {folder}")
        elif folder.exists() and not folder.is_dir():
            raise ValueError(f"Expected a directory: {folder}")
    for source in set(links.values()):
        if not source.exists():
            raise ValueError(f"Missing source: {source}")
    for destination, source in links.items():
        if under_legacy_link(destination):
            continue
        if destination.exists() and not destination.is_symlink():
            if destination not in pope_files or not destination.is_file() or destination.read_bytes() != source.read_bytes():
                raise ValueError(f"Refusing to replace an existing file or directory: {destination}")
    for destination in files:
        if under_legacy_link(destination):
            continue
        if destination.is_symlink() or (destination.exists() and not destination.is_file()):
            raise ValueError(f"Expected a generated annotation file: {destination}")
    for folder in image_dirs:
        if under_legacy_link(folder):
            continue
        if folder.is_dir() and not folder.is_symlink():
            for path in folder.iterdir():
                if not path.is_symlink():
                    raise ValueError(f"Expected only image symlinks in: {folder}")

    for folder in legacy_dirs:
        if folder.is_symlink():
            folder.unlink()
    for folder in sorted(directories, key=lambda p: len(p.parts)):
        folder.mkdir(parents=True, exist_ok=True)
    for destination, source in links.items():
        target = os.path.relpath(source, destination.parent)
        if destination.is_symlink() and os.readlink(destination) == target:
            continue
        if destination.is_symlink() or destination.exists():
            destination.unlink()
        destination.symlink_to(target)
    for folder, names in image_dirs.items():
        for path in folder.iterdir():
            if path.name not in names:
                path.unlink()
    for path, content in files.items():
        if not path.exists() or path.read_text(encoding="utf-8") != content:
            path.write_text(content, encoding="utf-8")

    return summaries


def prepare_data(project, coco, objects365, clevr, pope):
    prepared = False
    for benchmark, root in (("MSCOCO", coco), ("Objects365", objects365), ("CLEVR", clevr), ("POPE", pope)):
        try:
            summaries = prepare_dataset(project, benchmark, root, coco)
        except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
            print(f"[skip] {benchmark}: {exc}")
            continue
        print("\n".join(summaries))
        prepared = True
    if prepared:
        print(f"Prepared available evaluation data in: {project / 'data'}")
    else:
        print("No datasets prepared.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mscoco-root", type=Path, help="COCO 2014 directory containing val2014/ and annotations/")
    parser.add_argument("--objects365-root", type=Path, help="Objects365 v2 directory containing val/images/")
    parser.add_argument("--clevr-root", type=Path, help="CLEVR_v1.0 directory containing questions/, scenes/, and images/")
    parser.add_argument("--pope-root", type=Path, help="Directory containing the three coco_pope_*.json files; images come from COCO")
    args = parser.parse_args()
    roots = [path.expanduser().resolve() if path is not None else None
             for path in (args.mscoco_root, args.objects365_root, args.clevr_root, args.pope_root)]
    try:
        prepare_data(Path(__file__).resolve().parents[2], *roots)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
