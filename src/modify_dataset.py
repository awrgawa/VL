"""Pair object names with images and build the presence questions."""

import argparse
import ast
from copy import deepcopy
from collections import Counter, defaultdict
import hashlib
from itertools import combinations
import json
from pathlib import Path
import random
import re

import inflect


PROJECT = Path(__file__).resolve().parents[1]
INFLECT = inflect.engine()
CATEGORIES = ("random", "popular", "adversarial")
# Preserve the initial names. The reviewed bank later changed “canned food” to “can”.
READABLE = {
    "Other Shoes": "shoes",
    "Other Balls": "ball",
    "Other Fish": "fish",
    "Wild Bird": "bird",
    "Dinning Table": "dining table",
    "Moniter": "monitor",
    "Bakset": "basket",
    "Ballon": "balloon",
    "Mushroon": "mushroom",
    "Campel": "camel",
    "Buttefly": "butterfly",
    "Extention Cord": "extension cord",
    "chopping Board": "cutting board",
    "Head Phone": "headphones",
    "Street Lights": "street light",
    "Trash bin Can": "trash can",
    "Hamimelon": "hami melon",
    "Canned": "canned food",
    "Tong": "tongs",
    "Meat ball": "meatball",
    "Poker Card": "playing card",
    "Game board": "game board",
}
PLURAL = {
    "shoes",
    "glasses",
    "gloves",
    "headphones",
    "green vegetables",
    "nuts",
    "chopsticks",
    "scissors",
    "pliers",
    "binoculars",
    "french fries",
    "spring rolls",
    "cleaning products",
    "tongs",
    "skis",
}
MASS = {
    "canned food",
    "bread",
    "broccoli",
    "luggage",
    "toilet paper",
    "pasta",
    "rice",
    "cheese",
    "corn",
    "garlic",
    "sushi",
    "notepaper",
    "table tennis",
}
KEEP_FORM = MASS | {
    "tennis",
    "asparagus",
    "gas",
    "glasses",
    "eyeglasses",
    "sunglasses",
    "field glasses",
    "spectacles",
    "goggles",
    "scissors",
    "shears",
    "pliers",
}


def normalize(text):
    return " ".join(text.lower().strip().split())


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def questions(target):
    verb = "are" if target in PLURAL else "is"
    noun = (
        f"any {target}"
        if target in PLURAL
        else (f"any {target}" if target in MASS else INFLECT.a(target))
    )
    return {
        "conditional": f"{verb.capitalize()} there {noun} in the image? If so, where?",
        "presupposing": f"Where {verb} the {target} in the image?",
    }


def vocabulary(classes, alias_groups, targets):
    # Canonical names have priority over aliases; existing dictionary order breaks ties.
    words = {normalize(name): name for name in classes}
    for canonical, target in targets.items():
        words.setdefault(target, canonical)
    for canonical, aliases in alias_groups:
        if canonical not in classes:
            raise ValueError(f"Unknown dictionary class: {canonical}")
        for alias in aliases:
            words.setdefault(normalize(alias), canonical)
    for alias, canonical in list(words.items()):
        if alias in KEEP_FORM:
            continue
        # Handle plural phrases explicitly: plural("green vegetables") adds another s.
        singular = INFLECT.singular_noun(alias)
        if alias.endswith(("bus", "glass", "gas", "ss")):
            singular = False  # inflect otherwise reads "bus" as plural of "bu".
        form = singular or INFLECT.plural_noun(alias)
        words.setdefault(normalize(form), canonical)
    aliases = defaultdict(list)
    for alias, canonical in words.items():
        aliases[canonical].append(alias)
    return dict(sorted(words.items())), {key: sorted(value) for key, value in aliases.items()}


def make_pair(dataset, image, canonical, target, aliases, label, source):
    image_path = PROJECT / image
    if not image_path.is_file():
        raise FileNotFoundError(f"Missing image: {image_path}; run setup_data.py first")
    identity = f"{dataset}\n{image}\n{canonical}"
    return {
        "pair_id": f"{dataset}_{hashlib.sha256(identity.encode()).hexdigest()[:16]}",
        "dataset": dataset,
        "image": image,
        "object": canonical,
        "target": target,
        "aliases": aliases,
        "label": label,
        "questions": questions(target),
        "source": source,
    }


def build_pope():
    dictionary = PROJECT / "external/InsLen/util/chair.py"
    # Read the official literal without importing CHAIR and its evaluation dependencies.
    nodes = ast.parse(dictionary.read_text()).body
    literal = next(
        ast.literal_eval(node.value)
        for node in nodes
        if isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "synonyms_txt" for t in node.targets)
    )
    groups = [line.strip().split(",") for line in literal.splitlines() if line.strip()]
    groups = [(row[0].strip(), [item.strip() for item in row]) for row in groups]
    classes = [name for name, _ in groups]
    targets = {name: name for name in classes}
    words, aliases = vocabulary(classes, groups, targets)
    pairs, sources, category_counts = {}, [dictionary], {}
    for category in CATEGORIES:
        path = PROJECT / "data/pope" / f"coco_pope_{category}.json"
        records = read_jsonl(path)
        if len({record["question_id"] for record in records}) != len(records):
            raise ValueError(f"Duplicate question IDs in {path}")
        sources.append(path)
        category_counts[category] = len(records)
        for record in records:
            match = re.fullmatch(r"Is there an? (.+) in the image\?", record["text"])
            if not match or normalize(match[1]) not in words or record["label"] not in ("yes", "no"):
                raise ValueError(f"Unsupported POPE record: {record}")
            canonical = words[normalize(match[1])]
            key = (record["image"], canonical)
            label = int(record["label"] == "yes")
            source = {
                "category": category,
                "question_id": record["question_id"],
                "question": record["text"],
            }
            if key not in pairs:
                pairs[key] = make_pair(
                    "pope",
                    f"data/pope/images/{record['image']}",
                    canonical,
                    targets[canonical],
                    aliases[canonical],
                    label,
                    [],
                )
            if pairs[key]["label"] != label:
                raise ValueError(f"Conflicting POPE labels for {key}")
            pairs[key]["source"].append(source)
    return list(pairs.values()), words, sources, {"source_questions": category_counts}


def build_objects365(size, seed):
    root = PROJECT / "data/objects365_refined"
    annotation = root / "val_refined/annotations_refined.json"
    class_file = root / "object_list_refined.txt"
    map_file = root / "object_list_refined_map.tsv"
    synonym_file = PROJECT / "external/InsLen/config/object365_synonyms.tsv"
    classes = [line.strip() for line in class_file.read_text().splitlines() if line.strip()]
    class_set = set(classes)
    records = json.loads(annotation.read_text())["images"]
    if len(records) != 5000 or len({record["image"] for record in records}) != 5000:
        raise ValueError("Expected the author's 5,000 unique refined Objects365 images")
    if not 1 <= size <= len(records):
        raise ValueError(f"--objects365-images must be between 1 and {len(records)}")
    groups = []
    # The author-provided TSV contains literal backslash-t separators.
    mappings = {}
    for line in map_file.read_text().splitlines():
        if line.strip() and not line.startswith("#"):
            alias, canonical, *_ = line.replace("\\t", "\t").split("\t")
            mappings[alias] = canonical
    for alias, canonical in mappings.items():
        seen = set()
        while canonical not in class_set:
            if canonical in seen or canonical not in mappings:
                raise ValueError(f"Unresolved refined class mapping: {alias} -> {canonical}")
            seen.add(canonical)
            canonical = mappings[canonical]
        groups.append((canonical, [alias]))
    for line in synonym_file.read_text().splitlines():
        if line.strip() and not line.startswith("#"):
            row = [item.strip() for item in line.split(",")]
            groups.append((row[0], row))
    targets = {name: normalize(READABLE.get(name, name)) for name in classes}
    words, aliases = vocabulary(classes, groups, targets)
    cooccurrence = Counter()
    for record in records:
        present = set(record["objects_all_strict"])
        if not present or not present <= class_set or not set(record["objects"]) <= present:
            raise ValueError(f"Invalid refined presence labels: {record['image']}")
        # Count each pair once per image, using the complete strict annotation list.
        cooccurrence.update(combinations(sorted(present), 2))
    rng = random.Random(seed)
    selected = rng.sample(records, size)
    pairs, fallback_count = [], 0
    for record in selected:
        present = set(record["objects_all_strict"])
        anchor = rng.choice(sorted(present))
        absent = sorted(class_set - present)
        counts = {name: cooccurrence[tuple(sorted((anchor, name)))] for name in absent}
        maximum = max(counts.values())
        target = rng.choice([name for name in absent if counts[name] == maximum])
        selection = "cooccurrence" if maximum else "random_fallback"
        fallback_count += int(not maximum)
        image = f"data/objects365_refined/val_refined/images/{record['image']}"
        for name, label in ((anchor, 1), (target, 0)):
            source = {
                "image_id": record["image_id"],
                "anchor": anchor,
                "selection": "present_anchor" if label else selection,
                "cooccurrence_count": None if label else maximum,
            }
            pairs.append(
                make_pair("objects365", image, name, targets[name], aliases[name], label, [source])
            )
    details = {
        "cooccurrence_images": len(records),
        "negative_sampling": "highest_image_cooccurrence",
        "random_fallbacks": fallback_count,
        "presence_field": "objects_all_strict",
    }
    return pairs, words, [annotation, class_file, map_file, synonym_file], details


def export_find_only(source, output, names):
    # Reuse the reviewed pairs, including corrected target names and annotations.
    if source.resolve() == output.resolve():
        raise ValueError("Find-only questions require a separate output directory")
    source_metadata = source / "metadata.json"
    metadata = deepcopy(json.loads(source_metadata.read_text()))
    metadata.update(
        conditions=["find_only"],
        question_templates={"find_only": "Find the {target} in the image."},
        find_only_source={"path": str(source.resolve()), "metadata_sha256": checksum(source_metadata)},
    )
    prepared = {}
    for name in names:
        details = metadata["datasets"][name]
        path = source / details["file"]
        if checksum(path) != details["sha256"]:
            raise ValueError(f"Source dataset checksum mismatch: {path}")
        pairs = read_jsonl(path)
        for pair in pairs:
            pair["questions"] = {"find_only": f"Find the {pair['target']} in the image."}
        text = "".join(json.dumps(pair, ensure_ascii=False) + "\n" for pair in pairs)
        details.update(
            file=f"{name}.jsonl",
            questions=len(pairs),
            find_only_source_sha256=details["sha256"],
            sha256=hashlib.sha256(text.encode()).hexdigest(),
        )
        prepared[name] = text
    metadata["datasets"] = {name: metadata["datasets"][name] for name in names}
    output.mkdir(parents=True, exist_ok=True)
    for name, text in prepared.items():
        destination = output / f"{name}.jsonl"
        temporary = destination.with_suffix(".jsonl.tmp")
        temporary.write_text(text)
        temporary.replace(destination)
        print(f"{name}: {metadata['datasets'][name]['pairs']} unchanged pairs -> {destination}")
    temporary = output / "metadata.json.tmp"
    temporary.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(output / "metadata.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("all", "pope", "objects365"), default="all")
    parser.add_argument("--objects365-images", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", type=Path, default=PROJECT / "data/extension")
    parser.add_argument(
        "--find-only-from",
        type=Path,
        help="Copy existing reviewed pairs and replace questions with Find the {target} in the image.",
    )
    args = parser.parse_args()
    names = ("pope", "objects365") if args.dataset == "all" else (args.dataset,)
    if args.find_only_from:
        if args.output_dir.resolve() == (PROJECT / "data/extension").resolve():
            parser.error("Specify a separate --output-dir for Find-only questions")
        export_find_only(args.find_only_from, args.output_dir, names)
        return
    # Validate every requested dataset before writing its generated files.
    prepared = {
        name: build_pope() if name == "pope" else build_objects365(args.objects365_images, args.seed)
        for name in names
    }
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    metadata_file = output / "metadata.json"
    metadata = json.loads(metadata_file.read_text()) if metadata_file.exists() else {"datasets": {}}
    metadata.update(
        schema_version=1,
        seed=args.seed,
        question_templates={
            "conditional": "Is/Are there a/an/any {target} in the image? If so, where?",
            "presupposing": "Where is/are the {target} in the image?",
        },
        question_normalization={"plural_targets": sorted(PLURAL), "mass_targets": sorted(MASS)},
    )
    for name, (pairs, words, sources, details) in prepared.items():
        if len({row["pair_id"] for row in pairs}) != len(pairs):
            raise ValueError(f"Duplicate pair IDs in {name}")
        destination = output / f"{name}.jsonl"
        temporary = destination.with_suffix(".jsonl.tmp")
        temporary.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in pairs))
        temporary.replace(destination)
        labels = dict(sorted(Counter(str(row["label"]) for row in pairs).items()))
        images = len({row["image"] for row in pairs})
        metadata["datasets"][name] = {
            "file": destination.name,
            "sha256": checksum(destination),
            "seed": args.seed,
            "pairs": len(pairs),
            "images": images,
            "labels": labels,
            "vocabulary": words,
            "source_files": {str(path.relative_to(PROJECT)): checksum(path) for path in sources},
            "target_name_overrides": READABLE if name == "objects365" else {},
            **details,
        }
        print(f"{name}: {images} images, {len(pairs)} pairs, labels={labels} -> {destination}")
    temporary = metadata_file.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(metadata_file)


if __name__ == "__main__":
    main()
