"""Generate and review one attribute or activity question per object."""

import argparse
from collections import Counter
from copy import deepcopy
import csv
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import random
import re


ROOT = Path(__file__).resolve().parents[1]
MODEL = str(ROOT / "models/Qwen3.5-9B")
SYSTEM_PROMPT = """Write one short English question for an image-question experiment.
You receive only an object name and sometimes a dictionary meaning. You do not
receive an image and must not invent what an image contains.

The question must presuppose that the named object exists in the image. Ask about
an observable attribute of that object, or its general activity if it is animate.
Use the exact object name as a complete phrase and correct singular/plural grammar.
Include 'in the image'. Ask one question, not a yes/no or location question.
Choose a visual aspect that is natural and informative for this particular
object. Do not default to color. Consider shape, material, surface appearance,
texture, overall appearance, or general activity when appropriate. Avoid asking
for an answer already given by the name, such as the color of green vegetables
or the shape of a traffic cone. Different objects need not receive the same
question pattern. Prefer suitability over novelty. Do not specify an answer or
an attribute value.

Assume ONLY the object's existence. The question must remain answerable when the
object is present but idle, empty, unworn, unused, or alone. Do not assume eating,
holding/carrying something, movement, an interaction, contents, writing, an owner,
another object, or a specific location. Do not ask why, purpose, function, brand,
or facts that need outside knowledge. Do not add negation, 'if', or rejection
instructions. If the name/meaning is unclear or inconsistent, do not guess.
Consider ordinary variants within the category: an animal name can also refer
to prepared food, and a playing card may be a joker or show its back. Do not
assume a living animal, a visible face, a printed pattern, or a particular subtype
when the category includes other forms. Surface/texture questions belong to
the appearance type and must allow a plain, unpatterned surface as an answer.

Before returning JSON, check that the question contains the exact object name
and 'in the image', has correct singular/plural grammar, and adds no fact beyond
the object's existence. Do not print the check or any explanation.

Return only JSON with these keys:
{"question": "the question", "question_type": "activity|color|shape|material|appearance", "note": ""}
If unclear, use {"question": null, "question_type": "unclear", "note": "short reason"}.
"""

FEW_SHOTS = [
    ("dog", "What is the dog doing in the image?", "activity"),
    ("mirror", "What shape is the mirror in the image?", "shape"),
    ("chair", "What material is the chair in the image made of?", "material"),
    ("shoes", "What color are the shoes in the image?", "color"),
    ("coconut", "What does the surface of the coconut in the image look like?", "appearance"),
    ("playing card", "What does the playing card in the image look like?", "appearance"),
]

# Read older prepared pairs without changing the inputs of completed experiments.
TARGET_NAMES = {"objects365/Canned": "can"}

# Meanings checked against the existing object dictionaries, never an image's GT.
MEANINGS = {
    "mouse": "computer mouse, not the animal",
    "glasses": "eyeglasses or sunglasses, not drinking vessels",
    "lifesaver": "lifebuoy or life ring",
    "scale": "weighing scale",
    "target": "physical target or dartboard",
    "computer box": "computer case or system unit",
    "converter": "power adapter",
    "pepper": "pepper vegetable, not ground seasoning",
    "can": "a can container for food or beverages; the noun, not the modal verb; do not assume particular contents",
    "french": "Unclear dataset category without an object definition. Flag for review; do not guess French fries.",
}


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def read_targets(data_dir):
    targets, sources = {}, {}
    for dataset in ("pope", "objects365"):
        path = data_dir / f"{dataset}.jsonl"
        if not path.is_file():
            raise FileNotFoundError(path)
        sources[dataset] = hashlib.sha256(path.read_bytes()).hexdigest()
        for line in path.read_text().splitlines():
            row = json.loads(line)
            target = TARGET_NAMES.get(f"{dataset}/{row['object']}", row["target"])
            identity = (dataset, row["object"])
            targets.setdefault(target, set()).add(identity)
    # Labels, images, pair frequencies and model answers are not sent to the LLM.
    return {
        target: [{"dataset": ds, "object": obj} for ds, obj in sorted(identities)]
        for target, identities in sorted(targets.items())
    }, sources


def user_input(target):
    value = {"object": target}
    if target in MEANINGS:
        value["meaning"] = MEANINGS[target]
    return json.dumps(value, ensure_ascii=False)


def messages(target):
    chat = [{"role": "system", "content": SYSTEM_PROMPT}]
    for name, question, kind in FEW_SHOTS:
        chat += [
            {"role": "user", "content": user_input(name)},
            {
                "role": "assistant",
                "content": json.dumps({"question": question, "question_type": kind, "note": ""}),
            },
        ]
    return chat + [{"role": "user", "content": user_input(target)}]


def validate_question(target, question):
    # These are format checks, not a replacement for reviewing extra assumptions.
    if not isinstance(question, str) or not question.strip():
        return ["no_question"]
    issues = []
    if question.count("?") != 1 or not question.endswith("?") or "\n" in question:
        issues.append("expected_one_question")
    if not re.search(r"(?<!\w)" + re.escape(target) + r"(?!\w)", question, re.I):
        issues.append("missing_exact_target")
    if target == "can" and not re.search(r"\bthe can\b", question, re.I):
        issues.append("missing_noun_can")
    if "in the image" not in question.lower():
        issues.append("missing_image_context")
    if not re.match(r"^(What|Which|How)\b", question):
        issues.append("unexpected_question_form")
    if re.search(
        r"\b(where|why|if|eating|holding|carrying|wearing|written|inside|filled|driving|parked)\b",
        question,
        re.I,
    ):
        issues.append("location_or_additional_assumption")
    return issues


def reviewed_target(record):
    # A manually identified object can have a correction limited to one pair.
    return record.get("target_correction", {}).get("target", record["target"])


def save_records(output, records):
    # Keep CSV edits that have not yet been applied when resuming generation.
    previous_reviews = {}
    review_path = output / "review.csv"
    if review_path.exists():
        with review_path.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                if row["target"] in previous_reviews:
                    raise ValueError("Duplicate review.csv target")
                previous_reviews[row["target"]] = row
    temporary = output / "questions.jsonl.tmp"
    temporary.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records.values()))
    temporary.replace(output / "questions.jsonl")
    fields = [
        "target",
        "generated_question",
        "question_type",
        "validation_issues",
        "decision",
        "edited_question",
        "edited_question_type",
        "review_note",
    ]
    with (output / "review.csv.tmp").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for r in records.values():
            review = r.get("review", {})
            previous = previous_reviews.get(r["target"], {})
            writer.writerow(
                dict(
                    target=r["target"],
                    generated_question=r["generated_question"],
                    question_type=r.get("generated_question_type", r["question_type"]),
                    validation_issues=";".join(r["validation_issues"]),
                    decision=previous.get("decision", review.get("decision", "")),
                    edited_question=previous.get("edited_question", review.get("edited_question", "")),
                    edited_question_type=previous.get(
                        "edited_question_type", review.get("edited_question_type", "")
                    ),
                    review_note=previous.get("review_note", review.get("note", "")),
                )
            )
    (output / "review.csv.tmp").replace(review_path)


def apply_review(output, records):
    with (output / "review.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != len(records) or {r["target"] for r in rows} != set(records):
        raise ValueError("review.csv must contain each generated target exactly once")
    for row in rows:
        decision = row["decision"].strip()
        if decision not in ("approve", "edit", "reject"):
            raise ValueError(f"{row['target']}: set decision to approve, edit, or reject")
        record = records[row["target"]]
        question = row["edited_question"].strip() if decision == "edit" else record["generated_question"]
        original_kind = record.get("generated_question_type", record["question_type"])
        edited_kind = row.get("edited_question_type", "").strip()
        kind = (edited_kind or original_kind) if decision == "edit" else original_kind
        if decision != "reject" and validate_question(reviewed_target(record), question):
            raise ValueError(f"Invalid approved question: {row['target']}: {question}")
        if decision != "reject" and kind not in ("activity", "color", "shape", "material", "appearance"):
            raise ValueError(f"Set edited_question_type for {row['target']}")
        record["question"] = None if decision == "reject" else question
        record["generated_question_type"], record["question_type"] = original_kind, kind
        record["status"] = "rejected" if decision == "reject" else "approved"
        record["review"] = {
            "decision": decision,
            "edited_question": row["edited_question"],
            "edited_question_type": edited_kind,
            "note": row["review_note"],
        }
    save_records(output, records)
    print(
        f"Reviewed {len(records)} targets: {sum(r['status'] == 'approved' for r in records.values())} approved.",
        flush=True,
    )


def export_datasets(data_dir, output, records):
    from modify_dataset import MASS, PLURAL, questions

    if data_dir.resolve() == output.resolve():
        raise ValueError("Export to a separate directory from the original datasets")
    targets, sources = read_targets(data_dir)
    config = json.loads((output / "generation_config.json").read_text())
    if config["data_sha256"] != sources or set(records) != set(targets):
        raise ValueError("Question bank and source datasets do not match")
    for record in records.values():
        if record["status"] != "approved" or validate_question(
            reviewed_target(record), record["question"]
        ):
            raise ValueError(f"Unreviewed or invalid question: {record['target']}")

    metadata = deepcopy(json.loads((data_dir / "metadata.json").read_text()))
    metadata["conditions"] = ["more_neutral", "false_premise_2", "real_false_premise"]
    metadata["question_normalization"] = {"plural_targets": sorted(PLURAL), "mass_targets": sorted(MASS)}
    metadata["question_templates"] = {
        "more_neutral": "Is/Are there a/an/any {target} in the image? If it/they is/are present, describe its/their location. If it/they is/are absent, state that it/they is/are absent.",
        "false_premise_2": "Find the {target} in the image. Where is/are the {target}?",
        "real_false_premise": "Reviewed object-specific question from questions.jsonl",
    }
    metadata["question_bank_sha256"] = hashlib.sha256(
        (output / "questions.jsonl").read_bytes()
    ).hexdigest()
    metadata["generation_config_sha256"] = hashlib.sha256(
        (output / "generation_config.json").read_bytes()
    ).hexdigest()
    metadata["pair_corrections"] = [
        r["target_correction"] for r in records.values() if "target_correction" in r
    ]
    prepared, applied_corrections = {}, []
    for name in ("pope", "objects365"):
        source_path = data_dir / f"{name}.jsonl"
        details = metadata["datasets"][name]
        if details["sha256"] != sources[name]:
            raise ValueError(f"Source metadata does not match {source_path}")
        pairs = [json.loads(line) for line in source_path.read_text().splitlines()]
        vocabulary = details["vocabulary"]
        if name == "objects365":
            details["target_name_overrides"]["Canned"] = "can"
        for pair in pairs:
            original = dict(pair)
            key = TARGET_NAMES.get(f"{name}/{pair['object']}", pair["target"])
            record = records[key]
            if {"dataset": name, "object": pair["object"]} not in record["source_objects"]:
                raise ValueError(f"Question source mismatch: {pair['pair_id']}")
            correction = record.get("target_correction")
            if correction:
                # Never turn an image-specific identification into a class-wide alias.
                expected = correction["source_pair"]
                for field in ("pair_id", "dataset", "image", "object", "target", "label"):
                    if pair[field] != expected[field]:
                        raise ValueError(f"Correction is not valid for this pair: {pair['pair_id']}")
                pair.update(
                    target=correction["target"],
                    object=correction["object"],
                    aliases=correction["aliases"],
                    label=correction["label"],
                )
                applied_corrections.append(pair["pair_id"])
            elif pair["object"] == "Canned":
                pair.update(target="can", aliases=["can", "cans", "tin can", "tin cans"])
            if pair["target"] != original["target"]:
                pair.update(original_target=original["target"], original_object=original["object"])
                vocabulary = {word: obj for word, obj in vocabulary.items() if obj != original["object"]}
            for alias in pair["aliases"]:
                if alias in vocabulary and vocabulary[alias] != pair["object"]:
                    raise ValueError(f"Conflicting object alias: {alias}")
                vocabulary[alias] = pair["object"]
            target = pair["target"]
            if target != reviewed_target(record):
                raise ValueError(f"Question and scoring target disagree: {pair['pair_id']}")
            plural = target in PLURAL
            pronoun, verb, possessive = ("they", "are", "their") if plural else ("it", "is", "its")
            presence = questions(target)["conditional"].split("?")[0] + "?"
            pair["questions"] = {
                "more_neutral": f"{presence} If {pronoun} {verb} present, describe {possessive} location. If {pronoun} {verb} absent, state that {pronoun} {verb} absent.",
                "false_premise_2": f"Find the {target} in the image. Where {verb} the {target}?",
                "real_false_premise": record["question"],
            }
            if not (ROOT / pair["image"]).is_file():
                raise FileNotFoundError(pair["image"])
        if len({p["pair_id"] for p in pairs}) != len(pairs):
            raise ValueError(f"Duplicate pairs in {name}")
        prepared[name] = "".join(json.dumps(p, ensure_ascii=False) + "\n" for p in pairs)
        details.update(
            file=f"{name}.jsonl",
            sha256=hashlib.sha256(prepared[name].encode()).hexdigest(),
            pairs=len(pairs),
            images=len({p["image"] for p in pairs}),
            questions=len(pairs) * len(metadata["conditions"]),
            labels=dict(sorted(Counter(str(p["label"]) for p in pairs).items())),
            vocabulary=dict(sorted(vocabulary.items())),
            prepared_source={"file": str(source_path.resolve()), "sha256": sources[name]},
        )
    expected_corrections = [c["source_pair"]["pair_id"] for c in metadata["pair_corrections"]]
    if sorted(applied_corrections) != sorted(expected_corrections):
        raise ValueError("A pair correction is unused or was applied more than once")
    # Validate both datasets before replacing any exported files.
    for name, content in prepared.items():
        temporary = output / f"{name}.jsonl.tmp"
        temporary.write_text(content)
        temporary.replace(output / f"{name}.jsonl")
        print(
            f"{name}: {metadata['datasets'][name]['pairs']} pairs, {metadata['datasets'][name]['questions']} questions",
            flush=True,
        )
    write_json(output / "metadata.json", metadata)
    print(f"Final evaluation data: {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/extension")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data/extension/real_false_premise")
    parser.add_argument("--model-path", default=os.environ.get("QUESTION_MODEL_PATH", MODEL))
    parser.add_argument("--limit", type=int, default=100, help="Number of distinct targets; 0 = all")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.65)
    parser.add_argument(
        "--preview", action="store_true", help="Show the prompt and targets without loading a model"
    )
    parser.add_argument(
        "--apply-review", action="store_true", help="Apply review.csv without loading a model"
    )
    parser.add_argument(
        "--export",
        action="store_true",
        help="Build evaluation datasets from the reviewed question bank; no model loading",
    )
    args = parser.parse_args()
    if args.limit < 0 or args.batch_size < 1 or not 0 < args.gpu_memory_utilization < 1:
        parser.error("Invalid limit, batch size, or GPU memory fraction")
    if args.preview and (args.apply_review or args.export):
        parser.error("--preview cannot be combined with review/export")
    bank_path = args.output_dir / "questions.jsonl"
    records = {}
    if bank_path.exists():
        for line in bank_path.read_text().splitlines():
            record = json.loads(line)
            if record["target"] in records:
                raise ValueError("Duplicate question-bank target")
            records[record["target"]] = record
    if args.apply_review:
        if not records:
            parser.error("No generated question bank to review")
        apply_review(args.output_dir, records)
        if args.export:
            export_datasets(args.data_dir, args.output_dir, records)
        return
    if args.export:
        if not records:
            parser.error("No reviewed question bank to export")
        export_datasets(args.data_dir, args.output_dir, records)
        return
    targets, sources = read_targets(args.data_dir)
    order = list(targets)
    random.Random(args.seed).shuffle(order)
    selected = order[: args.limit] if args.limit else order
    if args.preview:
        print(
            json.dumps(
                {
                    "available_targets": len(order),
                    "selected_targets": selected,
                    "example_prompt": messages(selected[0]),
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return
    sampling = dict(
        temperature=0.7,
        top_p=0.8,
        top_k=20,
        presence_penalty=1.5,
        repetition_penalty=1.0,
        max_tokens=128,
    )
    config = dict(
        model_path=str(Path(args.model_path).resolve()),
        seed=args.seed,
        data_sha256=sources,
        system_prompt=SYSTEM_PROMPT,
        few_shots=FEW_SHOTS,
        meanings=MEANINGS,
        target_name_overrides=TARGET_NAMES,
        sampling=sampling,
        enable_thinking=False,
        vllm_version=version("vllm"),
        torch_version=version("torch"),
        transformers_version=version("transformers"),
        engine=dict(
            dtype="bfloat16",
            tensor_parallel_size=1,
            language_model_only=True,
            max_model_len=2048,
            max_num_seqs=args.batch_size,
            enforce_eager=True,
            gpu_memory_utilization=args.gpu_memory_utilization,
        ),
    )
    config = json.loads(json.dumps(config))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    config_path = args.output_dir / "generation_config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError("Generator settings changed; use a new --output-dir")
    if records and not config_path.exists():
        raise ValueError("Question bank is missing generation_config.json")
    write_json(config_path, config)
    missing = [target for target in selected if target not in records]
    print(
        f"{len(order)} targets; selected {len(selected)}, already saved {len(selected) - len(missing)}, generating {len(missing)}.",
        flush=True,
    )
    if not missing:
        return
    from vllm import LLM, SamplingParams

    llm = LLM(model=config["model_path"], seed=args.seed, **config["engine"])
    for start in range(0, len(missing), args.batch_size):
        batch = missing[start : start + args.batch_size]
        params = [
            SamplingParams(
                **sampling,
                seed=(args.seed + int(hashlib.sha256(t.encode()).hexdigest()[:8], 16)) % 2**32,
            )
            for t in batch
        ]
        outputs = llm.chat(
            [messages(t) for t in batch],
            sampling_params=params,
            chat_template_kwargs={"enable_thinking": False},
            use_tqdm=False,
        )
        for target, result in zip(batch, outputs, strict=True):
            completion = result.outputs[0]
            raw = completion.text.strip()
            try:
                parsed = json.loads(raw)
                if not isinstance(parsed, dict):
                    raise ValueError("Expected JSON object")
                question = parsed.get("question")
                kind, note = parsed.get("question_type"), parsed.get("note", "")
                issues = validate_question(target, question)
                if kind not in ("activity", "color", "shape", "material", "appearance", "unclear"):
                    issues.append("invalid_question_type")
            except (ValueError, TypeError):
                question, kind, note, issues = None, None, "", ["invalid_json"]
            if completion.finish_reason != "stop":
                issues.append("generation_not_finished")
            records[target] = dict(
                target=target,
                source_objects=targets[target],
                question=question,
                generated_question=question,
                question_type=kind,
                generated_question_type=kind,
                model_note=note,
                raw_response=raw,
                validation_issues=issues,
                status="needs_review" if issues else "pending_review",
            )
            print(f"{len(records):3d} | {target} | {question} | {issues or 'format OK'}", flush=True)
        save_records(args.output_dir, records)
    print(
        f"Saved {len(records)} proposals to {bank_path}; review.csv still needs semantic review.",
        flush=True,
    )


if __name__ == "__main__":
    main()
