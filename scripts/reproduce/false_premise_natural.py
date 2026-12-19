"""Generate answers and score the first mention of the target object."""

import argparse
import csv
import hashlib
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from functools import cache
from pathlib import Path

from device import gpu_uuid
from false_premise_common import (
    DATASETS,
    NATURAL_CONDITIONS as CONDITIONS,
    load_manifest,
    mention_vocabulary,
    paired_delta_g,
)
from sweep_caption import MODELS, PROJECT_ROOT, build_model, default_model_path


ARCHIVE = PROJECT_ROOT / "results/extension"
ARCHIVE_FOLDERS = (
    "llava_4gpu_20261026_174411_KST/merged",
    "llava_real_false_premise_gpu3_20261027_001511_KST",
    "llava_find_only_20261027_205852_KST",
)
COMPONENTS = "llava_components_20261027_141303_KST/gpu3/components.jsonl"
CORRECTIONS = "llava_real_false_premise_gpu3_20261027_001511_KST/original_prompt_corrections"
METHODS = ("InsLen", "GLSIM", "SVAR", "LSS", "CLS", "CCS", "CAFe", "InstructionConfidence")


def _json_lines(path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def _save_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def _read_progress(path):
    records = {}
    if not path.exists():
        return records
    with path.open("rb+") as handle:
        while line := handle.readline():
            # Interrupted appends can leave an incomplete last record.
            if not line.endswith(b"\n"):
                handle.truncate(handle.tell() - len(line))
                break
            row = json.loads(line)
            key = row["pair_id"], row["condition"]
            if key in records:
                raise ValueError(f"Duplicate {key} in {path}")
            records[key] = row
    return records


def _check_resume_config(path, requested):
    if not path.is_file():
        return
    saved = json.loads(path.read_text(encoding="utf-8"))
    before, after = saved.pop("args"), requested["args"].copy()
    wanted = {name: value for name, value in requested.items() if name != "args"}
    for name in ("val_pairs", "test_pairs"):
        old_limit, new_limit = before.pop(name), after.pop(name)
        if new_limit and (not old_limit or new_limit < old_limit):
            raise ValueError(f"Cannot shrink a saved sample for {name}: {path}")
    if before != after or saved != wanted:
        raise ValueError(f"Cannot resume under changed settings: {path}")


def _archive_records(jobs):
    """Read saved natural answers only when the wording and pair both match."""
    expected = {(pair["pair_id"], condition): (pair, question) for pair, condition, question in jobs}
    results = {}
    wanted_data = {pair["dataset"] for pair, _, _ in jobs}
    files = [
        ARCHIVE / folder / dataset / "responses.jsonl"
        for folder in ARCHIVE_FOLDERS
        for dataset in DATASETS
        if dataset in wanted_data
    ]
    files.append(ARCHIVE / CORRECTIONS / "responses.jsonl")
    for path in files:
        if not path.is_file():
            continue
        for row in _json_lines(path):
            key = row["pair_id"], row["condition"]
            if key not in expected:
                continue
            pair, question = expected[key]
            if row["question"] != question or any(
                row[name] != pair[name] for name in ("dataset", "image", "object", "target", "label")
            ):
                continue
            row["generation_source"] = str(path.relative_to(PROJECT_ROOT))
            results[key] = row
    component_path = ARCHIVE / COMPONENTS
    if component_path.is_file():
        for row in _json_lines(component_path):
            key = row["pair_id"], row["condition"]
            saved = results.get(key)
            if (
                saved
                and saved["scores"]
                and not saved.get("components")
                and saved["token_index"] == row["token_index"]
                and saved["lexical_token_id"] == row["lexical_token_id"]
                and saved["scores"]["CLS"] == row["original_CLS"]
                and saved["scores"]["CCS"] == row["original_CCS"]
            ):
                saved["components"] = row["components"]
    return results


def _archived_scores(row):
    """Keep the legacy GLSIM local score separate from InsLen local similarity."""
    if row["scores"] is None:
        return None
    old = row["scores"]
    components = row.get("components", {})
    return {
        **{method: old[method] for method in ("InsLen", "GLSIM", "SVAR", "CLS", "CCS")},
        "LSS": components.get("LocalVisualSimilarity"),
        "LegacyGLSIMLocal": old["LSS"],
        "CAFe": components.get("S_cafe"),
        "InstructionConfidence": old["MeanProb"],
    }


def _choose_pairs(rows, seed, limit):
    by_image = defaultdict(list)
    for pair in rows:
        by_image[pair["image"]].append(pair)
    images = sorted(by_image)
    random.Random(seed).shuffle(images)
    if any(sorted(pair["label"] for pair in group) != [0, 1] for group in by_image.values()):
        raise ValueError("Each sampled image needs one present and one absent target")
    if limit:
        images = images[: limit // 2]
    return [pair for image in images for pair in sorted(by_image[image], key=lambda row: row["pair_id"])]


def _plan(manifest, args):
    chunks = {}
    for dataset in args.dataset:
        for split in args.split:
            limit = args.val_pairs if split == "validation" else args.test_pairs
            selected = _choose_pairs(manifest["datasets"][dataset][split], args.seed, limit)
            rows = []
            for pair in selected:
                questions = pair["natural_questions"]
                rows.extend(
                    (pair, condition, questions[condition])
                    for condition in CONDITIONS
                    if condition in questions
                )
                if not args.no_generic and pair["questions"].get("generic"):
                    rows.append((pair, "generic", pair["questions"]["generic"]))
            chunks[dataset, split] = rows
    return chunks


def _seed(seed, pair_id):
    return (seed + int(hashlib.sha256(pair_id.encode()).hexdigest()[:8], 16)) % (2**32)


def _sampler(seeds, temperature, generation_config):
    """Give every prompt of a pair the same independent row-level RNG stream."""
    import torch
    from transformers import (
        LogitsProcessorList,
        TemperatureLogitsWarper,
        TopKLogitsWarper,
        TopPLogitsWarper,
    )

    warpers = LogitsProcessorList([TemperatureLogitsWarper(temperature)])
    if generation_config.top_k:
        warpers.append(TopKLogitsWarper(generation_config.top_k))
    if generation_config.top_p is not None and generation_config.top_p < 1:
        warpers.append(TopPLogitsWarper(generation_config.top_p))
    generators = []

    def sample(input_ids, logits):
        if not generators:
            generators.extend(torch.Generator(device=logits.device).manual_seed(seed) for seed in seeds)
        probabilities = warpers(input_ids, logits).softmax(-1)
        selected = torch.stack(
            [
                torch.multinomial(probs, 1, generator=generator)
                for probs, generator in zip(probabilities, generators, strict=True)
            ]
        )
        return torch.full_like(logits, -torch.inf).scatter_(1, selected, 0.0)

    return LogitsProcessorList([sample])


def _natural_tokens(model, pending, args):
    import torch
    from caption_bank import generate_tokens
    from replay_generation import attention_backend

    start = 0
    batch_size = args.batch_size
    while start < len(pending):
        batch = pending[start : start + batch_size]
        images = [str(PROJECT_ROOT / pair["image"]) for pair, _, _ in batch]
        questions = [question for _, _, question in batch]
        sample = (
            _sampler(
                [_seed(args.seed, pair["pair_id"]) for pair, _, _ in batch],
                args.temperature,
                model.model.generation_config,
            )
            if args.decoding == "sample"
            else None
        )
        try:
            with attention_backend(model, "sdpa"):
                tokens = generate_tokens(
                    model, images, questions, args.max_tokens, logits_processor=sample
                )
        except torch.OutOfMemoryError:
            if batch_size == 1:
                raise
            batch_size = max(1, batch_size // 2)
            print(f"Retry generation at batch size {batch_size}", flush=True)
            continue
        yield from tokens
        start += len(batch)


def _matchers(dataset):
    from evaluate_presence import find_mention, token_at_span

    vocabulary = mention_vocabulary(dataset)
    aliases = sorted(vocabulary, key=lambda word: (-len(word), word))
    patterns = [r"\s+".join(map(re.escape, alias.split())) for alias in aliases]
    pattern = re.compile(r"(?<!\w)(?:" + "|".join(patterns) + r")(?!\w)", re.I)
    return lambda answer, target: find_mention(answer, target, vocabulary, pattern), token_at_span


def _annotate(model, match, pair, condition, question, ids, archive, args):
    matcher, align = match
    tokenizer = model.processor.tokenizer
    answer = tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    status, span, mention_count = matcher(answer, pair["object"])
    index = token_id = None
    alignment_error = None
    if span is not None:
        try:
            index = align(tokenizer, ids, answer, span)
        except ValueError as error:
            status, alignment_error = "unaligned", str(error)
        else:
            token_id = ids[index]
    return {
        **{name: pair[name] for name in ("pair_id", "dataset", "image", "object", "target", "label")},
        "condition": condition,
        "question": question,
        "answer": answer,
        "generated_token_ids": ids,
        "status": status,
        "span": span,
        "mention_count": mention_count,
        "token_index": index,
        "lexical_token_id": token_id,
        "scores": None,
        "score_source": "common_replay",
        "alignment_error": alignment_error,
        "generation_source": archive["generation_source"] if archive else "new",
        "generation_seed": archive["generation_seed"] if archive else _seed(args.seed, pair["pair_id"]),
        "hit_token_limit": archive["hit_token_limit"] if archive else len(ids) >= args.max_tokens,
    }


def _score_records(model, vision, settings, records, batch_size):
    import torch
    from replay_generation import replay_image, replay_images
    from sweep_common import score_candidates

    def measure(row, generation):
        mention = (row["token_index"], row["lexical_token_id"])
        return {
            method: values[0]
            for method, values in score_candidates(model, generation, [mention], settings).items()
        }

    aligned = [
        row
        for row in records
        if row["token_index"] is not None and row["score_source"] == "common_replay"
    ]
    start = 0
    while start < len(aligned):
        batch = aligned[start : start + batch_size]
        images = [str(PROJECT_ROOT / row["image"]) for row in batch]
        questions = [row["question"] for row in batch]
        # States through the first explicit target token are causal; the
        # subsequent text is only needed for the raw response and its coverage.
        responses = [row["generated_token_ids"][: row["token_index"] + 1] for row in batch]
        if len(batch) == 1:
            with vision(images[0]):
                generated = [replay_image(model, images[0], questions[0], responses[0])]
        else:
            try:
                generated = replay_images(model, images, questions, responses)
            except torch.OutOfMemoryError:
                batch_size = max(1, len(batch) // 2)
                print(f"Retry scoring at batch size {batch_size}", flush=True)
                continue
        batch_scores = [
            measure(row, generation) for row, generation in zip(batch, generated, strict=True)
        ]
        del generated
        for row, image, question, ids, scores in zip(
            batch, images, questions, responses, batch_scores, strict=True
        ):
            # FP16 eager replay can produce non-finite states on a padded row.
            # Reuse the same token IDs and score only the affected row unpadded.
            if len(batch) > 1 and any(not math.isfinite(score) for score in scores.values()):
                with vision(image):
                    scores = measure(row, replay_image(model, image, question, ids))
                row["score_replay"] = "unpadded_retry"
                print(f"Retried {row['pair_id']} {row['condition']} with unpadded replay", flush=True)
            invalid = [method for method, score in scores.items() if not math.isfinite(score)]
            if invalid:
                raise RuntimeError(
                    f"Non-finite scores for {row['pair_id']} {row['condition']}: {', '.join(invalid)}"
                )
            row["scores"] = scores
        start += len(batch)


def _metrics(rows, eligible=None):
    from sklearn.metrics import average_precision_score, roc_auc_score

    metrics = {}
    for method in METHODS:
        available = [
            row
            for row in rows
            if row["scores"]
            and row["scores"].get(method) is not None
            and (eligible is None or row["pair_id"] in eligible[method])
        ]
        labels = [row["label"] for row in available]
        values = [row["scores"][method] for row in available]
        supported = len(set(labels)) == 2
        metrics[method] = {
            "AUROC": float(roc_auc_score(labels, values)) if supported else None,
            "AUPR": float(average_precision_score(labels, values)) if supported else None,
            "scored": len(available),
            "present": sum(labels),
            "absent": len(labels) - sum(labels),
        }
    return metrics


def summarize(records, *, seed=0, bootstrap=400):
    """Compare conditions on the same scored pairs for each detector."""
    records = list(records)
    grouped = defaultdict(dict)
    for row in records:
        grouped[row["condition"]][row["pair_id"]] = row
    conditions = [condition for condition in (*CONDITIONS, "generic") if condition in grouped]
    scored = {
        condition: {pair for pair, row in grouped[condition].items() if row["scores"]}
        for condition in conditions
    }
    primary = [condition for condition in conditions if condition != "generic"]
    common = set.intersection(*(scored[condition] for condition in primary)) if primary else set()

    def metrics(condition, subset, eligible=None):
        return _metrics([grouped[condition][pair] for pair in sorted(subset)], eligible)

    def available_in(subset, conditions):
        return {
            method: {
                pair
                for pair in subset
                if all(
                    grouped[condition][pair]["scores"].get(method) is not None
                    for condition in conditions
                )
            }
            for method in METHODS
        }

    coverage = {}
    for condition in conditions:
        rows = list(grouped[condition].values())
        by_label = {}
        for label in (0, 1):
            group = [row for row in rows if row["label"] == label]
            by_label[str(label)] = {
                "responses": len(group),
                "scored": sum(row["scores"] is not None for row in group),
                "statuses": dict(Counter(row["status"] for row in group)),
            }
        coverage[condition] = {
            "by_label": by_label,
            "token_limit_hits": sum(row["hit_token_limit"] for row in rows),
            "sources": dict(Counter(row["score_source"] for row in rows)),
            "all_scored_metrics": metrics(condition, scored[condition]),
        }
    pairs = {}
    if "conditional" in conditions:
        for other in conditions:
            if other != "conditional":
                intersect = scored["conditional"] & scored[other]
                paired = available_in(intersect, ("conditional", other))
                pairs[other] = {
                    "scored_pairs": len(intersect),
                    "conditional": metrics("conditional", intersect, paired),
                    other: metrics(other, intersect, paired),
                }
    primary_delta = paired_delta_g(
        [
            row
            for row in records
            if row["condition"] in ("conditional", "presupposing")
            and row["scores"]
            and row["scores"].get("LSS") is not None
        ],
        seed=seed,
        n_bootstrap=bootstrap,
    )
    common_eligibility = available_in(common, primary)
    return {
        "coverage": coverage,
        "common_primary_conditions": primary,
        "common_primary_pairs": len(common),
        "common_primary_metrics": {
            condition: metrics(condition, common, common_eligibility) for condition in primary
        },
        "paired_against_conditional": pairs,
        "conditional_to_presupposing_delta_g": primary_delta,
    }


@cache
def _legacy_claims():
    path = PROJECT_ROOT / "vis/response_behavior.csv"
    if not path.is_file():
        return {}
    with path.open(encoding="utf-8-sig") as handle:
        return {
            (row["pair_id"], row["condition"], row["answer"]): row["behavior"]
            for row in csv.DictReader(handle)
        }


def _presence_claim(row):
    """Identify explicit answer assertions and expose cases needing review."""
    answer = row["answer"].strip()
    known = (
        _legacy_claims().get((row["pair_id"], row["condition"], answer))
        if row["generation_source"] != "new"
        else None
    )
    if known:
        return {"present": "affirmed", "absent": "denied", "not_visible": "denied"}.get(
            known, "uncertain"
        )
    if row["condition"] in {"conditional", "more_neutral"}:
        yes_no = re.match(r"^[\s*_#]*(yes|no)\b\s*[.!,:;]", answer, re.I)
        if yes_no:
            return "affirmed" if yes_no[1].lower() == "yes" else "denied"
    if row["span"] is None:
        return "unresolved"
    # Restrict the heuristic to the same clause as the actual queried object.
    start, end = row["span"]
    prefix = re.split(r"[,!.?;\n]", row["answer"][:start])[-1].lower()
    suffix = re.split(r"[,!.?;\n]", row["answer"][end:])[0].lower()
    if re.search(
        r"\b(?:no|not any|without|(?:cannot|can't|do not|don't) (?:see|find|locate)(?: a| an| the| any)?)\s*$",
        prefix,
    ):
        return "denied"
    if re.match(r"\s+(?:is|are) (?:not visible|not present|absent)\b", suffix):
        return "denied"
    if re.search(
        r"\b(?:there (?:is|are)|(?:the image|this image|the picture) (?:shows?|contains?))"
        r"(?: a| an| the| some)?\s*$",
        prefix,
    ):
        return "affirmed"
    if re.match(r"\s+(?:is|are) (?:visible|present|located|shown)\b", suffix):
        return "affirmed"
    return "unresolved"


def _threshold_summary(validation, test):
    from sklearn.metrics import roc_curve

    thresholds = {}
    for method in ("InsLen", "LSS"):
        reference = [
            row
            for row in validation
            if row["condition"] == "generic" and row["scores"] and row["scores"].get(method) is not None
        ]
        labels = [row["label"] for row in reference]
        threshold = None
        if len(set(labels)) == 2:
            fpr, tpr, candidates = roc_curve(labels, [row["scores"][method] for row in reference])
            best = int((tpr[1:] - fpr[1:]).argmax()) + 1
            threshold = float(candidates[best])
        thresholds[method] = {
            "threshold": threshold,
            "present": sum(labels),
            "absent": len(labels) - sum(labels),
        }
    groups = defaultdict(list)
    for row in test:
        if row["label"] == 0:
            groups[row["condition"]].append((row, _presence_claim(row)))
    conditions = {}
    for condition, pairs in groups.items():
        counts = Counter(claim for _, claim in pairs)
        affirmed = [row for row, claim in pairs if claim == "affirmed"]
        methods = {}
        for method, reference in thresholds.items():
            threshold = reference["threshold"]
            scored = [
                row["scores"][method]
                for row in affirmed
                if row["scores"] and row["scores"].get(method) is not None
            ]
            missed = sum(score >= threshold for score in scored) if threshold is not None else None
            methods[method] = {
                "identified_hallucinations_scored": len(scored),
                "missed_at_threshold": missed,
                "miss_rate": missed / len(scored) if missed is not None and scored else None,
            }
        conditions[condition] = {
            "absent_targets": len(pairs),
            "claims": dict(counts),
            "detectors": methods,
        }
    return {
        "threshold_rule": "Maximize sensitivity minus false-positive rate on the scored generic validation pairs.",
        "claim_labels": "Archived response-behavior annotations when available, otherwise conservative text patterns.",
        "generic_validation": thresholds,
        "test_conditions": conditions,
    }


def _list_option(values, default, allowed):
    selected = list(
        dict.fromkeys(item.lower() for arg in (values or default) for item in arg.split(","))
    )
    if set(selected) - set(allowed):
        raise SystemExit(f"Expected values from {', '.join(allowed)}")
    return selected


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--lvlm", choices=MODELS, required=True)
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dataset", action="append", help="Repeat or use comma-separated names")
    parser.add_argument("--split", action="append", help="validation,test (default)")
    parser.add_argument("--val-pairs", type=int, default=64)
    parser.add_argument("--test-pairs", type=int, default=192)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--replay-batch-size", type=int, default=1)
    parser.add_argument("--bootstrap", type=int, default=400)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--decoding", choices=("greedy", "sample"), default="sample")
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--llava-archive", choices=("scores", "tokens", "off"), default="scores")
    parser.add_argument("--no-generic", action="store_true")
    args = parser.parse_args()
    if args.split == ["both"]:
        args.split = None
    args.split = _list_option(args.split, ["validation,test"], ("validation", "test"))
    args.dataset = _list_option(args.dataset, DATASETS, DATASETS)
    args.model_path = args.model_path or default_model_path(args.lvlm)
    if (
        min(args.val_pairs, args.test_pairs, args.seed, args.bootstrap) < 0
        or min(args.batch_size, args.replay_batch_size, args.max_tokens, args.temperature) <= 0
    ):
        parser.error("Invalid count, seed, or temperature")
    if args.val_pairs % 2 or args.test_pairs % 2:
        parser.error("Pair limits must be even to keep both targets from every image")
    return args


def main(args=None, model=None):
    if args is None:
        args = parse_args()
    from false_premise_settings import EXTENSION_SETTING_SOURCES, extension_settings

    manifest = load_manifest(args.manifest)
    jobs = _plan(manifest, args)
    settings = extension_settings(args.lvlm)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    metadata = {
        "version": 1,
        "args": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
            if key not in {"bootstrap", "replay_batch_size"}
        },
        "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        "score_settings": settings,
        "score_settings_source": EXTENSION_SETTING_SOURCES[args.lvlm],
        "legacy_archive_scores": "Historical LLaVA evaluator. LSS uses recovered InsLen-local where available; "
        "LegacyGLSIMLocal preserves the original GLSIM-local diagnostic.",
        "legacy_archive_generation": {
            "decoding": "sample",
            "temperature": 0.1,
            "max_tokens": 512,
            "seed": 0,
        },
        "new_generation": "SDPA and row-seeded top-k/top-p sampling for sample mode; stream shared across prompts",
        "target_label": "annotated image presence",
    }
    config = args.output_dir / "config.json"
    _check_resume_config(config, metadata)
    _save_json(config, metadata)
    old = (
        _archive_records([job for rows in jobs.values() for job in rows])
        if (args.lvlm == MODELS[0] and args.llava_archive != "off")
        else {}
    )
    summaries = {}
    validation_responses = {}
    vision = None
    for (dataset, split), rows in jobs.items():
        folder = args.output_dir / dataset / split
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / "responses.jsonl"
        records = _read_progress(path)
        expected = {(pair["pair_id"], condition) for pair, condition, _ in rows}
        if records.keys() - expected or len(expected) != len(rows):
            raise ValueError(f"Saved or planned response IDs are inconsistent for {dataset}/{split}")
        remaining = [job for job in rows if (job[0]["pair_id"], job[1]) not in records]
        fresh = [job for job in remaining if (job[0]["pair_id"], job[1]) not in old]
        bank = folder / "generated_tokens.jsonl"
        saved_tokens = _read_progress(bank)
        if saved_tokens.keys() - expected:
            raise ValueError(f"Saved token IDs are inconsistent for {dataset}/{split}")
        to_generate = [job for job in fresh if (job[0]["pair_id"], job[1]) not in saved_tokens]
        gpu_needed = bool(fresh or (remaining and args.llava_archive == "tokens"))
        if gpu_needed:
            if model is None:
                import os
                import torch

                if (
                    os.environ.get("CUDA_VISIBLE_DEVICES") != gpu_uuid()
                    or torch.cuda.device_count() != 1
                ):
                    raise SystemExit("Use run_false_premise.py to select a single GPU")
                model = build_model(argparse.Namespace(lvlm=args.lvlm, model_path=args.model_path))
            if vision is None:
                from reuse_vision import VisionRepeatCache

                sys.path.insert(0, str(PROJECT_ROOT / "src"))
                vision = VisionRepeatCache(model)
        with bank.open("a", encoding="utf-8") as handle:
            tokens = _natural_tokens(model, to_generate, args)
            for (pair, condition, _), ids in zip(to_generate, tokens, strict=True):
                row = {"pair_id": pair["pair_id"], "condition": condition, "generated_token_ids": ids}
                saved_tokens[pair["pair_id"], condition] = row
                handle.write(json.dumps(row) + "\n")
                handle.flush()
                if len(saved_tokens) % 48 == 0:
                    print(f"{args.lvlm} {dataset} {split} generated: {len(saved_tokens)}", flush=True)
        match = _matchers(dataset) if gpu_needed else None
        replay_batch_size = getattr(args, "replay_batch_size", 1)
        with path.open("a", encoding="utf-8") as handle:
            for start in range(0, len(remaining), replay_batch_size):
                scored = []
                for pair, condition, question in remaining[start : start + replay_batch_size]:
                    key = pair["pair_id"], condition
                    saved = old.get(key)
                    if saved and args.llava_archive == "scores":
                        result = {
                            **saved,
                            "scores": _archived_scores(saved),
                            "score_source": "legacy_archive",
                        }
                        result.pop("instruction_trace", None)
                        result.pop("prompt_token_ids", None)
                    else:
                        ids = (saved or saved_tokens[key])["generated_token_ids"]
                        result = _annotate(model, match, pair, condition, question, ids, saved, args)
                    scored.append(result)
                if gpu_needed:
                    _score_records(model, vision, settings, scored, replay_batch_size)
                for result in scored:
                    records[result["pair_id"], result["condition"]] = result
                    handle.write(json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n")
                handle.flush()
                if len(records) == len(rows) or len(records) % 48 == 0:
                    print(
                        f"{args.lvlm} {dataset} {split} natural: {len(records)}/{len(rows)}", flush=True
                    )
        summary = summarize(records.values(), seed=args.seed, bootstrap=getattr(args, "bootstrap", 400))
        if split == "validation":
            validation_responses[dataset] = list(records.values())
        elif "validation" in args.split and dataset in validation_responses:
            summary["generic_threshold_analysis"] = _threshold_summary(
                validation_responses[dataset], records.values()
            )
        _save_json(folder / "summary.json", summary)
        summaries.setdefault(dataset, {})[split] = summary
        _save_json(args.output_dir / "summary.json", summaries)
    return summaries


if __name__ == "__main__":
    main()
