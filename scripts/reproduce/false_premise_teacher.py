"""Score the same answer tokens under different questions."""

import argparse
import fcntl
import hashlib
import json
import math
import re
from functools import cache
from itertools import groupby
from pathlib import Path
from statistics import mean

from sweep_caption import MODELS, PROJECT_ROOT, build_model, default_model_path
from report_io import write_report


WEIGHTS = (1.0, 0.75, 0.5, 0.25, 0.0)
METRICS = ("InsLen", "LSS", "CLS", "CCS", "CAFe", "InstructionConfidence", "GLSIM", "SVAR")
CONTRASTS = {
    "primary": ("conditional", "presupposing"),
    "paraphrase": ("conditional_paraphrase", "presupposing_paraphrase"),
}
PREFIX_COUNTERS = ("prefix_runs", "cache_hits", "fallbacks")


def target_spans(text, target):
    return [match.span() for match in re.finditer(rf"(?<!\w){re.escape(target)}(?!\w)", text, re.I)]


def decode(tokenizer, ids, skip_special_tokens=False):
    return tokenizer.decode(
        ids, skip_special_tokens=skip_special_tokens, clean_up_tokenization_spaces=False
    )


def token_spans(tokenizer, ids):
    boundaries = [0, *(len(decode(tokenizer, ids[:i])) for i in range(1, len(ids) + 1))]
    if boundaries != sorted(boundaries):
        raise ValueError("Tokenizer prefix decoding does not give monotonic offsets")
    return list(zip(boundaries[:-1], boundaries[1:], strict=True))


def overlapping_tokens(spans, start, stop):
    return [i for i, (left, right) in enumerate(spans) if left < stop and start < right and left < right]


def fixed_answer_ids(tokenizer, answer, target):
    """Encode the shared response once and locate its first target token."""
    spans = target_spans(answer, target)
    if len(spans) != 1:
        raise ValueError(f"Fixed answer must mention {target!r} exactly once: {answer!r}")
    ids = tokenizer.encode(answer, add_special_tokens=False)
    text = decode(tokenizer, ids, skip_special_tokens=True)
    if text.strip() != answer.strip():
        raise ValueError(
            f"Fixed answer does not round-trip through the tokenizer: {answer!r} -> {text!r}"
        )
    positions = overlapping_tokens(token_spans(tokenizer, ids), *target_spans(text, target)[0])
    if not positions:
        raise ValueError(f"No response token overlaps {target!r}")
    return ids, positions[0]


def exclusion_positions(tokenizer, input_ids, image_end, question, target):
    """Mask object-name pieces and the predicting position in the actual prompt."""
    spans = target_spans(question, target)
    if not spans:
        return set(), set()
    offset = image_end + 1
    suffix = input_ids[offset:]
    decoded = decode(tokenizer, suffix)
    start = decoded.find(question)
    if start < 0:
        raise ValueError(f"Cannot align question to serialized prompt: {question!r}")
    positions = token_spans(tokenizer, suffix)
    objects, precursors = set(), set()
    for left, right in spans:
        match = overlapping_tokens(positions, start + left, start + right)
        if not match:
            raise ValueError(f"Target name is missing from the tokenized prompt: {question!r}")
        objects.update(i + offset for i in match)
        precursors.add(match[0] + offset - 1)
    return objects, precursors


def instruction_weights(wrapper, generated, config, index, input_ids, objects, precursors, lss):
    """Recompute the two confidence aggregates with pre-selection token weights."""
    import torch
    from sweep_common import _final_norm

    with torch.inference_mode():
        if config.get("instruction_text_only", False):
            span = generated.instruction_text
            if span is None:
                raise ValueError("The fixed configuration requires aligned question text")
        else:
            span = slice(generated.image_end + 1, None)
        layer = config["instruction_layer"]
        response_layer = config["response_layer"]
        hidden, _ = generated.state(index, config.get("state_source", "predictor"))
        positions = list(range(*span.indices(len(input_ids))))
        if not positions:
            raise ValueError("No instruction positions available for CAFe and CCS")
        target_positions = objects | precursors
        masked = torch.tensor(
            [position in target_positions for position in positions], device=hidden.device
        )
        if objects and not objects.intersection(positions):
            raise ValueError("The target name is outside the scored instruction span")

        def normalize(states, selected_layer, enabled):
            if enabled and selected_layer % len(generated.prompt) != len(generated.prompt) - 1:
                return _final_norm(wrapper)(states)
            return states

        norm = config.get("norm", False)
        lens_norm = config.get("lens_norm", norm)
        geometry_norm = config.get("geometry_norm", norm)
        prompt_states = generated.prompt[layer][span]
        head = wrapper.model.get_output_embeddings()
        lens_states = normalize(prompt_states, layer, lens_norm).to(head.weight.dtype)
        logits = head(lens_states).float() * config.get("instruction_scale", config["scale"])
        probs = logits.softmax(dim=-1)[:, generated.ids[index]]
        prompt_geometry = normalize(prompt_states, layer, geometry_norm).float()
        response = normalize(hidden[response_layer], response_layer, geometry_norm).float()
        response_norm = response.norm().clamp_min(1e-12)
        available = (~masked).nonzero().flatten()
        full_positions = torch.arange(len(probs), device=hidden.device)

        weighted = {}
        for weight in WEIGHTS:
            # Weight zero truly excludes name positions, including from the top-m geometry.
            eligible = available if weight == 0 else full_positions
            if eligible.numel() == 0:
                raise ValueError("Masking removed every instruction position")
            adjusted = probs if weight == 1 else torch.where(masked, probs * weight, probs)
            count = min(config["context_num"], eligible.numel())
            values, offsets = adjusted[eligible].topk(count)
            ctx_idx = eligible[offsets]
            context = prompt_geometry[ctx_idx].mean(0)
            consistency = config["bias"] - (response - context).norm() / response_norm
            cafe, confidence, ccs = (
                float(values[0]),
                float(values.mean()),
                float(consistency * values.mean()),
            )
            cls = lss * cafe
            mix = config["weight"]
            weighted[str(weight)] = {
                "CAFe": cafe,
                "InstructionConfidence": confidence,
                "CLS": cls,
                "CCS": ccs,
                "InsLen": mix * cls + (1 - mix) * ccs,
                "top_context_positions": [positions[i] for i in ctx_idx.tolist()],
            }
        tokenizer = wrapper.processor.tokenizer
        trace = [
            {
                "position": pos,
                "token_id": input_ids[pos],
                "token": decode(tokenizer, [input_ids[pos]]),
                "p_target": probability,
                "target_name": pos in objects,
                "precedes_target": pos in precursors,
            }
            for pos, probability in zip(positions, probs.tolist(), strict=True)
        ]
        return weighted, trace


def indexed_tasks(manifest, datasets, split, conditions):
    all_rows = []
    for dataset in datasets:
        rows = manifest["datasets"][dataset][split]
        prior = set()
        for row in sorted(rows, key=lambda r: (r["image"], r["pair_id"])):
            if row["pair_id"] in prior:
                raise ValueError(f"Duplicate pair {row['pair_id']} in {dataset} {split}")
            prior.add(row["pair_id"])
            if row["label"] not in {0, 1} or not row["target"] or "fixed_answer" not in row:
                raise ValueError(f"Invalid teacher-forcing pair {row['pair_id']}")
            if not (PROJECT_ROOT / row["image"]).is_file():
                raise FileNotFoundError(PROJECT_ROOT / row["image"])
            for condition in conditions:
                question = row["questions"][condition]
                if not question or (
                    condition != "generic" and not target_spans(question, row["target"])
                ):
                    raise ValueError(f"Question omits target {row['target']!r} in {condition}")
                all_rows.append(
                    {
                        **row,
                        "dataset": dataset,
                        "split": split,
                        "condition": condition,
                        "question": question,
                    }
                )
    return all_rows


def task_key(row):
    return row["dataset"], row["split"], row["pair_id"], row["condition"]


def read_saved(path, tasks):
    """Recover an ordered result prefix, truncating a partial trailing record."""
    saved = []
    if path.is_file():
        with path.open("r+b") as handle:
            while line := handle.readline():
                if not line.endswith(b"\n"):
                    handle.seek(-len(line), 1)
                    handle.truncate()
                    break
                saved.append(json.loads(line))
        if [task_key(row) for row in saved] != [task_key(row) for row in tasks[: len(saved)]]:
            raise ValueError(f"Saved rows do not match the fixed teacher-forcing manifest: {path}")
    return saved


def score_split(wrapper, tasks, settings, path, batch_size, image_prefix_cache=False):
    """Replay and score each condition, appending one recoverable row at a time."""
    import torch
    from replay_generation import replay_image, replay_images
    from reuse_vision import VisionRepeatCache
    from sweep_common import score_candidates
    from tqdm import tqdm

    tokenizer = wrapper.processor.tokenizer
    tokens_for = cache(lambda answer, target: fixed_answer_ids(tokenizer, answer, target))
    saved = read_saved(path, tasks)
    vision = VisionRepeatCache(wrapper)
    prefix_replay = None
    if image_prefix_cache:
        from false_premise_replay import ImagePrefixReplay

        prefix_replay = ImagePrefixReplay(wrapper)

    def replay_batch(image, jobs, tokens):
        questions = [row["question"] for row in jobs]
        if len(jobs) == 1:
            with vision(image):
                return [replay_image(wrapper, image, questions[0], tokens[0])]
        try:
            return replay_images(wrapper, [image] * len(jobs), questions, tokens)
        except torch.OutOfMemoryError:
            left = len(jobs) // 2
        return replay_batch(image, jobs[:left], tokens[:left]) + replay_batch(
            image, jobs[left:], tokens[left:]
        )

    def iter_replays(image, jobs, tokens):
        if prefix_replay is None:
            yield from ((result, None) for result in replay_batch(image, jobs, tokens))
            return
        # Reuse one image prefix across conditions and discard each suffix's states after scoring.
        for row, ids in zip(jobs, tokens, strict=True):
            before = {key: getattr(prefix_replay, key) for key in PREFIX_COUNTERS}
            result = prefix_replay(image, row["question"], ids)
            yield result, {key: getattr(prefix_replay, key) - before[key] for key in PREFIX_COUNTERS}

    def score_row(row, ids, index, generated):
        if generated.ids != ids:
            raise RuntimeError("Replay did not retain the fixed response token sequence")
        prompt_ids = generated.prompt_ids
        objects, precursors = exclusion_positions(
            tokenizer, prompt_ids, generated.image_end, row["question"], row["target"]
        )
        raw = score_candidates(wrapper, generated, [(index, ids[index])], settings)
        scores = {metric: raw[metric][0] for metric in METRICS}
        weighted, trace = instruction_weights(
            wrapper, generated, settings["InsLen"], index, prompt_ids, objects, precursors, scores["LSS"]
        )
        for component in ("CAFe", "InstructionConfidence", "CLS", "CCS", "InsLen"):
            if not math.isclose(
                weighted["1.0"][component], scores[component], rel_tol=3e-5, abs_tol=1e-7
            ):
                raise RuntimeError(f"Weight-one {component} does not match the fixed detector")
        if any(not math.isfinite(score) for score in scores.values()):
            raise RuntimeError(f"Non-finite score for {row['pair_id']} {row['condition']}")
        record = {
            key: row[key]
            for key in (
                "pair_id",
                "dataset",
                "split",
                "image",
                "target",
                "label",
                "condition",
                "question",
                "fixed_answer",
            )
        }
        record.update(
            response_token_ids=ids,
            target_token_index=index,
            target_token_id=ids[index],
            scores=scores,
            weighting=weighted,
            instruction_trace=trace,
        )
        return record

    with path.open("a", encoding="utf-8") as handle:
        groups = groupby(tasks[len(saved) :], key=lambda row: row["image"])
        with tqdm(total=len(tasks), initial=len(saved), desc=path.stem, mininterval=15) as progress:
            for image, group in groups:
                rows = list(group)
                for start in range(0, len(rows), batch_size):
                    jobs = rows[start : start + batch_size]
                    replies = [tokens_for(row["fixed_answer"], row["target"]) for row in jobs]
                    generations = iter_replays(
                        str(PROJECT_ROOT / image), jobs, [ids for ids, _ in replies]
                    )
                    for row, (ids, index), (generated, counters) in zip(
                        jobs, replies, generations, strict=True
                    ):
                        record = score_row(row, ids, index, generated)
                        if counters is not None:
                            record["image_prefix_replay"] = counters
                        handle.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
                        handle.flush()
                        saved.append(record)
                        progress.update()
                    del generations, generated
    return saved


def by_condition(rows, conditions, weight=1.0):
    from sklearn.metrics import average_precision_score, roc_auc_score

    result = {}
    for condition in conditions:
        chosen = [row for row in rows if row["condition"] == condition]
        labels = [row["label"] for row in chosen]
        result[condition] = {"examples": len(chosen), "present": sum(labels), "scores": {}}
        metrics = result[condition]["scores"]
        for name in METRICS:
            scores = [row["weighting"][str(weight)].get(name, row["scores"][name]) for row in chosen]
            if len(set(labels)) > 1:
                metrics[name] = {
                    "AUROC": float(roc_auc_score(labels, scores)),
                    "AUPR": float(average_precision_score(labels, scores)),
                }
            else:
                metrics[name] = {"AUROC": None, "AUPR": None}
    return result


def score_weighted(rows, weight):
    if weight == 1:
        return rows
    return [
        {**row, "scores": {**row["scores"], "InsLen": row["weighting"][str(weight)]["InsLen"]}}
        for row in rows
    ]


def summarize(rows, datasets, conditions, weight, seed, n_bootstrap):
    from false_premise_common import paired_delta_g

    report = {}
    for dataset in datasets:
        selected = [row for row in rows if row["dataset"] == dataset]
        weighted = score_weighted(selected, weight)
        report[dataset] = {
            "by_condition": by_condition(selected, conditions, weight),
            "contrasts": {
                name: paired_delta_g(
                    weighted,
                    conditional=pair[0],
                    presupposing=pair[1],
                    seed=seed,
                    n_bootstrap=n_bootstrap,
                )
                for name, pair in CONTRASTS.items()
            },
        }
    return report


def compare_weight(rows, datasets, weight, seed, n_bootstrap):
    from false_premise_common import paired_delta_g

    by_dataset = {}
    for dataset in datasets:
        selected = [
            {
                **row,
                "scores": {
                    "InsLen": row["scores"]["InsLen"],
                    "WeightedInsLen": row["weighting"][str(weight)]["InsLen"],
                },
            }
            for row in rows
            if row["dataset"] == dataset
        ]
        # LSS is unchanged by prompt-token weighting and cancels in the difference of gains.
        by_dataset[dataset] = {
            name: paired_delta_g(
                selected,
                conditional=pair[0],
                presupposing=pair[1],
                inslen="WeightedInsLen",
                lss="InsLen",
                seed=seed,
                n_bootstrap=n_bootstrap,
            )
            for name, pair in CONTRASTS.items()
        }
    return by_dataset


def tune_weight(validation, datasets):
    """Choose the best mean validation AUROC over the two primary conditions."""
    results = {}
    primary = CONTRASTS["primary"]
    for weight in WEIGHTS:
        values = []
        for dataset in datasets:
            selected = [row for row in validation if row["dataset"] == dataset]
            summary = by_condition(selected, primary, weight)
            values.extend(summary[name]["scores"]["InsLen"]["AUROC"] for name in primary)
        results[str(weight)] = mean(values)
    return max(WEIGHTS, key=lambda weight: results[str(weight)]), results


def prefix_stats(rows):
    return {
        key: sum(row.get("image_prefix_replay", {}).get(key, 0) for row in rows)
        for key in PREFIX_COUNTERS
    }


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lvlm", choices=MODELS, required=True)
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", "--output", type=Path, required=True)
    parser.add_argument("--dataset", action="append", help="Dataset name, repeated or comma-separated")
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument(
        "--image-prefix-cache",
        action="store_true",
        help="Reuse cached image prefixes across serial suffix replays",
    )
    parser.add_argument("--seed", type=int, default=9173)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args(argv)
    if min(args.bootstrap, args.batch_size) < 1 or args.seed < 0:
        parser.error("Bootstrap count and batch size must be positive and seed nonnegative")
    args.model_path = args.model_path or default_model_path(args.lvlm)
    return args


def run(args, wrapper=None):
    from false_premise_common import TEACHER_CONDITIONS
    from false_premise_settings import EXTENSION_SETTING_SOURCES, extension_settings

    contents = args.manifest.read_bytes()
    manifest = json.loads(contents)
    datasets = (
        tuple(dict.fromkeys(value.strip().lower() for item in args.dataset for value in item.split(",")))
        if args.dataset
        else tuple(manifest["datasets"])
    )
    if set(datasets) - manifest["datasets"].keys():
        raise ValueError("A requested dataset is absent from the manifest")
    settings = extension_settings(args.lvlm)
    parts = {
        name: indexed_tasks(manifest, datasets, name, TEACHER_CONDITIONS)
        for name in ("validation", "test")
    }
    if not all(parts.values()):
        raise ValueError("Teacher-forcing needs nonempty, independent validation and test sets")
    image_sets = [
        {Path(PROJECT_ROOT / row["image"]).resolve() for row in rows} for rows in parts.values()
    ]
    if image_sets[0] & image_sets[1]:
        raise ValueError("Teacher-forcing validation and test contain shared images")
    config = {
        "model": args.lvlm,
        "model_path": str(Path(args.model_path).resolve()),
        "manifest_sha256": hashlib.sha256(contents).hexdigest(),
        "manifest": str(args.manifest.resolve()),
        "settings": settings,
        "settings_source": EXTENSION_SETTING_SOURCES[args.lvlm],
        "datasets": list(datasets),
        "conditions": list(TEACHER_CONDITIONS),
        "seed": args.seed,
        "bootstrap": args.bootstrap,
        "batch_size": args.batch_size,
        "image_prefix_cache": args.image_prefix_cache,
        "rows": {split: len(rows) for split, rows in parts.items()},
        "weights": list(WEIGHTS),
        "score_unit": "first target token in the fixed affirmative response",
        "positive_label": "target present in ground truth",
        "mask_intervention": "Weight object-name tokens and their predecessor before CAFe and CCS selection",
        "selection": "Mean conditional and presupposing validation AUROC across datasets",
    }
    if args.preflight_only:
        print(json.dumps(config, indent=2))
        return config

    import torch

    if wrapper is None and (not torch.cuda.is_available() or torch.cuda.device_count() != 1):
        raise SystemExit("Expose one CUDA device for inference")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    location = args.output_dir / "metrics.json"
    config_path = args.output_dir / "config.json"
    with (args.output_dir / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if config_path.is_file() and json.loads(config_path.read_text(encoding="utf-8")) != config:
            raise ValueError("Output directory contains a different teacher-forcing experiment")
        write_report(config_path, config)
        if location.is_file():
            previous = json.loads(location.read_text(encoding="utf-8"))
            if previous["state"] == "complete":
                return previous
        wrapper = wrapper if wrapper is not None else build_model(args)
        result = {**config, "state": "validation"}
        write_report(location, result)
        validation = score_split(
            wrapper,
            parts["validation"],
            settings,
            args.output_dir / "validation_scores.jsonl",
            args.batch_size,
            args.image_prefix_cache,
        )
        weight, grid = tune_weight(validation, datasets)
        result.update(
            state="test",
            selected_weight=weight,
            validation_weight_grid=grid,
            validation=summarize(validation, datasets, TEACHER_CONDITIONS, 1.0, args.seed, 0),
        )
        if args.image_prefix_cache:
            result["prefix_replay_counters"] = {"validation": prefix_stats(validation)}
        write_report(location, result)
        test = score_split(
            wrapper,
            parts["test"],
            settings,
            args.output_dir / "test_scores.jsonl",
            args.batch_size,
            args.image_prefix_cache,
        )
        if args.image_prefix_cache:
            result["prefix_replay_counters"]["test"] = prefix_stats(test)
        tested = {
            choice: summarize(test, datasets, TEACHER_CONDITIONS, choice, args.seed, args.bootstrap)
            for choice in dict.fromkeys((1.0, 0.0, weight))
        }
        result["test"] = {
            "fixed": tested[1.0],
            "mask": tested[0.0],
            "validation_selected": tested[weight],
        }
        changes = {
            choice: compare_weight(test, datasets, choice, args.seed, args.bootstrap)
            for choice in dict.fromkeys((0.0, weight))
        }
        result["test"]["delta_g_change_vs_fixed"] = {
            "mask": changes[0.0],
            "validation_selected": changes[weight],
        }
        result["state"] = "complete"
        write_report(location, result)
    return result


if __name__ == "__main__":
    run(parse_args())
