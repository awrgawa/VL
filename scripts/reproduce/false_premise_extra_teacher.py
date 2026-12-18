"""Replay Find, FP2 and wording controls with the same fixed affirmative answer.

Use the expansion manifest's test pairs, including datasets of unequal size.
The original Conditional and Where scores can come from the same model's
completed teacher run in --base-dir. Missing datasets are scored here. No
weight selection or validation data is needed for these fixed comparisons.

Find-only and FP2 are copied verbatim from the natural generation study.
Please-find matches the word count of Where. Two FP2 variants replace the
second object name with a pronoun, with or without a final "located". The
longer variant matches FP2's word count for single-word targets. These are
wording comparisons, with residual lexical and token-length differences.

The original teacher scorer writes recoverable new rows to replay_scores.jsonl.
After matching all image, prompt, label, response and token fields, the runner
atomically publishes test_scores.jsonl in manifest task order and metrics.json.
Re-run the same command to resume. --preflight-only works before the reference
run has started and does not load model weights or write output.
"""

import argparse
import fcntl
import hashlib
import json
import math
import os
from collections import Counter
from pathlib import Path

from false_premise_common import paired_delta_g
from false_premise_natural import GPU3_UUID
from false_premise_teacher import (
    METRICS, by_condition, indexed_tasks, prefix_stats, read_saved, score_split,
    target_spans, task_key,
)
from sweep_caption import MODELS, build_model, default_model_path
from sweep_pope import write_report


REFERENCES = ("conditional", "presupposing")
CONDITIONS = (*REFERENCES, "find_only", "false_premise_2", "please_find",
              "find_where_pronoun", "find_where_located")
CONTRASTS = {
    "primary": REFERENCES,
    "conditional_to_find": ("conditional", "find_only"),
    "conditional_to_fp2": ("conditional", "false_premise_2"),
    "where_to_find": ("presupposing", "find_only"),
    "where_to_fp2": ("presupposing", "false_premise_2"),
    "where_to_please_find": ("presupposing", "please_find"),
    "find_to_please_find": ("find_only", "please_find"),
    "find_to_fp2": ("find_only", "false_premise_2"),
    "pronoun_to_fp2": ("find_where_pronoun", "false_premise_2"),
    "located_to_fp2": ("find_where_located", "false_premise_2"),
    "pronoun_to_located": ("find_where_pronoun", "find_where_located"),
}


def questions(pair):
    """Keep the reviewed wording, including singular and plural agreement."""
    natural, target = pair["natural_questions"], pair["target"]
    find, fp2 = natural["find_only"], natural["false_premise_2"]
    plural = fp2.endswith(f"Where are the {target}?")
    verb, pronoun = ("are", "they") if plural else ("is", "it")
    if find != f"Find the {target} in the image." or fp2 != f"{find} Where {verb} the {target}?":
        raise ValueError(f"Unexpected Find or FP2 template for {pair['pair_id']}")
    if any(pair["questions"][c] != natural[c] for c in REFERENCES):
        raise ValueError(f"Teacher and natural reference prompts differ for {pair['pair_id']}")
    return {
        **{c: natural[c] for c in CONDITIONS[:4]},
        "please_find": f"Please find the {target} in the image.",
        "find_where_pronoun": f"{find} Where {verb} {pronoun}?",
        "find_where_located": f"{find} Where {verb} {pronoun} located?",
    }


def make_tasks(manifest, datasets):
    """Retain the teacher runner's image, pair and question validation."""
    validation = {Path(row["image"]).name for ds in manifest["datasets"].values()
                  for row in ds.get("validation", [])}
    selected = {}
    for ds in datasets:
        rows = manifest["datasets"][ds]["test"]
        if not rows or {r["label"] for r in rows} != {0, 1}:
            raise ValueError(f"Missing positive or negative examples for {ds}")
        for row in rows:
            if Path(row["image"]).name in validation:
                raise ValueError(f"Test image occurs in validation: {row['image']}")
            if len(target_spans(row["fixed_answer"], row["target"])) != 1:
                raise ValueError(f"Expected one target in answer for {row['pair_id']}")
        selected[ds] = {"test": [{**r, "questions": questions(r)} for r in rows]}
    return indexed_tasks({"datasets": selected}, datasets, "test", CONDITIONS)


def check_record(row, task):
    """Reject wrong cached pairs, incompatible answer positions and bad scores."""
    fields = ("image", "target", "label", "question", "fixed_answer")
    if task_key(row) != task_key(task) or any(row[k] != task[k] for k in fields):
        raise ValueError(f"Mismatched teacher response for {task_key(task)}")
    ids, i = row["response_token_ids"], row["target_token_index"]
    if not 0 <= i < len(ids) or row["target_token_id"] != ids[i]:
        raise ValueError(f"Invalid target token for {task_key(task)}")
    if any(not math.isfinite(row["scores"][method]) for method in METRICS):
        raise ValueError(f"Invalid score for {task_key(task)}")


def reference_rows(folder, config, tasks):
    """Reuse whole reference datasets, never a partial or incompatible run."""
    if folder is None:
        return {}
    base = json.loads((folder / "metrics.json").read_text())
    if base.get("state") != "complete":
        raise ValueError(f"Reference run is incomplete in {folder}")
    for key in ("model", "model_path", "settings", "score_unit", "positive_label"):
        if config[key] != base[key]:
            raise ValueError(f"Incompatible reference {key} in {folder}")
    expected = {task_key(t): t for t in tasks
                if t["dataset"] in base["datasets"] and t["condition"] in REFERENCES}
    if not expected:
        return {}
    found = {}
    with (folder / "test_scores.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            key = task_key(row)
            if key not in expected:
                continue
            if key in found:
                raise ValueError(f"Duplicate reference score for {key}")
            check_record(row, expected[key])
            found[key] = row
    if found.keys() != expected.keys():
        raise ValueError(f"Missing {len(expected) - len(found)} reference scores in {folder}")
    return found


def merge_rows(tasks, references, replay):
    """Check identical answer IDs and first target position across all prompts."""
    expected_tokens = {}
    fresh = iter(replay)
    merged = []
    for task in tasks:
        key = task_key(task)
        row = references[key] if key in references else next(fresh)
        check_record(row, task)
        identity = (row["response_token_ids"], row["target_token_index"])
        if expected_tokens.setdefault(key[:3], identity) != identity:
            raise ValueError(f"Fixed answer tokens changed for {key}")
        merged.append({**row, "score_source": "base_teacher" if key in references else "extra_teacher"})
    if next(fresh, None) is not None:
        raise ValueError("Replay contains unexpected extra scores")
    return merged


def token_lengths(rows):
    """Audit the actual scored instruction span, including any chat delimiters.

    Report equal-token descriptive scores for the two word-count controls.
    These subsets can depend on target and tokenizer. Primary estimates
    retain every pair irrespective of span length.
    """
    index = {(r["pair_id"], r["condition"]): r for r in rows}
    ids = sorted({r["pair_id"] for r in rows})
    result = {}
    for name, (a, b) in CONTRASTS.items():
        differences = {
            key: len(index[key, b]["instruction_trace"]) - len(index[key, a]["instruction_trace"])
            for key in ids
        }
        matched = [key for key in ids if differences[key] == 0]
        counts = Counter(differences.values())
        result[name] = {"paired_pairs": len(ids), "equal_length_pairs": len(matched),
                        "second_minus_first_counts": {str(k): counts[k] for k in sorted(counts)}}
        if name in {"where_to_please_find", "located_to_fp2"} and matched:
            subset = [index[k, c] for k in matched for c in (a, b)]
            result[name]["equal_length_scores"] = by_condition(subset, (a, b))
    return result


def summarize(rows, datasets, seed, bootstrap):
    """Pair by image for each contrast. Delta G follows the proposal's sign."""
    summaries = {}
    for ds in datasets:
        part = [r for r in rows if r["dataset"] == ds]
        summaries[ds] = {
            "by_condition": by_condition(part, CONDITIONS),
            "instruction_token_lengths": token_lengths(part),
            "contrasts": {
                name: paired_delta_g(part, conditional=a, presupposing=b,
                                     seed=seed, n_bootstrap=bootstrap)
                for name, (a, b) in CONTRASTS.items()
            },
        }
    return summaries


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lvlm", choices=MODELS, required=True)
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--base-dir", type=Path, help="Completed per-model teacher directory")
    parser.add_argument("--dataset", action="append", help="Dataset name, repeated or comma-separated")
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--image-prefix-cache", action="store_true")
    parser.add_argument("--seed", type=int, default=9173)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args(argv)
    if min(args.bootstrap, args.batch_size) < 1 or args.seed < 0:
        parser.error("Positive bootstrap and batch size and a nonnegative seed are required")
    args.model_path = args.model_path or default_model_path(args.lvlm)
    return args


def run(args, wrapper=None):
    from false_premise_settings import EXTENSION_SETTING_SOURCES, extension_settings

    contents = args.manifest.read_bytes()
    manifest = json.loads(contents)
    datasets = (list(dict.fromkeys(d.strip().lower() for item in args.dataset for d in item.split(",")))
                if args.dataset else list(manifest["datasets"]))
    tasks = make_tasks(manifest, datasets)
    settings = extension_settings(args.lvlm)
    config = {
        "model": args.lvlm, "model_path": str(args.model_path.resolve()),
        "manifest_sha256": hashlib.sha256(contents).hexdigest(), "manifest": str(args.manifest.resolve()),
        "base_dir": str(args.base_dir.resolve()) if args.base_dir else None,
        "settings": settings, "settings_source": EXTENSION_SETTING_SOURCES[args.lvlm],
        "datasets": datasets, "conditions": list(CONDITIONS), "rows": {"test": len(tasks)},
        "test_rows_by_dataset": dict(Counter(t["dataset"] for t in tasks)),
        "questions_sha256": hashlib.sha256(json.dumps([t["question"] for t in tasks]).encode()).hexdigest(),
        "seed": args.seed, "bootstrap": args.bootstrap, "batch_size": args.batch_size,
        "image_prefix_cache": args.image_prefix_cache,
        "score_unit": "first target token in the fixed affirmative response",
        "positive_label": "target present in ground truth",
        "contrast_order": {k: list(pair) for k, pair in CONTRASTS.items()},
    }
    if args.preflight_only:
        print(json.dumps(config, indent=2))
        return config

    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        scores, metrics, cfg = out / "test_scores.jsonl", out / "metrics.json", out / "config.json"
        progress = out / "replay_scores.jsonl"
        if cfg.exists() and json.loads(cfg.read_text()) != config:
            raise ValueError(f"Different teacher experiment in {out}")
        if not cfg.exists() and any(p.exists() for p in (scores, metrics, progress)):
            raise ValueError(f"Missing config for existing scores in {out}")
        write_report(cfg, config)
        if scores.exists() and metrics.exists():
            report = json.loads(metrics.read_text())
            if report["state"] == "complete":
                return report
        base = reference_rows(args.base_dir, config, tasks)
        todo = [task for task in tasks if task_key(task) not in base]
        report = {**config, "state": "test", "base_rows": len(base), "replay_rows": len(todo)}
        write_report(metrics, report)
        print(f"Reusing {len(base)} reference rows, replaying {len(todo)} rows", flush=True)
        replay = read_saved(progress, todo)
        if len(replay) < len(todo):
            del replay
            if wrapper is None:
                import torch

                if os.environ.get("CUDA_VISIBLE_DEVICES") != GPU3_UUID or torch.cuda.device_count() != 1:
                    raise SystemExit(f"Set CUDA_VISIBLE_DEVICES={GPU3_UUID} for physical GPU 3")
                wrapper = build_model(args)
            replay = score_split(wrapper, todo, settings, progress, args.batch_size, args.image_prefix_cache)
        rows = merge_rows(tasks, base, replay)
        tmp = scores.with_suffix(".tmp")
        with tmp.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        tmp.replace(scores)
        report["prefix_replay_counters"] = {"test": prefix_stats(replay)}
        report["test"] = {"fixed": summarize(rows, datasets, args.seed, args.bootstrap)}
        report["state"] = "complete"
        write_report(metrics, report)
        return report


if __name__ == "__main__":
    run(parse_args())
