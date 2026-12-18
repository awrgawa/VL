"""Resume six-prompt natural generation for the final false-premise evaluation.

Called by the final GPU-3 runner. Reuse the six original 9173 prompts and the
four 9174 prompts only on exact image, object, label and question matches.
For missing LLaVA rows, check the same historical archives as the 9173 run.
Generate the remaining answers with the same pair-specific seed and decoding
as 9174. For fresh images the full run accepts only exact matches from its
own completed 256-image subset, never responses from the historical runs.

responses.jsonl contains one row per (pair_id, condition), including answers
where no target could be scored. Its order depends on cache availability.
generated_tokens.jsonl checkpoints new IDs before replay. A resume validates
the task list and scorer settings, checks all previously written data, and
only discards an incomplete final JSONL fragment. The downstream scorer uses
the actual lexical_token_id from each answer for generic confidence.
"""

from collections import Counter
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from types import SimpleNamespace

from false_premise_natural import (
    CONDITIONS, GPU3_UUID, METHODS, _annotate, _archive_records, _archived_scores,
    _json_lines, _matchers, _natural_tokens, _read_progress, _save_json, _score_records,
)
from false_premise_settings import extension_settings
from sweep_caption import MODELS, PROJECT_ROOT


PREVIOUS = {"9173": "false_premise_9173", "9174": "false_premise_scale_9174"}
DECODING = dict(seed=0, temperature=0.1, max_tokens=96, decoding="sample")
IDENTITY = ("image", "dataset", "pair_id", "label", "object", "target")


def _jobs(pairs):
    """Keep each image's prompts together for in-batch vision reuse."""
    jobs = {}
    for pair in pairs:
        if pair["cohort"] not in (*PREVIOUS, "fresh") or pair["split"] != "test":
            raise ValueError(f"Unexpected test cohort for {pair['pair_id']}")
        for condition in CONDITIONS:
            key = pair["pair_id"], condition
            if key in jobs:
                raise ValueError(f"Duplicate natural job {key}")
            jobs[key] = pair, condition, pair["natural_questions"][condition]
    return jobs


def _check(row, job):
    pair, condition, question = job
    if (row["question"] != question or row["condition"] != condition
            or row["cohort"] != pair["cohort"] or any(row[k] != pair[k] for k in IDENTITY)):
        raise ValueError(f"Different natural task for {pair['pair_id']}/{condition}")
    ids, index, token, scores = (row[k] for k in (
        "generated_token_ids", "token_index", "lexical_token_id", "scores"))
    if index is None:
        if token is not None or scores is not None:
            raise ValueError(f"Inconsistent missing mention for {pair['pair_id']}/{condition}")
    elif (not 0 <= index < len(ids) or ids[index] != token or not scores
          or any(not math.isfinite(scores[m]) for m in METHODS)):
        raise ValueError(f"Invalid natural scores or token alignment for {pair['pair_id']}/{condition}")


def _cached(model_key, jobs, settings):
    """Yield only scored (or explicitly unscorable) responses from earlier runs."""
    for cohort, name in PREVIOUS.items():
        datasets = {p["dataset"] for p, _, _ in jobs.values() if p["cohort"] == cohort}
        if not datasets:
            continue
        prior = PROJECT_ROOT / "results" / name
        base = prior / "natural" / model_key
        config = json.loads((base / "config.json").read_text())
        if (config["args"]["lvlm"] != model_key or settings != config["score_settings"]
                or any(config["args"][k] != v for k, v in DECODING.items())
                or config["manifest_sha256"] != hashlib.sha256((prior / "manifest.json").read_bytes()).hexdigest()):
            raise ValueError(f"Prior manifest or settings changed for {base}")
        for dataset in sorted(datasets):
            source = base / dataset / "test/responses.jsonl"
            for row in _json_lines(source):
                key = row["pair_id"], row["condition"]
                if key in jobs and jobs[key][0]["cohort"] == cohort:
                    yield {**row, "cohort": cohort, "response_source": name}


def _hour_subset(root, model_key, jobs, settings, batch_size):
    """Reuse only the subset's exact same-seed 9175 generations, not its metrics."""
    subset = root.parent / "false_premise_hour_9175"
    folder = subset / "natural" / model_key
    if (root.name != "false_premise_final_9175" or model_key == MODELS[1]
            or not (folder / "config.json").is_file()):
        return
    status = json.loads((subset / "status.json").read_text())
    if status["stages"][model_key]["state"] != "complete":
        return
    rules = json.loads((subset / "protocol.json").read_text())
    config = json.loads((folder / "config.json").read_text())
    if (rules["parent_sha256"] != hashlib.sha256((root / "manifest.json").read_bytes()).hexdigest()
            or rules["manifest_sha256"] != hashlib.sha256((subset / "manifest.json").read_bytes()).hexdigest()
            or config["model"] != model_key or config["settings"] != settings
            or config["decoding"] != DECODING or config["batch_size"] != batch_size
            or config["conditions"] != list(CONDITIONS)):
        raise ValueError(f"Subset protocol differs from full evaluation for {model_key}")
    bank = {(r["pair_id"], r["condition"]): r["generated_token_ids"]
            for r in _json_lines(folder / "generated_tokens.jsonl")}
    for r in _json_lines(folder / "responses.jsonl"):
        key = r["pair_id"], r["condition"]
        if key not in jobs or r["cohort"] != "fresh":
            continue
        _check(r, jobs[key])
        if r["response_source"] != "generated" or bank.get(key) != r["generated_token_ids"]:
            raise ValueError(f"Invalid token provenance in subset for {key}")
        yield {**r, "response_source": subset.name}


def _legacy(jobs):
    """Convert the original LLaVA component names without conflating LSS and GLSIM."""
    selected = [job for job in jobs.values()
                if job[0]["cohort"] == "9174" and job[0]["dataset"] in ("pope", "objects365")]
    if not selected:
        return
    for row in _archive_records(selected).values():
        scores = _archived_scores(row)
        if scores and any(scores.get(m) is None for m in METHODS):
            # Leave incomplete archive entries pending for the common scorer.
            continue
        row.pop("instruction_trace", None)
        row.pop("prompt_token_ids", None)
        yield {**row, "scores": scores, "score_source": "legacy_archive",
               "response_source": "extension", "cohort": "9174"}


def _gpu_rows(jobs, get_model, args, settings, replay_batch_size, bank, tokens):
    """Checkpoint generated answers before scoring their first explicit mention."""
    if os.environ.get("CUDA_VISIBLE_DEVICES") not in (GPU3_UUID, "3"):
        raise RuntimeError("Natural inference requires only physical GPU 3")
    import torch
    from reuse_vision import VisionRepeatCache

    if torch.cuda.device_count() != 1:
        raise RuntimeError("Natural inference requires one visible CUDA device")
    model = get_model()
    if str(PROJECT_ROOT / "src") not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT / "src"))
    datasets = {p["dataset"] for p, _, _ in jobs.values()}
    match = {ds: _matchers(ds) for ds in datasets}
    vision = VisionRepeatCache(model)
    keys = list(jobs)
    window = args.batch_size * 8
    with bank.open("a", encoding="utf-8") as token_file:
        for start in range(0, len(keys), window):
            batch = keys[start:start + window]
            missing = [k for k in batch if k not in tokens]
            sampled = _natural_tokens(model, [jobs[k] for k in missing], args)
            for key, ids in zip(missing, sampled, strict=True):
                data = {"pair_id": key[0], "condition": key[1], "generated_token_ids": ids}
                token_file.write(json.dumps(data) + "\n")
                token_file.flush()
                tokens[key] = data
            records = []
            for key in batch:
                pair, condition, question = jobs[key]
                row = _annotate(model, match[pair["dataset"]], pair, condition, question,
                                tokens[key]["generated_token_ids"], None, args)
                row.update(cohort=pair["cohort"], response_source="generated")
                records.append(row)
            _score_records(model, vision, settings, records, replay_batch_size)
            yield from records
            print(f"Natural replay {start + len(batch)}/{len(keys)} pending jobs", flush=True)


def run(root, model_key, pairs, get_model, batch_size, replay_batch_size):
    """Publish natural responses and return their path. Load the wrapper only for missing rows."""
    if model_key not in MODELS or min(batch_size, replay_batch_size) < 1:
        raise ValueError("Invalid backbone or batch size")
    pairs = list(pairs)
    jobs = _jobs(pairs)
    settings = extension_settings(model_key)
    base = Path(root) / "natural" / model_key
    base.mkdir(parents=True, exist_ok=True)
    path = base / "responses.jsonl"
    bank = base / "generated_tokens.jsonl"
    config = base / "config.json"
    args = SimpleNamespace(batch_size=batch_size, **DECODING)
    digest = hashlib.sha256(json.dumps(pairs, sort_keys=True).encode()).hexdigest()
    metadata = {"model": model_key, "pair_sha256": digest, "conditions": list(CONDITIONS),
                "settings": settings, "decoding": DECODING, "batch_size": batch_size,
                "legacy_llava": "Matching archived generation (512 token limit) and InsLen components"}

    with (base / ".natural.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if config.exists():
            if json.loads(config.read_text()) != metadata:
                raise ValueError(f"Different natural task list or settings for {base}")
        elif path.exists() or bank.exists():
            raise ValueError(f"Missing natural config for {base}")
        else:
            _save_json(config, metadata)

        records = _read_progress(path)
        tokens = _read_progress(bank)
        if (records.keys() | tokens.keys()) - jobs.keys():
            raise ValueError(f"Unexpected natural task in {base}")
        counts = Counter()
        for key, row in records.items():
            _check(row, jobs.pop(key))
            if key in tokens and row["generated_token_ids"] != tokens[key]["generated_token_ids"]:
                raise ValueError(f"Token bank differs from saved answer for {key}")
            counts[row["response_source"]] += 1
        del records
        with path.open("a", encoding="utf-8") as handle:
            def publish(rows):
                for row in rows:
                    key = row["pair_id"], row["condition"]
                    _check(row, jobs.pop(key))
                    handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                    counts[row["response_source"]] += 1
                    if counts["generated"] and counts["generated"] % 48 == 0:
                        handle.flush()
                handle.flush()

            cached = {k: v for k, v in jobs.items() if k not in tokens}
            publish(_cached(model_key, cached, settings))
            publish(_hour_subset(Path(root), model_key, cached, settings, batch_size))
            if model_key == MODELS[0]:
                publish(_legacy({k: v for k, v in jobs.items() if k not in tokens}))
            print(f"{model_key} natural sources {dict(counts)}, pending {len(jobs)}", flush=True)
            if jobs:
                publish(_gpu_rows(jobs, get_model, args, settings, replay_batch_size, bank, tokens))
            if jobs:
                raise ValueError(f"Missing {len(jobs)} natural answers in {base}")
        _save_json(base / "sources.json", dict(counts))
    return path
