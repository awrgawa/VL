"""Run the resumable POPE reproduction for one backbone.

Supply ``--lvlm`` and ``--output-dir`` to use the POPE question files and a
local checkpoint. ``--preflight-only`` prints the split without loading a
model. Validation and test are image-disjoint and share the same image
division across the three POPE categories. The default dataset also excludes
images used in the earlier pilot. An image-question pair shared by multiple
categories uses one generated response and one detector score record.

Score the first token of the parsed Yes or No answer under the shared pooled
protocol from ``sweep_pope.py``. Correct answers are positive. Select one
configuration per detector by macro AUROC on validation, then report those
settings and fixed references on the held-out test. NLL and entropy references
use the distribution that predicted the selected answer token.

``manifest.json`` freezes the split and settings. Each split has a token bank
and a score bank in JSONL. Resume from matching complete rows in the existing
output directory. ``metrics.json`` contains the selected settings, coverage,
and per-category and macro-averaged AUROC and AUPR.
"""

import argparse
import fcntl
import json
import re
from pathlib import Path

from caption_bank import generate_tokens
from sweep_caption import MODELS, PROJECT_ROOT, build_model, default_model_path
from sweep_pope import (
    CATEGORIES, DETECTORS, PAPER_AUROC, POPE_PROMPT, POPE_PROTOCOL,
    choose_candidates, make_splits, summarize_pope, write_report,
)


DATA_ROOT = PROJECT_ROOT / "data/pope"
REFERENCE_NAMES = ("NLL", "Entropy")
# Table 11 reference (AUROC, AUPR) in random, popular, adversarial order.
PAPER_REFERENCE = {
    "llava-1.5-7b-hf": {"NLL": ((.5899, .9107), (.6551, .8899), (.6829, .8647)),
                       "Entropy": ((.5671, .9097), (.5019, .8570), (.5086, .8032))},
    "QwenVL3": {"NLL": ((.6078, .9332), (.5118, .9732), (.5362, .8714)),
                "Entropy": ((.7753, .9718), (.7461, .9142), (.6843, .9007))},
    "llava-one-version1.5": {"NLL": ((.7096, .9233), (.7045, .9383), (.6389, .9066)),
                            "Entropy": ((.5659, .8850), (.6237, .8225), (.6322, .8333))},
}


def prepare_split(args):
    excluded = set()
    if args.data_root.resolve() == DATA_ROOT.resolve():
        for path in sorted((PROJECT_ROOT / "results/subsets").glob("pope_*_s603_v24_t40/metrics.json")):
            for images in json.loads(path.read_text(encoding="utf-8"))["images"].values():
                excluded.update(images)

    manifest, original = make_splits(args.data_root, args.val_images, args.test_images + len(excluded), args.seed)
    eligible = [image for images in manifest.values() for image in images if image not in excluded]
    images = {"validation": eligible[:args.val_images],
              "test": eligible[args.val_images:args.val_images + args.test_images]}
    all_rows = {category: original["validation"][category] + original["test"][category]
                for category in CATEGORIES}
    splits = {}
    for split, names in images.items():
        selected = set(names)
        splits[split] = {category: [row for row in rows if row["image"] in selected]
                         for category, rows in all_rows.items()}
    return images, splits, sorted(excluded)


def read_prefix(path, keys):
    """Recover complete JSONL rows that match the start of the ordered split."""
    if not path.is_file():
        return []
    rows = []
    with path.open("r+b") as handle:
        while line := handle.readline():
            # A killed process may leave half a JSON record at the end of the cache.
            if not line.endswith(b"\n"):
                handle.seek(-len(line), 1)
                handle.truncate()
                break
            rows.append(json.loads(line))
    if [(row["image"], row["question"]) for row in rows] != keys[:len(rows)]:
        raise ValueError(f"Existing cache does not match the POPE question manifest: {path}")
    return rows


def append_row(handle, row):
    handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    handle.flush()


def affirmative_prefix(tokenizer, ids, eos_ids):
    if not ids:
        return False
    text = tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    match = re.search(r"\byes\b", text, re.IGNORECASE)
    return bool(match and (match.end() < len(text) or ids[-1] in eos_ids))


def answer_bank(args, wrapper, keys, path):
    """Append greedy answer IDs, stopping early when a complete Yes settles parsing."""
    import torch
    from replay_generation import attention_backend
    from tqdm import tqdm

    def generate(paths, prompts, limit):
        try:
            return generate_tokens(wrapper, paths, prompts, limit)
        except torch.OutOfMemoryError:
            if len(paths) < 2:
                raise
        cut = len(paths) // 2
        return generate(paths[:cut], prompts[:cut], limit) + generate(paths[cut:], prompts[cut:], limit)

    saved = read_prefix(path, keys)
    eos = wrapper.model.generation_config.eos_token_id
    eos_ids = {eos} if isinstance(eos, int) else set(eos or ())
    tokenizer = wrapper.processor.tokenizer
    block_size = args.batch_size * 2
    prefix_limit = min(8, args.max_tokens)
    with path.open("a", encoding="utf-8") as handle, attention_backend(wrapper, "sdpa"):
        starts = range(len(saved), len(keys), block_size)
        for start in tqdm(starts, desc=path.stem, mininterval=15):
            batch = keys[start:start + block_size]
            prompts = [POPE_PROMPT.format(question=question) for _, question in batch]
            paths = [str(args.data_root / "images" / image) for image, _ in batch]
            generated = generate(paths, prompts, prefix_limit)
            # A complete Yes is sufficient for the paper's contains-Yes rule.
            # Keep full greedy responses for every unresolved prefix.
            unresolved = [i for i, ids in enumerate(generated)
                          if args.max_tokens > prefix_limit and len(ids) == prefix_limit
                          and ids[-1] not in eos_ids and not affirmative_prefix(tokenizer, ids, eos_ids)]
            if unresolved:
                full = generate([paths[i] for i in unresolved], [prompts[i] for i in unresolved], args.max_tokens)
                for i, ids in zip(unresolved, full, strict=True):
                    generated[i] = ids
            for (image, question), ids in zip(batch, generated, strict=True):
                record = {"image": image, "question": question, "generated_token_ids": ids}
                append_row(handle, record)
                saved.append(record)
    return saved


def uncertainty_scores(wrapper, generated, index):
    """Return answer-token log probability and negative predictive entropy."""
    import torch

    with torch.inference_mode():
        head = wrapper.model.get_output_embeddings()
        last_hidden = generated.predictive_hidden[index, -1].to(head.weight.dtype)
        log_probs = head(last_hidden).float().log_softmax(-1)
        probs = log_probs.exp()
        return {"NLL": float(log_probs[generated.ids[index]]),
                "Entropy": float(torch.special.xlogy(probs, probs).sum())}


def score_split(args, wrapper, rows, candidates, split_name):
    """Replay through the selected answer token and restore category membership."""
    from evaluate_pope import find_answer_token, parse_answer
    from replay_generation import replay_image
    from reuse_vision import VisionRepeatCache
    from sweep_common import score_candidates
    from tqdm import tqdm

    keys = sorted({(row["image"], row["text"]) for category in rows.values() for row in category})
    answers = answer_bank(args, wrapper, keys, args.output_dir / f"{split_name}_tokens.jsonl")
    path = args.output_dir / f"{split_name}_scores.jsonl"
    scores = read_prefix(path, keys)
    tokenizer = wrapper.processor.tokenizer
    vision_cache = VisionRepeatCache(wrapper)
    with path.open("a", encoding="utf-8") as handle:
        for row in tqdm(answers[len(scores):], desc=path.stem, mininterval=15):
            ids = row["generated_token_ids"]
            answer = tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
            prediction = parse_answer(answer)
            index = find_answer_token(tokenizer, ids, answer, prediction)
            values = {}
            if index is not None:
                image = str(args.data_root / "images" / row["image"])
                prompt = POPE_PROMPT.format(question=row["question"])
                with vision_cache(image):
                    generated = replay_image(wrapper, image, prompt, ids[:index + 1])
                values = {name: value[0] for name, value in score_candidates(
                    wrapper, generated, [(index, ids[index])], candidates).items()}
                values.update(uncertainty_scores(wrapper, generated, index))
                del generated
            record = {"image": row["image"], "question": row["question"], "answer": answer,
                      "prediction": prediction, "answer_index": index, "scores": values}
            append_row(handle, record)
            scores.append(record)
    lookup = {(row["image"], row["question"]): row for row in scores}
    return {category: [{**row, **lookup[(row["image"], row["text"])]} for row in records]
            for category, records in rows.items()}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lvlm", required=True, choices=MODELS)
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--output-dir", "--output", type=Path, required=True)
    parser.add_argument("--val-images", type=int, default=96)
    parser.add_argument("--test-images", type=int, default=280)
    parser.add_argument("--seed", type=int, default=9173)
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args(argv)
    if min(args.val_images, args.test_images, args.max_tokens, args.batch_size) < 1:
        parser.error("Image, token and batch counts must be positive")
    args.model_path = args.model_path or default_model_path(args.lvlm)
    return args


def run(args, wrapper=None):
    images, splits, excluded = prepare_split(args)
    manifest = {"model": args.lvlm, "model_path": str(Path(args.model_path).resolve()),
                "data_root": str(args.data_root.resolve()), "seed": args.seed,
                "generation": {"prompt": POPE_PROMPT, "decoding": "greedy", "max_tokens": args.max_tokens,
                               "batch_size": args.batch_size},
                "images": images, "excluded_pilot_images": excluded,
                "questions": {part: {category: len(rows) for category, rows in by_category.items()}
                              for part, by_category in splits.items()}}
    if args.preflight_only:
        print(json.dumps({**manifest, "protocol": POPE_PROTOCOL}, indent=2))
        return

    from reproduction_grid import reproduction_grid

    candidates = reproduction_grid(args.lvlm, "POPE")
    baseline = {detector: next(name for name, config in candidates.items() if config["detector"] == detector)
                for detector in DETECTORS}
    paper_settings = {"InsLen": "InsLen/paper_equations", "GLSIM": "GLSIM/original_equations",
                      "SVAR": "SVAR/5-18/emitted"}
    paper_reference = {method: {category: {"AUROC": auroc, "AUPR": aupr}
                                for category, (auroc, aupr) in zip(CATEGORIES, scores, strict=True)}
                       for method, scores in PAPER_REFERENCE[args.lvlm].items()}
    report = {**manifest, "state": "validation", "candidates": candidates, "protocol": POPE_PROTOCOL,
              "paper_auroc": PAPER_AUROC[args.lvlm], "baseline": baseline, "paper_settings": paper_settings,
              "positive_label": "correct generated answer", "paper_reference_by_category": paper_reference,
              "answer_capture": "Affirmative generation may stop after a complete Yes in the first 8 tokens; scoring replays through the selected answer token."}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    destination = args.output_dir / "metrics.json"
    config_path = args.output_dir / "manifest.json"
    with (args.output_dir / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        config = {**manifest, "candidates": candidates}
        if config_path.is_file() and json.loads(config_path.read_text(encoding="utf-8")) != config:
            raise ValueError("Output directory contains a different POPE split, model, or settings")
        if destination.is_file():
            previous = json.loads(destination.read_text(encoding="utf-8"))
            if previous["state"] == "complete" and previous["paper_settings"] == paper_settings:
                previous["protocol"] = POPE_PROTOCOL
                for section in ("validation", "selected", "validation_selection_categories", "test"):
                    previous[section] = {POPE_PROTOCOL: previous[section][POPE_PROTOCOL]}
                return previous
        import torch

        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise SystemExit("Make physical GPU 3 the only visible CUDA device")
        write_report(config_path, config)
        write_report(destination, report)
        if wrapper is None:
            wrapper = build_model(args)
        validation = score_split(args, wrapper, splits["validation"], candidates, "validation")
        summary = summarize_pope(validation, (*candidates, *REFERENCE_NAMES))
        selected = choose_candidates(candidates, summary["macro_mean"])
        report.update(state="test", validation={POPE_PROTOCOL: summary},
                      selected={POPE_PROTOCOL: selected},
                      validation_selection_categories={POPE_PROTOCOL: CATEGORIES})
        write_report(destination, report)
        names = dict.fromkeys((*baseline.values(), *paper_settings.values(), *selected.values()))
        frozen = {name: candidates[name] for name in names if name in candidates}
        test = score_split(args, wrapper, splits["test"], frozen, "test")
        report["test"] = {POPE_PROTOCOL: summarize_pope(test, (*frozen, *REFERENCE_NAMES))}
        report["state"] = "complete"
        write_report(destination, report)
    return report


if __name__ == "__main__":
    outcome = run(parse_args())
    if outcome is not None:
        test = outcome["test"][POPE_PROTOCOL]["macro_mean"]
        selected = outcome["selected"][POPE_PROTOCOL]
        print(json.dumps({"protocol": POPE_PROTOCOL, "test": {method: test[name]
                          for method, name in selected.items()}}, indent=2))
