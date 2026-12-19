"""Evaluate POPE answer correctness and repeat the analysis on Yes replies."""

import argparse
import fcntl
import json
import re
from pathlib import Path

from caption_bank import generate_tokens
from sweep_caption import MODELS, PROJECT_ROOT, build_model, default_model_path
from report_io import write_report
from sweep_pope import (
    CATEGORIES,
    DETECTORS,
    PAPER_AUROC,
    POPE_PROMPT,
    POPE_PROTOCOL,
    choose_candidates,
    make_splits,
    summarize_pope,
)


DATA_ROOT = PROJECT_ROOT / "data/pope"
POPE_SPLIT = PROJECT_ROOT / "data/splits/pope_9173.json"
REFERENCE_NAMES = ("NLL", "Entropy")
# InsLen paper Table 11 reference (AUROC, AUPR) in random, popular, adversarial order.
PAPER_REFERENCE = {
    "llava-1.5-7b-hf": {
        "NLL": ((0.5899, 0.9107), (0.6551, 0.8899), (0.6829, 0.8647)),
        "Entropy": ((0.5671, 0.9097), (0.5019, 0.8570), (0.5086, 0.8032)),
    },
    "QwenVL3": {
        "NLL": ((0.6078, 0.9332), (0.5118, 0.9732), (0.5362, 0.8714)),
        "Entropy": ((0.7753, 0.9718), (0.7461, 0.9142), (0.6843, 0.9007)),
    },
    "llava-one-version1.5": {
        "NLL": ((0.7096, 0.9233), (0.7045, 0.9383), (0.6389, 0.9066)),
        "Entropy": ((0.5659, 0.8850), (0.6237, 0.8225), (0.6322, 0.8333)),
    },
}


def prepare_split(args):
    """Exclude the pilot images and check the recorded 96/280 image split."""
    saved = json.loads(POPE_SPLIT.read_text())
    published = (args.seed, args.val_images, args.test_images) == (9173, 96, 280)
    use_pilot = published or args.data_root.resolve() == DATA_ROOT.resolve()
    excluded = set(saved["excluded_pilot_images"]) if use_pilot else set()

    manifest, original = make_splits(
        args.data_root, args.val_images, args.test_images + len(excluded), args.seed
    )
    eligible = [image for images in manifest.values() for image in images if image not in excluded]
    images = {
        "validation": eligible[: args.val_images],
        "test": eligible[args.val_images : args.val_images + args.test_images],
    }
    all_rows = {
        category: original["validation"][category] + original["test"][category]
        for category in CATEGORIES
    }
    splits = {}
    for split, names in images.items():
        selected = set(names)
        splits[split] = {
            category: [row for row in rows if row["image"] in selected]
            for category, rows in all_rows.items()
        }
    if published:
        counts = {s: {k: len(v) for k, v in groups.items()} for s, groups in splits.items()}
        if images != saved["images"] or counts != saved["questions"]:
            raise ValueError("POPE image split or question counts differ from seed 9173")
    return images, splits, sorted(excluded)


def summarize_protocols(rows, candidates):
    """Apply both protocols to the same predictions, preserving category weights."""
    pooled = summarize_pope(rows, candidates)
    output = {POPE_PROTOCOL: pooled}
    affirmative = {k: [row for row in group if row["prediction"] == "yes"] for k, group in rows.items()}
    if all(affirmative.values()):
        diagnostic = summarize_pope(affirmative, candidates)
        for key, category in diagnostic["categories"].items():
            # Accuracy describes the original questions, eligible counts the Yes replies.
            category["questions"] = pooled["categories"][key]["questions"]
            category["accuracy"] = pooled["categories"][key]["accuracy"]
        output["yes-only"] = diagnostic
    return output


def select_protocols(candidates, summaries):
    """Select by validation AUROC, skipping undefined Yes-only diagnostics."""
    selected = {POPE_PROTOCOL: choose_candidates(candidates, summaries[POPE_PROTOCOL]["macro_mean"])}
    if "yes-only" in summaries:
        metrics = summaries["yes-only"]["macro_mean"]
        if all(metrics[name]["AUROC"] is not None for name in candidates):
            selected["yes-only"] = choose_candidates(candidates, metrics)
    return selected


def image_bootstrap(rows, images, selected, baseline, seed, draws=600):
    """Resample images jointly across categories, detectors and answer filters."""
    import numpy as np
    from false_premise_common import _weighted_auc_draws

    index = {image: i for i, image in enumerate(images)}
    n = len(images)
    weights = np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=draws)
    results = {}
    for protocol, choices in selected.items():
        names = set(choices.values()) | set(baseline.values())
        samples = {name: [] for name in names}
        for category in CATEGORIES:
            scored = [
                r
                for r in rows[category]
                if r["scores"] and (protocol == POPE_PROTOCOL or r["prediction"] == "yes")
            ]
            labels = np.array([r["prediction"] == r["label"] for r in scored], dtype=int)
            counts = weights[:, [index[r["image"]] for r in scored]]
            for name in names:
                if scored:
                    values = np.array([r["scores"][name] for r in scored])
                    auc = _weighted_auc_draws(labels, values, counts)
                else:
                    auc = np.full(draws, np.nan)
                samples[name].append(auc)

        # Keep draws where every category has both correct and incorrect answers.
        macro = {name: np.mean(values, axis=0) for name, values in samples.items()}
        results[protocol] = {}
        for detector, name in choices.items():
            scores = macro[name]
            delta = scores - macro[baseline[detector]]
            valid = np.isfinite(delta)
            results[protocol][detector] = {
                "valid_resamples": int(valid.sum()),
                "auroc_ci95": np.quantile(scores[valid], [0.025, 0.975]).tolist()
                if valid.any()
                else None,
                "paired_delta_ci95": np.quantile(delta[valid], [0.025, 0.975]).tolist()
                if valid.any()
                else None,
            }
    return {"images": n, "resamples": draws, "protocol": results}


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
    if [(row["image"], row["question"]) for row in rows] != keys[: len(rows)]:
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
            batch = keys[start : start + block_size]
            prompts = [POPE_PROMPT.format(question=question) for _, question in batch]
            paths = [str(args.data_root / "images" / image) for image, _ in batch]
            generated = generate(paths, prompts, prefix_limit)
            # A complete Yes is sufficient for the paper's contains-Yes rule.
            # Keep full greedy responses for every unresolved prefix.
            unresolved = [
                i
                for i, ids in enumerate(generated)
                if args.max_tokens > prefix_limit
                and len(ids) == prefix_limit
                and ids[-1] not in eos_ids
                and not affirmative_prefix(tokenizer, ids, eos_ids)
            ]
            if unresolved:
                full = generate(
                    [paths[i] for i in unresolved], [prompts[i] for i in unresolved], args.max_tokens
                )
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
        return {
            "NLL": float(log_probs[generated.ids[index]]),
            "Entropy": float(torch.special.xlogy(probs, probs).sum()),
        }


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
        for row in tqdm(answers[len(scores) :], desc=path.stem, mininterval=15):
            ids = row["generated_token_ids"]
            answer = tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
            prediction = parse_answer(answer)
            index = find_answer_token(tokenizer, ids, answer, prediction)
            values = {}
            if index is not None:
                image = str(args.data_root / "images" / row["image"])
                prompt = POPE_PROMPT.format(question=row["question"])
                with vision_cache(image):
                    generated = replay_image(wrapper, image, prompt, ids[: index + 1])
                values = {
                    name: value[0]
                    for name, value in score_candidates(
                        wrapper, generated, [(index, ids[index])], candidates
                    ).items()
                }
                values.update(uncertainty_scores(wrapper, generated, index))
                del generated
            record = {
                "image": row["image"],
                "question": row["question"],
                "answer": answer,
                "prediction": prediction,
                "answer_index": index,
                "scores": values,
            }
            append_row(handle, record)
            scores.append(record)
    lookup = {(row["image"], row["question"]): row for row in scores}
    return {
        category: [{**row, **lookup[(row["image"], row["text"])]} for row in records]
        for category, records in rows.items()
    }


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lvlm", required=True, choices=MODELS)
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--output-dir", "--output", type=Path)
    parser.add_argument("--val-images", type=int, default=96)
    parser.add_argument("--test-images", type=int, default=280)
    parser.add_argument("--seed", type=int, default=9173)
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args(argv)
    if min(args.val_images, args.test_images, args.max_tokens, args.batch_size) < 1:
        parser.error("Image, token and batch counts must be positive")
    args.model_path = args.model_path or default_model_path(args.lvlm)
    args.output_dir = args.output_dir or PROJECT_ROOT / "results/reproduction_9173/pope" / args.lvlm
    return args


def run(args, wrapper=None):
    images, splits, excluded = prepare_split(args)
    manifest = {
        "model": args.lvlm,
        "model_path": str(Path(args.model_path).resolve()),
        "data_root": str(args.data_root.resolve()),
        "seed": args.seed,
        "generation": {
            "prompt": POPE_PROMPT,
            "decoding": "greedy",
            "max_tokens": args.max_tokens,
            "batch_size": args.batch_size,
        },
        "images": images,
        "excluded_pilot_images": excluded,
        "questions": {
            part: {category: len(rows) for category, rows in by_category.items()}
            for part, by_category in splits.items()
        },
    }
    if args.preflight_only:
        print(json.dumps({**manifest, "protocol": POPE_PROTOCOL}, indent=2))
        return

    from reproduction_grid import reproduction_grid

    candidates = reproduction_grid(args.lvlm, "POPE")
    baseline = {
        detector: next(name for name, config in candidates.items() if config["detector"] == detector)
        for detector in DETECTORS
    }
    paper_settings = {
        "InsLen": "InsLen/paper_equations",
        "GLSIM": "GLSIM/original_equations",
        "SVAR": "SVAR/5-18/emitted",
    }
    paper_reference = {
        method: {
            category: {"AUROC": auroc, "AUPR": aupr}
            for category, (auroc, aupr) in zip(CATEGORIES, scores, strict=True)
        }
        for method, scores in PAPER_REFERENCE[args.lvlm].items()
    }
    report = {
        **manifest,
        "state": "validation",
        "candidates": candidates,
        "protocol": POPE_PROTOCOL,
        "paper_auroc": PAPER_AUROC[args.lvlm],
        "baseline": baseline,
        "paper_settings": paper_settings,
        "positive_label": "correct generated answer",
        "paper_reference_by_category": paper_reference,
        "answer_capture": "Affirmative generation may stop after a complete Yes in the first 8 tokens; scoring replays through the selected answer token.",
    }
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
                return previous
        import torch

        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise SystemExit("Expose one CUDA device for inference")
        write_report(config_path, config)
        write_report(destination, report)
        if wrapper is None:
            wrapper = build_model(args)
        validation = score_split(args, wrapper, splits["validation"], candidates, "validation")
        summary = summarize_protocols(validation, (*candidates, *REFERENCE_NAMES))
        selected = select_protocols(candidates, summary)
        report.update(
            state="test",
            validation=summary,
            selected=selected,
            validation_selection_categories={key: CATEGORIES for key in selected},
        )
        write_report(destination, report)
        # Score the union on every answer so Table 9 can also filter without retuning.
        choices = [name for settings in selected.values() for name in settings.values()]
        names = dict.fromkeys((*baseline.values(), *paper_settings.values(), *choices))
        frozen = {name: candidates[name] for name in names if name in candidates}
        test = score_split(args, wrapper, splits["test"], frozen, "test")
        report["test"] = summarize_protocols(test, (*frozen, *REFERENCE_NAMES))
        intervals = image_bootstrap(test, images["test"], selected, baseline, args.seed)
        write_report(args.output_dir / "image_bootstrap.json", intervals)
        report["state"] = "complete"
        write_report(destination, report)
    return report


if __name__ == "__main__":
    outcome = run(parse_args())
    if outcome is not None:
        test = outcome["test"][POPE_PROTOCOL]["macro_mean"]
        selected = outcome["selected"][POPE_PROTOCOL]
        print(
            json.dumps(
                {
                    "protocol": POPE_PROTOCOL,
                    "test": {method: test[name] for method, name in selected.items()},
                },
                indent=2,
            )
        )
