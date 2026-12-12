"""Run the captioning pilot and provide shared utilities for reproduction.

The CLI samples disjoint MSCOCO and Objects365 image subsets, generates one
caption per image, and aligns CHAIR mentions to exact generated token IDs.
It writes split manifests, per-mention scores, and held-out results for the
baseline and the validation-AUROC selection of each detector.
The full-length replay runner and false-premise runners also import this
module's model loader or caption evaluation utilities.
"""

import argparse
import json
import os
import random
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
INSLEN_ROOT = PROJECT_ROOT / "external" / "InsLen"
MODELS = ("llava-1.5-7b-hf", "QwenVL3", "llava-one-version1.5")
DATASETS = ("MSCOCO", "Objects365")
DETECTORS = ("InsLen", "GLSIM", "SVAR")
CHECKPOINTS = {
    "llava-1.5-7b-hf": "llava-hf",
    "QwenVL3": "Qwen/Qwen3-VL-8B-Instruct",
    "llava-one-version1.5": "LLaVA-OneVision-1.5-8B-Instruct",
}
PAPER_AUROC = {
    "MSCOCO": ((86.93, 83.24, 73.97), (81.02, 73.32, 75.36), (82.41, 68.03, 73.08)),
    "Objects365": ((76.32, 72.16, 68.18), (77.44, 69.33, 70.84), (72.66, 67.56, 67.86)),
}


def default_model_path(model_key):
    if model_key == "llava-one-version1.5":
        return PROJECT_ROOT / "models" / CHECKPOINTS[model_key]
    return PROJECT_ROOT.parent / "nas_data2/LLM_weight/vlm" / CHECKPOINTS[model_key]


def build_model(args):
    """Load the requested local checkpoint through its existing adapter."""
    if str(INSLEN_ROOT) not in sys.path:
        sys.path.insert(0, str(INSLEN_ROOT))
    from lvlm import LVLM_MAP

    path = Path(args.model_path).resolve()
    if not (path / "config.json").is_file():
        raise FileNotFoundError(f"Model config not found in checkpoint {path}")
    args.model_path = str(path)
    if args.lvlm == "QwenVL3":
        from evaluate_qwen import register_qwen

        register_qwen()
    return LVLM_MAP[args.lvlm](args)


def _dataset_inputs(dataset):
    import yaml

    config = yaml.safe_load((INSLEN_ROOT / "config" / "datasets.yaml").read_text())["datasets"][dataset]
    image_dir, annotations = (
        INSLEN_ROOT / os.path.expandvars(config[key]) for key in ("val_dir", "annotation")
    )
    with annotations.open(encoding="utf-8") as handle:
        records = [json.loads(line) for line in handle] if dataset == "MSCOCO" else json.load(handle)["images"]
    return image_dir, records


def split_dataset(dataset, seed, val_size, test_size):
    image_dir, records = _dataset_inputs(dataset)
    by_id = {}
    for row in records:
        previous = by_id.setdefault(row["image_id"], row["image"])
        if previous != row["image"]:
            raise ValueError(f"{dataset} image {row['image_id']} has inconsistent filenames")
    if val_size + test_size > len(by_id):
        raise ValueError(f"{dataset} has {len(by_id)} unique images")
    ids = sorted(by_id)
    random.Random(seed).shuffle(ids)
    splits = {
        name: [{"image_id": image_id, "image": by_id[image_id]} for image_id in group]
        for name, group in (("validation", ids[:val_size]), ("test", ids[val_size:val_size + test_size]))
    }
    missing = [str(image_dir / row["image"]) for rows in splits.values() for row in rows
               if not (image_dir / row["image"]).is_file()]
    if missing:
        raise FileNotFoundError(f"{dataset}: {len(missing)} sampled images missing, including {missing[0]}")
    return image_dir, splits


def _coco_terms(evaluator, tokens):
    from util.chair import singularize

    # Align CHAIR's normalized phrases with their original caption positions.
    words = [singularize(word) for word in tokens]
    normalized = []
    i = 0
    while i < len(words):
        phrase = " ".join(words[i:i + 2])
        if i + 1 < len(words) and phrase in evaluator.double_word_dict:
            mapped = evaluator.double_word_dict[phrase]
            position = i + (mapped == words[i + 1] and mapped != words[i])
            normalized.append((mapped, position))
            i += 2
        else:
            normalized.append((words[i], i))
            i += 1
    present_words = {word for word, _ in normalized}
    if {"toilet", "seat"} <= present_words:
        normalized = [(word, i) for word, i in normalized if word != "seat"]
    object_words = set(evaluator.mscoco_objects)
    return [(word, evaluator.inverse_synonym_dict[word], i) for word, i in normalized if word in object_words]


def _token_positions(tokenizer, ids, answer, tokens):
    # NLTK preserves the caption words except for the conventional quote aliases.
    offsets = []
    cursor = 0
    lower = answer.lower()
    if len(lower) != len(answer):
        return {}, "lowercasing changed the number of characters"
    for token in tokens:
        position = lower.find(token, cursor)
        if token in ("``", "''"):
            quote = lower.find('"', cursor)
            if quote >= 0 and (position < 0 or quote < position):
                position, token = quote, '"'
        if position < 0:
            return {}, f"caption token could not be aligned: {token!r}"
        offsets.append(position)
        cursor = position + len(token)

    by_word = {}
    word_idx = 0
    previous = ""
    for i in range(len(ids)):
        current = tokenizer.decode(ids[:i + 1], skip_special_tokens=True, clean_up_tokenization_spaces=False)
        stable = previous.rstrip("\N{REPLACEMENT CHARACTER}")
        if not current.startswith(stable):
            return {}, "tokenizer prefix changed while decoding"
        while word_idx < len(offsets) and offsets[word_idx] < len(current.rstrip("\N{REPLACEMENT CHARACTER}")):
            by_word[word_idx] = i
            word_idx += 1
        if word_idx == len(offsets):
            break
        previous = current
    return by_word, None


def align_mentions(dataset, evaluator, image_id, tokenizer, generation):
    """Map each retained CHAIR mention to the first token of its caption occurrence."""
    import nltk

    tokens = nltk.word_tokenize(generation.answer.lower())
    if dataset == "MSCOCO":
        terms = _coco_terms(evaluator, tokens)
    else:
        words, canonical, indices, _ = evaluator.caption_to_words(generation.answer)
        terms = list(zip(words, canonical, indices))
    if not terms:
        return [], 0, None
    positions, error = _token_positions(tokenizer, generation.ids, generation.answer, tokens)
    ground_truth = evaluator.imid_to_objects[image_id]
    mentions = []
    seen = set()
    unaligned = 0
    for word, canonical, word_index in terms:
        if word in seen:
            continue
        response_index = positions.get(word_index)
        if response_index is None:
            unaligned += 1
        else:
            seen.add(word)
            mentions.append({
                "word": word, "canonical": canonical, "response_index": response_index,
                "token_id": generation.ids[response_index], "truthful": canonical in ground_truth,
            })
    return mentions, unaligned, error


def _bootstrap_auroc(labels, scores, image_indices, n_images, seed):
    import numpy as np
    from sklearn.metrics import roc_auc_score

    if len(set(labels)) < 2:
        return None
    generator = np.random.default_rng(seed)
    labels = np.asarray(labels)
    image_indices = np.asarray(image_indices)
    replicates = []
    for _ in range(400):
        sampled = generator.integers(n_images, size=n_images)
        weights = np.bincount(sampled, minlength=n_images)[image_indices]
        if weights[labels].sum() and weights[~labels].sum():
            replicates.append(roc_auc_score(labels, scores, sample_weight=weights))
    return np.quantile(replicates, (0.025, 0.975)).tolist() if replicates else None


def score_split(args, dataset, split, rows, image_dir, evaluator, wrapper, prompt, candidates, output):
    from PIL import Image
    from sklearn.metrics import average_precision_score, roc_auc_score
    from sweep_common import generate_image, score_candidates
    from evaluate import fix_seed

    labels = []
    image_indices = []
    scores = {name: [] for name in candidates}
    total_unaligned = 0
    with (output / f"{split}.jsonl").open("x", encoding="utf-8") as log:
        for i, row in enumerate(rows, start=1):
            # This keeps sampled output independent of candidate count and ordering.
            image_seed = int(row["image_id"]) if str(row["image_id"]).isdigit() else i
            fix_seed((args.seed * 1_000_003 + image_seed) % (2 ** 32))
            with Image.open(image_dir / row["image"]) as image:
                response = generate_image(
                    wrapper, image.convert("RGB"), prompt, max_tokens=args.max_tokens,
                    decoding=args.decoding, temperature=args.inference_temp,
                )
            mentions, n_unaligned, error = align_mentions(
                dataset, evaluator, row["image_id"], wrapper.processor.tokenizer, response,
            )
            values = score_candidates(wrapper, response,
                                      [(m["response_index"], m["token_id"]) for m in mentions], candidates)
            labels.extend(m["truthful"] for m in mentions)
            image_indices.extend([i - 1] * len(mentions))
            total_unaligned += n_unaligned
            for name, vector in values.items():
                scores[name].extend(vector)
            log.write(json.dumps({
                **row, "caption": response.answer, "mentions": mentions,
                "unaligned": n_unaligned, "alignment_error": error, "scores": values,
            }, allow_nan=False) + "\n")
            log.flush()
            del response
            if i == 1 or i % 8 == 0 or i == len(rows):
                print(f"{dataset} {split}: {i}/{len(rows)} images, {len(labels)} scored mentions", flush=True)
    metrics = {}
    both_classes = len(set(labels)) == 2
    for name, vector in scores.items():
        metrics[name] = {
            "auroc": float(roc_auc_score(labels, vector)) if both_classes else None,
            "aupr": float(average_precision_score(labels, vector)) if both_classes else None,
        }
        if split == "test":
            metrics[name]["auroc_ci95_image_bootstrap"] = _bootstrap_auroc(
                labels, vector, image_indices, len(rows), args.seed,
            )
    return {
        "images": len(rows), "truthful_mentions": sum(labels), "hallucinated_mentions": len(labels) - sum(labels),
        "unaligned_mentions": total_unaligned, "metrics": metrics,
    }


def _write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lvlm", choices=MODELS, default=MODELS[0])
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--dataset", choices=(*DATASETS, "both"), default="both")
    parser.add_argument("--val-images", type=int, default=96)
    parser.add_argument("--test-images", type=int, default=128)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--decoding", choices=("greedy", "sample"))
    parser.add_argument("--inference-temp", type=float, default=0.1)
    parser.add_argument("--prompt", choices=("paper", "official"), default="official")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--split-only", action="store_true")
    args = parser.parse_args()
    if min(args.val_images, args.test_images, args.max_tokens) < 1 or args.seed < 0:
        parser.error("image and token counts must be positive and seed must be nonnegative")
    if args.inference_temp <= 0:
        parser.error("temperature must be positive")
    if args.model_path is None:
        args.model_path = default_model_path(args.lvlm)
    args.decoding = args.decoding or ("sample" if args.lvlm == MODELS[0] else "greedy")
    return args


def main(args=None, model=None):
    if args is None:
        args = parse_args()
    datasets = DATASETS if args.dataset == "both" else (args.dataset,)
    partitions = {dataset: split_dataset(dataset, args.seed, args.val_images, args.test_images)
                  for dataset in datasets}
    args.output_dir.mkdir(parents=True)
    if args.split_only:
        for dataset, (_, splits) in partitions.items():
            _write_json(args.output_dir / f"{dataset}.json", splits)
        return
    if model is None:
        model = build_model(args)
    if str(INSLEN_ROOT) not in sys.path:
        sys.path.insert(0, str(INSLEN_ROOT))
    from evaluate import build_dataset
    from sweep_common import detector_candidates

    candidates = detector_candidates(args.lvlm)
    settings = {
        key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()
    }
    settings["image_processor_size"] = model.processor.image_processor.size
    _write_json(args.output_dir / "settings.json", settings)
    all_summaries = {}
    for dataset, (image_dir, splits) in partitions.items():
        args.dataset = dataset
        _, _, evaluator, official_prompt = build_dataset(args)
        prompt = official_prompt if args.prompt == "official" else "Please describe the image in detail."
        output = args.output_dir / dataset
        output.mkdir()
        _write_json(output / "split.json", splits)
        _write_json(output / "candidates.json", candidates)
        validation = score_split(args, dataset, "validation", splits["validation"], image_dir, evaluator,
                                 model, prompt, candidates, output)
        _write_json(output / "validation.json", validation)
        selected = {}
        baseline = {}
        for detector in DETECTORS:
            names = [name for name, config in candidates.items() if config["detector"] == detector]
            baseline[detector] = names[0]
            available = [name for name in names if validation["metrics"][name]["auroc"] is not None]
            if available:
                selected[detector] = max(available, key=lambda name: validation["metrics"][name]["auroc"])
        if not selected:
            raise ValueError(f"{dataset} validation needs both truthful and hallucinated mentions")
        _write_json(output / "selections.json", {
            "prompt_text": prompt, "selection_metric": "validation AUROC", "selected": selected, "baseline": baseline,
        })
        test_candidates = {name: candidates[name] for name in dict.fromkeys((*selected.values(), *baseline.values()))}
        test = score_split(args, dataset, "test", splits["test"], image_dir, evaluator,
                           model, prompt, test_candidates, output)
        summary = {
            "prompt_text": prompt, "validation": validation, "test": test,
            "selected": selected, "baseline": baseline,
            "paper_auroc_percent": dict(zip(DETECTORS, PAPER_AUROC[dataset][MODELS.index(args.lvlm)])),
        }
        _write_json(output / "summary.json", summary)
        all_summaries[dataset] = summary
        for detector, name in selected.items():
            print(f"{dataset} {detector}: held-out {test['metrics'][name]} ({name})", flush=True)
        _write_json(args.output_dir / "summary.json", all_summaries)
    return all_summaries


if __name__ == "__main__":
    main()
