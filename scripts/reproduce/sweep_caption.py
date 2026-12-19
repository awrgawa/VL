"""Load model adapters and evaluate detector settings on caption mentions."""

import json
import os
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
INSLEN_ROOT = PROJECT_ROOT / "external" / "InsLen"
MODELS = ("llava-1.5-7b-hf", "QwenVL3", "llava-one-version1.5")
DATASETS = ("MSCOCO", "Objects365")
DETECTORS = ("InsLen", "GLSIM", "SVAR")
CHECKPOINTS = {
    "llava-1.5-7b-hf": "llava-1.5-7b-hf",
    "QwenVL3": "Qwen3-VL-8B-Instruct",
    "llava-one-version1.5": "LLaVA-OneVision-1.5-8B-Instruct",
}
PAPER_AUROC = {
    "MSCOCO": ((86.93, 83.24, 73.97), (81.02, 73.32, 75.36), (82.41, 68.03, 73.08)),
    "Objects365": ((76.32, 72.16, 68.18), (77.44, 69.33, 70.84), (72.66, 67.56, 67.86)),
}


def default_model_path(model_key):
    return PROJECT_ROOT / "models" / CHECKPOINTS[model_key]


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
        records = (
            [json.loads(line) for line in handle] if dataset == "MSCOCO" else json.load(handle)["images"]
        )
    return image_dir, records


def _coco_terms(evaluator, tokens):
    from util.chair import singularize

    # Align CHAIR's normalized phrases with their original caption positions.
    words = [singularize(word) for word in tokens]
    normalized = []
    i = 0
    while i < len(words):
        phrase = " ".join(words[i : i + 2])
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
    return [
        (word, evaluator.inverse_synonym_dict[word], i) for word, i in normalized if word in object_words
    ]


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
        current = tokenizer.decode(
            ids[: i + 1], skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        stable = previous.rstrip("\N{REPLACEMENT CHARACTER}")
        if not current.startswith(stable):
            return {}, "tokenizer prefix changed while decoding"
        while word_idx < len(offsets) and offsets[word_idx] < len(
            current.rstrip("\N{REPLACEMENT CHARACTER}")
        ):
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
            mentions.append(
                {
                    "word": word,
                    "canonical": canonical,
                    "response_index": response_index,
                    "token_id": generation.ids[response_index],
                    "truthful": canonical in ground_truth,
                }
            )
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
