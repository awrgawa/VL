"""Select caption images and cache the generated token IDs for scoring."""

import argparse
import gzip
import hashlib
import json
import os
import random
import time
from pathlib import Path

from sweep_caption import (
    DATASETS,
    MODELS,
    PROJECT_ROOT,
    _dataset_inputs,
    build_model,
    default_model_path,
)


PAPER_PROMPT = "Please describe the image in detail."
CAPTION_SPLIT = PROJECT_ROOT / "data/splits/caption_9173.json"
LLAVA_TOKENS = CAPTION_SPLIT.with_name("llava_caption_ids.json.gz")
TOKEN_SHA256 = "3d3b3f950edfe65bb13f2c1f56eac31d933d25b7b656484680fba5a329fa1848"


def archived_tokens(manifest, dataset):
    """Reuse LLaVA's greedy captions only for the exact published task."""
    reference = json.loads(CAPTION_SPLIT.read_text())
    if any(manifest[k] != reference[k] for k in ("prompt", "max_new_tokens")):
        return None
    original = reference["datasets"][dataset]
    if any(manifest["datasets"][dataset][k] != original[k] for k in ("validation", "test")):
        return None
    raw = LLAVA_TOKENS.read_bytes()
    if hashlib.sha256(raw).hexdigest() != TOKEN_SHA256:
        raise ValueError(f"LLaVA token checksum mismatch: {LLAVA_TOKENS}")
    return json.loads(gzip.decompress(raw))[dataset]


def read_jsonl(path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def prepare_manifest(seed, val_images, test_images):
    """Recreate the seed-0 caption pool and exclude the 64-image pilot."""
    manifest = {"seed": seed, "prompt": PAPER_PROMPT, "max_new_tokens": 512, "datasets": {}}
    for dataset in DATASETS:
        image_dir, rows = _dataset_inputs(dataset)
        by_id = {row["image_id"]: row["image"] for row in rows}
        pilot = sorted(by_id)
        random.Random(603).shuffle(pilot)
        pool = random.Random(0).sample(rows, 5000)
        ids = sorted({row["image_id"] for row in pool} - set(pilot[:64]))
        if val_images + test_images > len(ids):
            raise ValueError(f"Only {len(ids)} eligible images in {dataset}")
        random.Random(seed).shuffle(ids)
        splits = {}
        for split, ids_for_split in (
            ("validation", ids[:val_images]),
            ("test", ids[val_images : val_images + test_images]),
        ):
            splits[split] = [dict(image_id=i, image=by_id[i]) for i in ids_for_split]
            for row in splits[split]:
                if not (image_dir / row["image"]).is_file():
                    raise FileNotFoundError(image_dir / row["image"])
        # Keep the project's data symlinks instead of resolving them to host paths.
        manifest["datasets"][dataset] = {"image_dir": os.path.relpath(image_dir, PROJECT_ROOT), **splits}
    return manifest


def generate_tokens(wrapper, images, questions, max_tokens, *, logits_processor=None):
    """Left-pad prompts for generation and return each response through its first EOS."""
    import torch
    from reuse_vision import deduplicate_vision
    from torch.nn.functional import pad

    if not images or len(images) != len(questions):
        raise ValueError("Pass one question per image")
    with torch.inference_mode():
        examples = [wrapper._build_inputs(image, question) for image, question in zip(images, questions)]
        if any(examples[0].keys() != row.keys() for row in examples):
            raise ValueError("Processor outputs differ within the batch")
        width = max(row["input_ids"].shape[-1] for row in examples)
        tokenizer = wrapper.processor.tokenizer
        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        if pad_id is None:
            raise ValueError("Model tokenizer supplies neither PAD nor EOS")
        values = {}
        for key in examples[0]:
            tensors = [row[key] for row in examples]
            if key in {"input_ids", "attention_mask", "token_type_ids", "mm_token_type_ids"}:
                fill = pad_id if key == "input_ids" else 0
                tensors = [pad(tensor, (width - tensor.shape[-1], 0), value=fill) for tensor in tensors]
            values[key] = torch.cat(tensors, dim=0)
        sampling = {"logits_processor": logits_processor} if logits_processor is not None else {}
        with deduplicate_vision(wrapper, images):
            outputs = wrapper.model.generate(
                **values,
                do_sample=False,
                num_beams=1,
                max_new_tokens=max_tokens,
                pad_token_id=pad_id,
                return_dict_in_generate=False,
                output_hidden_states=False,
                output_attentions=False,
                **sampling,
            )
    eos = wrapper.model.generation_config.eos_token_id
    eos_ids = {eos} if isinstance(eos, int) else set(eos or ())
    generated = []
    for row in outputs[:, width:].tolist():
        end = next((i + 1 for i, token in enumerate(row) if token in eos_ids), len(row))
        generated.append(row[:end])
    return generated


def run_bank(args, manifest, wrapper=None):
    """Resume each token file at its last saved image in manifest order."""
    import torch
    from replay_generation import attention_backend

    if wrapper is None:
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise SystemExit("Expose one CUDA device for inference")
        wrapper = build_model(args)
    args.output.mkdir(parents=True, exist_ok=True)
    for dataset, partition in manifest["datasets"].items():
        for split in getattr(args, "only_splits", ("validation", "test")):
            path = args.output / f"{dataset}_{split}.jsonl"
            rows = partition[split]
            saved = read_jsonl(path) if path.is_file() else []
            if [row["image_id"] for row in saved] != [row["image_id"] for row in rows[: len(saved)]]:
                raise ValueError(f"Existing bank does not match {dataset} {split} manifest")
            started = time.monotonic()
            with path.open("a", encoding="utf-8") as handle, attention_backend(wrapper, "sdpa"):
                start = len(saved)
                limit = args.batch_size
                while start < len(rows):
                    batch = rows[start : start + limit]
                    images = [str(PROJECT_ROOT / partition["image_dir"] / row["image"]) for row in batch]
                    try:
                        tokens = generate_tokens(
                            wrapper,
                            images,
                            [manifest["prompt"]] * len(batch),
                            manifest["max_new_tokens"],
                        )
                    except torch.OutOfMemoryError:
                        if len(batch) == 1:
                            raise
                        limit = max(1, len(batch) // 2)
                        print(
                            f"{dataset} {split}: retrying row {start + 1} with batch size {limit}",
                            flush=True,
                        )
                        continue
                    for row, ids in zip(batch, tokens):
                        handle.write(json.dumps({**row, "generated_token_ids": ids}) + "\n")
                    handle.flush()
                    n = start + len(batch)
                    if start == len(saved) or n % (args.batch_size * 4) == 0 or n == len(rows):
                        print(
                            f"{args.lvlm} {dataset} {split} {n}/{len(rows)} "
                            f"in {time.monotonic() - started:.1f}s",
                            flush=True,
                        )
                    start = n
    return wrapper


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=9173)
    parser.add_argument("--val-images", type=int, default=128)
    parser.add_argument("--test-images", type=int, default=256)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--lvlm", choices=MODELS)
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if min(args.val_images, args.test_images, args.batch_size) < 1:
        parser.error("Image and batch counts must be positive")
    if args.prepare:
        manifest = prepare_manifest(args.seed, args.val_images, args.test_images)
        args.manifest.parent.mkdir(parents=True, exist_ok=True)
        with args.manifest.open("x", encoding="utf-8") as handle:
            json.dump(manifest, handle, indent=2)
        return
    if not args.lvlm or not args.output:
        parser.error("--lvlm and --output are required for generation")
    args.model_path = args.model_path or default_model_path(args.lvlm)
    run_bank(args, json.loads(args.manifest.read_text()))


if __name__ == "__main__":
    main()
