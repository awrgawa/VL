"""Prepare caption reproduction splits and cache generated token IDs.

The CLI's --prepare mode writes the MSCOCO and Objects365 image manifest.
Eligible images have archived LLaVA captions and exclude the earlier pilot.
The manifest fixes the prompt, generation limit, and disjoint validation and
test sets. reproduce_caption.py reads the archive for LLaVA and calls
run_bank to create resumable token JSONL files for the other backbones.
generate_tokens also serves the POPE and natural false-premise runners.
"""

import argparse
import json
import random
import time
from pathlib import Path

from sweep_caption import DATASETS, MODELS, PROJECT_ROOT, _dataset_inputs, build_model, default_model_path


PAPER_PROMPT = "Please describe the image in detail."
ARCHIVE = PROJECT_ROOT / "results/launches/inslen_layers_24_32_22_20261023"
PILOT = PROJECT_ROOT / "results/subsets/caption_llava15_s603_v24_t40"


def archive(dataset):
    return ARCHIVE / ("mscoco_seed0" if dataset == "MSCOCO" else "objects365_seed0") / "predictions.jsonl"


def read_jsonl(path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def prepare_manifest(seed, val_images, test_images):
    manifest = {"seed": seed, "prompt": PAPER_PROMPT, "max_new_tokens": 512, "datasets": {}}
    for dataset in DATASETS:
        image_dir, rows = _dataset_inputs(dataset)
        by_id = {row["image_id"]: row["image"] for row in rows}
        previous = json.loads((PILOT / dataset / "split.json").read_text())
        excluded = {row["image_id"] for partition in previous.values() for row in partition}
        # All models can use the same sample. The eligible archive was drawn
        # before detector scoring and contributes IDs, filenames and raw tokens.
        ids = sorted({row["image_id"] for row in read_jsonl(archive(dataset))} - excluded)
        if val_images + test_images > len(ids):
            raise ValueError(f"Only {len(ids)} eligible images in {dataset}")
        random.Random(seed).shuffle(ids)
        splits = {}
        for split, ids_for_split in (("validation", ids[:val_images]),
                                     ("test", ids[val_images:val_images + test_images])):
            splits[split] = [dict(image_id=i, image=by_id[i]) for i in ids_for_split]
            for row in splits[split]:
                if not (image_dir / row["image"]).is_file():
                    raise FileNotFoundError(image_dir / row["image"])
        manifest["datasets"][dataset] = {"image_dir": str(image_dir.resolve()), **splits}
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
                **values, do_sample=False, num_beams=1, max_new_tokens=max_tokens,
                pad_token_id=pad_id, return_dict_in_generate=False,
                output_hidden_states=False, output_attentions=False, **sampling,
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
            raise SystemExit("Make physical GPU 3 the only visible CUDA device")
        wrapper = build_model(args)
    args.output.mkdir(parents=True, exist_ok=True)
    for dataset, partition in manifest["datasets"].items():
        for split in getattr(args, "only_splits", ("validation", "test")):
            path = args.output / f"{dataset}_{split}.jsonl"
            rows = partition[split]
            saved = read_jsonl(path) if path.is_file() else []
            if [row["image_id"] for row in saved] != [row["image_id"] for row in rows[:len(saved)]]:
                raise ValueError(f"Existing bank does not match {dataset} {split} manifest")
            started = time.monotonic()
            with path.open("a", encoding="utf-8") as handle, attention_backend(wrapper, "sdpa"):
                start = len(saved)
                limit = args.batch_size
                while start < len(rows):
                    batch = rows[start:start + limit]
                    images = [str(Path(partition["image_dir"]) / row["image"]) for row in batch]
                    try:
                        tokens = generate_tokens(wrapper, images, [manifest["prompt"]] * len(batch),
                                                 manifest["max_new_tokens"])
                    except torch.OutOfMemoryError:
                        if len(batch) == 1:
                            raise
                        limit = max(1, len(batch) // 2)
                        print(f"{dataset} {split}: retrying row {start + 1} with batch size {limit}", flush=True)
                        continue
                    for row, ids in zip(batch, tokens):
                        handle.write(json.dumps({**row, "generated_token_ids": ids}) + "\n")
                    handle.flush()
                    n = start + len(batch)
                    if start == len(saved) or n % (args.batch_size * 4) == 0 or n == len(rows):
                        print(f"{args.lvlm} {dataset} {split} {n}/{len(rows)} "
                              f"in {time.monotonic() - started:.1f}s", flush=True)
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
