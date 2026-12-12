"""Reproduce MSCOCO and Objects365 captioning results from a frozen token bank.

Run this CLI with the manifest from caption_bank.py. LLaVA uses archived
answer IDs. The other backbones generate and cache answers to the manifest
prompt. Causal replay supplies the predictor and emitted states for CHAIR
object mentions, so a detector sweep can share the same generated captions.

Validation AUROC selects settings per detector. The held-out split scores
the selected, baseline, and paper configurations. Outputs include resumable
per-image scores, the selection record, and image-bootstrap intervals.
The optional Qwen InsLen follow-up selects using two fixed validation halves.
"""

import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import torch

from caption_bank import archive, read_jsonl, run_bank
from replay_generation import replay_image
from reproduction_grid import qwen_inslen_calibration_grid, reproduction_grid
from sweep_caption import (
    DATASETS, DETECTORS, MODELS, PAPER_AUROC, _bootstrap_auroc, _write_json,
    align_mentions, build_model, default_model_path,
)
from sweep_common import score_candidates


def get_tokens(args, model, manifest, dataset, split):
    partition = manifest["datasets"][dataset]
    rows = partition[split]
    if args.lvlm == MODELS[0]:
        tokens = {row["image_id"]: row for row in read_jsonl(archive(dataset))}
        return [tokens[row["image_id"]] for row in rows]
    bank_dir = args.bank_dir / args.lvlm
    bank_manifest = {**manifest, "datasets": {dataset: {**partition,
        "validation": rows if split == "validation" else [], "test": rows if split == "test" else []}}}
    bank_args = SimpleNamespace(lvlm=args.lvlm, output=bank_dir, batch_size=args.batch_size,
                                only_splits=(split,))
    run_bank(bank_args, bank_manifest, model)
    return read_jsonl(bank_dir / f"{dataset}_{split}.jsonl")


def score_bank(model, manifest, dataset, evaluator, rows, candidates, destination):
    """Replay each caption once and reuse its aligned mention states across candidates."""
    partition = manifest["datasets"][dataset]
    folder = Path(partition["image_dir"])
    previous = read_jsonl(destination) if destination.is_file() else []
    if [row["image_id"] for row in previous] != [row["image_id"] for row in rows[:len(previous)]]:
        raise ValueError(f"Existing scores do not match manifest prefix: {destination}")
    if previous and set(previous[0]["scores"]) != set(candidates):
        raise ValueError(f"Existing candidates differ: {destination}")
    start = time.monotonic()
    with destination.open("a", encoding="utf-8") as handle:
        for count, row in enumerate(rows[len(previous):], start=len(previous) + 1):
            generation = replay_image(model, str(folder / row["image"]), manifest["prompt"],
                                      row["generated_token_ids"])
            labels, unaligned, alignment_error = align_mentions(
                dataset, evaluator, row["image_id"], model.processor.tokenizer, generation,
            )
            scores = score_candidates(model, generation,
                                      [(m["response_index"], m["token_id"]) for m in labels], candidates)
            result = dict(image=row["image"], image_id=row["image_id"], caption=generation.answer,
                          mentions=labels, unaligned=unaligned, alignment_error=alignment_error, scores=scores,
                          response_tokens=len(generation.ids))
            handle.write(json.dumps(result, allow_nan=False, ensure_ascii=False) + "\n")
            handle.flush()
            del generation
            if count == len(previous) + 1 or count % 16 == 0 or count == len(rows):
                print(f"{dataset} {destination.stem} replay {count}/{len(rows)} "
                      f"({time.monotonic() - start:.1f}s)", flush=True)
    return read_jsonl(destination)


def metrics(rows, candidates, bootstrap_seed=None):
    from sklearn.metrics import average_precision_score, roc_auc_score

    truths = [mention["truthful"] for row in rows for mention in row["mentions"]]
    image_indices = [index for index, row in enumerate(rows) for _ in row["mentions"]]
    if len(set(truths)) != 2:
        raise ValueError("AUROC requires both truthful and hallucinated mentions")
    results = {}
    for name in candidates:
        values = [score for row in rows for score in row["scores"][name]]
        result = {"auroc": float(roc_auc_score(truths, values)),
                  "aupr": float(average_precision_score(truths, values))}
        if bootstrap_seed is not None:
            result["auroc_ci95_image_bootstrap"] = _bootstrap_auroc(
                truths, values, image_indices, len(rows), bootstrap_seed,
            )
        results[name] = result
    return {"images": len(rows), "truthful_mentions": sum(truths),
            "hallucinated_mentions": len(truths) - sum(truths),
            "unaligned_mentions": sum(row["unaligned"] for row in rows),
            "at_token_limit": sum(row["response_tokens"] == 512 for row in rows),
            "metrics": results}


def main(args=None, model=None):
    if args is None:
        args = parse_args()
    manifest = json.loads(args.manifest.read_text())
    datasets = DATASETS if args.dataset == "both" else (args.dataset,)
    if model is None:
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise SystemExit("Make physical GPU 3 the only visible CUDA device")
        model = build_model(args)
    from evaluate import build_dataset

    calibrate = getattr(args, "qwen_inslen_calibration", False)
    methods = ("InsLen",) if calibrate else DETECTORS
    for dataset in datasets:
        out = args.output / args.lvlm / dataset
        out.mkdir(parents=True, exist_ok=True)
        if (out / "summary.json").is_file():
            continue
        _, _, evaluator, _ = build_dataset(SimpleNamespace(dataset=dataset))
        candidates = qwen_inslen_calibration_grid() if calibrate else reproduction_grid(args.lvlm, dataset)
        _write_json(out / "candidates.json", candidates)
        validation_tokens = get_tokens(args, model, manifest, dataset, "validation")
        validation_rows = score_bank(model, manifest, dataset, evaluator, validation_tokens,
                                     candidates, out / "validation.jsonl")
        val = metrics(validation_rows, candidates)
        stable_val = None
        if calibrate:
            halves = [metrics(validation_rows[i::2], candidates)["metrics"] for i in (0, 1)]
            stable_val = {name: min(half[name]["auroc"] for half in halves) for name in candidates}
        selected = {}
        references = {}
        for detector in methods:
            family = [name for name, config in candidates.items()
                      if config["detector"] == detector and "diagnostic_component" not in config]
            references[detector] = family[0]
            def validation_key(name):
                auroc = val["metrics"][name]["auroc"]
                return (stable_val[name], auroc) if stable_val is not None else (auroc,)
            selected[detector] = max(family, key=validation_key)
            print(f"{args.lvlm} {dataset} {detector}: validation {selected[detector]} "
                  f"{val['metrics'][selected[detector]]['auroc']:.4f}", flush=True)
        _write_json(out / "validation.json", val)
        paper_settings = {"InsLen": "InsLen/paper_equations", "GLSIM": "GLSIM/original_equations",
                          "SVAR": "SVAR/5-18/emitted"}
        paper_settings = {method: paper_settings[method] for method in methods}
        criterion = "minimum AUROC across two fixed validation halves" if calibrate else "validation AUROC"
        _write_json(out / "selection.json", {"criterion": criterion, "selected": selected,
                    "baseline": references, "paper_settings": paper_settings,
                    "manifest": str(args.manifest.resolve())})
        fixed = {name: candidates[name] for name in (*references.values(), *selected.values(),
                                                      *paper_settings.values())}
        if calibrate:
            fixed["InsLen/i28_r36_t22/predictor/raw/v1.0_w0.8"] = candidates[
                "InsLen/i28_r36_t22/predictor/raw/v1.0_w0.8"]
        test_tokens = get_tokens(args, model, manifest, dataset, "test")
        test_rows = score_bank(model, manifest, dataset, evaluator, test_tokens, fixed,
                              out / "test.jsonl")
        test = metrics(test_rows, fixed, manifest["seed"])
        paper = dict(zip(DETECTORS, PAPER_AUROC[dataset][MODELS.index(args.lvlm)]))
        summary = {"model": args.lvlm, "dataset": dataset, "seed": manifest["seed"],
                   "prompt": manifest["prompt"], "max_new_tokens": manifest["max_new_tokens"],
                   "baseline": references, "selected": selected, "paper_auroc_percent": paper,
                   "paper_settings": paper_settings,
                   "selection_criterion": criterion,
                   "caption_source": str(archive(dataset)) if args.lvlm == MODELS[0] else "SDPA greedy",
                   "test": test, "validation": val}
        _write_json(out / "summary.json", summary)
        for method, name in selected.items():
            print(f"{args.lvlm} {dataset} {method}: test {test['metrics'][name]}", flush=True)
    return model


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lvlm", choices=MODELS, required=True)
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--dataset", choices=("both", *DATASETS), default="both")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--bank-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--qwen-inslen-calibration", action="store_true")
    args = parser.parse_args(argv)
    if args.batch_size < 1:
        parser.error("Batch size must be positive")
    if args.qwen_inslen_calibration and args.lvlm != "QwenVL3":
        parser.error("The calibration follow-up is defined for Qwen3-VL")
    args.model_path = args.model_path or default_model_path(args.lvlm)
    return args


if __name__ == "__main__":
    main()
