"""Select detectors on validation captions and score held-out object mentions."""

import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

from report_io import write_report
from caption_bank import CAPTION_SPLIT, LLAVA_TOKENS, archived_tokens, read_jsonl, run_bank
from sweep_caption import (
    DATASETS,
    DETECTORS,
    MODELS,
    PAPER_AUROC,
    PROJECT_ROOT,
    _bootstrap_auroc,
    align_mentions,
    build_model,
    default_model_path,
)


def caption_grid(model, dataset):
    """Match the validation candidates recorded for each caption run."""
    from reproduction_grid import reproduction_grid

    candidates = reproduction_grid(model, dataset)
    # Qwen's first COCO sweep predates the separate paper-equation reference.
    if model == "QwenVL3" and dataset == "MSCOCO":
        del candidates["InsLen/paper_equations"]
    return candidates


def get_tokens(args, model, manifest, dataset, split, archived):
    partition = manifest["datasets"][dataset]
    rows = partition[split]
    if archived is not None:
        return [{**row, "generated_token_ids": archived[str(row["image_id"])]} for row in rows]
    bank_dir = args.bank_dir / args.lvlm
    bank_manifest = {
        **manifest,
        "datasets": {
            dataset: {
                **partition,
                "validation": rows if split == "validation" else [],
                "test": rows if split == "test" else [],
            }
        },
    }
    bank_args = SimpleNamespace(
        lvlm=args.lvlm, output=bank_dir, batch_size=args.batch_size, only_splits=(split,)
    )
    run_bank(bank_args, bank_manifest, model)
    return read_jsonl(bank_dir / f"{dataset}_{split}.jsonl")


def score_bank(model, manifest, dataset, evaluator, rows, candidates, destination):
    """Replay each caption once and reuse its aligned mention states across candidates."""
    from replay_generation import replay_image
    from sweep_common import score_candidates

    partition = manifest["datasets"][dataset]
    folder = PROJECT_ROOT / partition["image_dir"]
    previous = read_jsonl(destination) if destination.is_file() else []
    if [row["image_id"] for row in previous] != [row["image_id"] for row in rows[: len(previous)]]:
        raise ValueError(f"Existing scores do not match manifest prefix: {destination}")
    if previous and set(previous[0]["scores"]) != set(candidates):
        raise ValueError(f"Existing candidates differ: {destination}")
    start = time.monotonic()
    with destination.open("a", encoding="utf-8") as handle:
        for count, row in enumerate(rows[len(previous) :], start=len(previous) + 1):
            generation = replay_image(
                model, str(folder / row["image"]), manifest["prompt"], row["generated_token_ids"]
            )
            labels, unaligned, alignment_error = align_mentions(
                dataset,
                evaluator,
                row["image_id"],
                model.processor.tokenizer,
                generation,
            )
            scores = score_candidates(
                model, generation, [(m["response_index"], m["token_id"]) for m in labels], candidates
            )
            result = dict(
                image=row["image"],
                image_id=row["image_id"],
                caption=generation.answer,
                mentions=labels,
                unaligned=unaligned,
                alignment_error=alignment_error,
                scores=scores,
                response_tokens=len(generation.ids),
            )
            handle.write(json.dumps(result, allow_nan=False, ensure_ascii=False) + "\n")
            handle.flush()
            del generation
            if count == len(previous) + 1 or count % 16 == 0 or count == len(rows):
                print(
                    f"{dataset} {destination.stem} replay {count}/{len(rows)} "
                    f"({time.monotonic() - start:.1f}s)",
                    flush=True,
                )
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
        result = {
            "auroc": float(roc_auc_score(truths, values)),
            "aupr": float(average_precision_score(truths, values)),
        }
        if bootstrap_seed is not None:
            result["auroc_ci95_image_bootstrap"] = _bootstrap_auroc(
                truths,
                values,
                image_indices,
                len(rows),
                bootstrap_seed,
            )
        results[name] = result
    return {
        "images": len(rows),
        "truthful_mentions": sum(truths),
        "hallucinated_mentions": len(truths) - sum(truths),
        "unaligned_mentions": sum(row["unaligned"] for row in rows),
        "at_token_limit": sum(row["response_tokens"] == 512 for row in rows),
        "metrics": results,
    }


def check_inputs(manifest, dataset, model):
    """Validate image paths, split identities and optional cached LLaVA captions."""
    partition = manifest["datasets"][dataset]
    rows = partition["validation"] + partition["test"]
    if (
        not partition["validation"]
        or not partition["test"]
        or len({row["image_id"] for row in rows}) != len(rows)
        or len({row["image"] for row in rows}) != len(rows)
    ):
        raise ValueError(f"Empty or overlapping {dataset} caption split")
    archived = archived_tokens(manifest, dataset) if model == MODELS[0] else None
    for row in rows:
        path = PROJECT_ROOT / partition["image_dir"] / row["image"]
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing {path}. Prepare the images with scripts/reproduce/setup_data.py."
            )
        if archived is not None and not archived.get(str(row["image_id"])):
            raise ValueError(f"Missing caption IDs for {dataset}/{row['image_id']}")
    return archived


def main(args=None, model=None):
    if args is None:
        args = parse_args()
    manifest = json.loads(args.manifest.read_text())
    datasets = DATASETS if args.dataset == "both" else (args.dataset,)
    banks = {d: check_inputs(manifest, d, args.lvlm) for d in datasets}
    if args.preflight_only:
        for dataset, bank in banks.items():
            rows = manifest["datasets"][dataset]
            print(
                f"{dataset}: {len(rows['validation'])} validation images, {len(rows['test'])} test images, "
                f"{len(bank) if bank else 0} archived captions"
            )
        return
    if model is None:
        import torch

        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise SystemExit("Expose one CUDA device for inference")
        model = build_model(args)
    from evaluate import build_dataset

    methods = DETECTORS
    for dataset in datasets:
        out = args.output / args.lvlm / dataset
        out.mkdir(parents=True, exist_ok=True)
        if (out / "summary.json").is_file():
            continue
        _, _, evaluator, _ = build_dataset(SimpleNamespace(dataset=dataset))
        candidates = caption_grid(args.lvlm, dataset)
        write_report(out / "candidates.json", candidates)
        validation_tokens = get_tokens(args, model, manifest, dataset, "validation", banks[dataset])
        validation_rows = score_bank(
            model, manifest, dataset, evaluator, validation_tokens, candidates, out / "validation.jsonl"
        )
        val = metrics(validation_rows, candidates)
        selected = {}
        references = {}
        for detector in methods:
            family = [
                name
                for name, config in candidates.items()
                if config["detector"] == detector and "diagnostic_component" not in config
            ]
            references[detector] = family[0]
            selected[detector] = max(family, key=lambda name: val["metrics"][name]["auroc"])
            print(
                f"{args.lvlm} {dataset} {detector}: validation {selected[detector]} "
                f"{val['metrics'][selected[detector]]['auroc']:.4f}",
                flush=True,
            )
        write_report(out / "validation.json", val)
        paper_settings = {
            "InsLen": "InsLen/paper_equations",
            "GLSIM": "GLSIM/original_equations",
            "SVAR": "SVAR/5-18/emitted",
        }
        paper_settings = (
            {method: paper_settings[method] for method in methods}
            if "InsLen/paper_equations" in candidates
            else {}
        )
        criterion = "validation AUROC"
        write_report(
            out / "selection.json",
            {
                "criterion": criterion,
                "selected": selected,
                "baseline": references,
                "paper_settings": paper_settings,
                "manifest": str(args.manifest.resolve()),
            },
        )
        fixed = {
            name: candidates[name]
            for name in (*references.values(), *selected.values(), *paper_settings.values())
        }
        test_tokens = get_tokens(args, model, manifest, dataset, "test", banks[dataset])
        test_rows = score_bank(
            model, manifest, dataset, evaluator, test_tokens, fixed, out / "test.jsonl"
        )
        test = metrics(test_rows, fixed, manifest["seed"])
        paper = dict(zip(DETECTORS, PAPER_AUROC[dataset][MODELS.index(args.lvlm)]))
        summary = {
            "model": args.lvlm,
            "dataset": dataset,
            "seed": manifest["seed"],
            "prompt": manifest["prompt"],
            "max_new_tokens": manifest["max_new_tokens"],
            "baseline": references,
            "selected": selected,
            "paper_auroc_percent": paper,
            "paper_settings": paper_settings,
            "selection_criterion": criterion,
            "caption_source": LLAVA_TOKENS.name if banks[dataset] is not None else "SDPA greedy",
            "test": test,
            "validation": val,
        }
        write_report(out / "summary.json", summary)
        for method, name in selected.items():
            print(f"{args.lvlm} {dataset} {method}: test {test['metrics'][name]}", flush=True)
    return model


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lvlm", choices=MODELS, required=True)
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--dataset", choices=("both", *DATASETS), default="both")
    parser.add_argument("--manifest", type=Path, default=CAPTION_SPLIT)
    parser.add_argument("--bank-dir", type=Path, default=PROJECT_ROOT / "results/reproduction_9173/bank")
    parser.add_argument(
        "--output", type=Path, default=PROJECT_ROOT / "results/reproduction_9173/caption"
    )
    parser.add_argument(
        "--preflight-only",
        action="store_true",
        help="Check split images and archived captions without loading models",
    )
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args(argv)
    if args.batch_size < 1:
        parser.error("Batch size must be positive")
    args.model_path = args.model_path or default_model_path(args.lvlm)
    return args


if __name__ == "__main__":
    main()
