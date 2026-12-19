"""Export score ranks and fresh MSCOCO confidence factors from the original journals."""

from pathlib import Path
import argparse
import json
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/reproduce"))
import s1s2_report as report


def fresh_factors(source, wide, model, keys, arrays):
    """Keep raw operands for the token swap, confidence ablation and shuffle."""
    size = len(report.PROMPTS), len(keys)
    index = {key: i for i, key in enumerate(keys)}
    tokens = {mode: np.full(size, -1, dtype="<i4") for mode in report.base.MODES}
    factors = {mode: np.zeros((*size, 3), dtype="<f4") for mode in report.base.MODES}
    with (wide / "scores" / model / "scores.jsonl").open("rb") as stream:
        for row in map(json.loads, stream):
            if row["cohort"] != "fresh" or row["scores"] is None:
                continue
            i = report.PROMPTS.index(row["condition"])
            j = index[row["pair_id"]]
            mode = row["mode"]
            scores = row["scores"]
            local = scores["LSS"]
            if local == 0:
                raise ValueError("Cannot reconstruct Inventory confidence with zero local similarity")
            tokens[mode][i, j] = row["target_token_id"]
            # Scores were products of two float32 factors evaluated in Python float.
            factors[mode][i, j] = local, scores["GenericCAFe"], scores["Inventory_CLS"] / local
            lss, generic, inventory = factors[mode][i, j].tolist()
            if (
                lss != local
                or generic != scores["GenericCAFe"]
                or lss * generic != scores["Generic_CLS"]
                or lss * inventory != scores["Inventory_CLS"]
            ):
                raise ValueError(f"Lossy factor recovery for {model}/{mode}/{i}/{j}")
    prefix = f"m{report.base.MODELS.index(model)}_fresh_mscoco"
    for mode in report.base.MODES:
        key = f"{prefix}_{mode}"
        np.testing.assert_array_equal(tokens[mode] >= 0, arrays[key][:, :, 0] > 0)
        arrays[key + "_tokens"] = tokens[mode]
        arrays[key + "_factors"] = factors[mode]

    if model == "QwenVL3":
        bbox = np.zeros(len(keys), dtype=bool)
        with (source / "natural" / model / "responses.jsonl").open("rb") as stream:
            for row in map(json.loads, stream):
                if row["cohort"] == "fresh" and row["condition"] == "false_premise_2":
                    bbox[index[row["pair_id"]]] = "bbox_2d" in row["answer"]
        arrays["qwen_repeated_bbox"] = bbox


def export(root, destination):
    source = root / "results/false_premise_final_9175"
    wide = root / "results/s1s2_wide_9175"
    cells, _, digest = report.base.read_manifest(source)
    archived = json.loads((wide / "final_report.json").read_text())
    if digest != archived["manifest_sha256"] or archived["partial"] or archived["pending"]:
        raise ValueError("Run is incomplete or manifest differs from the score summary")
    arrays = dict(
        methods=np.array(report.METHODS),
        conditions=np.array(report.PROMPTS),
        manifest=np.array(digest),
        models=np.array(report.base.MODELS),
    )
    counts = dict(fixed=0, natural=0)
    for model_id, model in enumerate(report.base.MODELS):
        print("Checking original and rescored journals for", model, flush=True)
        blocks, _ = report.read_blocks(wide, source, model, cells, False)
        for (group, ds), pairs in sorted(cells.items()):
            keys = sorted(pairs)
            if len(keys) >= 65535:
                raise ValueError("Pair count exceeds the uint16 rank format")
            for mode in report.base.MODES:
                block = blocks[group, ds, mode]
                if len(block) != len(keys) * len(report.PROMPTS):
                    raise ValueError(f"Missing rows in {model}/{group}/{ds}/{mode}")
                ranks = np.zeros((len(report.PROMPTS), len(keys), len(report.METHODS)), dtype="<u2")
                for i, prompt in enumerate(report.PROMPTS):
                    mask = np.array([block[prompt, k] is not None for k in keys])
                    counts[mode] += int(mask.sum())
                    raw = np.array([block[prompt, k] for k in keys if block[prompt, k] is not None])
                    for j in range(raw.shape[1]):
                        # Dense positive ranks preserve score order and all ties.
                        ranks[i, mask, j] = 1 + np.unique(raw[:, j], return_inverse=True)[1]
                arrays[f"m{model_id}_{group}_{ds}_{mode}"] = ranks
        fresh_factors(source, wide, model, sorted(cells["fresh", "mscoco"]), arrays)
    if counts != dict(fixed=138168, natural=134977):
        raise ValueError(counts)
    print(counts)
    np.savez_compressed(destination, **arrays)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, default=ROOT / "results/ranks.npz")
    args = parser.parse_args()
    export(args.run_root, args.output)
