"""Replay the fixed-answer confidence swap and locate Repeated's peak on CPU."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "scripts/reproduce"))
from false_premise_common import _weighted_auc_draws
from false_premise_fp2_diagnostics import C, X, MODELS, DATA
from false_premise_scale_report import bootstrap_weights, read_manifest
from manifests import reference


FIELDS = ("InsLen", "LSS", "CCS", "CAFe", "InstructionConfidence")
COLUMNS = ("C", "Repeated", "Repeated_from_C", "C_from_Repeated")
RUN = ROOT / "results/false_premise_scale_9174"


def export(run, source, path):
    """Align both prompts by pair ID and keep only the factors needed for this test."""
    arrays = dict(manifest=run["digest"], fields=FIELDS, prompts=[C, X])
    for model in MODELS:
        folder = source / "extra_teacher" / model
        config = json.loads((folder / "config.json").read_bytes())
        if config["manifest_sha256"] != run["digest"] or config["model"] != model:
            raise ValueError(f"Wrong score source for {model}")
        arrays[model + "_weight"] = config["settings"]["InsLen"]["weight"]
        answers, scores, peaks = {}, {}, {}
        with (folder / "test_scores.jsonl").open(encoding="utf-8") as journal:
            for line in journal:
                row = json.loads(line)
                prompt, key = row["condition"], row["pair_id"]
                if prompt not in (C, X):
                    continue
                pair = run["datasets"][row["dataset"]][key]
                answer = row["response_token_ids"], row["target_token_index"]
                if (
                    any(row[k] != pair[k] for k in ("image", "target", "label", "fixed_answer"))
                    or answers.setdefault(key, answer) != answer
                    or (prompt, key) in scores
                ):
                    raise ValueError(f"Unmatched or duplicate answer for {key}")
                scores[prompt, key] = [row["scores"][k] for k in FIELDS]
                if prompt == X:
                    trace = row["instruction_trace"]
                    first, second = [i for i, pos in enumerate(trace) if pos["precedes_target"]]
                    if any(trace[i + 1]["token_id"] != row["target_token_id"] for i in (first, second)):
                        raise ValueError(f"Wrong target token in {key}")
                    other = max(pos["p_target"] for i, pos in enumerate(trace) if i != second)
                    peaks[key] = trace[second]["p_target"], other

        # Each matrix follows the lexicographic pair IDs in the published split.
        for dataset in DATA:
            keys = sorted(run["datasets"][dataset])
            name = f"{model}_{dataset}"
            arrays[name] = np.array(
                [[scores[prompt, k] for k in keys] for prompt in (C, X)], dtype=np.float64
            )
            arrays[name + "_peaks"] = np.array([peaks[k] for k in keys], dtype=np.float64)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)


def swap(recipient, donor, weight):
    """Keep the two similarities and substitute both donor probabilities."""
    _, local, ccs, _, confidence = recipient.T
    if np.any(confidence <= 0):
        raise ValueError("Cannot recover context similarity from zero confidence")
    context = ccs / confidence
    peak, top_mean = donor.T[3:]
    return weight * local * peak + (1 - weight) * context * top_mean


def evaluate(pairs, factors, weight, draws):
    rows = [pairs[k] for k in sorted(pairs)]
    labels = np.array([row["label"] for row in rows])
    _, image = np.unique([row["image"] for row in rows], return_inverse=True)
    conditional, repeated = factors
    # Original scores preserve the model's rounding. The swaps follow the
    # discovery analysis, which divided saved CCS by confidence in float64.
    for prompt in factors:
        np.testing.assert_allclose(swap(prompt, prompt, weight), prompt[:, 0], rtol=4e-5, atol=1e-7)
    scores = (
        conditional[:, 0],
        repeated[:, 0],
        swap(repeated, conditional, weight),
        swap(conditional, repeated, weight),
    )
    points = np.array([[roc_auc_score(labels, score) for score in scores]])
    batches = [points]
    for start in range(0, len(draws), 128):
        weights = draws[start : start + 128, image]
        batches.append(
            np.column_stack([_weighted_auc_draws(labels, score, weights) for score in scores])
        )
    return 100 * np.vstack(batches)


def check(actual, expected):
    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0)


def report(run, data, draws):
    reference_data = json.loads((HERE / "early.json").read_bytes())["discovery"]
    fixed = reference_data["fixed"]
    if (
        str(data["manifest"]) != run["digest"]
        or tuple(data["fields"]) != FIELDS
        or tuple(data["prompts"]) != (C, X)
    ):
        raise ValueError("Incompatible factor file")
    samples = bootstrap_weights(run, draws)
    cells = []
    total = hits = 0
    for model, label in zip(MODELS, ("LLaVA", "Qwen", "OneVision"), strict=True):
        weight = float(data[model + "_weight"])
        for ds, dataset in zip(DATA, ("POPE", "MSCOCO", "Objects365"), strict=True):
            name = f"{model}_{ds}"
            pairs = run["datasets"][ds]
            expected = fixed["cells"][f"{label}/{dataset}"]
            before_second, elsewhere = data[name + "_peaks"].T
            # A tie with any other position is not a unique peak.
            count = np.count_nonzero(before_second > elsewhere)
            check(
                [len(before_second), len(pairs), count],
                [expected["pairs"]] * 2 + [expected["peak_before_second"]],
            )
            total += len(pairs)
            hits += count
            cell = evaluate(pairs, data[name], weight, samples[ds])
            check(cell[0], [expected[k] for k in COLUMNS])
            cells.append(cell)

    def interval(delta, bounds):
        if not draws:
            return ""
        lo, hi = np.quantile(delta[1:], [0.025, 0.975])
        check([lo, hi], bounds)
        return f" [{lo:+.2f}, {hi:+.2f}]"

    c, r, rc, cr = np.mean(cells, axis=0).T
    check(r[0] - c[0], fixed["changes"]["C→Repeated"]["InsLen"])
    print(f"Unique peak before the second name    {hits:,}/{total:,} ({hits / total:.2%})")
    print(
        f"Conditional → Repeated    {c[0]:.2f} → {r[0]:.2f}    "
        f"{r[0] - c[0]:+.2f}{interval(r - c, fixed['change_ci95'])} points"
    )
    print("Table 14    Fixed-answer AUROC (%)    C = Conditional")
    for name, before, donor, after in (("Repeated_from_C", r, c, rc), ("C_from_Repeated", c, r, cr)):
        ci = reference_data["swap_ci95"][name]
        print(
            f"{name.replace('_from_', ' ← ')}    {before[0]:.2f} → {after[0]:.2f}    "
            f"Change {after[0] - before[0]:+.2f}{interval(after - before, ci['gain'])}    "
            f"vs. donor {after[0] - donor[0]:+.2f}{interval(after - donor, ci['vs_donor'])}"
        )
    print(f"Verified four AUROCs and peak counts in each of {len(cells)} model–dataset cells.")
    if draws:
        print(f"Verified five 95% intervals using {draws:,} paired image bootstrap draws.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--intervals", action="store_true", help="Also verify the paired image bootstrap intervals"
    )
    parser.add_argument(
        "--export",
        nargs="?",
        type=Path,
        const=RUN / "discovery.npz",
        metavar="FILE",
        help="Extract the factors from original score journals and verify the new NPZ file",
    )
    parser.add_argument("--run", type=Path, default=RUN, help="Seed 9174 run directory for --export")
    args = parser.parse_args()
    run = read_manifest(reference(9174).parent)
    if args.export:
        if args.export.suffix != ".npz":
            parser.error("--export expects an .npz path")
        export(run, args.run, args.export)
    with np.load(args.export or HERE / "discovery.npz", allow_pickle=False) as data:
        report(run, data, 2000 if args.intervals else 0)


if __name__ == "__main__":
    main()
