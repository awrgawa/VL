"""Recompute matched-answer, confidence, object-name and Qwen token checks on new MSCOCO."""

import numpy as np

from bootstrap import HERE, image_draws, interval, populations, rank_auc
from shuffle import auc, named_groups


METHODS = ("InsLen", "Generic_CLS", "Inventory_CLS", "CLS", "LSS")
C, WHERE, REPEATED = 0, 2, 4


def formatted(values):
    estimate, low, high = interval(values)
    digits = 3 if min(abs(low), abs(high)) < 0.005 else 2
    return f"{estimate:+.{digits}f} [{low:+.{digits}f}, {high:+.{digits}f}]"


def matched(data, y, image, weights):
    """Use either each prompt's targets, a pairwise intersection or all six prompts."""
    columns = [data["methods"].tolist().index(method) for method in METHODS]
    for mode in ("fixed", "natural", "all six"):
        totals, contrasts = [], []
        print(f"\n{mode}  |  S1 gains over InsLen, CLS, Inventory confidence and Generic + CLS")
        for i, model in enumerate(data["models"]):
            key = f"m{i}_fresh_mscoco_" + ("fixed" if mode == "fixed" else "natural")
            scores = data[key][:, :, columns]
            # Inventory confidence alone is a probability, not a ratio of score ranks.
            inventory = data[key + "_factors"][:, :, 2]
            scores = np.dstack([scores.astype(float), inventory])
            masks = scores[:, :, 0] > 0
            if mode == "all six":
                masks = np.broadcast_to(masks.all(axis=0), masks.shape)

            def measure(prompt, keep):
                return np.array(
                    [rank_auc(y[keep], x[keep], image[keep], weights) for x in scores[prompt].T]
                )

            values = np.array([measure(j, mask) for j, mask in enumerate(masks)])
            means = values.mean(axis=0)
            totals.append(means)
            gains = means[2] - means[[0, 3, 5, 1]]
            print(f"{model:22} " + "  ".join(map(formatted, gains)))
            changes = []
            for right in (WHERE, REPEATED):
                common = masks[C] & masks[right]
                left_values = values[C] if np.array_equal(masks[C], common) else measure(C, common)
                right_values = (
                    values[right] if np.array_equal(masks[right], common) else measure(right, common)
                )
                changes.append(right_values - left_values)
            contrasts.append(changes)

        means = np.mean(totals, axis=0)
        print(f"{'Average':22} " + "  ".join(map(formatted, means[2] - means[[0, 3, 5, 1]])))
        print(
            f"Mean AUROC   InsLen {means[0, 0]:.2f}   Generic + CLS {means[1, 0]:.2f}   "
            f"S1 {means[2, 0]:.2f}   Inventory confidence {means[5, 0]:.2f}"
        )
        by_prompt = np.mean(contrasts, axis=0)
        print("AUROC change from Conditional for InsLen, Generic + CLS and S1")
        for prompt, changes in zip(("Where", "Repeated"), by_prompt):
            print(f"{prompt:12} " + "  ".join(map(formatted, changes[:3])))
        print(
            "Change in the InsLen minus LSS gap from Conditional to Where",
            formatted(by_prompt[0, 0] - by_prompt[0, 4]),
        )


def coverage(data, y):
    print("Natural targets (present / absent) by prompt, C and Where, C and Repeated, all six")
    for i, model in enumerate(data["models"]):
        masks = data[f"m{i}_fresh_mscoco_natural"][:, :, 0] > 0
        groups = [*masks, masks[C] & masks[WHERE], masks[C] & masks[REPEATED], masks.all(axis=0)]
        print(f"{model:22} " + "  ".join(f"{y[m].sum()}/{(1 - y[m]).sum()}" for m in groups))


def within_name(data, y, rows):
    groups = named_groups(rows)
    keep = np.concatenate(groups)
    cols = [data["methods"].tolist().index(m) for m in ("InsLen", "Inventory_CLS")]
    totals = []
    print("\nFixed answers  |  InsLen and S1 on all targets, eligible targets and within names")
    for i, model in enumerate(data["models"]):
        block = data[f"m{i}_fresh_mscoco_fixed"][:, :, cols].transpose(0, 2, 1)
        values = [
            auc(y, block),
            auc(y[keep], block[..., keep]),
            np.mean([auc(y[g], block[..., g]) for g in groups], axis=0),
        ]
        totals.append(np.mean(values, axis=1).ravel())
    for name, values in zip([*data["models"], "Average"], [*totals, np.mean(totals, axis=0)]):
        print(f"{name:22} " + " ".join(f"{v:7.2f}" for v in values))


def token_substitution(data, y):
    """Keep Repeated local similarity and look up the Conditional token instead."""
    model = data["models"].tolist().index("QwenVL3")
    key = f"m{model}_fresh_mscoco_natural"
    tokens = data[key + "_tokens"]
    factors = data[key + "_factors"].astype(float)
    inslen = data[key][:, :, data["methods"].tolist().index("InsLen")]
    matched = (tokens[C] >= 0) & (tokens[REPEATED] >= 0)
    same = matched & (tokens[C] == tokens[REPEATED])
    different = matched & ~same
    local, inventory = factors[..., 0], factors[..., 2]
    scores = np.stack(
        [
            inslen[C],
            inslen[REPEATED],
            local[C] * inventory[C],
            local[REPEATED] * inventory[REPEATED],
            local[REPEATED] * inventory[C],
        ]
    )
    np.testing.assert_array_equal(scores[3, same], scores[4, same])
    print("\nQwen  |  Present / absent, InsLen (C, Repeated), S1 (C, Repeated), substitution")
    for name, mask in [("Matched", matched), ("Same token", same), ("Different token", different)]:
        values = auc(y[mask], scores[:, mask])
        print(
            f"{name:18} {y[mask].sum()} / {(1 - y[mask]).sum()} " + " ".join(f"{v:7.2f}" for v in values)
        )
    print(
        "Repeated responses containing bbox_2d with changed tokens",
        data["qwen_repeated_bbox"][different].sum(),
    )
    cross = np.where(y, different, same)
    c, repeated, swap = auc(y[cross], scores[2:, cross])
    pairs = y[cross].sum() * (1 - y[cross]).sum()
    total = y[matched].sum() * (1 - y[matched]).sum()
    print(
        f"Changed positives vs unchanged negatives ({pairs:,} pairs)  {c:.2f}  {repeated:.2f}  {swap:.2f}"
    )
    print(f"Contribution to pooled S1 change  {(repeated - c) * pairs / total:+.2f} points")


if __name__ == "__main__":
    with np.load(HERE / "ranks.npz", allow_pickle=False) as ranks:
        _, rows, strata, seed = next(g for g in populations(ranks) if g[0] == ("fresh", "mscoco"))
        labels = np.array([row["label"] for row in rows])
        coverage(ranks, labels)
        within_name(ranks, labels, rows)
        token_substitution(ranks, labels)
        matched(ranks, labels, *image_draws(rows, strata, seed))
