"""Measure how redistributing confidence within object names changes fixed-answer AUROC."""

import argparse
from collections import defaultdict

import numpy as np
from scipy.stats import rankdata

from bootstrap import HERE, populations


def auc(labels, scores):
    """Compute tie-averaged AUROC along the last axis."""
    positives = int(labels.sum())
    negatives = len(labels) - positives
    ranks = rankdata(scores, axis=-1, method="average")
    wins = (ranks * labels).sum(axis=-1) - positives * (positives + 1) / 2
    return 100 * wins / (positives * negatives)


def named_groups(rows):
    """Follow the original shuffle order by sorting names and then image IDs."""
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[row["target"]].append(i)
    return [
        sorted(indices, key=lambda i: rows[i]["image"])
        for _, indices in sorted(groups.items())
        if {rows[i]["label"] for i in indices} == {0, 1}
    ]


def assignments(groups, n, ordinary):
    """Use the same donor index for each model, prompt and scoring instruction."""
    seed, repeats = (9178, 1000) if ordinary else (9177, 32)
    rng = np.random.default_rng(seed)
    donors = np.tile(np.arange(n), (repeats + 1, 1))
    for ids in groups:
        for k in range(1, repeats + 1):
            while True:
                sample = rng.permutation(ids)
                if ordinary or np.all(sample != ids):
                    donors[k, ids] = sample
                    break
    return donors


def shuffle(data, ordinary):
    _, rows, _, _ = next(group for group in populations(data) if group[0] == ("fresh", "mscoco"))
    y = np.array([row["label"] for row in rows])
    groups = named_groups(rows)
    eligible = np.concatenate(groups)
    if (len(groups), len(eligible), int(y[eligible].sum())) != (41, 1663, 663):
        raise ValueError("Unexpected eligible names or labels")
    factors = []
    for i in range(len(data["models"])):
        key = f"m{i}_fresh_mscoco_fixed"
        token = data[key + "_tokens"]
        for ids in groups:
            if len(np.unique(token[:, ids])) != 1 or len({rows[j]["image"] for j in ids}) != len(ids):
                raise ValueError("Expected a single first token and distinct images within each name")
        factors.append(data[key + "_factors"].astype(float))
    # Axis order is model, prompt, image–object pair, factor.
    values = np.array(factors)
    local = values[..., 0]
    confidence = values[:, 0, :, 1:]
    if not (values[..., 1:] == confidence[:, None]).all():
        raise ValueError("Fixed-answer confidence changed across prompts")
    donors = assignments(groups, len(y), ordinary)
    matches = (donors[1:, eligible] == eligible).sum(axis=1).mean()
    print(
        f"{len(groups)} names, {len(eligible):,} targets, {len(donors) - 1:,} draws, "
        f"{matches:.1f} self-matches per draw"
    )

    batches = []
    for start in range(0, len(donors), 20):
        # Keep local similarity fixed. Transfer only Generic and Inventory confidence.
        donor = confidence[:, donors[start : start + 20], :].transpose(0, 3, 1, 2)
        scores = donor[:, :, :, None, :] * local[:, None, None, :, :]
        within = np.mean([auc(y[ids], scores[..., ids]) for ids in groups], axis=0)
        batches.append(within.mean(axis=-1))
    values = np.concatenate(batches, axis=2)
    summary = np.stack([values[..., 0], values[..., 1:].mean(axis=-1)], axis=-1)
    print("Model                      Generic + CLS       Inventory + CLS")
    for model, pairs in zip([*data["models"], "Mean"], [*summary, summary.mean(axis=0)]):
        print(f"{model:24} " + "     ".join(f"{a:5.2f} -> {b:5.2f}" for a, b in pairs))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ordinary",
        action="store_true",
        help="Allow self-matches in 1,000 draws. Default: 32 draws with new donors.",
    )
    args = parser.parse_args()
    with np.load(HERE / "ranks.npz", allow_pickle=False) as ranks:
        shuffle(ranks, args.ordinary)
