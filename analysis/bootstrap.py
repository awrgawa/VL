"""Check the paired intervals by independently counting weighted positive–negative pairs."""

import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
REFERENCE = HERE / "reference"
SOURCE = REFERENCE / "false_premise_final_9175"
WIDE = REFERENCE / "s1s2_wide_9175"
DRAWS = 2000


def populations(ranks):
    """Keep the manifest order of cohorts and the rank file's sorted pair IDs."""
    raw = (SOURCE / "manifest.json").read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != str(ranks["manifest"]):
        raise ValueError("Ranks and manifest differ")
    manifest = json.loads(raw)
    groups = defaultdict(list)
    for dataset, data in manifest["datasets"].items():
        for row in data["test"]:
            cohort = "fresh" if row["cohort"] == "fresh" else "old"
            groups[cohort, dataset].append(row)
    seeds = np.random.SeedSequence(manifest["seed"]).spawn(len(groups))
    for key, seed in zip(sorted(groups), seeds):
        rows = groups[key]
        strata = list(dict.fromkeys(row["cohort"] for row in rows))
        yield key, sorted(rows, key=lambda row: row["pair_id"]), strata, seed


def image_draws(rows, strata, seed):
    """Use one row of unit weights followed by paired bootstrap draws."""
    names = sorted({row["image"] for row in rows})
    positions = {name: i for i, name in enumerate(names)}
    image = np.array([positions[row["image"]] for row in rows])
    weights = np.ones((DRAWS + 1, len(names)), dtype=np.int32)
    rng = np.random.default_rng(seed)
    for cohort in strata:
        ids = sorted({positions[row["image"]] for row in rows if row["cohort"] == cohort})
        n = len(ids)
        draws = rng.integers(n, size=(DRAWS, n)) + np.arange(DRAWS)[:, None] * n
        weights[1:, ids] = np.bincount(draws.ravel(), minlength=DRAWS * n).reshape(DRAWS, n)
    return image, weights


def rank_auc(labels, scores, image, weights):
    """Count weaker negative examples plus half of exact ties at each score."""
    order = np.argsort(scores)
    starts = np.flatnonzero(np.r_[True, np.diff(scores[order]) != 0])
    y, idx = labels[order], image[order]
    result = []
    for start in range(0, len(weights), 200):
        w = weights[start : start + 200, idx]
        pos = np.add.reduceat(w * y, starts, axis=1)
        neg = np.add.reduceat(w * (1 - y), starts, axis=1)
        wins2 = pos * (2 * np.cumsum(neg, axis=1) - neg)
        result.append(50.0 * wins2.sum(axis=1) / (pos.sum(axis=1) * neg.sum(axis=1)))
    return np.concatenate(result)


def interval(x):
    return np.r_[x[0], np.percentile(x[1:], [2.5, 97.5])]


def main(ranks):
    evidence = json.loads((WIDE / "s1_comparison/score_evidence.json").read_bytes())
    if evidence["manifest_sha256"] != str(ranks["manifest"]) or evidence["bootstrap"] != DRAWS:
        raise ValueError("Incompatible reference comparison")
    methods = ["InsLen", "Generic_CLS", "Inventory_CLS"]
    columns = [ranks["methods"].tolist().index(method) for method in methods]
    blocks = defaultdict(list)
    for (group, dataset), rows, strata, seed in populations(ranks):
        image, weights = image_draws(rows, strata, seed)
        y = np.array([row["label"] for row in rows])
        for model, name in enumerate(ranks["models"]):
            for mode in ("fixed", "natural"):
                scores = ranks[f"m{model}_{group}_{dataset}_{mode}"]
                prompts = []
                for values in scores:
                    mask = values[:, 0] > 0
                    prompts.append(
                        [rank_auc(y[mask], values[mask, j], image[mask], weights) for j in columns]
                    )
                blocks[group, mode].append(prompts)
            print(f"Checked {group}/{dataset}/{name}", flush=True)

    count = 0
    for (group, mode), cells in sorted(blocks.items()):
        for metric, reduce in (("mean", np.mean), ("worst", np.min)):
            totals = reduce(cells, axis=1).mean(axis=0)
            expected = evidence["groups"][group][mode]["macro"][metric]["differences"]
            for first, second in ((1, 0), (2, 0), (2, 1)):
                key = methods[first] + " - " + methods[second]
                ref = expected[key]
                values = interval(totals[first] - totals[second])
                np.testing.assert_allclose(values, [ref["estimate"], *ref["ci95"]], atol=1e-9, rtol=0)
                print(group, mode, metric, key, "%.2f [%.2f, %.2f]" % tuple(values))
                count += 1
    print(f"Verified {count} paired comparisons with {DRAWS:,} draws each.")


if __name__ == "__main__":
    with np.load(HERE / "ranks.npz", allow_pickle=False) as data:
        main(data)
