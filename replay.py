"""Verify the six-prompt comparison from saved score ranks on CPU."""

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "scripts/reproduce"))
import s1s2_report as report
from manifests import REFERENCE, reference

WIDE = REFERENCE / "s1s2_wide_9175"
S1, S2, GENERIC = "Inventory_CLS", "Prefix_Full", "Generic_CLS"


def read(path):
    return json.loads(path.read_bytes())


def ensure(test, message):
    if not test:
        raise ValueError(message)


def check_points(actual, expected):
    """The original JSON is used as a reference after computing the metrics."""
    count = 0
    for level, result in actual.items():
        for metric in ["AUROC", "AP"]:
            for method, score in result[metric].items():
                if not np.isclose(score, expected[level][metric][method], rtol=0, atol=1e-9):
                    raise ValueError(f"Mismatch for {level}/{metric}/{method}")
                count += 1
    return count


def unpack(ranks, pairs):
    n = len(pairs)
    ensure(ranks.shape == (len(report.PROMPTS), n, len(report.METHODS)), "Unexpected array dimensions")
    ensure(np.all((ranks == 0) == (ranks[:, :, :1] == 0)), "Inconsistent coverage flags")
    return {
        (c, key): tuple(row.tolist()) if row[0] else None
        for c, matrix in zip(report.PROMPTS, ranks)
        for key, row in zip(sorted(pairs), matrix)
    }


def verify_intervals(macro, archived):
    n = 0
    for level in ("mean", "worst", *report.base.CONTRASTS):
        metric = "changes" if level in report.base.CONTRASTS else "differences"
        for key, ci in macro[level][metric].items():
            old = archived[level][metric][key]
            ensure(ci["draws"] == old["draws"] == 2000, "Unexpected bootstrap size")
            np.testing.assert_allclose(
                [ci["estimate"], *ci["ci95"]], [old["estimate"], *old["ci95"]], atol=1e-9, rtol=0
            )
            n += 1
    return n


def main(intervals=False):
    primary = read(WIDE / "final_report.json")
    paired = read(WIDE / "s1_comparison/score_evidence.json")
    manifest = reference(9175)
    cells, seed, digest = report.base.read_manifest(manifest.parent)
    ensure(digest == primary["manifest_sha256"] == paired["manifest_sha256"], "Manifest mismatch")
    ensure(not primary["partial"] and not primary["pending"], "Incomplete published study")
    ensure(seed == 9175 and sum(map(len, cells.values())) == 7676, "Unexpected population")
    for cohort, sha in read(manifest)["history_sha256"].items():
        path = reference(int(cohort))
        ensure(hashlib.sha256(path.read_bytes()).hexdigest() == sha, str(path))
    draws = 2000 if intervals else 0
    seeds = np.random.SeedSequence(seed).spawn(len(cells))
    samples = {k: report.base.image_weights(cells[k], s, draws) for k, s in zip(sorted(cells), seeds)}
    report.COMPARISONS = tuple(
        (S1, k) for k in ("InsLen", "CLS", "Inventory_Conf", GENERIC, "Prefix_CLS", S2)
    )
    report.COMPARISONS += ((GENERIC, "InsLen"),)
    report.PAIRED = tuple(dict.fromkeys(m for pair in report.COMPARISONS for m in pair))
    scores = defaultdict(list)
    counts = defaultdict(int)
    points = n_ci = 0
    with np.load(ROOT / "analysis/ranks.npz", allow_pickle=False) as z:
        ensure(str(z["manifest"]) == digest, "Wrong dataset for rank file")
        ensure(list(z["methods"]) == list(report.METHODS), "Wrong method list")
        ensure(list(z["conditions"]) == list(report.PROMPTS), "Wrong prompt list")
        ensure(list(z["models"]) == list(report.base.MODELS), "Wrong model list")
        for i, model in enumerate(report.base.MODELS):
            print(f"Checking {model}", flush=True)
            for (g, ds), pairs in cells.items():
                for mode in report.base.MODES:
                    block = unpack(z[f"m{i}_{g}_{ds}_{mode}"], pairs)
                    counts[mode] += sum(row is not None for row in block.values())
                    detail, matrix = report.evaluate(pairs, block, samples[g, ds])
                    ref = primary["groups"][g][mode]["cells"][model + "/" + ds]
                    for key in ("coverage", "matched", "pairs", "images"):
                        ensure(detail[key] == ref[key], f"Check failed at {model}/{ds}/{key}")
                    points += check_points(detail["summary"], ref["summary"])
                    scores[g, mode].append(matrix)
    ensure(dict(counts) == dict(fixed=138168, natural=134977), "Coverage mismatch")
    for (g, mode), blocks in sorted(scores.items()):
        averaged = {
            k: tuple(np.mean([x[k][i] for x in blocks], axis=0) for i in range(3)) for k in blocks[0]
        }
        macro = report.describe(averaged)
        points += check_points(macro, primary["groups"][g][mode]["macro"])
        if intervals:
            n_ci += verify_intervals(macro, paired["groups"][g][mode]["macro"])
        print(f"\n{g} / {mode}   ({len(blocks)} equally weighted model-dataset cells)")
        print(f"{'method':19} {'mean AUROC':>11} {'worst':>8} {'mean AP':>8} {'C to Repeated':>15}")
        for m in ("InsLen", "GLSIM", "SVAR", "LSS", GENERIC, "MC_item_Conf", "Prefix_CLS", S2, S1):
            print(
                f"{m:19} {macro['mean']['AUROC'][m]:11.2f} {macro['worst']['AUROC'][m]:8.2f}"
                f" {macro['mean']['AP'][m]:8.2f} {macro['C→FP2']['AUROC'][m]:+15.2f}"
            )
        if intervals:
            for key, ci in macro["mean"]["differences"].items():
                lo, hi = ci["ci95"]
                print(f"{key:36} {ci['estimate']:+.2f} [{lo:+.2f}, {hi:+.2f}]")
    ensure(points == 12880, "Incomplete metric check")
    print(f"\nVerified {points:,} AUROC and AP values across 23 methods and both cohorts.")
    print(f"Scorable answers: {counts['fixed']:,} fixed and {counts['natural']:,} natural.")
    if intervals:
        ensure(n_ci == 112, "Incomplete interval check")
        print(f"Verified {n_ci} pointwise intervals with {draws:,} paired image bootstrap draws.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--intervals", action="store_true", help="Run the slower 2,000-draw paired analysis."
    )
    args = parser.parse_args()
    main(args.intervals)
