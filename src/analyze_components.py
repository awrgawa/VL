"""Compare visual and confidence terms in the midterm LLaVA answers."""

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]


def main():
    RUN = ROOT / "results/extension/llava_components_20261027_141303_KST"
    OUT = RUN / "analysis"
    OUT.mkdir(exist_ok=True, parents=True)
    COMPONENTS = RUN / "gpu3/components.jsonl"
    VIEWER = ROOT / "vis/data.js"
    v = json.loads(VIEWER.read_text().removeprefix("window.PRESENCE_DATA = ").strip().removesuffix(";"))
    conds = v["meta"]["conditions"]
    rec = {}
    for line in COMPONENTS.open():
        r = json.loads(line)
        key = (r["pair_id"], r["condition"])
        assert key not in rec
        rec[key] = r
    assert len(rec) == v["meta"]["total_answers"] == 75635
    fields = [
        "LocalVisualSimilarity",
        "S_cafe",
        "CLS",
        "ContextConsistency",
        "InstructionConfidence",
        "CCS",
        "InsLen",
        "GLSIM",
        "SVAR",
        "LSS",
        "Global",
    ]
    labels = [
        "Local visual similarity",
        "S_cafe",
        "CLS = Local × S_cafe",
        "Context consistency",
        "Instruction confidence",
        "CCS = Consistency × Confidence",
        "InsLen = 0.6 CLS + 0.4 CCS",
    ]
    metrics_rows, datasets = [], {}
    max_cls_error = max_prob_error = 0.0
    checked = set()
    for dataset in ("pope", "objects365"):
        pairs = [p for p in v["pairs"] if p["dataset"] == dataset]
        y = np.array([p["label"] for p in pairs])
        masks = (
            {
                cat: np.array([cat in p["categories"] for p in pairs])
                for cat in ("random", "popular", "adversarial")
            }
            if dataset == "pope"
            else {"overall": np.ones(len(pairs), bool)}
        )
        if dataset == "pope":
            assert all(int(m.sum()) == 3000 for m in masks.values())

        def auc(x):
            return float(np.mean([roc_auc_score(y[m], x[m]) for m in masks.values()]))

        def ap(x):
            return float(np.mean([average_precision_score(y[m], x[m]) for m in masks.values()]))

        data = {}
        report = dict(
            pairs=len(pairs),
            labels=dict(Counter(str(int(z)) for z in y)),
            conditions={},
            comparisons={},
            substitutions=[],
        )
        for c in conds:
            scores = []
            for p in pairs:
                r = rec[p["id"], c]
                checked.add((p["id"], c))
                assert (
                    r["dataset"] == dataset and r["label"] == p["label"] and r["target"] == p["target"]
                )
                assert all(r[k] == p[c][k] for k in ("source_run", "token_index", "lexical_token_id"))
                assert (
                    r["original_CLS"] == p[c]["scores"]["CLS"]
                    and r["original_CCS"] == p[c]["scores"]["CCS"]
                )
                max_cls_error = max(max_cls_error, abs(r["replay_CLS"] - p[c]["scores"]["CLS"]))
                max_prob_error = max(
                    max_prob_error, abs(r["replay_MeanProb"] - p[c]["scores"]["MeanProb"])
                )
                assert r["components"]["InstructionConfidence"] == p[c]["scores"]["MeanProb"]
                row = dict(p[c]["scores"], **r["components"])
                # Restore original FP16 ties, otherwise float division invents rank differences.
                row["ContextConsistency"] = float(np.float16(row["ContextConsistency"]))
                assert (
                    float(np.float32(row["S_cafe"]) * np.float32(row["LocalVisualSimilarity"]))
                    == row["CLS"]
                )
                assert (
                    float(
                        np.float32(row["ContextConsistency"]) * np.float32(row["InstructionConfidence"])
                    )
                    == row["CCS"]
                )
                scores.append(row)
            a = {k: np.array([s[k] for s in scores]) for k in fields}
            data[c] = a
            met = {k: dict(AUROC=auc(a[k]), AUPR=ap(a[k])) for k in fields}
            for k in ("CLS", "CCS", "InsLen", "GLSIM", "SVAR", "LSS", "Global"):
                for metric in ("AUROC", "AUPR"):
                    assert abs(met[k][metric] - v["summary"][dataset][c][k][metric]) < 1e-12
            for k in fields:
                metrics_rows.append(
                    dict(
                        benchmark=dataset,
                        condition=v["meta"]["condition_labels"][c],
                        component=k,
                        AUROC_percent=100 * met[k]["AUROC"],
                        AUPR_percent=100 * met[k]["AUPR"],
                    )
                )
            dist = {}
            for k in fields:
                dist[k] = {
                    str(label): {
                        "n": int((y == label).sum()),
                        "mean": float(a[k][y == label].mean()),
                        "median": float(np.median(a[k][y == label])),
                        "std": float(a[k][y == label].std()),
                    }
                    for label in (0, 1)
                }
            report["conditions"][c] = dict(
                metrics=met,
                distributions=dist,
                spearman_CCS_InstructionConfidence=float(
                    spearmanr(a["CCS"], a["InstructionConfidence"]).statistic
                ),
                spearman_InsLen_CCS=float(spearmanr(a["InsLen"], a["CCS"]).statistic),
                median_weighted_CCS_fraction=float(np.median(0.4 * a["CCS"] / a["InsLen"])),
            )
        for source, target in [
            ("conditional", "presupposing"),
            ("more_neutral", "false_premise_2"),
            ("presupposing", "false_premise_2"),
            ("false_premise_2", "real_false_premise"),
        ]:
            same = np.array(
                [p[source]["lexical_token_id"] == p[target]["lexical_token_id"] for p in pairs]
            )
            result = dict(
                reference=source, comparison=target, same_lexical_count=int(same.sum()), by_label={}
            )
            for label in (0, 1):
                m = same & (y == label)
                result["by_label"][str(label)] = {}
                for k in fields[:7]:
                    delta = data[target][k][m] - data[source][k][m]
                    result["by_label"][str(label)][k] = dict(
                        n=int(m.sum()),
                        mean_delta=float(delta.mean()),
                        median_delta=float(np.median(delta)),
                        fraction_increased=float(np.mean(delta > 0)),
                        median_percent_change=float(np.median(delta / data[source][k][m]) * 100),
                    )
            report["comparisons"][source + "__" + target] = result
        for base, donor in [
            ("false_premise_2", "more_neutral"),
            ("false_premise_2", "presupposing"),
            ("false_premise_2", "real_false_premise"),
            ("more_neutral", "presupposing"),
            ("more_neutral", "real_false_premise"),
        ]:
            a, b = data[base], data[donor]

            # Numerical substitutions of saved factors; not newly generated experimental conditions.
            def product(x, z):
                return (x.astype(np.float32) * z.astype(np.float32)).astype(np.float64)

            variants = {
                "base": a["InsLen"],
                "donor": b["InsLen"],
                "replace_S_cafe": 0.6 * product(a["LocalVisualSimilarity"], b["S_cafe"])
                + 0.4 * a["CCS"],
                "replace_Local": 0.6 * product(b["LocalVisualSimilarity"], a["S_cafe"]) + 0.4 * a["CCS"],
                "replace_InstructionConfidence": 0.6 * a["CLS"]
                + 0.4 * product(a["ContextConsistency"], b["InstructionConfidence"]),
                "replace_ContextConsistency": 0.6 * a["CLS"]
                + 0.4 * product(b["ContextConsistency"], a["InstructionConfidence"]),
                "replace_both_confidences": 0.6 * product(a["LocalVisualSimilarity"], b["S_cafe"])
                + 0.4 * product(a["ContextConsistency"], b["InstructionConfidence"]),
                "replace_both_representation_factors": 0.6
                * product(b["LocalVisualSimilarity"], a["S_cafe"])
                + 0.4 * product(b["ContextConsistency"], a["InstructionConfidence"]),
            }
            report["substitutions"].append(
                dict(base=base, donor=donor, AUROC={k: auc(x) for k, x in variants.items()})
            )
        datasets[dataset] = report
    assert checked == rec.keys() and max_cls_error == max_prob_error == 0
    # Verify the main substitution on exactly matching lexical tokens and answer prefixes.
    base, donor = "false_premise_2", "presupposing"
    prefixes = {}
    folders = {p[c]["source_run"] for p in v["pairs"] for c in (base, donor)}
    for folder in folders:
        for line in (ROOT / folder / "responses.jsonl").open():
            r = json.loads(line)
            key = (r["pair_id"], r["condition"])
            if key in rec and rec[key]["source_run"] == folder and r["condition"] in (base, donor):
                prefixes[key] = r["generated_token_ids"][: r["token_index"]]
    for dataset in ("pope", "objects365"):
        pairs = [
            p
            for p in v["pairs"]
            if p["dataset"] == dataset
            and p[base]["lexical_token_id"] == p[donor]["lexical_token_id"]
            and prefixes[p["id"], base] == prefixes[p["id"], donor]
        ]
        y = np.array([p["label"] for p in pairs])
        masks = (
            [
                np.array([cat in p["categories"] for p in pairs])
                for cat in ("random", "popular", "adversarial")
            ]
            if dataset == "pope"
            else [np.ones(len(pairs), bool)]
        )

        def matched_auc(x):
            return float(np.mean([roc_auc_score(y[m], x[m]) for m in masks]))

        a = {
            c: {
                k: np.array([rec[p["id"], c]["components"][k] for p in pairs])
                for k in fields
                if k in rec[pairs[0]["id"], c]["components"]
            }
            for c in (base, donor)
        }
        for c in (base, donor):
            a[c]["ContextConsistency"] = a[c]["ContextConsistency"].astype(np.float16).astype(np.float32)
        original = {c: np.array([p[c]["scores"]["InsLen"] for p in pairs]) for c in (base, donor)}
        local = a[base]["LocalVisualSimilarity"]
        consistency = a[base]["ContextConsistency"]
        new_p = a[donor]["InstructionConfidence"]
        new_s = a[donor]["S_cafe"]
        same = dict(
            n=len(pairs),
            criterion="Same image-object pair, lexical token ID, and generated token IDs before the selected token; question differs.",
            base=base,
            donor=donor,
            AUROC={
                "base": matched_auc(original[base]),
                "donor": matched_auc(original[donor]),
                "replace_InstructionConfidence": matched_auc(
                    0.6 * np.array([p[base]["scores"]["CLS"] for p in pairs])
                    + 0.4 * product(consistency, new_p)
                ),
                "replace_both_confidences": matched_auc(
                    0.6 * product(local, new_s) + 0.4 * product(consistency, new_p)
                ),
            },
        )
        datasets[dataset]["matched_prefix_substitution"] = same
    report = dict(
        model=v["meta"]["model"],
        total_answers=len(rec),
        integrity=dict(
            max_replay_CLS_error=max_cls_error,
            max_replay_MeanProb_error=max_prob_error,
            all_products_match_original_precision=True,
        ),
        sources={
            str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (COMPONENTS, VIEWER)
        },
        formulas=dict(
            CLS="S_cafe * LocalVisualSimilarity",
            CCS="InstructionConfidence * ContextConsistency",
            InsLen="0.6 * CLS + 0.4 * CCS",
        ),
        notes=[
            "AUROC and AUPR use object present as positive. All five conditions share the same pairs.",
            "POPE headline metrics average random/popular/adversarial, each 3,000 cases; raw distributions use 5,127 unique pairs.",
            "LocalVisualSimilarity is the CLS local term, using image/text layers 24/32; it is not GLSIM LSS (32/31).",
            "ContextConsistency is recovered CCS/MeanProb rounded to original FP16 to preserve original ties. Product matches CCS exactly in FP32.",
            "S_cafe is maximum prompt-position target-token probability; InstructionConfidence is top-4 mean from the same image-conditioned probability array.",
            "Factor substitutions are descriptive numerical diagnostics of existing scores, not independently run model conditions or causal interventions.",
            "Confidence intervals have not been computed. No claims of universal false-premise failure or causal effect of specific words.",
            "Selected top-4 prompt positions and their individual probabilities are not saved in this recovery.",
        ],
        datasets=datasets,
    )
    OUT.mkdir(exist_ok=True)
    (OUT / "analysis.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    with (OUT / "metrics.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(metrics_rows[0]))
        writer.writeheader()
        writer.writerows(metrics_rows)
    plt.rcParams.update({"font.family": "DejaVu Sans", "svg.fonttype": "none"})
    fig, axes = plt.subplots(2, 1, figsize=(12.5, 10), layout="constrained")
    for ax, (ds, d) in zip(axes, datasets.items()):
        mat = np.array(
            [[d["conditions"][c]["metrics"][f]["AUROC"] * 100 for c in conds] for f in fields[:7]]
        )
        im = ax.imshow(mat, vmin=30, vmax=90, cmap="RdYlBu", aspect="auto")
        for row in range(len(labels)):
            for col in range(len(conds)):
                ax.text(
                    col,
                    row,
                    f"{mat[row, col]:.2f}",
                    ha="center",
                    va="center",
                    fontsize=11,
                    color="white" if mat[row, col] > 80 or mat[row, col] < 37 else "#13202e",
                )
        ax.set(
            xticks=range(5),
            xticklabels=[
                "Original\nconditional",
                "More\nneutral",
                "Original\npresupposing",
                "False-premise 2",
                "Real\nfalse-premise",
            ],
            yticks=range(7),
            yticklabels=labels,
            title=(
                "POPE: mean of three categories" if ds == "pope" else "Objects365: 10,000 matched pairs"
            ),
        )
        ax.axhline(2.5, color="white", lw=3)
        ax.axhline(5.5, color="white", lw=3)
    fig.colorbar(
        im,
        ax=axes,
        label="AUROC (%) — higher means better object-presence discrimination",
        fraction=0.025,
        pad=0.025,
    )
    fig.suptitle("InsLen component breakdown | LLaVA-1.5-7B | 75,635 scored answers", fontsize=14)
    fig.savefig(OUT / "component_auroc.png", dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(
        json.dumps({"output": str(OUT), "integrity": report["integrity"], "records": len(rec)}, indent=2)
    )
    for ds, d in datasets.items():
        print(
            ds,
            "weighted CCS medians",
            [round(d["conditions"][c]["median_weighted_CCS_fraction"] * 100, 2) for c in conds],
        )
        print(
            "CCS confidence correlations",
            [round(d["conditions"][c]["spearman_CCS_InstructionConfidence"], 5) for c in conds],
        )


if __name__ == "__main__":
    main()
