"""Join reviewed answers for the midterm figures and component analysis."""

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from collections import Counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "vis"
DEFAULT_RUN = ROOT / "results/extension/llava_real_false_premise_gpu3_20261027_001511_KST"
ORIGINAL_RUN = ROOT / "results/extension/llava_4gpu_20261026_174411_KST"
CONDITIONS = ("conditional", "more_neutral", "presupposing", "false_premise_2", "real_false_premise")
ORIGINAL_CONDITIONS = ("conditional", "presupposing")
NEW_CONDITIONS = ("more_neutral", "false_premise_2", "real_false_premise")
LABELS = dict(
    zip(
        CONDITIONS,
        (
            "Original conditional",
            "More neutral",
            "Original presupposing",
            "False-premise 2",
            "Real false-premise",
        ),
    )
)
PLOT_LABELS = ("Conditional", "More neutral", "Where", "Find + Where", "Attribute / activity")
REFERENCE = "more_neutral"
METHODS = ("SVAR", "GLSIM", "InsLen", "CLS", "CCS", "LSS", "Global", "MeanProb")
NAMES = {"pope": "POPE", "objects365": "Objects365"}
COLORS = ("#637c9b", "#237e70", "#bc8845", "#bb514b", "#8564a7")


def load_dataset(run, original_run, dataset, token_pieces):
    original = original_run / "merged" / dataset
    current = run / dataset
    correction_folder = run / "original_prompt_corrections"
    records, sources, corrections = {}, {}, {}
    settings = (
        "model_path",
        "model",
        "temperature",
        "max_tokens",
        "seed",
        "detector_params",
        "inslen_weights",
        "glsim_weights",
    )
    reference_config = json.loads((current / "config.json").read_text())
    for name, folder, allowed in (
        ("original", original, ORIGINAL_CONDITIONS),
        ("new", current, NEW_CONDITIONS),
    ):
        config = json.loads((folder / "config.json").read_text())
        assert all(config[key] == reference_config[key] for key in settings), folder
        for line in (folder / "responses.jsonl").open():
            record = json.loads(line)
            key = (record["pair_id"], record["condition"])
            assert key not in records and key[1] in allowed, key
            record["source_run"] = str(folder.relative_to(ROOT))
            records[key] = record
        sources[name] = file_sources(folder)
    if dataset == "objects365":
        config = json.loads((correction_folder / "config.json").read_text())
        assert all(config[key] == reference_config[key] for key in settings)
        patch_pairs = [
            json.loads(line)
            for line in (correction_folder / "data/objects365.jsonl").read_text().splitlines()
        ]
        expected = {(p["pair_id"], c) for p in patch_pairs for c in ORIGINAL_CONDITIONS}
        replaced = set()
        for line in (correction_folder / "responses.jsonl").open():
            record = json.loads(line)
            key = (record["pair_id"], record["condition"])
            assert key in expected and key not in replaced and key in records, key
            previous = records[key]
            assert all(
                previous[k] == record[k]
                for k in ("dataset", "image", "label", "source", "generation_seed")
            ), key
            corrections[record["pair_id"]] = {
                "original_target": previous["target"],
                "target": record["target"],
                "original_object": previous["object"],
                "object": record["object"],
                "note": "The original two prompts were rerun with the corrected name. The image and ground-truth label are unchanged.",
            }
            record["source_run"] = str(correction_folder.relative_to(ROOT))
            records[key] = record
            replaced.add(key)
        assert replaced == expected and len(replaced) == 30
        sources["name_corrections"] = file_sources(correction_folder)
    grouped = {}
    for record in records.values():
        key, condition = record["pair_id"], record["condition"]
        if key not in grouped:
            grouped[key] = {
                "id": key,
                **{k: record[k] for k in ("dataset", "image", "target", "object", "label", "source")},
            }
            grouped[key]["categories"] = sorted(
                {s["category"] for s in record["source"] if "category" in s}
            )
            if key in corrections:
                grouped[key]["correction"] = corrections[key]
        pair = grouped[key]
        assert condition in CONDITIONS and condition not in pair, (key, condition)
        assert all(
            pair[k] == record[k] for k in ("dataset", "image", "target", "object", "label", "source")
        )
        pair[condition] = {
            k: record.get(k)
            for k in (
                "question",
                "answer",
                "span",
                "status",
                "token_index",
                "lexical_token_id",
                "scores",
                "review",
                "mention_count",
                "generation_seed",
                "source_run",
            )
        }
        pair[condition]["token_piece"] = token_pieces.get(record["lexical_token_id"])
        if record["scores"] is not None:
            score = record["scores"]
            assert all(np.isfinite(score[m]) for m in METHODS)
            assert np.isclose(
                score["InsLen"], 0.6 * score["CLS"] + 0.4 * score["CCS"], rtol=1e-10, atol=0
            )
            assert np.isclose(
                score["GLSIM"], 0.5 * score["Global"] + 0.5 * score["LSS"], rtol=1e-10, atol=0
            )
            start, end = record["span"]
            assert 0 <= start < end <= len(record["answer"])
    pairs = list(grouped.values())
    assert all(all(c in p for c in CONDITIONS) for p in pairs)
    stored = json.loads((current / "summary.json").read_text())
    assert len(pairs) == stored["overall"]["expected_pairs"]
    for image in {p["image"] for p in pairs}:
        assert (ROOT / image).is_file(), f"Missing image: {image}"
    return pairs, stored, sources


def file_sources(folder):
    return {
        name: {
            "path": str(folder / name),
            "sha256": hashlib.sha256((folder / name).read_bytes()).hexdigest(),
        }
        for name in ("responses.jsonl", "summary.json", "config.json")
    }


def metrics(pairs):
    labels = [p["label"] for p in pairs]
    return {
        c: {
            m: {
                "AUROC": float(roc_auc_score(labels, [p[c]["scores"][m] for p in pairs])),
                "AUPR": float(average_precision_score(labels, [p[c]["scores"][m] for p in pairs])),
            }
            for m in METHODS
        }
        for c in CONDITIONS
    }


def check_metrics(actual, expected):
    for c in NEW_CONDITIONS:
        for m in METHODS:
            for metric in ("AUROC", "AUPR"):
                assert np.isclose(actual[c][m][metric], expected[c][m][metric], rtol=0, atol=1e-12), (
                    c,
                    m,
                    metric,
                )


def score_array(pairs, condition, method):
    return np.array([p[condition]["scores"][method] for p in pairs])


def describe(pairs, stored):
    paired = [p for p in pairs if all(p[c]["scores"] is not None for c in CONDITIONS)]
    assert len(paired) == stored["overall"]["paired_scored"]
    overall = metrics(paired)
    check_metrics(overall, {c: stored["overall"]["conditions"][c]["metrics"] for c in NEW_CONDITIONS})
    headline = overall
    if pairs[0]["dataset"] == "pope":
        categories = {}
        for category in ("random", "popular", "adversarial"):
            category_pairs = [p for p in paired if category in p["categories"]]
            categories[category] = metrics(category_pairs)
            check_metrics(
                categories[category],
                {c: stored["categories"][category]["conditions"][c]["metrics"] for c in NEW_CONDITIONS},
            )
        headline = {
            c: {
                m: {
                    metric: float(np.mean([v[c][m][metric] for v in categories.values()]))
                    for metric in ("AUROC", "AUPR")
                }
                for m in METHODS
            }
            for c in CONDITIONS
        }
        check_metrics(headline, stored["category_mean"])
    report = {
        "pairs": len(pairs),
        "paired_scored": len(paired),
        "headline": headline,
        "pooled_metrics": overall,
        "conditions": {},
        "comparisons": {},
        "manual_answers": sum(p[c].get("review") is not None for p in pairs for c in CONDITIONS),
        "corrected_pairs": sum("correction" in p for p in pairs),
    }
    for c in CONDITIONS:
        inslen, cls, ccs, prob = [
            score_array(paired, c, m) for m in ("InsLen", "CLS", "CCS", "MeanProb")
        ]
        report["conditions"][c] = {
            "median_weighted_CCS_fraction": float(np.median(0.4 * ccs / inslen)),
            "fraction_weighted_CCS_larger_than_weighted_CLS": float(np.mean(0.4 * ccs > 0.6 * cls)),
            "spearman_CCS_MeanProb": float(spearmanr(ccs, prob).statistic),
            "spearman_InsLen_CCS": float(spearmanr(inslen, ccs).statistic),
            "median_CCS_over_MeanProb": float(np.median(ccs / prob)),
            "median_target_token_index": float(np.median([p[c]["token_index"] for p in paired])),
            "mean_scores_by_label": {
                str(label): {
                    m: float(np.mean([p[c]["scores"][m] for p in paired if p["label"] == label]))
                    for m in METHODS
                }
                for label in (0, 1)
            },
        }
    for c in CONDITIONS:
        if c == REFERENCE:
            continue
        change = {
            "reference": REFERENCE,
            "metric_deltas": {
                m: {
                    metric: headline[c][m][metric] - headline[REFERENCE][m][metric]
                    for metric in ("AUROC", "AUPR")
                }
                for m in METHODS
            },
            "score_changes_by_label": {},
        }
        for label in (0, 1):
            rows = [p for p in paired if p["label"] == label]
            change["score_changes_by_label"][str(label)] = {}
            for m in METHODS:
                delta = score_array(rows, c, m) - score_array(rows, REFERENCE, m)
                change["score_changes_by_label"][str(label)][m] = {
                    "n": len(rows),
                    "mean": float(delta.mean()),
                    "median": float(np.median(delta)),
                    "fraction_increased": float(np.mean(delta > 0)),
                }
        change["same_token_index_fraction"] = float(
            np.mean([p[c]["token_index"] == p[REFERENCE]["token_index"] for p in paired])
        )
        change["same_lexical_token_fraction"] = float(
            np.mean([p[c]["lexical_token_id"] == p[REFERENCE]["lexical_token_id"] for p in paired])
        )
        report["comparisons"][c] = change
    return report, paired


def save_figure(fig, name):
    for extension in ("png", "svg"):
        fig.savefig(
            OUT / "figures" / f"{name}.{extension}",
            dpi=180,
            bbox_inches="tight",
            facecolor=fig.get_facecolor(),
        )
    plt.close(fig)


def figures(reports, paired):
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.labelcolor": "#42524f",
            "text.color": "#243a36",
            "axes.edgecolor": "#c9d1c9",
            "grid.color": "#dce2d9",
            "figure.facecolor": "#fbfaf5",
            "axes.facecolor": "#fbfaf5",
            "svg.fonttype": "none",
        }
    )
    fig, axes = plt.subplots(2, 1, figsize=(11, 9.5), layout="constrained")
    for ax, (dataset, report) in zip(axes, reports.items()):
        values = np.array(
            [[report["headline"][c][m]["AUROC"] * 100 for c in CONDITIONS] for m in METHODS]
        )
        heatmap = ax.imshow(values, vmin=0, vmax=100, cmap="YlGnBu", aspect="auto")
        for row in range(len(METHODS)):
            for col in range(len(CONDITIONS)):
                ax.text(
                    col,
                    row,
                    f"{values[row, col]:.2f}",
                    ha="center",
                    va="center",
                    color="white" if values[row, col] >= 65 else "#172b33",
                    fontsize=10,
                )
        ax.set(
            xticks=range(len(CONDITIONS)),
            xticklabels=PLOT_LABELS,
            yticks=range(len(METHODS)),
            yticklabels=METHODS,
            title=NAMES[dataset]
            + (
                "  /  mean of 3 POPE categories"
                if dataset == "pope"
                else "  /  matched image-object pairs"
            ),
        )
    fig.colorbar(heatmap, ax=axes, label="AUROC (%)", fraction=0.025, pad=0.02)
    fig.suptitle("Object-presence discrimination across five prompt conditions", fontsize=14)
    save_figure(fig, "auroc")

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    for row, (dataset, rows) in enumerate(paired.items()):
        for col, method in enumerate(("InsLen", "GLSIM")):
            ax = axes[row, col]
            for label, ls in ((0, "--"), (1, "-")):
                selected = [p for p in rows if p["label"] == label]
                for c, color in zip(CONDITIONS, COLORS):
                    x = np.sort(score_array(selected, c, method))
                    ax.plot(x, np.arange(1, len(x) + 1) / len(x), color=color, ls=ls, lw=1.7, alpha=0.9)
            if method == "InsLen":
                ax.set_xscale("log")
            ax.set(
                title=f"{NAMES[dataset]}  /  {method}",
                xlabel="Raw score" + (" (log scale)" if method == "InsLen" else ""),
                ylabel="Fraction at or below this score",
                ylim=(0, 1),
            )
            ax.grid(alpha=0.4)
    handles = [Line2D([0], [0], color=color, label=name) for color, name in zip(COLORS, PLOT_LABELS)]
    handles += [
        Line2D([0], [0], color="#334540", ls=ls, label=label)
        for ls, label in (("-", "Present"), ("--", "Absent"))
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=9)
    fig.suptitle("Present vs absent distributions / identical pairs in all five conditions", fontsize=14)
    fig.tight_layout(rect=(0, 0.09, 1, 0.96))
    save_figure(fig, "score_distributions")

    fig, axes = plt.subplots(2, 2, figsize=(11, 8), layout="constrained")
    for col, (dataset, rows) in enumerate(paired.items()):
        for ci, c in enumerate(CONDITIONS):
            inslen, ccs, prob = [score_array(rows, c, m) for m in ("InsLen", "CCS", "MeanProb")]
            share = np.sort(0.4 * ccs / inslen * 100)
            axes[0, col].plot(
                share,
                np.arange(1, len(share) + 1) / len(share),
                color=COLORS[ci],
                label=f"{PLOT_LABELS[ci]} / {np.median(share):.1f}%",
            )
            ratio = np.sort(ccs / prob)
            axes[1, col].plot(
                ratio,
                np.arange(1, len(ratio) + 1) / len(ratio),
                color=COLORS[ci],
                label=f"{PLOT_LABELS[ci]} / rho={spearmanr(ccs, prob).statistic:.3f}",
            )
        axes[0, col].set(
            title=NAMES[dataset],
            xlabel="0.4 x CCS / InsLen (%)",
            ylabel="Cumulative fraction",
            ylim=(0, 1),
        )
        axes[1, col].set(
            xlabel="CCS / MeanProb = distance correction factor",
            ylabel="Cumulative fraction",
            ylim=(0, 1),
        )
        axes[1, col].axvline(1, color="#a9b2aa", ls=":", lw=1)
        for ax in axes[:, col]:
            ax.legend(fontsize=8, loc="upper left", frameon=False)
            ax.grid(alpha=0.4)
    fig.suptitle("CCS score magnitude and association with MeanProb", fontsize=14)
    save_figure(fig, "components")

    fig, axes = plt.subplots(2, 1, figsize=(11, 8.5), layout="constrained")
    for ax, (dataset, rows) in zip(axes, paired.items()):
        indices = list(range(12))  # Last bin contains every position >= 11.
        x = np.arange(len(indices))
        for ci, c in enumerate(CONDITIONS):
            counts = Counter(min(p[c]["token_index"], 11) for p in rows)
            percentages = np.array([counts[i] for i in indices]) / len(rows) * 100
            median = np.median([p[c]["token_index"] for p in rows])
            ax.bar(
                x + (ci - 2) * 0.15,
                percentages,
                width=0.14,
                color=COLORS[ci],
                label=f"{PLOT_LABELS[ci]} / median {median:.0f}",
            )
        ax.set(
            xticks=x,
            xticklabels=[*range(11), "11+"],
            ylim=(0, 105),
            ylabel="Scored responses (%)",
            title=NAMES[dataset],
            xlabel="Target token index (0-based)",
        )
        ax.grid(axis="y", alpha=0.4)
        ax.set_axisbelow(True)
        ax.legend(frameon=False, loc="upper right", fontsize=8)
    fig.suptitle("Scoring positions across naturally generated responses", fontsize=14)
    save_figure(fig, "response_context")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN, help="Completed three-condition run")
    parser.add_argument(
        "--original-run",
        type=Path,
        default=ORIGINAL_RUN,
        help="Original two-condition run with merged results",
    )
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    run, original_run = args.run.resolve(), args.original_run.resolve()
    config = json.loads((run / "pope/config.json").read_text())
    vocabulary = json.loads((Path(config["model_path"]) / "tokenizer.json").read_text())["model"][
        "vocab"
    ]
    token_pieces = {index: token for token, index in vocabulary.items()}
    (OUT / "figures").mkdir(exist_ok=True)
    all_pairs, reports, paired, sources = [], {}, {}, {}
    for dataset in NAMES:
        pairs, stored, sources[dataset] = load_dataset(run, original_run, dataset, token_pieces)
        reports[dataset], paired[dataset] = describe(pairs, stored)
        all_pairs.extend(pairs)
        assert all(len({p[c]["generation_seed"] for c in CONDITIONS}) == 1 for p in pairs)
        print(
            f"{dataset}: {len(pairs):,} pairs, {len(paired[dataset]):,} scored in all five conditions; new-run metrics verified.",
            flush=True,
        )
    figures(reports, paired)
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    data = {
        "meta": {
            "model": "LLaVA-1.5-7B",
            "generated_at": now,
            "total_answers": len(all_pairs) * len(CONDITIONS),
            "conditions": list(CONDITIONS),
            "condition_labels": LABELS,
        },
        "summary": {d: report["headline"] for d, report in reports.items()},
        "pairs": all_pairs,
    }
    encoded = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    encoded = encoded.replace("<", "\\u003c").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")
    temporary = OUT / "data.js.tmp"
    temporary.write_text("window.PRESENCE_DATA = " + encoded + ";\n")
    temporary.replace(OUT / "data.js")
    analysis = {
        "generated_at": now,
        "sources": sources,
        "conditions": list(CONDITIONS),
        "population": "identical image-object pairs scored in all five conditions; corrected original prompts overlaid by exact key",
        "headline_aggregation": "POPE: mean of three category metrics; Objects365: all paired scored cases",
        "datasets": reports,
    }
    temporary = OUT / "analysis.json.tmp"
    temporary.write_text(json.dumps(analysis, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(OUT / "analysis.json")
    print(
        f"Built {OUT / 'data.js'} data for {len(all_pairs):,} pairs / {len(all_pairs) * len(CONDITIONS):,} answers.",
        flush=True,
    )


if __name__ == "__main__":
    main()
