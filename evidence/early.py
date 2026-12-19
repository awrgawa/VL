"""Summarize archived benchmark, midterm and prompt experiments on CPU."""

import argparse
import json
from math import isclose
from pathlib import Path
from statistics import mean


def pair(values):
    return "/".join(f"{value:.2f}" for value in values)


def interval(values):
    return f"[{values[0]:.2f}, {values[1]:.2f}]"


def change(values):
    return values[1] - values[0]


def benchmark(data, tables):
    rows, yes = data["reproduction"], data["yes_only"]
    if len(rows) != 27 or len(yes) != 9:
        raise ValueError("Expected 27 benchmark results and nine affirmative-only comparisons")
    close = sum(abs(row["test"][0] - row["paper"][0]) <= 5 for row in rows)
    print(
        f"Benchmark reproduction (Tables 8–9)    {close}/{len(rows)} test AUROCs within five points of the paper"
    )
    if not tables:
        return
    print("Table 8    AUROC/AP (%)    POPE pools Yes and No, with correct answers positive")
    print(
        "Benchmark  Model     Method        Paper      Midterm   Validation         Test    Test − paper    Test AUROC 95% CI"
    )
    for row in rows:
        gap = "/".join(f"{test - ref:+.2f}" for test, ref in zip(row["test"], row["paper"]))
        print(
            f"{row['dataset']:<11}{row['model']:<10}{row['method']:<6}"
            f"{pair(row['paper']):>13}{pair(row['midterm']):>13}{pair(row['validation']):>13}"
            f"{pair(row['test']):>13}{gap:>16}{interval(row['test_auroc_ci95']):>21}"
        )
    print("\nTable 9    Affirmative POPE answers only    Filter retains the pooled settings")
    print("Model     Method      Midterm       Filter      Yes val     Yes test    Test AUROC 95% CI")
    for row in yes:
        print(
            f"{row['model']:<10}{row['method']:<6}{pair(row['midterm']):>13}{pair(row['filter_only']):>13}"
            f"{pair(row['validation']):>13}{pair(row['test']):>13}{interval(row['test_auroc_ci95']):>21}"
        )


def midterm(study):
    print("\nMidterm    LLaVA-1.5 natural answers (Figure 1)")
    scores = [row for ds in study.values() for row in ds["auroc"].values()]
    wins = sum(s["CLS"] > s["InsLen"] for s in scores)
    print(f"CLS outranked InsLen in {wins}/{len(scores)} dataset–prompt conditions.")
    for dataset, row in study.items():
        name = {"pope": "POPE", "objects365": "Objects365"}[dataset]
        a = row["auroc"]
        print(
            f"{name:<12}Where → Find    InsLen {a['presupposing']['InsLen']:.2f} → {a['find_only']['InsLen']:.2f}"
            f"    GLSim {a['presupposing']['GLSIM']:.2f} → {a['find_only']['GLSIM']:.2f}"
        )
        print(
            f"{'':12}Repeated with Where confidence    {a['false_premise_2']['InsLen']:.2f} → "
            f"{row['repeated_with_where_confidence']:.2f}    Peak before the second name in "
            f"{row['repeated_peak_before_second']}/{row['stratified_sample']} sampled replies"
        )


def initial(study, tables):
    cells = list(study.values())
    valid = sum(all(row["validation_mentions"]) for row in cells)
    delta = mean(change(row["natural_C_Repeated"]) for row in cells)
    print("\nInitial study    Seed 9173")
    print(f"Both labels appeared in validation captions in {valid}/{len(cells)} cells.")
    print(f"Matched natural answers    Conditional → Repeated    InsLen {delta:+.2f} points")
    if not tables:
        return
    print("Table 12    Fixed-answer AUROC (%) and change in G = InsLen − LSS")
    print(
        "Model/data                InsLen C/Where  LSS C/Where       ΔG [95% CI]          Paraphrase ΔG [95% CI]"
    )
    for name, row in study.items():
        if "primary" not in row:
            continue
        original = row["primary"]
        line = f"{name:<26}{pair(original['InsLen']):>14}{pair(original['LSS']):>14}"
        for variant in ("primary", "paraphrase"):
            item = row[variant]
            gain = change(item["InsLen"]) - change(item["LSS"])
            line += f"    {gain:+6.2f} {interval(item['delta_G_ci95'])}"
        print(line)
    print("\nTable 30    Generic caption mentions (present/absent) and test AUROC/AP (%)")
    print("Model/data               Validation        Test      InsLen")
    for name, row in study.items():
        val, test = ("/".join(map(str, row[k + "_mentions"])) for k in ("validation", "test"))
        print(f"{name:<24}{val:>11}{test:>12}{pair(row['test_caption']):>13}")


def discovery(study, tables):
    print("\nDiscovery study    Seed 9174    C = Conditional")
    print("Table 3    Matched AUROC changes in points across nine model–dataset cells")
    print("Answers     Prompt change    InsLen    GLSim     SVAR      LSS")
    for mode in ("fixed", "natural"):
        run = study[mode]
        cells = list(run["cells"].values())
        for comparison, changes in run["changes"].items():
            scores = "".join(f"{changes[key]:+9.2f}" for key in ("InsLen", "GLSIM", "SVAR", "LSS"))
            print(f"{mode:<12}{comparison:<13}{scores}")
        delta = mean(row["Repeated"] - row["C"] for row in cells)
        if len(cells) != 9 or not isclose(delta, run["changes"]["C→Repeated"]["InsLen"]):
            raise ValueError(f"Inconsistent discovery average for {mode}")
    if tables:
        print("\nTable 13    Matched InsLen AUROC (%) and change in points")
        print("Answers    Model/data                     C   Repeated     Change [95% CI]")
        for mode in ("fixed", "natural"):
            run = study[mode]
            rows = run["cells"]
            average = {key: mean(row[key] for row in rows.values()) for key in ("C", "Repeated")}
            average["change_ci95"] = run["change_ci95"]
            for name, row in {**rows, "Average": average}.items():
                print(
                    f"{mode:<11}{name:<25}{row['C']:7.2f}{row['Repeated']:10.2f}"
                    f"    {row['Repeated'] - row['C']:+6.2f} {interval(row['change_ci95'])}"
                )
    cells = list(study["fixed"]["cells"].values())
    hits = sum(row["peak_before_second"] for row in cells)
    total = sum(row["pairs"] for row in cells)
    print(f"\nPeak before the second name in {hits:,}/{total:,} fixed answers ({hits / total:.2%}).")
    print("Table 14    Swap the two confidence terms on fixed answers")
    for key, ci in study["swap_ci95"].items():
        recipient, donor = key.split("_from_")
        before, after, ref = (mean(row[k] for row in cells) for k in (recipient, key, donor))
        print(
            f"{recipient} ← {donor}    {before:.2f} → {after:.2f}    Donor {ref:.2f}    "
            f"Change {after - before:+.2f} {interval(ci['gain'])}    "
            f"vs. donor {after - ref:+.2f} {interval(ci['vs_donor'])}"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables", action="store_true", help="Also print tables 8, 9, 12, 13 and 30")
    args = parser.parse_args()
    data = json.loads(Path(__file__).with_name("early.json").read_text(encoding="utf-8"))
    benchmark(data, args.tables)
    midterm(data["midterm"])
    initial(data["initial"], args.tables)
    discovery(data["discovery"], args.tables)


if __name__ == "__main__":
    main()
