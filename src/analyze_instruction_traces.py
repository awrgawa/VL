"""Locate peak target confidence in the sampled midterm questions."""

import json
from pathlib import Path
from collections import Counter
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main():
    RUN = ROOT / "results/extension/llava_find_only_20261027_205852_KST"
    selection = json.loads((RUN / "diagnostic_pairs.json").read_text())
    sel = {p["pair_id"]: p for p in selection["pairs"]}
    traces = [json.loads(l) for l in (RUN / "instruction_subset/instruction_traces.jsonl").open()]
    assert len(traces) == 1000 and len(sel) == 200
    wanted = {(t["source_run"], t["pair_id"], t["condition"]) for t in traces}
    records = {}
    for folder in {key[0] for key in wanted}:
        for line in (ROOT / folder / "responses.jsonl").open():
            r = json.loads(line)
            key = (folder, r["pair_id"], r["condition"])
            if key in wanted:
                records[key] = r
    assert len(records) == 1000
    rows = []
    for t in traces:
        p = sel[t["pair_id"]]
        q = t["instruction_trace"]
        r = records[t["source_run"], t["pair_id"], t["condition"]]
        ids = r["prompt_token_ids"]
        start = q["instruction_start_position"]
        token = t["lexical_token_id"]
        occurrences = [pos for pos in range(start, len(ids)) if ids[pos] == token]
        maxpos = q["S_cafe_prompt_position"]
        selected = q["selected_positions"]
        assert all(ids[s["prompt_position"]] == s["input_token"]["token_id"] for s in selected)
        assert all(
            (None if s["prompt_position"] + 1 == len(ids) else ids[s["prompt_position"] + 1])
            == (None if s["next_prompt_token"] is None else s["next_prompt_token"]["token_id"])
            for s in selected
        )
        assert selected[0]["prompt_position"] == maxpos
        assert selected[0]["inslen"]["target_probability"] == q["S_cafe"]
        assert (
            abs(
                np.mean([s["inslen"]["target_probability"] for s in selected])
                - q["InstructionConfidence"]
            )
            < 1e-10
        )
        d = {k: t[k] for k in ["pair_id", "dataset", "condition", "target", "label", "question"]}
        d.update(
            reason=p["reason"],
            occurrences=occurrences,
            max_prompt_position=maxpos,
            S=q["S_cafe"],
            P=q["InstructionConfidence"],
            max_input_piece=selected[0]["input_token"]["piece"],
            max_prefix=selected[0]["prefix_text"],
            max_next_piece=selected[0]["next_prompt_token"]["piece"]
            if selected[0]["next_prompt_token"]
            else None,
            max_inslen_target_rank=selected[0]["inslen"]["target_rank"],
            max_unscaled_probability=selected[0]["unscaled"]["target_probability"],
            max_before_first=len(occurrences) >= 1 and maxpos == occurrences[0] - 1,
            max_before_second=len(occurrences) >= 2 and maxpos == occurrences[1] - 1,
            any_before_second=len(occurrences) >= 2
            and any(s["prompt_position"] == occurrences[1] - 1 for s in selected),
            any_assistant_colon=any(s["prompt_position"] == len(ids) - 1 for s in selected),
            max_assistant_colon=maxpos == len(ids) - 1,
            selected=[
                dict(
                    position=s["prompt_position"],
                    piece=s["input_token"]["piece"],
                    nextpiece=s["next_prompt_token"]["piece"] if s["next_prompt_token"] else None,
                    prefix=s["prefix_text"],
                    p=s["inslen"]["target_probability"],
                    unscaledp=s["unscaled"]["target_probability"],
                    rank=s["inslen"]["target_rank"],
                    top=s["inslen"]["top10"][0]["piece"],
                )
                for s in selected
            ],
        )
        rows.append(d)
    lookup = {(r["pair_id"], r["condition"]): r for r in rows}
    summary = {}
    for dataset in ["pope", "objects365"]:
        summary[dataset] = {}
        for reason in ["all", "stratified_random", "largest_confidence_ratio"]:
            group = [
                r for r in rows if r["dataset"] == dataset and (reason == "all" or r["reason"] == reason)
            ]
            summary[dataset][reason] = {}
            for c in [
                "conditional",
                "more_neutral",
                "presupposing",
                "false_premise_2",
                "real_false_premise",
            ]:
                rs = [r for r in group if r["condition"] == c]
                v = {
                    "n": len(rs),
                    "lexical_occurrence_counts": dict(Counter(len(r["occurrences"]) for r in rs)),
                    **{
                        k: sum(r[k] for r in rs)
                        for k in [
                            "max_before_first",
                            "max_before_second",
                            "any_before_second",
                            "max_assistant_colon",
                            "any_assistant_colon",
                        ]
                    },
                    "max_token_pieces": dict(Counter(r["max_input_piece"] for r in rs)),
                    "top4_token_pieces": dict(Counter(s["piece"] for r in rs for s in r["selected"])),
                    "max_target_rank1": sum(r["max_inslen_target_rank"] == 1 for r in rs),
                    "median_max_unscaled_probability_percent": float(
                        np.median([r["max_unscaled_probability"] for r in rs]) * 100
                    ),
                }
                summary[dataset][reason][c] = v
                if c in ["presupposing", "false_premise_2"]:
                    print(dataset, reason, c, v)
    # Complete records suffice to choose examples without cherry-picking unrecorded cases.
    report = {
        "sources": {
            "selection": str(RUN / "diagnostic_pairs.json"),
            "traces": str(RUN / "instruction_subset/instruction_traces.jsonl"),
        },
        "definitions": {
            "max_before_second": "Maximum over included prompt positions is exactly one token before the second occurrence of the scored lexical token ID. Checked against original full prompt_token_ids.",
            "probabilities": "Image-conditioned layer22 lm_head softmax; InsLen scale=0.1, unscaled scale=1.0, neither final generation distribution.",
            "selection_caveat": selection["selection"],
            "counterfactual_caveat": "A maximum immediately before the repeated object is consistent with prompt repetition influencing confidence, not proof of repetition as sole causal explanation.",
        },
        "summary": summary,
        "records": rows,
    }
    (RUN / "instruction_subset/trace_audit.json").write_text(json.dumps(report, indent=2))
    print("EXAMPLES")
    for dataset in ["pope", "objects365"]:
        rs = [
            r
            for r in rows
            if r["dataset"] == dataset
            and r["condition"] == "false_premise_2"
            and r["reason"] == "stratified_random"
            and r["label"] == 0
        ]
        for r in sorted(
            rs, key=lambda r: r["P"] / lookup[r["pair_id"], "presupposing"]["P"], reverse=True
        )[:3]:
            a = lookup[r["pair_id"], "presupposing"]
            print(
                dataset,
                r["pair_id"],
                r["target"],
                "P_ratio",
                r["P"] / a["P"],
                "S_ratio",
                r["S"] / a["S"],
            )
            print("Where", a["selected"])
            print("FP2", r["selected"])
    print("EXCEPTIONS FP2 max not second")
    for r in rows:
        if r["condition"] == "false_premise_2" and not r["max_before_second"]:
            print(
                r["dataset"],
                r["reason"],
                r["target"],
                r["label"],
                r["occurrences"],
                r["max_prefix"],
                r["max_input_piece"],
                r["max_next_piece"],
                r["S"],
            )


if __name__ == "__main__":
    main()
