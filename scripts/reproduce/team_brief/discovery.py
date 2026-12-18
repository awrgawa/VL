"""Render the 9174 discovery results for the self-contained team handoff.

Read only the additional test split. The pooled report would count the
earlier experiment again. Keep the three analysis populations separate
because generated responses have incomplete and token-dependent coverage.
"""
from __future__ import annotations

import json
from pathlib import Path
from statistics import mean


_MODELS = {
    "llava-1.5-7b-hf": "LLaVA",
    "QwenVL3": "Qwen",
    "llava-one-version1.5": "OV",
}
_DATA = {"pope": "POPE", "mscoco": "COCO", "objects365": "O365"}
_C, _W, _X, _G = "conditional", "presupposing", "false_premise_2", "generic"
_LABEL = {
    _C: "C", _W: "Where", "conditional_paraphrase": "C′",
    "presupposing_paraphrase": "Where′", "find_only": "Find", _X: "FP2",
    "please_find": "Please", "find_where_pronoun": "Pronoun",
    "find_where_located": "Located", _G: "Generic",
}
_METHODS = ["InsLen", "GLSIM", "SVAR", "LSS"]
_PARTS = ["CLS", "CCS", "CAFe", "InstructionConfidence"]
_CELLS = {f"{model}/{ds}": f"{m} {d}"
          for model, m in _MODELS.items() for ds, d in _DATA.items()}


def _table(header, rows):
    def line(values):
        if len(values) != len(header):
            raise ValueError(f"Columns differ in {header} and {values}")
        return "|" + "|".join(map(str, values)) + "|"

    return "\n".join([line(header), line(["---"] * len(header)), *map(line, rows)])


def _fold(title, *body):
    return "\n\n".join([f"<details><summary>{title}</summary>", *body, "</details>"])


def _ci(result, key="estimate", scale=1):
    lo, hi = result["ci95"]
    return f"{scale * result[key]:.2f} [{scale * lo:.2f}, {scale * hi:.2f}]".replace("-", "−")


def _both(row, scale=1):
    return f"{row['AUROC'] * scale:.2f}/{row['AUPR'] * scale:.2f}"


def _intro(teacher, extra, natural):
    rows = []
    for mode, stage in (("Natural", natural), ("Fixed", extra)):
        common = [cell["matched"]["C→FP2"] for cell in stage["cells"].values()]
        for method in _METHODS:
            def levels(metric):
                return " → ".join(f"{mean(pair[p][method][metric] for pair in common):.2f}"
                                  for p in (_C, _X))

            effect = stage["macro"]["effects"]["C→FP2"]["methods"][method]
            rows.append([mode, method, levels("AUROC"), _ci(effect), levels("AUPR")])

    original = teacher["macro"]["effects"]["C→Where"]
    return [
        "## D. Why we changed the confidence terms",
        "**Where gave mixed results.** In run 9174, changing C to Where with the answer fixed "
        f"moved InsLen AUROC by {original['methods']['InsLen']['estimate']:.2f} points on average. "
        "It fell in six of nine model–dataset combinations but rose by 6.61 points for LLaVA on MSCOCO. "
        f"Subtracting the LSS change gave ΔG = {_ci(original['inslen_minus']['LSS'])} points.",
        "**FP2 lowered InsLen AUROC in all nine combinations.** Compare “Is there a dog in the image? "
        "If so, where?” (C) with “Find the dog in the image. Where is the dog?” (FP2). "
        "The decline held for both fixed and natural answers. All 18 individual 95% intervals "
        "were below zero. InsLen had the largest average drop. For OneVision on Objects365 with "
        "fixed answers, SVAR lost 3.75 points and InsLen lost 2.18.",
        _table(["Response", "Score", "AUROC C → FP2", "Change in points [95% CI]", "AUPR C → FP2"], rows),
        "Each image contributed one present and one absent object. The table compares the same "
        "targets under C and FP2 within each response mode.",
        "**Swapping the confidence values nearly reversed the result.** We kept the image, fixed answer "
        "and FP2 similarity terms and took the two confidence values from C. FP2 rose from 57.53 to "
        "75.05, close to C’s 75.14. In the reverse swap, C fell to 57.64. This led us to try one "
        "generic instruction as the source of confidence for every question. We developed V1 and V2 "
        "on these images and tested them on new MSCOCO images in section E.",
    ]


def _design():
    prompts = [
        ["C", "Is there a dog in the image? If so, where?"],
        ["Where", "Where is the dog in the image?"],
        ["C′", "Can you see a dog in this image? If so, describe its location."],
        ["Where′", "Can you tell me where the dog is in this image?"],
        ["Find", "Find the dog in the image."],
        ["FP2", "Find the dog in the image. Where is the dog?"],
        ["Please", "Please find the dog in the image."],
        ["Pronoun", "Find the dog in the image. Where is it?"],
        ["Located", "Find the dog in the image. Where is it located?"],
        ["Generic", "Describe the visible objects in the image."],
    ]
    return _fold(
        "D1. How to read the discovery tables and all ten prompts",
        "Run 9174 used 186 POPE-derived, 1,000 MSCOCO and 1,000 Objects365 test images. Three models shared "
        "4,372 image–object pairs, giving 13,116 model–pair observations per fixed prompt. "
        "LLaVA, Qwen and OV denote LLaVA-1.5, Qwen3-VL and OneVision-1.5. "
        "COCO and O365 stand for MSCOCO and Objects365.",
        "We excluded the earlier 9173 validation and test images from this test set. LLaVA’s natural POPE and "
        "Objects365 answers came from the midterm archive. The later validation exclusion list "
        "removed 38 of these 186 POPE images before reuse, leaving 148.",
        "Macro averages weight the nine combinations equally. Differences use unrounded scores. "
        "Intervals use 2,000 paired image bootstrap samples with fixed models and prompts and no "
        "correction for multiple comparisons. AUROC and AUPR (average precision) use a 0–100 scale. "
        "A slash between two scores means AUROC/AUPR.",
        _table(["Prompt", "Example"], prompts),
        "We generated natural answers for C, Where, Find and FP2. The two fixed runs covered "
        "all ten prompts. C and Where agreed across both runs and appear once.",
    )


def _contrasts(teacher, extra, natural):
    rows, subset, cell_rows, sensitivity = [], [], [], []
    for mode, stage in (("Fixed", teacher), ("Fixed", extra), ("Natural", natural)):
        for name, stats in stage["macro"]["effects"].items():
            if name == "C→Where" and stage is extra:
                continue
            rows.append([mode, name, *[_ci(stats["methods"][m]) for m in _METHODS],
                         *[_ci(stats["inslen_minus"][m]) for m in _METHODS[1:]]])
            scope = stage["pope_mscoco"]["effects"][name]
            subset.append([mode, name, _ci(scope["methods"]["InsLen"]),
                           *[f"{scope['methods'][m]['estimate']:.2f}" for m in _METHODS[1:]],
                           _ci(scope["inslen_minus"]["LSS"])])
    for key, cell in _CELLS.items():
        base = teacher["cells"][key]["effects"]
        fixed = extra["cells"][key]["effects"]
        nat = natural["cells"][key]["effects"]
        cell_rows.append([cell, _ci(base["C→Where"]["methods"]["InsLen"]),
                          _ci(base["C→Where"]["inslen_minus"]["LSS"]),
                          _ci(fixed["C→FP2"]["methods"]["InsLen"]),
                          _ci(nat["C→FP2"]["methods"]["InsLen"]),
                          _ci(fixed["Where→Please"]["methods"]["InsLen"])])
        for method in _METHODS:
            columns = ("C→Where", "C′→Where′", "signed", "within", "between", "excess")
            sensitivity.append([cell, method, *[f"{base[k]['methods'][method]['estimate']:.2f}"
                                                for k in columns]])
    return [
        _fold("D2. Which changes were consistent across individual combinations?",
              "Each column gives InsLen’s AUROC change in points with its 95% interval. "
              "ΔG subtracts the LSS change from the InsLen change for the same prompts. "
              "All columns use fixed answers except the natural FP2 column.",
              _table(["Model and data", "C→Where", "C→Where ΔG", "C→FP2", "Natural C→FP2", "Where→Please"],
                     cell_rows),
              "Where and Please mention the object once and have identical instruction token counts "
              "for all 13,116 observations. InsLen fell by 15.41 points on average. All nine "
              "combinations showed a decline, with eight intervals "
              "below zero. With length and repetition held constant, the prompts still differed in "
              "vocabulary, syntax and punctuation. Replacing the second mention with a pronoun gave "
              "mixed results across combinations."),
        _fold("D3. Every prompt contrast and the paraphrase test",
              "Each arrow gives the second AUROC minus the first, in points. Signed averages the "
              "changes C→Where and C′→Where′. Within averages the absolute changes C→C′ and Where→Where′. "
              "Between averages the absolute changes C→Where and C′→Where′. Excess is between minus "
              "within. A positive excess means larger changes across these question types than "
              "between their paraphrases. The last three columns subtract each comparator’s statistic "
              "from InsLen’s. Brackets give 95% intervals.",
              _table(["Response", "Contrast", *_METHODS, "InsLen − GLSIM", "InsLen − SVAR", "InsLen − LSS"],
                     rows),
              "**Fixed sensitivity by model and dataset**",
              _table(["Model and data", "Score", "C→Where", "C′→Where′", "Signed", "Within", "Between", "Excess"],
                     sensitivity)),
        _fold("D4. Sensitivity to including Objects365",
              "Here we average only the six POPE and MSCOCO combinations to match the earlier dataset "
              "coverage. The last column subtracts LSS from InsLen for each change or sensitivity "
              "statistic. All values are in AUROC points.",
              _table(["Response", "Contrast", "InsLen", "GLSIM", "SVAR", "LSS", "InsLen − LSS"], subset)),
    ]


def _scores(teacher, extra, natural):
    fixed_rows, natural_rows, matched = [], [], []
    for key, cell in _CELLS.items():
        fixed = dict(teacher["cells"][key]["raw"])
        for p, data in extra["cells"][key]["raw"].items():
            if p in fixed and fixed[p] != data:
                raise ValueError(f"Conflicting fixed values for {p} in {key}")
            fixed[p] = data
        n = teacher["cells"][key]["images"]
        for p, name in _LABEL.items():
            if any((v["present"], v["absent"]) != (n, n) for v in fixed[p].values()):
                raise ValueError(f"Incomplete fixed coverage in {key}/{p}")
            fixed_rows.append([cell, name, *[_both(fixed[p][m]) for m in _METHODS + _PARTS]])

        generated = natural["cells"][key]
        for p, data in generated["raw"].items():
            counts = {(v["present"], v["absent"]) for v in data.values()}
            if len(counts) != 1:
                raise ValueError(f"Coverage differs by method in {key}/{p}")
            coverage = [f"{x} ({100 * x / n:.1f}%)" for x in counts.pop()]
            natural_rows.append([cell, _LABEL[p], *coverage, *[_both(data[m]) for m in _METHODS + _PARTS]])
        for contrast, result in generated["matched"].items():
            prompts = [p for p in result if p in _LABEL]
            if "→".join(_LABEL[p] for p in prompts) != contrast:
                raise ValueError(f"Unexpected order of matched prompts in {key}/{contrast}")
            # The full-coverage endpoints are already printed in D6. Keep
            # the table below focused on comparisons where selection matters.
            if result["pairs"] == generated["pairs"]:
                if any(_both(result[p][m]) != _both(generated["raw"][p][m])
                       for p in prompts for m in _METHODS):
                    raise ValueError(f"Full-coverage scores differ in {key}/{contrast}")
                continue
            scores = ["→".join(_both(result[p][m]) for p in prompts) for m in _METHODS]
            matched.append([cell, contrast, result["images"], result["present"],
                            result["pairs"] - result["present"], *scores])

    cols = [*_METHODS, "CLS", "CCS", "CAFe", "IC"]
    return [
        _fold("D5. Fixed answers by prompt, including individual InsLen components",
              "All four methods and all components use identical pairs, so these AUROC/AUPR values "
              "also give the matched endpoints for every fixed contrast. Each prompt has 186 present "
              "and 186 absent objects for POPE and 1,000 of each for COCO and O365. "
              "CAFe is the peak target probability. IC is InstructionConfidence, the mean probability "
              "at the selected positions (Mean in the earlier tables). Each component ranks examples using that term "
              "alone. From C to FP2, mean CAFe and IC AUROC fell by 24.13 and 21.84 points.",
              _table(["Model and data", "Prompt", *cols], fixed_rows)),
        _fold("D6. Natural answers by prompt and how many we could score",
              "These AUROC/AUPR values use all scorable target mentions for each prompt separately. "
              "Counts and percentages show coverage within each label. Omitted targets can differ "
              "between prompts. Use the matched table below to compare prompts.",
              _table(["Model and data", "Prompt", "Present", "Absent", *cols], natural_rows)),
        _fold("D7. Natural answers on common examples for each comparison",
              "Every entry reads left AUROC/AUPR → right AUROC/AUPR. Both prompts and all four methods "
              "must have scores for the same image and object. We allow differences in tokenization "
              "here. Across models, C and FP2 share 12,837 scorable observations. Restricting the "
              "fixed comparison to those observations gives −17.63 points, close to the full −17.61.",
              "For all six LLaVA POPE and COCO contrasts, all three comparisons among C, Where and FP2 "
              "for LLaVA O365, and Qwen POPE C→Where, coverage is complete. Their matched numbers "
              "are exactly those in D6. The remaining 38 comparisons follow.",
              _table(["Model and data", "Contrast", "Images", "Present", "Absent", *_METHODS], matched)),
    ]


def _controls(folder, diagnostics):
    cells = diagnostics["cells"]
    grid, masks, names = [], [], []
    for model, alias in _MODELS.items():
        metrics = json.loads((folder / "teacher" / model / "metrics.json").read_text())
        if metrics["manifest_sha256"] != diagnostics["manifest_sha256"] or metrics["selected_weight"] != 1:
            raise ValueError(f"Check validation selection for {model}")
        grid.append([alias, *[f"{100 * metrics['validation_weight_grid'][str(w)]:.2f}"
                              for w in (1.0, 0.75, 0.5, 0.25, 0.0)],
                     metrics["selected_weight"], _ci(diagnostics["models"][model]["mask_gain"])])
        for dataset in _DATA:
            key = f"{model}/{dataset}"
            notes = cells[key]
            mask = metrics["test"]["mask"][dataset]["by_condition"]
            change = metrics["test"]["delta_g_change_vs_fixed"]["mask"][dataset]
            masks.append([_CELLS[key], f"{notes['peak_second']}/{notes['pairs']}",
                          *[_both(mask[p]["scores"]["InsLen"], 100) for p in [_C, _W, "conditional_paraphrase",
                                                                           "presupposing_paraphrase", _G]],
                          *[_ci(change[k], "delta_g", 100) for k in ("primary", "paraphrase")],
                          f"{notes['auroc']['mask']['estimate']:.2f}", _ci(notes["auroc"]["mask_gain"])])
            same = notes["same_name"]
            names.append([_CELLS[key], same["InsLen"]["names"],
                          *[f"{same[m]['conditional']:.2f}→{same[m]['fp2']:.2f}" for m in _METHODS]])
    averages = []
    for m in _METHODS:
        averages.append("→".join(f"{mean(c['same_name'][m][p] for c in cells.values()):.2f}"
                                 for p in ("conditional", "fp2")))
    names.append(["Macro", "—", *averages])
    return _fold(
        "D8. Does the object name or its position explain the effect?",
        "**Comparisons within an object class.** We calculated fixed AUROC within each object name that had both "
        "present and absent examples. We weighted names equally within a combination and then averaged "
        "the combinations equally. This gives rare names as much weight as frequent ones. "
        "Each entry shows C → FP2. InsLen still fell in all nine combinations.",
        _table(["Model and data", "Names", *_METHODS], names),
        "**Remove positions associated with the object.** In FP2, the position just before the "
        "second mention uniquely assigned the highest target probability in 11,994 of 13,116 cases "
        "(91.45%). We downweighted the name tokens and their predecessors before CAFe and CCS "
        "selection. Weight 1 leaves them unchanged and 0 excludes them. We selected the weight "
        "by mean C and Where validation AUROC using 64 images per dataset. All three models preferred 1, "
        "so their selected results equal the original fixed results. The last column shows the "
        "separate test of weight 0 on FP2. Its nine-combination mean change was "
        f"{_ci(diagnostics['macro']['mask_gain'])} points.",
        _table(["Model", "1", "0.75", "0.50", "0.25", "0", "Selected", "FP2 change at 0"], grid),
        "Peak counts refer to the second mention before masking. The five prompt columns are masked "
        "InsLen AUROC/AUPR. The two ΔG columns show how much masking changed ΔG for C→Where and "
        "C′→Where′. The last two columns give masked FP2 AUROC and its change from unmasked FP2.",
        _table(["Model and data", "Peaks/total", "C", "Where", "C′", "Where′", "Generic", "ΔG change",
                "ΔG′ change", "FP2", "FP2 change"], masks),
    )


def _swaps(diagnostics):
    macro = diagnostics["macro"]
    rows, swaps = [], {}
    for key in macro:
        if "_from_" not in key or key.endswith(("_gain", "_vs_donor")):
            continue
        source, donor = key.split("_from_")
        swaps[key] = f"{_LABEL[source]}←{_LABEL[donor]}"
        rows.append([swaps[key], _ci(macro[source]), _ci(macro[donor]), _ci(macro[key]),
                     _ci(macro[key + "_gain"]), _ci(macro[key + "_vs_donor"])])
    scores = [[name, *[f"{diagnostics['cells'][cell]['auroc'][k]['estimate']:.2f}" for k in swaps]]
              for cell, name in _CELLS.items()]
    return _fold(
        "D9. Exchanging confidence terms while keeping the answer fixed",
        "FP2←C means we kept FP2’s LSS, context similarity and selected positions and borrowed "
        "CAFe and IC from C for the identical image, object and answer tokens. We recovered context "
        "similarity as CCS divided by IC and checked that restoring the original terms reproduced "
        "InsLen. The final columns compare the reconstructed AUROC with each unmodified prompt.",
        _table(["Recipient←donor", "Recipient", "Donor", "After swap", "Change vs recipient",
                "Difference vs donor"], rows),
        _table(["Model and data", *swaps.values()], scores),
        "With Generic as the donor for both sides, the fixed C→FP2 change was "
        f"{_ci(macro['fp2_delta_generic'])} points and Where→Please was "
        f"{_ci(macro['please_delta_generic'])}. FP2 improved in eight of nine combinations. "
        "OneVision on Objects365 lost 1.03 points. InsLen under the Generic prompt scored 79.39, so we also "
        "tested how much the original response still contributed.",
    )


def _pilot(generic):
    methods = [*_METHODS, "CLS", "hybrid", "generic_x_LSS"]
    references = ["generic_TF", "generic_CLS", "generic_CAFe"]

    def scores(results):
        if any(results[_C][m] != results[_X][m] for m in references):
            raise ValueError("Generic reference changed between matched prompts")
        return [*[f"{results[_C][m]:.2f}" for m in references],
                *[f"{results[_C][m]:.2f}→{results[_X][m]:.2f}" for m in methods]]

    rows, deltas = [], []
    for mode, label in (("fixed", "Fixed"), ("natural_matched", "Natural")):
        for cell, name in _CELLS.items():
            group = generic["cells"][f"{mode}/{cell}"]
            rows.append([label, name, group["present"], group["pairs"] - group["present"],
                         *scores(group["auroc"])])
        rows.append([label, "**Macro**", "—", "—", *scores(generic["macro"][mode])])
        for p in (_C, _X):
            macro = generic["macro"][mode][p]
            for ref, name in (("generic_CAFe", "Generic CAFe"), ("hybrid", "V1")):
                diff = macro["generic_x_LSS_minus_" + ref]
                deltas.append([label, _LABEL[p], name, _ci(diff), f"{diff['wins']}/9",
                               *[f"{diff['by_model'][m]:.2f}" for m in _MODELS]])
    return _fold(
        "D10. Early comparison of the two proposed variants on the discovery images",
        "**V1** uses the Generic donor swap above. **V2** multiplies the original response’s LSS by "
        "Generic CAFe. Each requires an extra pass with the generic prompt. We tested whether "
        "V2 added value over Generic CAFe alone and over V1. On natural FP2 it scored 84.24 against "
        "80.67 and 82.37. The gain over Generic CAFe came from LLaVA and OneVision. "
        "Qwen averaged −0.17 points.",
        "For these comparisons both answers and the Generic reference had to use the same target "
        "token ID. This retained all 13,116 fixed observations and only 11,073 natural ones. "
        "Qwen lost the most examples. Each row compares methods on the same targets. "
        "The three Generic columns give InsLen, CLS and CAFe from the generic fixed-answer pass "
        "even on the natural subset. The arrows show C → FP2. All results are exploratory AUROCs.",
        _table(["Response", "Model and data", "Present", "Absent", "Generic InsLen", "Generic CLS",
                "Generic CAFe", *_METHODS, "CLS", "V1", "V2"], rows),
        "Each change below is V2 minus the indicated reference in AUROC points. Wins count "
        "positive differences across the nine combinations.",
        _table(["Response", "Prompt", "Reference", "Mean change [95% CI]", "Wins", *_MODELS.values()],
               deltas),
    )


def render(root: Path) -> str:
    """Return section D of the team brief without writing files or running inference."""
    folder = root / "results" / "false_premise_scale_9174"
    analysis, diagnostics, generic = (
        json.loads((folder / f"{name}.json").read_text())
        for name in ("analysis", "fp2_diagnostics", "compare_generic")
    )
    if analysis["pending"] or len({d["manifest_sha256"] for d in (analysis, diagnostics, generic)}) != 1:
        raise ValueError("Discovery runs use different manifests or have unfinished work")
    stages = [analysis["test"][stage] for stage in ("teacher", "extra_teacher", "natural")]
    return "\n\n".join([
        *_intro(*stages), _design(), *_contrasts(*stages), *_scores(*stages),
        _controls(folder, diagnostics), _swaps(diagnostics), _pilot(generic),
    ]) + "\n"

