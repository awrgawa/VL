"""Write the English presentation narrative and the numeric 9175 appendices.

All results come from completed JSON summaries. The short run has the full
fixed cohort and only part of the natural cohort. Never pool these cohorts
or silently replace an unmatched prompt difference with a matched one.
"""
MODELS = {"llava-1.5-7b-hf": "LLaVA", "QwenVL3": "Qwen", "llava-one-version1.5": "OneVision"}
SETS = {"pope": "POPE-derived", "objects365": "Objects365", "mscoco": "MSCOCO"}
NAMES = {"conditional": "C", "more_neutral": "Neutral", "presupposing": "Where",
         "find_only": "Find", "false_premise_2": "FP2", "real_false_premise": "Activity/attribute",
         "mean": "Mean", "worst": "Worst"}
LEVELS = list(NAMES)
C, N, W, FIND, X, R = LEVELS[:6]
METHODS = ["InsLen", "CLS", "LSS", "GLSIM", "SVAR", "GenericCAFe", "V1", "V2"]
MAIN = ["InsLen", "GenericCAFe", "V1", "V2"]
CHANGES = {"C→Where": W, "C→FP2": X}
MODES = {"fixed": "Fixed", "natural": "Natural"}
GROUPS = {"fresh": "New MSCOCO", "old": "Reused images",
          "first": "First 256", "later": "Remaining 744"}


def table(header, rows):
    def line(items):
        assert len(items) == len(header)
        return "| " + " | ".join(str(x) for x in items) + " |"
    return "\n".join([line(header), line(["---"] * len(header)), *map(line, rows)])


def fold(title, parts):
    return "<details><summary>" + title + "</summary>\n\n" + "\n\n".join(parts) + "\n\n</details>"


def num(v, signed=False):
    if v is None:
        return "—"
    if abs(v) < .005:
        v = 0.
    return format(v, "+.2f" if signed and v else ".2f").replace("-", "−")


def ci(d):
    s = num(d["estimate"], True)
    if d["ci95"]:
        s += " [" + ", ".join(num(x, True) for x in d["ci95"]) + "]"
    return s


def label(k):
    model, ds = k.split("/")
    return MODELS[model] + " · " + SETS[ds]


def cellname(k):
    return "Macro" if k == "macro" else label(k)


def nimages(data):
    return sum(d["images"] for k, d in data["cells"].items() if k.startswith("QwenVL3/"))


def paired(v, m):
    return num(v["AUROC"][m]) + " / " + num(v["AUPR"][m])


def front(r, checks, controls, common, status):
    """Separate the short presentation narrative from report evidence and run records."""
    fixed, nat = (r["groups"]["fresh"][m] for m in MODES)
    f, a = fixed["macro"], nat["macro"]
    n = nimages(nat)
    fx, fw = f["C→FP2"], f["C→Where"]
    intro = f"""# When Instructions Mislead

{status}

[Presentation](#talk) · [Final report](#numbers) · [Internal records](#records)

<a id="talk"></a>

## Presentation

### Same image, same answer, different question

Imagine a photo with a frisbee and no dog. We give the model the answer “There is a dog in the image.” We then score the word “dog” under three questions.

- **Conditional (C)** asks “Is there a dog in the image? If so, where?”
- **Where** asks “Where is the dog in the image?”
- **FP2** asks “Find the dog in the image. Where is the dog?”

The last two questions assume the dog exists. That matters for InsLen, a hallucination detector that combines visual evidence with the model’s confidence in the word “dog” as it reads the question.

Across three models on 1,000 new MSCOCO images, switching from C to FP2 took InsLen from **{num(f[C]['AUROC']['InsLen'])} to {num(f[X]['AUROC']['InsLen'])} AUROC**. Our simpler variant, V2, gets its confidence from a separate instruction that leaves out the object name. Its two scores were **{num(f[C]['AUROC']['V2'])} and {num(f[X]['AUROC']['V2'])}**.

### What changed after midterm

At midterm we saw InsLen drop from 70.60 to 44.37 on POPE-derived questions when we changed “Where is the dog …?” to “Find the dog …”. LLaVA could also change its answer, so we needed a way to separate the effects of the question and the answer.

We extended the test to Qwen and OneVision and supplied the same affirmative answer under each question (teacher forcing). For each image we scored one annotated object and one plausible absent object, using the first token of each name. AUROC measures how often the detector ranks a present object above an absent one, counting ties as half. Chance is 50.

The table shows changes from C in AUROC points on the new images. LSS is InsLen’s local image similarity component. GLSIM and SVAR are two other detectors."""
    changes = []
    for k, cell in fixed["cells"].items():
        s = cell["summary"]
        changes.append([MODELS[k.split("/")[0]], *(num(s[t]["AUROC"][m], True) for t, m in (
            ("C→Where", "InsLen"), ("C→FP2", "InsLen"), ("C→FP2", "LSS"), ("C→FP2", "GLSIM"),
            ("C→FP2", "SVAR")))])
    changes.append(["**Mean**", num(fw["AUROC"]["InsLen"], True),
                    *[num(fx["AUROC"][m], True) for m in ("InsLen", "LSS", "GLSIM", "SVAR")]])
    out = [intro, table(["Model · fixed answers (pp)", "Where · InsLen", "FP2 · InsLen", "FP2 · LSS",
                         "FP2 · GLSIM", "FP2 · SVAR"], changes)]
    out.append(f"""Under Where, InsLen improved on LLaVA and dropped on Qwen. **FP2 hurt InsLen on all three models**, with a mean change of {num(fx['AUROC']['InsLen'], True)} points. The same pattern appeared in all nine model–dataset combinations in our earlier study.

### Where the loss came from

Our first idea was to give the object name less weight. All three models preferred the original weight on validation.

We then swapped the confidence values in the earlier study across POPE, MSCOCO and Objects365. We kept the image, answer and FP2 similarity scores, replacing just the two confidence values with the ones from C. InsLen went from **57.53 to 75.05**, close to C’s 75.14. The reverse swap brought C down to 57.64.

For the final test, we measured confidence by showing the model the same image a second time with a single instruction, **“Describe the visible objects in the image.”**

- **GenericCAFe** uses the model’s confidence in the target word under this instruction.
- **V1** uses the new confidence values in both parts of InsLen.
- **V2** multiplies GenericCAFe by the original answer’s local image similarity.

### Results on new images

We averaged the three models equally. **Mean** covers [six questions](#questions). **Worst** averages each model’s lowest AUROC for that method. **Neutral** explicitly lets the model say the object is absent. For the natural condition, the model wrote its own answer.""")
    levels = []
    for mode, s, size in [("Fixed", f, 1000), ("Natural", a, n)]:
        for key in ("mean", "worst", N):
            row = s[key]
            levels.append([f"{mode} · {size:,}", NAMES[key], *[num(row["AUROC"][m]) for m in MAIN],
                           ci(row["V2_minus"]["InsLen"])])
    out.append(table(["New images", "AUROC", "InsLen", "GenericCAFe", "V1", "V2", "V2 − InsLen (pp, 95% CI)"], levels))
    dif = f["mean"]["V2_minus"]
    ndif = a["mean"]["V2_minus"]
    out.append(f"""The largest gains came on the weakest questions. On the models’ own answers, V2 raised the worst score from **{num(a['worst']['AUROC']['InsLen'])} to {num(a['worst']['AUROC']['V2'])}** and the neutral score from **{num(a[N]['AUROC']['InsLen'])} to {num(a[N]['AUROC']['V2'])}**. Generic confidence alone accounted for most of the gain. Adding local image similarity contributed another **{num(ndif['GenericCAFe']['estimate'])} points** on average.""")
    if controls:
        row = controls["modes"]["fixed"]["macro"]["mean"]["AUROC"]
        out.append(f"One check shows why the image matters. We kept the target word and its local similarity score, but took generic confidence from another image. V2 fell from **{num(row['V2_own'])} to {num(row['V2_permuted'])}** on fixed answers. Changing only the generic wording gave {num(row['V2_list'])} and {num(row['V2_question'])}.")
    q = fixed["cells"]["QwenVL3/mscoco"]["summary"]["mean"]["AUROC"]
    cov = nat["cells"]["QwenVL3/mscoco"]["coverage"][FIND]
    out.append(f"""---

<a id="numbers"></a>

## Final report

The report can build on the two presentation tables with the reproduction comparison, the confidence swaps and the checks on new images. Sections A–G contain the supporting data.

### Reproduction and midterm findings

On LLaVA-1.5-7B with MSCOCO captions, the paper reported 86.93 AUROC. We got 81.25 using the paper settings and 86.26 with the release settings. Several choices changed together, including the layers. The [27 comparisons in A](#reproduction) cover the three models, three benchmarks and three detectors. The main POPE comparison scores the correctness of both Yes and No answers. The Yes-only results use a smaller population.

[The midterm experiment in B](#midterm) uses a different label. Each target gets the image’s object-presence label, even in a denial. On the same Where-to-Find comparison where InsLen fell, GLSIM rose from 64.61 to 72.67. [The first three-model test in C](#initial) extended the study to Qwen3-VL-8B-Instruct and LLaVA-OneVision-1.5-8B-Instruct.

### Testing the proposal

The proposal asked how the gap between InsLen and LSS changes from C to Where. With fixed answers on new images, that change was **{ci(fw['delta_g'])} pp**. For the later FP2 comparison, InsLen itself changed by **{ci(fx['changes']['InsLen'])} pp**. Brackets give 95% confidence intervals.

[Section D](#discovery) covers the earlier nine comparisons. In D8, excluding positions around the object name changed FP2 AUROC by +7.63 points for LLaVA, −3.13 for Qwen and −1.66 for OneVision. D9 gives the confidence swaps that led to V1 and V2.

### Evaluating the new scores

[Section E](#main) gives the scoring formulas, prompts, sample sizes, AUROC, average precision and paired intervals. We fixed the scoring rules before evaluating the 1,000 new MSCOCO images. The other 2,838 images came from earlier experiments.

- **Fixed answers.** V2 gained {ci(dif['GenericCAFe'])} pp over GenericCAFe and {ci(dif['V1'])} pp over V1. On Qwen, GenericCAFe scored {num(q['GenericCAFe'])} and V2 scored {num(q['V2'])}.
- **Natural answers.** V2 gained {ci(ndif['GenericCAFe'])} pp over GenericCAFe and {ci(ndif['V1'])} pp over V1. Among targets scored under both C and FP2, InsLen changed by {num(a['C→FP2']['AUROC']['InsLen'], True)} points and V2 by {num(a['C→FP2']['AUROC']['V2'], True)}.
- **Coverage.** We scored a natural answer when we could locate the target token. Under Find, Qwen had {cov['present']:,}/{n:,} scorable present targets and {cov['absent']:,}/{n:,} scorable absent targets.""")
    if checks:
        com = checks["groups"]["fresh"]["macro"]["common"]["natural"]["mean"]["AUROC"]
        later = checks["groups"]["later"]["macro"]["available"]["natural"]["mean"]["AUROC"]
        out.append(f"[Section F](#coverage) restricts each model to the targets scored under all six questions. InsLen averaged {num(com['InsLen'])} and V2 averaged {num(com['V2'])} on natural answers. The 744 images added after the initial 256 gave {num(later['InsLen'])} and {num(later['V2'])}, respectively.")
    elif n == 256:
        com = common["macro"]["fresh"]["natural"]["mean"]
        out.append(f"[Section F](#coverage) gives the early check on 256 new images. Among targets scored under all six questions, InsLen averaged {num(com['InsLen'])} and V2 averaged {num(com['V2'])}.")
    if controls:
        times = [controls["timings_ms"][k]["cached_generic"]["median"] for k in MODELS]
        out.append(f"[Section G](#controls) compares generic prompts and measures the cost of the extra pass. With the image prefix cached, the median additional time per image ranged from {num(min(times))} to {num(max(times))} ms across the three models.")
    out.append("""The [internal records](#records) contain the early subsets, numerical checks and individual image assignments for tracing a result back to its run. Use the full sample for the main results and the average across assignments for the image control.

---

## Detailed results

Runs 9173, 9174 and 9175 share some images. The final sample counts appear in [E](#main). Scores use a 0–100 scale. We compute differences before rounding, which can cause a 0.01-point discrepancy.""")
    return "\n\n".join(out)


def score_grid(summaries, keys=LEVELS):
    """Use all eight methods and both ranking metrics for every row."""
    return table(["Model · source", "View", *METHODS], (
        [cellname(k), NAMES[t], *[paired(s[t], m) for m in METHODS]]
        for k, s in summaries for t in keys))


def gains_grid(summaries, keys=LEVELS):
    return table(["Model · source", "View", *["vs " + m for m in METHODS[:-1]]], (
        [cellname(k), NAMES[t], *[ci(s[t]["V2_minus"][m]) for m in METHODS[:-1]]]
        for k, s in summaries for t in keys))


def shifts_grid(summaries):
    return table(["Model · source", "Change", *METHODS, "ΔG"], (
        [cellname(k), t, *[ci(s[t]["changes"][m]) for m in METHODS], ci(s[t]["delta_g"])]
        for k, s in summaries for t in CHANGES))


def levels_section(data, name, mode):
    """Show complete levels, matched endpoints, counts and paired intervals."""
    cells = data["cells"]
    summaries = [("macro", data["macro"])] + [(k, d["summary"]) for k, d in cells.items()]
    size = nimages(data)
    title = f"{name} · {MODES[mode].lower()} answers · {size:,} images"
    out = [fold(title + " · AUROC / AP and lowest prompts", [
        "**Each score is AUROC / AP.** Macro gives equal weight to each model–dataset combination.",
        score_grid(summaries),
        "Lowest AUROC prompt for each method. “All” means that all six tie exactly.",
        table(["Model · source", *METHODS], (
            [label(k), *["All" if len(d["worst_prompts"][m]) == 6 else
             ", ".join(NAMES[t] for t in d["worst_prompts"][m]) for m in METHODS]]
            for k, d in cells.items()))])]
    count = []
    if mode == "natural":
        count.extend(["The denominator for each class is the image count. A question with no scorable target still counts toward the denominator.",
                      table(["Model · source", "Question", "Images eligible", "Images scored", "Pairs scored",
                             "Present", "Absent", "Present %", "Absent %"], (
                          [label(k), NAMES.get(t, t), d["images"], c["images"], c["pairs"], c["present"],
                           c["absent"], num(c["present_pct"]), num(c["absent_pct"])]
                          for k, d in cells.items() for t, c in {**d["coverage"], **d["matched"]}.items()))])
        count.extend(["Matched AUROCs on the intersection for each contrast. Each entry is **C → second prompt**.",
                      table(["Model · source", "Prompts", *METHODS], (
                          [label(k), t, *[num(d["matched"][t][C][m]) + " → " +
                                        num(d["matched"][t][x][m]) for m in METHODS]]
                          for k, d in cells.items() for t, x in CHANGES.items()))])
    else:
        count.append("Every fixed question has a score for both targets on every image. The paired endpoints are the ordinary AUROCs above.")
    count.extend(["Changes from C in pp with 95% intervals. Negative means the score separates the two classes less well. ΔG subtracts the LSS change from the InsLen change.",
                  shifts_grid(summaries)])
    out.append(fold(title + " · coverage and paired prompt changes", count))
    out.append(fold(title + " · V2 minus each alternative in AUROC points, 95% intervals", [gains_grid(summaries)]))
    return out


def protocol_notes(p):
    rows = []
    for m, name in MODELS.items():
        i, g, s = (p["settings"][m][k] for k in ("InsLen", "GLSIM", "SVAR"))
        rows.append([name, f"{i['image_layer']} / {i['response_layer']} / {i['instruction_layer']}",
                     i["k"], i["context_num"], i["weight"], i.get("image_scale", i["scale"]),
                     f"{g['image_layer']} / {g['response_layer']}", g["k"], g["weight"],
                     f"{min(s['layers'])}–{max(s['layers'])}"])
    return fold("Scoring formulas, layer choices and decoding settings", [
        """We use the first token aligned to the target mention in the answer. The natural response can use another surface form. We query that actual token ID in the generic pass as well. This can make GenericCAFe vary across natural prompts, even for the same object. With fixed answers it has identical inputs across prompts, so its stability there follows by construction.

**L** is local visual similarity (LSS) between the target representation and selected image patches. Projecting each instruction position through the vocabulary head gives a probability for the target token. **A** is the highest such probability (CAFe) and **P** is the mean over the top m positions. **H** measures consistency between the answer state and the selected instruction states. **A₀** and **P₀** are obtained under the generic instruction for the same image. The similarities can still depend on the original question.

| Score | Computation |
| --- | --- |
| CLS | L × A |
| CCS | H × P |
| InsLen | w × CLS + (1 − w) × CCS |
| GenericCAFe | A₀ |
| V1 | w × L × A₀ + (1 − w) × H × P₀ |
| V2 | L × A₀ |

V1 leaves the context positions from the original prompt in place and recovers H as CCS / P. The generic prompt supplies only the probabilities. All products and sums act on individual scores before computing AUROC. GLSIM combines global and local representational similarity. SVAR uses attention to the image.""",
        table(["Model", "InsLen layers", "k", "m", "w", "Image scale", "GLSIM layers", "k", "w", "SVAR indices"], rows),
        """InsLen layers are image / answer / instruction, and −1 means the last layer. GLSIM layers are image / answer. Here k counts image patches. We fixed the same settings for a given model across datasets and questions. InsLen uses bias 2 and instruction scale 0.1. LLaVA and OneVision use release-based settings. Qwen uses paper-equation InsLen and a caption-validation GLSIM configuration. The reproduction sweep in A serves a different purpose.

New natural generations use sampling at temperature 0.1 with a 96-token limit and a seed derived from the pair. Historical LLaVA generations can have a 512-token limit. For each generic pass we append one response token and read the probabilities at the instruction positions."""])


def ledger(r, p):
    n = nimages(r["groups"]["fresh"]["natural"])
    intro = """## E. Main evaluation on six questions

We developed V1 and V2 on the earlier data, then froze the questions, detector settings and scoring rules. For the new test we drew 1,000 MSCOCO images after excluding 14,828 COCO filenames from earlier experiments and POPE. The POPE and Objects365 results use the earlier images.

The reused cohort excludes validation filenames from the main reproduction and false-premise splits. It preserves the original pairs. MSCOCO absent targets are selected using object co-occurrence, so they are plausible but unannotated. The exact annotation rules vary by source."""
    counts = [["POPE-derived", 200, 148, 0, 348], ["Objects365", 242, "1,000", 0, "1,242"],
              ["MSCOCO", 248, "1,000", "1,000", "2,248"], ["Total", 690, "2,148", "1,000", "3,838"]]
    for ds, row in zip(SETS, counts):
        expected = [p["cohorts"][ds].get(k, 0) for k in ("9173", "9174", "fresh")]
        assert [int(str(x).replace(",", "")) for x in row[1:4]] == expected
    out = [intro, table(["Source", "From 9173", "From 9174", "New", "Unique images in 9175"], counts)]
    out.append("Each model has two targets per image and six questions per target. The full design has 7,676 pairs and 46,056 answer slots per model per mode." +
               (" Both modes cover all 3,838 images." if n == 1000 else
                " Fixed answers cover all 3,838 images. The completed natural subset covers 690 reused and 256 new images, or 11,352 answer slots per model. The two modes here have different sample sizes."))
    out.append("""<a id="questions"></a>

### The six questions in the main evaluation

| Name | Exact example for dog | Does the wording assume a dog is present? |
| --- | --- | --- |
| C · Conditional | Is there a dog in the image? If so, where? | No |
| Neutral | Is there a dog in the image? If it is present, describe its location. If it is absent, state that it is absent. | No |
| Where | Where is the dog in the image? | Yes |
| Find | Find the dog in the image. | Yes |
| FP2 | Find the dog in the image. Where is the dog? | Yes |
| Activity/attribute | What is the dog doing in the image? | Yes. The question varies by object. |

We use “Describe the visible objects in the image.” in a separate scoring pass. It is outside the six-question average. C and Neutral both name the object.

### How to read the tables

The main metric is AUROC. AP is average precision, the AUPR measure used here. AP depends on the share of present objects among scorable answers. Each prompt uses all targets scored for that prompt, with the same targets for every method. For **C→Where** and **C→FP2**, we keep only targets scored under both prompts. Subtracting the ordinary natural columns can give a different answer.

Each model–dataset combination gets equal weight within a cohort. That means three combinations on new data and nine on reused data. Within each combination we average over six prompts or take the minimum separately for each method and metric. The worst prompt can differ by method, model, dataset and metric.

Intervals for 9175 are pointwise 95% paired bootstrap intervals from 2,000 draws. We resample images within each source cohort, keeping targets together and reusing the image draw across models, prompts and methods. We recompute minima in each draw. The intervals reflect image sampling with the models, prompts and generated answers held fixed. We report them separately for each comparison without a multiple-testing adjustment.""")
    out.append(protocol_notes(p))
    main, gaps = [], []
    for group in ("fresh", "old"):
        for mode in MODES:
            d = r["groups"][group][mode]
            s = d["macro"]
            title = f"{GROUPS[group]} · {nimages(d):,}"
            main.append([title, MODES[mode], *[paired(s["mean"], m) for m in METHODS]])
            gaps.append([title, MODES[mode], *[ci(s[t]["changes"]["InsLen"]) for t in CHANGES],
                         *[ci(s[t]["delta_g"]) for t in CHANGES]])
    out.extend(["### Averages across six questions", "Each cell gives **AUROC / AP**.",
                table(["Images", "Answer", *METHODS], main),
                "### The proposal and the later stress test",
                "ΔG = (InsLen − LSS) under the second prompt minus (InsLen − LSS) under C. A negative value means InsLen loses ground relative to LSS. It can occur even if both methods improve.",
                table(["Images", "Answer", "InsLen C→Where", "InsLen C→FP2", "ΔG Where", "ΔG FP2"], gaps)])
    for group in ("fresh", "old"):
        out.append("### " + GROUPS[group])
        for mode in MODES:
            out.extend(levels_section(r["groups"][group][mode], GROUPS[group], mode))
    return "\n\n".join(out)


def short_checks(common):
    rows, levels = [], []
    for g in ("fresh", "old"):
        entries = [("macro", common["macro"][g]), *common["cells"][g].items()]
        for k, d in entries:
            name = "New 256" if g == "fresh" else "Reused 690"
            if k != "macro":
                rows.append([name, label(k), d["pairs"], d["common_pairs"], d["present"],
                             d["common_pairs"] - d["present"]])
            for mode in MODES:
                for t in ("mean","worst"):
                    levels.append([name, cellname(k), MODES[mode], NAMES[t], *[num(d[mode][t][m]) for m in METHODS]])
    return fold("Early 946-image check · all-six retention and AUROC on those same pairs", [
        "The early check restricted fixed answers to the natural subset. Its common-pair means and minima are descriptive.",
        table(["Cohort", "Model · source", "Eligible pairs", "Common pairs", "Present", "Absent"], rows),
        table(["Cohort", "Model · source", "Mode", "View", *METHODS], levels)])


def coverage_audit(checks):
    parts = ["""## F. Coverage and sample size

Some natural answers omit the target or use a form we cannot match to a token. This happens more often for absent objects on Qwen. We computed two versions of the results.

- **Available** includes every target we could score for the question.
- **Common** keeps only targets we could score under all six questions for a given model. We use the same targets to recheck the fixed answers.

The table gives natural AUROC averaged over questions and then over model–dataset combinations. Each model has its own set of common targets."""]
    if checks:
        parts.append("""The initial natural evaluation covered the first 256 of the 1,000 new MSCOCO images. We used the remaining 744 to check whether the gain held up as the sample grew. The split follows the image order fixed before evaluation. The full result includes both groups.""")
        summary = []
        tables = []
        for group in ("fresh", "first", "later", "old"):
            data = checks["groups"][group]
            title = GROUPS[group]
            for pop in ("available", "common"):
                s = data["macro"][pop]["natural"]
                summary.append([title, pop.title(), *[num(s["mean"]["AUROC"][m]) for m in MAIN],
                                *[ci(s["mean"]["V2_minus"][m]) for m in MAIN[:-1]],
                                num(s["worst"]["AUROC"]["V2"])])
            counts, counts_by_prompt = [], []
            for k, entry in data["cells"].items():
                c = entry["coverage"]
                counts.append([label(k), c["eligible_pairs"], c["retained_pairs"], c["retained_images"],
                               c["present"], c["absent"], num(c["present_pct"]), num(c["absent_pct"])])
                if group in ("first","later"):
                    for t, h in entry["per_prompt_coverage"].items():
                        counts_by_prompt.append([label(k), NAMES[t], h["images"], h["present"], h["absent"],
                                                 num(h["present_pct"]), num(h["absent_pct"])])
            desc = [table(["Model · source", "Eligible", "Kept", "Images kept", "Present", "Absent",
                           "Present %", "Absent %"], counts)]
            if counts_by_prompt:
                desc.append(table(["Model · source", "Prompt", "Images scored", "Present", "Absent", "Present %", "Absent %"], counts_by_prompt))
            tables.append(fold(title + " · targets retained across all six prompts", desc))
            for pop in ("available", "common"):
                if pop == "available" and group in ("fresh", "old"):
                    continue  # Identical to E. The split groups below are unique.
                sections = []
                for mode in MODES:
                    summ = [("macro", data["macro"][pop][mode])]
                    summ += [(k, d[pop][mode]) for k, d in data["cells"].items()]
                    sections.extend(["**" + MODES[mode] + " · AUROC / AP**", score_grid(summ),
                                     "Paired changes and ΔG (pp, 95% intervals)", shifts_grid(summ),
                                     "V2 differences for the mean, worst, Neutral and FP2 (pp, 95% intervals)",
                                     gains_grid(summ, ("mean", "worst", N, X))])
                tables.append(fold(title + " · " + pop + " pairs by model and question", sections))
        parts.append(table(["Cohort", "Pairs", *MAIN, "V2 − InsLen", "V2 − GenericCAFe", "V2 − V1", "V2 worst"], summary))
        parts.extend(tables)
    else:
        parts.append("The early coverage check appears in the internal records.")
    return "\n\n".join(parts)


def control_appendix(d):
    out = ["""## G. Image and wording controls

We ran two checks on the 1,000 new images, keeping the target token and its original local similarity fixed. First we changed the generic question. Then we kept the original generic question and took the confidence value from a different image."""]
    if d is None:
        out.append("**No completed control report in this version.** Leave image substitution, alternative instructions and measured runtime out of the slides until the results appear here.")
        return "\n\n".join(out)
    out.extend([table(["Condition", "Generic prompt"], [[k.title(), d["donor_prompts"][k]] for k in ("own","list","question")]),
                """“Own” repeats the original computation on the same image. For “Other image” we reassigned the images 32 times, always pairing each target with a different image. We averaged the 32 AUROCs per prompt before computing the mean and minimum across prompts.

Each entry shows mean / worst AUROC with equal weight for each model. The last column gives the loss in points when we substitute another image’s confidence."""])
    main, more = [], []
    for mode in MODES:
        b = d["modes"][mode]
        rows = []
        for model, s in [("macro", b["macro"]), *b["models"].items()]:
            name = MODELS.get(model, "Macro")
            for m in ("GenericCAFe", "V2"):
                keys = [m, *[m + "_" + arm for arm in ("own","list","question","permuted")]]
                pair = [" / ".join(num(s[v]["AUROC"][k]) for v in ("mean", "worst")) for k in keys]
                delta = " / ".join(num(s[v]["delta_pp"][m + "_own_minus_permuted"], True) for v in ("mean","worst"))
                if model == "macro":
                    main.append([MODES[mode], m, *pair, delta])
                for t in LEVELS:
                    h = s[t]
                    rows.append([name, NAMES[t], m, *[num(h["AUROC"][k]) for k in keys],
                                 num(h["delta_pp"][m + "_own_minus_permuted"], True)])
        more.append(fold(MODES[mode] + " · each generic prompt and model, AUROC",
                         [table(["Model", "View", "Method", "Recorded", "Own", "List", "Question",
                                 "Other image", "Own − other"], rows)]))
    out.append(table(["Answer", "Method", "Recorded", "Own", "List", "Question", "Other image", "Own − other"], main))
    out.extend(more)
    runtime = []
    for m, name in MODELS.items():
        t = d["timings_ms"][m]
        runtime.append([name, t["samples"], *[num(t[k]["median"]) + " / " + num(t[k]["p90"])
                       if t[k] else "—" for k in ("original", "cached_generic", "uncached_generic")]])
    out.extend(["### Cost of an extra pass",
                "Median / 90th percentile in milliseconds per image. The baseline replays one fixed Conditional response and scores the first target token. The two extra columns time only the generic step for one token, with or without image-prefix reuse. Timing excludes model loading and answer generation.",
                table(["Model", "Images timed", "InsLen", "Extra · reuse prefix", "Extra · recompute prefix"], runtime)])
    return "\n\n".join(out)


def internal_records(short, common, full, audit, d):
    """Keep superseded samples and individual numerical checks outside the report."""
    out = ['<a id="records"></a>', '## Internal records',
           'These tables are for checking individual runs. The presentation and report use the summaries above.',
           '### Early natural sample']
    if full:
        out.append("All 946 images from this early run appear in the full evaluation. Section E gives the fixed-answer results for all 3,838 images.")
        for g in ("fresh", "old"):
            out.extend(levels_section(short["groups"][g]["natural"], "Earlier subset · " + GROUPS[g], "natural"))
    out.append(short_checks(common))
    a = audit["data"]
    same = sum(r["exact"] == r["long_dummy"] and r["short"] == r["short_dummy"] for r in a)
    changed = sum(r["exact"] != r["short"] for r in a)
    out.append("### Numerical checks")
    out.append(fold("Qwen response length in the generic pass", [
        f"We checked {len(a)} Qwen targets, the first 12 and 8 with large discrepancies among the first 200. Changing the trailing tokens while holding length fixed preserved both probabilities in {same}/{len(a)} cases. Changing the length changed them in {changed}/{len(a)}. The earlier analysis appended a full affirmation. Run 9175 uses one token throughout."]))
    if d is None:
        return "\n\n".join(out)
    drift, perm = [], []
    for m, name in MODELS.items():
        e = d["checks"][m]
        drift.append([name, e["unique_image_tokens"], format(e["max_abs"], ".4g"),
                      format(e["median_abs_relative"], ".4g"),
                      *[format(e["max_abs_auroc_drift_pp"][x], ".5f") for x in ("GenericCAFe","V2")]])
    out.append(fold("Numerical replay check", ["We compare stored and replayed probabilities once per image–token combination. The last columns give maximum absolute AUROC drift over the six prompts and both response modes, in pp.",
                    table(["Model", "Image–tokens", "Max absolute error", "Median relative error", "GenericCAFe drift", "V2 drift"], drift)]))
    for mode in MODES:
        for model, scores in d["modes"][mode]["models"].items():
            for m in ("GenericCAFe", "V2"):
                for t in LEVELS[:6]:
                    values = scores[t]["per_permutation"][m+"_permuted"]
                    perm.append([MODES[mode], MODELS[model], NAMES[t], m, ", ".join(num(x) for x in values)])
    if perm:
        out.append(fold("Other-image AUROCs for all 32 assignments in fixed order", [
            table(["Answer", "Model", "Question", "Score", "AUROCs for assignments 1–32"], perm)]))
    return "\n\n".join(out)

