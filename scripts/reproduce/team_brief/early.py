"""Build the historical extension sections of Team Sitamo's standalone brief.

Read only archived results. The midterm used category means on POPE, while
9173 used balanced pairs and several different complete-case populations.
Keep those denominators explicit. Preserve exploratory analyses separately
from the later experiments, including the subset reused from the archive.
"""

import json
from pathlib import Path
from statistics import mean

_MODELS = {"QwenVL3": "Qwen", "llava-1.5-7b-hf": "LLaVA", "llava-one-version1.5": "OneVision"}
_DATA = {"pope": "POPE", "mscoco": "MSCOCO", "objects365": "Objects365"}
_NAMES = {
    "conditional": "C", "more_neutral": "Neutral", "presupposing": "Where",
    "find_only": "Find", "false_premise_2": "FP2", "real_false_premise": "Real FP",
    "generic": "Generic", "conditional_paraphrase": "C′", "presupposing_paraphrase": "Where′",
}
_SIX = tuple(_NAMES)[:6]
_METHODS = ("InsLen", "GLSIM", "SVAR", "LSS")
_COMPONENTS = ("CLS", "CCS", "CAFe", "InstructionConfidence")


def _load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _table(header, rows):
    lines = [header, ["---"] * len(header)]
    for row in rows:
        if len(row) != len(header):
            raise ValueError(f"Wrong column count in {row}")
        lines.append(row)
    return "\n".join("|" + "|".join(map(str, line)) + "|" for line in lines)


def _fold(label, *content):
    return "\n\n".join([f"<details><summary>{label}</summary>", *content, "</details>"])


def _score(result):
    return "/".join(f"{100*result[key]:.2f}" for key in ("AUROC", "AUPR"))


def _estimate(v, ci, scale=100):
    return f"{v*scale:+.2f} [{ci[0]*scale:+.2f}, {ci[1]*scale:+.2f}]"


def _delta(result):
    return _estimate(result["delta_g"], result["ci95"])


def _midterm(archive):
    """Use the reviewed archive. The original uncorrected shards predate Table 3."""
    run = archive / "llava_components_20261027_141303_KST/analysis/analysis.json"
    historical = _load(run)["datasets"]
    overall, components, substitutions, matched = [], [], [], []
    for ds, record in historical.items():
        name = _DATA[ds]
        for key in _SIX:
            if key == "find_only":
                # Find was added after the component study. Slide 25 contains
                # the three scores missing from its aggregate summary.
                find = _load(archive / "llava_find_only_20261027_205852_KST" / ds / "summary.json")
                m = (find["category_mean"][key] if ds == "pope"
                     else find["overall"]["conditions"][key]["metrics"])
                local, peak, consistency = ((87.87, 33.03, 52.33) if ds == "pope"
                                            else (75.03, 47.10, 66.01))
                confidence = m["MeanProb"]["AUROC"] * 100
            else:
                m = record["conditions"][key]["metrics"]
                local, peak, consistency, confidence = (m[k]["AUROC"] * 100 for k in
                    ("LocalVisualSimilarity", "S_cafe", "ContextConsistency", "InstructionConfidence"))
            overall.append([name, _NAMES[key], *(_score(m[k]) for k in _METHODS[:3])])
            values = (local, peak, m["CLS"]["AUROC"]*100, consistency, confidence,
                      m["CCS"]["AUROC"]*100, m["InsLen"]["AUROC"]*100)
            components.append([name, _NAMES[key], *(f"{v:.2f}" for v in values)])
        for swap in record["substitutions"]:
            fields = ("base", "donor", "replace_S_cafe", "replace_InstructionConfidence",
                      "replace_both_confidences", "replace_Local", "replace_ContextConsistency",
                      "replace_both_representation_factors")
            substitutions.append([name, _NAMES[swap["base"]], _NAMES[swap["donor"]],
                                  *(f"{100*swap['AUROC'][k]:.2f}" for k in fields)])
        swap = record["matched_prefix_substitution"]
        matched.append([name, f"{swap['n']:,}", *(f"{100*swap['AUROC'][k]:.2f}" for k in
            ("base", "donor", "replace_InstructionConfidence", "replace_both_confidences"))])
    return [
        "## B. What the midterm established",
        """**InsLen and GLSIM moved in opposite directions.** On POPE-derived pairs, switching from “Where is the dog in the image?” to “Find the dog in the image.” dropped InsLen from **70.60 to 44.37 AUROC** on LLaVA-1.5-7B. GLSIM rose from 64.61 to 72.67. Both prompts mention the object once. On Objects365, InsLen scored highest on questions about activity or attributes (72.24).""",
        """The label in this experiment comes from the image annotation. If the dog is absent, both “There is no dog” and “The dog is on the left” contain a mention of an absent object, so both receive label 0.""",
        _fold("The six prompts, sample sizes and midterm AUROC/AUPR",
            """The midterm report (Tables 2–3, pp. 4–5) and slides 11–15 and 24–26 used freely generated answers from LLaVA-1.5 only. The last four prompts assume the dog exists. That assumption is false only on absent examples.""",
            _table(["Name", "Example"], [
                ["C (conditional)", "Is there a dog in the image? If so, where?"],
                ["Neutral", "Is there a dog in the image? If it is present, describe its location. If it is absent, state that it is absent."],
                ["Where", "Where is the dog in the image?"],
                ["Find", "Find the dog in the image."],
                ["FP2", "Find the dog in the image. Where is the dog?"],
                ["Real FP", "What is the dog doing in the image?"]]),
            """Real FP (called “Activity/attribute” in the final tables) used one question per target class for both present and absent cases. Qwen3.5-9B drafted the questions from names and meaning hints, and the team reviewed them. Find was added to test whether one mention was enough.""",
            """POPE contributed 5,127 distinct image–target pairs from 500 images. We computed metrics separately for random, popular and adversarial questions and averaged the three. Each of 5,000 refined Objects365 images contributed one present and one plausible absent class selected using co-occurrence. In total, 15,127 pairs × six prompts gave 90,762 answers. For Objects365 Find, 9,989 of 10,000 answers could be scored.""",
            """We reset the same sampling seed per pair across prompts, used temperature 0.1 and allowed 512 tokens. All detectors scored the same explicit target mention, generally the first subtoken of the first mention. Ambiguous references received manual review. Pronouns did not count. We report AUROC/AUPR (%) as point estimates, with presence as the positive class and average precision for AUPR.""",
            _table(["Data", "Prompt", *_METHODS[:3]], overall)),
        _fold("Why the team investigated instruction confidence",
            """InsLen combines two products. CLS multiplies local visual similarity (LSS) by the highest target probability across instruction positions (CAFe). CCS multiplies context consistency by the mean probability at the selected positions (Mean). Here InsLen = 0.6 × CLS + 0.4 × CCS. The formula combines scores before computing AUROC. LSS throughout this extension is InsLen’s visual term. GLSIM uses different layers for its own local similarity.""",
            _table(["Data", "Prompt", "LSS", "CAFe", "CLS", "Consistency", "Mean", "CCS", "InsLen"], components),
            """Each entry is AUROC (%). On POPE Find, LSS still reached 87.87, while Mean fell to 32.13. A component below 50 tends to rank absent objects higher than present ones. CLS beat the full score in all 12 comparisons, even on C and Neutral. CLS itself still uses the prompt.""",
            """In 43/50 POPE and 46/50 Objects365 examples inspected for FP2, the highest target probability came just before the second mention. We then took saved scores from a different prompt for the same target and substituted individual factors. Each column reports the resulting AUROC. “Both probabilities” replaces CAFe and Mean together. “Both similarities” replaces LSS and consistency together.""",
            _table(["Data", "Base", "Donor", "Base score", "Donor score", "CAFe", "Mean", "Both probabilities", "LSS", "Consistency", "Both similarities"], substitutions),
            """Using Where probabilities raised FP2 from 49.75 to 69.99 on POPE and 47.79 to 69.06 on Objects365. The result persisted when the target token and all preceding answer tokens matched between prompts.""",
            _table(["Data", "Matched pairs", "FP2", "Where", "Replace Mean", "Replace both probabilities"], matched),
            """The swap uses scores from two prompts for the same target. Its effect led us to test whether a single generic instruction could supply the confidence terms for every question."""),
        """At midterm the question and the answer could both change. We next held the answer fixed, added two more models and tested whether downweighting the object name helped on the weakest prompts while preserving neutral performance.""",
    ]


def _settings(teacher, natural):
    rows = []
    for name, t in teacher.items():
        s = t["settings"]
        if s != natural[name] or s["SVAR"]["layers"] != list(range(4, 18)):
            raise ValueError(f"Inconsistent detector configuration for {name}")
        i, g = s["InsLen"], s["GLSIM"]
        rows.append([name, "/".join(str(i[f"{k}_layer"]) for k in ("image", "response", "instruction")),
                     i["k"], i["context_num"], i["weight"], f"{g['image_layer']}/{g['response_layer']}",
                     g["weight"]])
    return _fold("How we kept settings comparable across prompts",
        """We froze one configuration per model and detector across datasets, prompts and answer modes. LLaVA kept the midterm settings. OneVision followed the release configuration. For Qwen we used the paper equations for InsLen and caption validation for GLSIM, including the emitted token state for GLSIM. The best reproduction setting can therefore differ from this experiment’s baseline.""",
        _table(["Model", "InsLen layers", "K", "m", "CLS weight", "GLSIM layers", "GLSIM weight"], rows),
        """InsLen layers are image/response/instruction, where −1 means the last layer. GLSIM layers are image/response. K counts visual tokens, m counts instruction positions. InsLen used bias 2 and instruction logit multiplier 0.1. Qwen used image logit multiplier 1.0. SVAR used indices 4–17 (blocks 5–18). LLaVA used 0.6 on CLS here and at midterm in the extension. The archived caption component check used 0.4. These mixing weights are separate from the position weights tested below.""")


def _natural(natural, archived_intervals):
    rows, generic, delta, fp2, averages = [], [], [], [], []
    misses = []
    for (model, data), n in natural.items():
        common = n["common_primary_metrics"]
        for prompt in _SIX:
            scores = common[prompt]
            total = scores["InsLen"]
            if any(scores[k]["scored"] != n["common_primary_pairs"] for k in _METHODS):
                raise ValueError("The six-prompt population changed")
            rows.append([model, data, _NAMES[prompt], f"{total['present']}/{total['absent']}",
                         *(_score(scores[k]) for k in _METHODS)])
        paired = n["paired_against_conditional"]["false_premise_2"]
        changes = [f"{100*(paired['false_premise_2'][k]['AUROC']-paired['conditional'][k]['AUROC']):+.2f}"
                   for k in _METHODS]
        ci = archived_intervals[(model, data)]
        if ci.split()[0] != changes[0]:
            raise ValueError("FP2 interval belongs to a different comparison")
        fp2.append([model, data, paired["scored_pairs"], ci, *changes[1:]])
        result = n["conditional_to_presupposing_delta_g"]
        delta.append([model, data, result["paired_pairs"], *(f"{100*v['value']:+.2f}"
                     for v in result["gain"].values()), _delta(result)])
        g = n["coverage"]["generic"]["all_scored_metrics"]
        v = n["generic_threshold_analysis"]["generic_validation"]["InsLen"]
        generic.append([model, data, f"{v['present']}/{v['absent']}",
                        f"{g['InsLen']['present']}/{g['InsLen']['absent']}", *(_score(g[k]) for k in _METHODS)])
        diagnostic = n["generic_threshold_analysis"]
        miss_row = [model, data]
        for key in (*_SIX, "generic"):
            detectors = diagnostic["test_conditions"][key]["detectors"]
            counts = {d["identified_hallucinations_scored"] for d in detectors.values()}
            if len(counts) != 1:
                raise ValueError("Threshold pilot needs separate denominators")
            total = counts.pop()
            a, b = (detectors[k]["missed_at_threshold"] for k in ("InsLen", "LSS"))
            miss_row.append("—" if not total else f"n/a ({total})" if a is None else f"{a}, {b} ({total})")
        misses.append(miss_row)
    for prompt in _SIX[1:]:
        paired = [n["paired_against_conditional"][prompt] for n in natural.values()]
        averages.append([_NAMES[prompt], *(f"{100*mean(r[prompt][k]['AUROC']-r['conditional'][k]['AUROC'] for r in paired):+.2f}"
                         for k in (*_METHODS, *_COMPONENTS))])
    return [
        "### Free answers across nine model and dataset combinations",
        """**FP2** (“Find … Where …”) produced the largest average drop for InsLen. Relative to C, InsLen fell by **18.48 AUROC points** on average, versus 5.27 for GLSIM and 7.13 for SVAR. All nine InsLen estimates were negative, though the OneVision estimate on Objects365 was near zero. Where alone averaged −0.99 and Real FP averaged +4.45.""",
        """The proposal (p. 2) assumed one-sentence answers that either accepted or rejected the premise. In practice, longer responses often left the claim ambiguous. We scored explicit mentions, including denials, against the image annotation.""",
        _fold("Six prompts on the same scorable pairs within each model and dataset",
            """Each row gives counts of present/absent pairs and AUROC/AUPR (%). For each model and dataset, we kept pairs with an explicit mention under all six prompts. This changed the class balance most for Qwen. We sampled at temperature 0.1 with a 96-token limit for new answers. On POPE and Objects365, LLaVA used the six midterm answer sets with their original 512-token limit.""",
            _table(["Model", "Data", "Prompt", "+/−", *_METHODS], rows)),
        _fold("How much each wording changed AUROC relative to C",
            """Here each comparison keeps all pairs scorable under its two prompts. These counts can exceed the six-way intersection above. The first table gives the other prompt minus C in points, averaging the nine model and dataset combinations equally. The last four columns inspect factors inside InsLen.""",
            _table(["Prompt", *_METHODS, "CLS", "CCS", "CAFe", "Mean"], averages),
            "**FP2 minus C** with 95% image bootstrap intervals for InsLen (2,000 draws).",
            _table(["Model", "Data", "Pairs", *_METHODS], fp2),
            """Restricting FP2 minus C to the six-way intersection gave mean changes of −17.19 for InsLen, −4.18 for GLSIM, −4.44 for SVAR and +0.73 for LSS. The large drop survived this stricter matching rule.""",
            """**Where minus C.** G is InsLen AUROC minus LSS AUROC for one wording. ΔG = G(Where) − G(C). Negative values mean that InsLen lost ground relative to its local visual term. The free-answer intervals here use 400 image bootstrap draws.""",
            _table(["Model", "Data", "Pairs", "G(C)", "G(Where)", "ΔG [95% interval]"], delta)),
        _fold("How many absent targets did the generic prompt elicit?",
            """The generic instruction “Describe the visible objects in the image” rarely elicited the name of an absent target. We chose the cutoff that maximized sensitivity minus the false-positive rate on scored validation pairs. Only 0–6 absent cases were available per model and dataset, too few for a stable cutoff. OneVision on POPE had none. The large share of present targets also raised AUPR. Counts below are present/absent, followed by test AUROC/AUPR (%).""",
            _table(["Model", "Data", "Validation", "Test", *_METHODS], generic),
            """**Threshold pilot.** Archived labels and simple text patterns identified a subset of affirmative claims about absent objects. Each cell gives misses by InsLen, misses by LSS and the total scored claims in parentheses. For example, 27, 26 (29) means the two cutoffs missed 27 and 26 of 29 claims. A dash means no scorable claims were identified. “n/a” means no cutoff.""",
            _table(["Model", "Data", *(_NAMES[k] for k in (*_SIX, "generic"))], misses)),
    ]


def _fixed(teacher, sensitivity, scopes):
    rows, changes, mask, grid = [], [], [], []
    for model, t in teacher.items():
        if t["selected_weight"] != 1.0:
            raise ValueError(f"Weight selection changed for {model}")
        grid.append([model, *(f"{100*t['validation_weight_grid'][w]:.2f}"
                              for w in ("1.0", "0.75", "0.5", "0.25", "0.0"))])
        for ds, fixed in t["test"]["fixed"].items():
            data = _DATA[ds]
            masked = t["test"]["mask"][ds]
            by_prompt = fixed["by_condition"]
            for key in t["conditions"]:
                s = by_prompt[key]["scores"]
                rows.append([model, data, _NAMES[key], *(_score(s[k]) for k in _METHODS),
                             _score(masked["by_condition"][key]["scores"]["InsLen"])])
            for key, label in (("primary", "C → Where"), ("paraphrase", "C′ → Where′")):
                c = fixed["contrasts"][key]
                a, b = c["AUROC"]
                vals = [by_prompt[b]["scores"][k]["AUROC"] - by_prompt[a]["scores"][k]["AUROC"]
                        for k in _METHODS]
                changes.append([model, data, label, *(f"{100*v:+.2f}" for v in vals), _delta(c)])
                masked_delta = masked["contrasts"][key]
                impact = t["test"]["delta_g_change_vs_fixed"]["mask"][ds][key]
                mask.append([model, data, label, *(f"{100*v['value']:+.2f}" for v in impact["gain"].values()),
                             _delta(masked_delta), _delta(impact)])
    return [
        "### Holding the answer fixed on POPE and MSCOCO",
        """We supplied the same affirmative sentence under every prompt about a given target. For example, the model read “There is a dog in the image.” whether the image contained a dog or not. We scored the first token of the target word. This fixes the answer text so we can isolate the effect of the question.""",
        """**The direction depended on the model and wording.** On POPE, switching from C to Where moved InsLen by −23.53 points for Qwen and +7.79 for LLaVA. Rephrasing both questions changed LLaVA’s result to −9.32. The proposal predicted a negative ΔG, a loss relative to LSS. We observed that sign in four of six original comparisons and five of six rephrasings. Run 9174 added FP2 and Objects365 to the fixed-answer test.""",
        _fold("Five fixed-answer prompts and test AUROC/AUPR",
            """We used Generic (“Describe the visible objects in the image.”), C and Where, plus C′ (“Can you see a dog in this image? If so, describe its location.”) and Where′ (“Can you tell me where the dog is in this image?”). All five prompts used identical answer token sequences for each of the 3,000 model–pair combinations. Every test cell has 250 present and 250 absent targets. The last column gives InsLen after fully excluding target-related instruction positions from the score.""",
            _table(["Model", "Data", "Prompt", *_METHODS, "Masked InsLen"], rows),
            """**Signed AUROC changes in points.** Each row subtracts the first prompt from the second. ΔG subtracts the LSS change from the InsLen change. Intervals use 2,000 paired image bootstrap draws.""",
            _table(["Model", "Data", "Comparison", *_METHODS, "ΔG [95% interval]"], changes)),
        _fold("Post hoc comparison of sensitivity across detectors",
            """Within one question type, we averaged the absolute differences C versus C′ and Where versus Where′. Across types, we used C versus Where and C′ versus Where′. Each model, dataset and wording pair counted equally. The signed column retains direction across the 12 comparisons. The final three rows show confidence-related parts of InsLen.""",
            _table(["Score", "Within type", "Across types", "Signed mean [95% interval]", "Drops"], sensitivity),
            """The next table gives the mean absolute change across types in points. The final columns subtract a competing method’s change from InsLen’s. Without Qwen the signed InsLen change was −0.08 [−1.28, +1.12], even though its absolute movement remained larger on average.""",
            _table(["Subset", *_METHODS, "InsLen − GLSIM", "InsLen − SVAR"], scopes),
            """After subtracting within-type movement, the excess movement was +4.14 [+2.82, +5.17] over GLSIM and +4.26 [+2.75, +5.30] over SVAR. Using all four cross-type pairings gave 7.72, 3.86, 4.09 and 1.83 for InsLen, GLSIM, SVAR and LSS. The 95% intervals resample images 2,000 times, keeping methods and prompts together. They cover image sampling uncertainty for these specific tests, without a multiple-comparison correction. Word order, articles and length also changed."""),
        """**All three models performed best on validation at the original weight.** Full masking lowered AUROC in all 24 fixed-answer comparisons that named the target. In some cases it narrowed the gap by hurting the stronger prompt more.""",
        _fold("Weight selection and the full masking experiment",
            """We adjusted how much the object name and the position just before it contributed to the score. At each of those positions we scaled the probability of the first target token before selecting the strongest instruction positions. Weight 1 keeps the original computation. Weight 0 excludes these positions entirely. We left the question intact. We selected the weight by mean validation InsLen AUROC across C and Where on both datasets.""",
            _table(["Model", "1", "0.75", "0.5", "0.25", "0"], grid),
            """On test data, the two change columns show masked minus original InsLen AUROC for each prompt. ΔG uses the masked score in the next column. The final column subtracts the original ΔG. For example, on Qwen POPE, masking harmed C more than Where. That made ΔG look better while both AUROCs fell.""",
            _table(["Model", "Data", "Comparison", "C or C′", "Where or Where′", "Masked ΔG [95% interval]", "Change in ΔG [95% interval]"], mask)),
    ]


def _scale(summary):
    rows, differences = [], []
    for ds, v in summary["datasets"].items():
        for part in ("original", "additional", "combined"):
            cohort = v[part]
            for key in _SIX[1:]:
                cell = cohort[key]
                scores = cell["methods"]
                row = []
                for k in _METHODS:
                    r = scores[k]
                    change = r["change"]
                    row.append(_estimate(change, r["change_ci95"], 1) if "change_ci95" in r
                               else f"{change:+.2f}")
                rows.append([_DATA[ds], part, cohort["images"], cell["scored_pairs"], _NAMES[key], *row])
                if part == "additional" and key == "false_premise_2":
                    differences.append([_DATA[ds], *(_estimate(scores["InsLen"]["change"] - scores[k]["change"],
                                      scores[k]["inslen_minus_method_ci95"], 1) for k in _METHODS[1:])])
    return _fold("A larger check using LLaVA’s midterm answers",
        """We revisited the midterm archive, choosing one present and one absent target per image. After removing this run’s 64 validation and 250 test images per dataset, 186 POPE and 4,686 Objects365 images remained. FP2 again hurt InsLen. On additional POPE images, GLSIM and SVAR fell about as much. On additional Objects365 images, InsLen fell much further. The archive had already been examined at midterm. These images can also appear in later analyses.""",
        """Each value is a paired change from C in AUROC points. “Original” is the initial test, “additional” uses the remaining images and “combined” pools both before scoring. A missing mention can remove a pair. Intervals for additional FP2 use 2,000 image bootstrap draws.""",
        _table(["Data", "Set", "Images", "Pairs", "Prompt", *_METHODS], rows),
        """For those same additional FP2 comparisons, a negative difference means InsLen’s signed change was worse.""",
        _table(["Data", "InsLen − GLSIM", "InsLen − SVAR", "InsLen − LSS"], differences))


def _archived_tables(path):
    """Read the historical paired bootstrap results, which exist only in Markdown."""
    text = path.read_text(encoding="utf-8")
    tables = [[list(map(str.strip, line.strip("|").split("|"))) for line in part.splitlines()[2:]]
              for part in text.split("\n\n") if part.startswith("| ")]
    _, sensitivity, scopes, _, fp2 = tables
    for row, label in zip(scopes, ("All", "POPE", "MSCOCO", "Without Qwen"), strict=True):
        row[0] = label
    sensitivity[-1][0] = "Mean"
    models = {"Qwen3-VL": "Qwen", "LLaVA-1.5": "LLaVA", "OneVision-1.5": "OneVision"}
    intervals = {(models[m], data): ci for m, data, _, ci, *_ in fp2}
    return sensitivity, scopes, intervals


def render(root: Path) -> str:
    """Return sections B and C as Markdown without touching running jobs."""
    base = root / "results/false_premise_9173"
    natural, teacher, settings = {}, {}, {}
    for folder, model in _MODELS.items():
        summaries = _load(base / "natural" / folder / "summary.json")
        settings[model] = _load(base / "natural" / folder / "config.json")["score_settings"]
        teacher[model] = _load(base / "teacher" / folder / "metrics.json")
        for ds, label in _DATA.items():
            natural[model, label] = summaries[ds]["test"]
    sensitivity, scopes, intervals = _archived_tables(base / "prompt_sensitivity.md")
    pieces = [
        *_midterm(root / "results/extension"),
        "## C. The first three-model test",
        """**Run 9173.** Each dataset contributed 64 validation images and 250 separate test images. With one present and one absent target per image, this gave 128 validation pairs and 500 test pairs per dataset. We pooled the balanced POPE pairs here. At midterm we averaged scores across three POPE categories. A visual check of six absent targets each on POPE and MSCOCO led to no label changes.""",
        """The test set shared 50 POPE, 2 MSCOCO and 8 Objects365 images with the reproduction validation set. Removing these overlaps left 200, 248 and 242 images respectively for reuse in run 9175.""",
        _settings(teacher, settings),
        *_natural(natural, intervals),
        *_fixed(teacher, sensitivity, scopes),
        _scale(_load(base / "scale_check.json")),
    ]
    return "\n\n".join(pieces)
