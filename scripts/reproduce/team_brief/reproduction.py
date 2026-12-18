"""Render the reproduction appendix of the team's English presentation notes.

The historical tables below preserve the precision of the paper and the
midterm materials. Read subsequent scores from saved runs, check the main
selection against its validation record, and keep sensitivity checks separate.
This module runs on the CPU and never changes an experiment or its outputs.
"""

import json
from pathlib import Path
from statistics import mean

_MODELS = {
    "LLaVA": "llava-1.5-7b-hf",
    "Qwen": "QwenVL3",
    "OneVision": "llava-one-version1.5",
}
_METHODS = ("InsLen", "GLSIM", "SVAR")
# Rows follow the _MODELS order. Columns follow _METHODS.
# InsLen v1, tables 1 and 2, p. 6. Each pair is AUROC / AUPR in percent.
_PAPER = {
    "MSCOCO": (
        ((86.93, 96.38), (83.24, 93.81), (73.97, 91.33)),
        ((81.02, 96.70), (73.32, 93.41), (75.36, 93.44)),
        ((82.41, 96.99), (68.03, 93.24), (73.08, 95.13)),
    ),
    "Objects365": (
        ((76.32, 78.49), (72.16, 76.04), (68.18, 76.82)),
        ((77.44, 80.12), (69.33, 72.61), (70.84, 78.63)),
        ((72.66, 81.73), (67.56, 70.91), (67.86, 80.13)),
    ),
    "POPE": (
        ((83.94, 96.14), (70.13, 87.32), (51.62, 85.21)),
        ((75.42, 93.70), (68.24, 88.44), (61.47, 88.23)),
        ((76.50, 95.90), (60.60, 87.89), (63.62, 85.00)),
    ),
}
# Team Sitamo slides 22–23 and interim report p. 4, Table 1.
_MIDTERM = {
    "MSCOCO": (
        ("86.26/95.61", "82.31/93.37", "75.27/92.05"),
        ("77.00/93.43", "52.24/82.07", "73.47/91.79"),
        ("81.01/95.22", "67.18/89.55", "72.71/92.82"),
    ),
    "Objects365": (
        ("74.26/87.42", "71.04/84.04", "68.49/83.83"),
        ("54.23/73.98", "41.97/61.82", "60.71/75.59"),
        ("63.79/84.82", "63.05/81.45", "67.69/85.85"),
    ),
    "POPE": (
        ("60.25/90.95", "39.66/81.73", "39.53/83.46"),
        ("53.59/89.08", "51.74/89.72", "49.92/89.15"),
        ("80.8/96.9", "48.9/88.4", "43.6/87.3"),
    ),
    "Yes-only": (
        ("78.8/95.0", "38.2/84.3", "41.0/84.9"),
        ("69.7/95.5", "55.4/93.1", "50.2/92.1"),
        ("84.7/98.9", "35.5/91.6", "48.5/93.9"),
    ),
}


def _load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _values(record):
    return tuple(record[key] if key in record else record[key.upper()] for key in ("auroc", "aupr"))


def _pair(record):
    if record is None:
        return "—"
    return "/".join(f"{x * 100:.2f}" for x in _values(record))


def _interval(bounds):
    return f"{bounds[0] * 100:.2f}–{bounds[1] * 100:.2f}"


def _row(*values):
    return "| " + " | ".join(str(x) for x in values) + " |"


def _table(*headers):
    return [_row(*headers), _row("---", *["---:"] * (len(headers) - 1))]


def _fold(title, *blocks):
    return "\n\n".join([f"<details><summary>{title}</summary>", *blocks, "</details>"])


def _setting(config):
    """Use one-based SVAR blocks and the actual stored hidden-state indices."""
    state = "E" if config.get("state_source", "predictor") == "emitted" else "P"
    if config["detector"] == "SVAR":
        blocks = config["layers"]
        return f"{min(blocks) + 1}–{max(blocks) + 1} {state}"
    layers = f"{config['image_layer']}/{config['response_layer']}"
    if "instruction_layer" in config:
        layers += f"/{config['instruction_layer']}"
    else:
        layers += f" ({config['global_prompt_layer']}/{config['global_response_layer']})"
    norm = "both" if config["geometry_norm"] else "lens" if config["lens_norm"] else "raw"
    return f"{layers} {state} {norm} {config['image_scale']:g} {config['weight']}"


def _counts(split):
    if "categories" in split:
        return "/".join(str(sum(c[key] for c in split["categories"].values()))
                        for key in ("correct_scored", "incorrect_scored"))
    return f"{split['truthful_mentions']}/{split['hallucinated_mentions']}"


def _components(root):
    """Verify the proposal's component ordering on the archived LLaVA runs."""
    archive = root / "results" / "launches" / "inslen_layers_24_32_22_20261023"
    table = _table("LLaVA component check", "CLS", "CCS", "InsLen")
    for dataset, seeds, published in [
        ("MSCOCO", 3, ("84.31/94.37", "82.72/93.83", "86.93/96.38")),
        ("Objects365", 1, ("75.49/78.48", "73.70/79.62", "76.32/78.49")),
    ]:
        runs = [_load(archive / f"{dataset.lower()}_seed{i}" / "status.json") for i in range(seeds)]
        if any(run["inslen_weights"] != {"CLS": 0.4, "CCS": 0.6}
               or run["processed_images"] != 5000 for run in runs):
            raise ValueError(f"Unexpected archived LLaVA run for {dataset}")
        table.append(_row(f"{dataset} paper", *published))
        table.append(_row(f"{dataset} archive", *(
            _pair({metric: mean(r["metrics"][part][metric] for r in runs)
                   for metric in ("AUROC", "AUPR")}) for part in ("CLS", "CCS", "InsLen")
        )))
    return "\n".join(table)


def _diagnostics(root, report):
    """Show why the attractive scores from narrower probes are separate."""
    archive, audit, semantic, prompt, reference, indexing = (
        _load(root / path) for path in report["diagnostic_sources"]
    )
    calibration = report["Qwen_InsLen_calibration"]["methods"]["InsLen"]
    probes = _table("Frozen Qwen InsLen setting", "Paper prompt", "95% CI", "Release prompt", "95% CI")
    names = {
        "Local default": "InsLen/released_or_local",
        "Main selection": report["models"]["QwenVL3"]["MSCOCO"]["methods"]["InsLen"]["selected_name"],
        "Calibration selection": calibration["selected_name"],
        "Paper equations": "InsLen/paper_equations",
    }
    for label, name in names.items():
        cells = []
        for key in ("paper_prompt", "public_prompt"):
            metrics = prompt[key]["metrics"][name]
            cells.extend((_pair(metrics), _interval(metrics["auroc_ci95_image_bootstrap"])))
        probes.append(_row(label, *cells))

    references = _table("Qwen POPE SVAR check", "Split", "Pooled", "Yes-only")
    for source, split, labels in [
        (reference, "Test", {"CVPR_predictor_6_19": "Predictor 6–19",
                             "InsLen_release_predictor_5_18": "Predictor 5–18",
                             "CVPR_emitted_6_19": "Emitted 6–19"}),
        (indexing, "Validation", {"predictor": "Predictor", "wrapped_index_zero": "Legacy index wrap"}),
    ]:
        for key, label in labels.items():
            references.append(_row(label, split, *(_pair(source[t]["macro_mean"][key])
                                                   for t in ("pooled", "yes-only"))))
    filtered = semantic["method_auroc"]
    changes = ", ".join(f"{k} {100 * v['standard']:.2f} → {100 * v['filtered']:.2f}"
                        for k, v in filtered.items())
    controls = []
    for dataset, run in archive["datasets"].items():
        w, test = run["selected_cls_weight"], run["test"]
        controls.append(f"{dataset} {_pair(test)} (CI {_interval(test['auroc_ci95_image_bootstrap'])}, "
                        f"CLS weight {w}, {test['true_mentions']}/{test['hallucinated_mentions']} mentions)")
    paired = audit["cases"]["MSCOCO"]["methods"]["InsLen"]["delta_auroc_ci95"]
    return _fold(
        "Qwen prompt and scoring checks, including the 75.63 result, and LLaVA caption weights",
        "On MSCOCO, Qwen InsLen scored 72.38/90.20 with the setting selected on validation and "
        f"74.64/91.70 with our default. The 95% interval for the paired AUROC difference was {paired[0]*100:+.2f} to "
        f"{paired[1]*100:+.2f} points. We also split the 128 validation images in half and chose the setting "
        "with the highest score on its weaker half. This calibration gave "
        f"{_pair(calibration['validation'])} across all validation images.",
        "We then tried four settings and two prompts on a separate 192-image test. With greedy "
        "decoding and a 512-token limit, the paper’s prompt “Please describe the image in detail.” "
        "produced 616 supported and 140 unsupported mentions. The released prompt “Describe the "
        "given image in detail.” produced 601 and 144.",
        "\n".join(probes),
        "The paper equations with the released prompt gave **75.63/93.16** on this separate test, "
        "5.39 AUROC and 3.54 AUPR points below the paper. The main table uses the setting selected "
        "on the original validation split.",
        "On Objects365, Qwen used “photograph” 183 times for the input image itself and “key” 27 times "
        "as a modifier. We counted these mentions in the main run and then reran the analysis without "
        f"them. The AUROCs shifted in different directions ({changes}).",
        "On POPE, Qwen SVAR stayed near or below chance across attention windows and token positions. "
        "We tested the older indexing rule on validation images only.",
        "\n".join(references),
        "For LLaVA captions, we kept the archived mentions and changed the weights of CLS and CCS. "
        f"This gave {' and '.join(controls)}. The main run extracted a different set of mentions.",
    )


def render(root: Path) -> str:
    """Build a stand-alone Markdown appendix from the complete seed-9173 study."""
    directory = root / "results" / "reproduction_9173"
    report = _load(directory / "report.json")
    tables = []
    gaps = []
    counts = _table("Dataset and model", "Val +/−", "Test +/−", "Unaligned", "At cap", "Candidates")
    settings = _table("Dataset and model", "InsLen", "GLSIM", "SVAR")
    controls = _table("Dataset and model", "InsLen", "GLSIM", "SVAR")
    yes = _table("Model and method", "Midterm", "Filter only", "Yes-only val", "Yes-only test", "95% CI")
    for dataset, paper_rows in _PAPER.items():
        is_pope = dataset == "POPE"
        table = _table(f"{dataset} model and method", "Paper", "Midterm", "Val", "Test",
                       "Test − paper", "95% CI")
        for i, (model, key) in enumerate(_MODELS.items()):
            run = report["models"][key][dataset]
            raw = _load(root / run["source"])
            if is_pope:
                methods = run["protocols"]["pooled"]["methods"]
                intervals = _load(directory / "pope" / key / "image_bootstrap.json")["protocol"]
                v, t = raw["validation"]["pooled"], raw["test"]["pooled"]
                selection = raw["selected"]["pooled"]
                grid = len(raw["candidates"])
                yes_v, yes_t = raw["validation"]["yes-only"], raw["test"]["yes-only"]
            else:
                methods = run["methods"]
                v, t = raw["validation"], raw["test"]
                selection = raw["selected"]
                grid = len(v["metrics"])
            label = f"{dataset} {model}"
            counts.append(_row(label, _counts(v), _counts(t), t.get("unaligned_mentions", "—"),
                               t.get("at_token_limit", "—"), grid))
            if is_pope:
                counts.append(_row(f"Yes-only {model}", _counts(yes_v), _counts(yes_t), "—", "—", grid))
            settings.append(_row(label, *(_setting(methods[k]["selected"]) for k in _METHODS)))
            controls.append(_row(label, *(f"{_pair(methods[k]['baseline_held_out'])} · "
                                          f"{_pair(methods[k]['formula_reference_held_out'])}" for k in _METHODS)))
            for j, method in enumerate(_METHODS):
                result = methods[method]
                paper = paper_rows[i][j]
                name = selection[method]
                field = "macro_mean" if is_pope else "metrics"
                if (round(100 * result["paper_auroc"], 2) != paper[0] or name != result["selected_name"]
                        or _values(v[field][name]) != _values(result["validation"])
                        or _values(t[field][name]) != _values(result["held_out"])):
                    raise ValueError(f"Mismatch in recorded reproduction scores for {label}, {method}")
                held = result["held_out"]
                delta = [100 * score - target for score, target in zip(_values(held), paper)]
                gaps.append(delta[0])
                interval = (intervals["pooled"][method]["auroc_ci95"] if is_pope
                            else held["auroc_ci95_image_bootstrap"])
                table.append(_row(f"{model} {method}", f"{paper[0]:.2f}/{paper[1]:.2f}",
                                  _MIDTERM[dataset][i][j], _pair(result["validation"]), _pair(held),
                                  f"{delta[0]:+.2f}/{delta[1]:+.2f}", _interval(interval)))
                if is_pope:
                    yes_name = raw["selected"]["yes-only"][method]
                    yes.append(_row(f"{model} {method}", _MIDTERM["Yes-only"][i][j],
                                    _pair(yes_t[field][name]), _pair(yes_v[field][yes_name]),
                                    _pair(yes_t[field][yes_name]), _interval(intervals["yes-only"][method]["auroc_ci95"])))
        tables.append("\n".join(table))

    close = sum(abs(d) <= 5 for d in gaps)
    lower = sum(d < -5 for d in gaps)
    higher = sum(d > 5 for d in gaps)
    return "\n\n".join([
        "## A. How close was the reproduction?",
        "We first checked InsLen on LLaVA-1.5-7B captions for MSCOCO, as planned in the proposal. "
        "At midterm we reported **86.26 AUROC**, close to the paper’s **86.93**. InsLen ranked above "
        "GLSIM and SVAR in both evaluations. We also tested Qwen3-VL-8B and LLaVA-OneVision-1.5-8B. "
        "The paper’s other two models were InstructBLIP and mPLUG-Owl3.",
        "After midterm we tried different layers, token positions, normalization options and weights. "
        "For each model, benchmark and detector, we picked the setting with the highest validation AUROC "
        "and kept it for the test images. In the false-premise experiment we used one setting per model "
        "and detector across all datasets and questions.",
        f"Of the 27 test AUROCs, **{close} were within five points of the paper**. Another {lower} were "
        f"more than five points lower and {higher} more than five higher. We chose this range after "
        "the runs to summarize the gaps. For Qwen InsLen on Objects365, AUROC was 9.05 points below "
        "the paper while AUPR was 1.62 points above it. AUPR depends on the share of positive examples.",
        "Scores are **AUROC/AUPR** in percent, with differences in percentage points. We use average "
        "precision for AUPR. The 95% intervals describe test AUROC at the selected settings. We resampled "
        "images 400 times for captioning and 600 times for POPE.",
        _fold("All 27 comparisons with the paper, the midterm and the new validation and test sets",
              "For MSCOCO and refined Objects365, a positive is a supported object mention in a generated "
              "caption. Each dataset used 128 validation and 256 test images per model. We used greedy "
              "decoding up to 512 tokens and replayed archived captions for LLaVA.",
              *tables[:2],
              "For POPE, a positive is a correct answer, including a correct No. We used 96 validation "
              "and 280 test images. Each of Random, Popular and Adversarial contributed 576 validation and "
              "1,680 test questions. We averaged the three category metrics equally. This table pools Yes "
              "and No within each category for every method and model.", tables[2]),
        _fold("Midterm LLaVA results with the paper settings and the released code",
              "At midterm we followed the released settings where available and used the paper to fill "
              "in gaps. The released evaluation covered LLaVA on MSCOCO. We added the other models and "
              "tasks. For LLaVA we prepared three MSCOCO samples of 5,000 images (seeds 0–2), 5,000 "
              "refined Objects365 images and all 3,000 questions per POPE category. Some of these images "
              "also appear in later subsets.",
              "Several settings differed between the paper and the release, including the image/response/"
              "instruction layers for LLaVA InsLen (32/31/31 in the paper and 24/32/22 in the code). "
              "Both used 32 patches, four instruction tokens, bias 2 and temperature 10 (logit multiplier "
              "0.1). The table below shows our first runs with the paper settings. The Midterm column "
              "in the main tables shows our results with the released settings.",
              "| LLaVA | InsLen | GLSIM | SVAR |\n|---|---:|---:|---:|\n"
              "| MSCOCO | 81.25/93.42 | 82.74/93.63 | 75.20/91.76 |\n"
              "| Objects365 | 68.25/84.48 | 71.24/84.43 | 68.71/84.00 |\n"
              "| POPE pooled | 60.48/90.43 | 40.15/82.04 | 38.94/83.32 |",
              "We also tested each component separately on LLaVA. With layers 24/32/22, the proposal’s "
              "mix of 40% calibrated local score (CLS) and 60% context consistency score (CCS) gave "
              "higher AUROC than either score alone. The archive rows average three MSCOCO seeds equally "
              "and use one Objects365 run. The archived totals differ from the slide values in the Midterm "
              "column. The records leave the cause unresolved.",
              _components(root)),
        _fold("Why the Yes-only numbers differ from the pooled POPE results",
              "The midterm showed both protocols. The paper and an author reply describe a Yes/No "
              "evaluation but leave the exact filtering and labels unclear. Our main POPE results pool "
              "Yes and No answers, so a false denial counts as an error. In the Yes-only subset, every "
              "error is a false claim of presence.",
              "All columns below score affirmative answers. **Filter only** applies that restriction to "
              "the pooled test run without changing settings. **Yes-only val** and **Yes-only test** use "
              "a separate selection on affirmative validation answers. The CI applies to that last test. "
              "For OneVision InsLen, filtering alone gives 73.85 while reselecting settings gives 87.59.",
              "\n".join(yes)),
        _fold("How many examples contributed to each score?",
              "Counts are positive/negative mentions or scored question entries. POPE questions can repeat "
              "across categories. We used the first explicit answer token matching the parsed answer. One "
              "Qwen validation response shared across three categories lacked such a token. All 5,040 test "
              "entries per model were scored. Unaligned counts and captions at the token limit refer to test. "
              "The candidate count includes all three detectors together.",
              "\n".join(counts),
              "Validation and test images were disjoint within each benchmark. Across the two lists, "
              "four image filenames occur in both MSCOCO and POPE."),
        _fold("Which settings won validation, and what did the reference settings score?",
              "InsLen lists image/response/instruction layers (−1 means last). GLSIM lists image/response "
              "layers followed by global prompt/response layers in parentheses. SVAR shows one-based attention "
              "blocks. P uses the state predicting the token and E uses the state after reading it. "
              "Raw, lens and both indicate normalization of neither part, the vocabulary projection alone "
              "or the projection and similarity inputs. The last two numbers give the image logit multiplier "
              "and the weight on CLS for InsLen or global similarity for GLSIM.",
              "\n".join(settings),
              "The selected InsLen and GLSIM settings use 32 patches for LLaVA and 16 for both other models. "
              "InsLen uses four instruction tokens for LLaVA and Qwen, five for OneVision, bias 2 and an "
              "instruction logit multiplier of 0.1.",
              "Each cell below shows **local default · formula reference** on the same test sample. "
              "The first uses released or locally adapted settings. The second uses our interpretation "
              "of published equations or the emitted-token SVAR window 5–18. A dash marks an unrecorded test.",
              "\n".join(controls)),
        _diagnostics(root, report),
        "*Sources for this appendix include the proposal §2, the interim report pp. 3–4 (Table 1), "
        "midterm slides 8–10 and 21–23, InsLen v1 pp. 6, 12 and 18 (Tables 1, 2, 9 and Appendix C), "
        "and the saved reproduction study (seed 9173) with its Qwen follow-up (seed 12563).*",
    ])
