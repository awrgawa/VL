"""Build the detector configuration grids used by the reproduction runners.

The grids retain released and paper settings and vary layer, state,
normalization, and aggregation choices. Predictor states precede the
emitted token states. SVAR indexes decoder attention blocks from zero,
while its candidate names show the corresponding one-based block numbers.
reproduce_caption.py and reproduce_pope.py select configurations on
validation. false_premise_settings.py reads fixed entries for the extension.
"""

from itertools import product

from sweep_common import detector_candidates


def reproduction_grid(model_key, dataset):
    """Return named InsLen, GLSIM, and SVAR configurations for one backbone."""
    candidates = detector_candidates(model_key)
    signatures = {repr(sorted(candidate.items())) for candidate in candidates.values()}

    def add(name, base, **overrides):
        candidate = {**base, **overrides}
        signature = repr(sorted(candidate.items()))
        if signature not in signatures:
            signatures.add(signature)
            candidates[name] = candidate

    inslen = candidates["InsLen/released_or_local"]
    glsim = candidates["GLSIM/released_or_local"]
    add("InsLen/paper_equations", candidates["InsLen/paper"], image_scale=1.0, instruction_scale=0.1)
    depth = 32 if model_key == "llava-1.5-7b-hf" else 36
    normalizations = {"raw": (False, False), "lens": (True, False), "all": (True, True)}
    sources = ("predictor", "emitted")
    weights = (0.2, 0.4, 0.6, 0.8)

    inslen_axes = ("image_layer", "response_layer", "instruction_layer")
    released_layers = tuple(inslen[role] for role in inslen_axes)
    paper_layers = (depth, 31, 31) if depth == 32 else (35, 35, 35)
    inslen_layers = (released_layers, paper_layers, (depth - 8, depth - 1, depth - 9),
                     (depth - 4, depth - 1, depth - 6), (depth - 8, depth, depth - 14),
                     (depth - 4, depth - 2, depth - 4), (depth, depth - 2, depth - 4))
    for layers, norm, source, image_scale in product(dict.fromkeys(inslen_layers), normalizations,
                                                     sources, (0.1, 1.0)):
        lens_norm, geometry_norm = normalizations[norm]
        for weight in weights:
            i, r, t = layers
            name = f"InsLen/i{i}_r{r}_t{t}/{source}/{norm}/v{image_scale}_w{weight}"
            add(name, inslen, image_layer=i, response_layer=r, instruction_layer=t,
                lens_norm=lens_norm, geometry_norm=geometry_norm, state_source=source,
                image_scale=image_scale, instruction_scale=0.1, weight=weight)

    glsim_axes = ((glsim["image_layer"], glsim["response_layer"]), (depth, depth - 2),
                  (depth - 1, depth - 2), (depth - 1, depth - 1), (depth - 2, depth - 2),
                  (depth - 4, depth - 4), (depth - 4, depth - 1), (depth - 8, depth - 1))
    variants = (
        ("release", "predictor", "raw", 0.1), ("release", "predictor", "all", 0.1),
        ("release", "emitted", "raw", 0.1), ("paper", "emitted", "raw", 1.0),
        ("paper", "emitted", "lens", 1.0), ("paper", "emitted", "all", 1.0),
        ("paper", "predictor", "raw", 1.0), ("same", "emitted", "raw", 1.0),
        ("same", "predictor", "raw", 0.1),
    )
    for (i, r), (anchor, source, norm, image_scale) in product(dict.fromkeys(glsim_axes), variants):
        anchor_layer, global_response = {"paper": (i, r), "release": (r, i), "same": (r, r)}[anchor]
        lens_norm, geometry_norm = normalizations[norm]
        for k, weight in product(dict.fromkeys((8, glsim["k"])), (0.1, 0.3, 0.5, 0.7)):
            name = f"GLSIM/i{i}_r{r}/{anchor}/{source}/{norm}/v{image_scale}_k{k}_w{weight}"
            add(name, glsim, image_layer=i, response_layer=r, global_prompt_layer=anchor_layer,
                global_response_layer=global_response, state_source=source, lens_norm=lens_norm,
                geometry_norm=geometry_norm, image_scale=image_scale, k=k, weight=weight)

    if model_key == "QwenVL3" and dataset != "POPE":
        # Published Qwen3-VL-8B settings from the independent 2610.27041 study.
        add("GLSIM/independent_Qwen3", glsim, image_layer=35, response_layer=35,
            image_scale=1.0, k=8, weight=0.3 if dataset == "MSCOCO" else 0.1,
            state_source="predictor")

    ranges = {(start, start + width) for start, width in product(range(0, 21, 3), (4, 8, 12, 16, 20))
              if start + width <= depth}
    ranges.update(((4, 18), (1, 21), (9, 35), (0, depth)))
    for (start, stop), source in product(sorted(ranges), sources):
        if stop <= depth:
            add(f"SVAR/{start + 1}-{stop}/{source}", {"detector": "SVAR"},
                layers=list(range(start, stop)), state_source=source)
    return candidates


def qwen_inslen_calibration_grid():
    """Test instruction tokens, calibration strength and the paper's shared text layer."""
    base = reproduction_grid("QwenVL3", "MSCOCO")
    names = ("InsLen/released_or_local", "InsLen/paper_equations",
             "InsLen/i28_r36_t22/predictor/raw/v1.0_w0.8")
    result = {name: base[name] for name in names}
    signatures = {repr(sorted(config.items())) for config in result.values()}

    def add(prefix, **kwargs):
        candidate = {**base["InsLen/paper_equations"], **kwargs}
        sig = repr(sorted(candidate.items()))
        if sig not in signatures:
            signatures.add(sig)
            result[prefix] = candidate

    # Keep the paper's text-layer equality in this stage and independently vary
    # the vision layer and which textual states count as instruction tokens.
    layers = tuple((image, text, text) for image, text in product((28, 32, 35), (22, 28, 32, 34, 35, 36)))
    for (i, r, t), lexical, source, lens_norm, weight in product(
        layers, (False, True), ("predictor", "emitted"), (False, True), (0.4, 0.6, 0.8),
    ):
        add(f"InsLen/layers/{i}-{r}-{t}/{lexical}/{source}/{lens_norm}/{weight}",
            image_layer=i, response_layer=r, instruction_layer=t, instruction_text_only=lexical,
            state_source=source, lens_norm=lens_norm, weight=weight)

    anchors = ((35, 35, 35), (28, 36, 22), (32, 34, 32), (35, 30, 30))
    profiles = ((.033, 4, 2), (.05, 4, 2), (.1, 4, 2), (.2, 4, 2),
                (.1, 1, 2), (.1, 2, 2), (.1, 6, 2), (.1, 4, .5),
                (.1, 4, 1), (.1, 4, 4), (.05, 2, 1), (.2, 6, 4))
    for (i, r, t), lexical, norm, (scale, m, bias), weight in product(
        anchors, (False, True), (False, True), profiles, (0.4, 0.6, 0.8),
    ):
        add(f"InsLen/confidence/{i}-{r}-{t}/{lexical}/{norm}/{scale}-{m}-{bias}/{weight}",
            image_layer=i, response_layer=r, instruction_layer=t, instruction_text_only=lexical,
            lens_norm=norm, instruction_scale=scale, context_num=m, bias=bias, weight=weight)
    for (i, r, t), lexical, comp in product(anchors, (False, True), ("CAFe", "confidence", "CCS", "CLS", "Local")):
        add(f"diagnostic/{i}-{r}-{t}/{lexical}/{comp}", image_layer=i, response_layer=r,
            instruction_layer=t, instruction_text_only=lexical, diagnostic_component=comp)
    return result
