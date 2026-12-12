"""Select the fixed detector baselines shared by both false-premise runners.

Each backbone uses the same layer, token-state, and weighting choices across
datasets and prompt conditions. The choices draw on the release, the InsLen
paper, and the recorded caption experiments. Both runners save the settings
and their source alongside the results.

The component entries use the same InsLen configuration for LSS, CLS, CCS,
and instruction confidence. In particular, LSS measures the visual component
of this InsLen baseline for the proposal's AUROC contrast. The teacher runner
selects its separate prompt-position intervention on validation data.
"""

from reproduction_grid import reproduction_grid


EXTENSION_SETTING_SOURCES = {
    "llava-1.5-7b-hf": "InsLen release layers, temperature and weights used in the midterm study",
    "QwenVL3": (
        "InsLen paper equations and Qwen layers, caption-validation GLSIM, "
        "and the common SVAR reference window"
    ),
    "llava-one-version1.5": "InsLen release YAML layers, temperature and weights",
}


def extension_settings(model_key):
    """Use one configuration per detector and backbone across all prompts and datasets."""
    candidates = reproduction_grid(model_key, "MSCOCO")
    names = {
        "InsLen": "InsLen/released_or_local",
        "GLSIM": "GLSIM/released_or_local",
        "SVAR": "SVAR/blocks_5_18",
    }
    if model_key == "QwenVL3":
        names.update(InsLen="InsLen/paper_equations",
                     GLSIM="GLSIM/i36_r34/paper/emitted/raw/v1.0_k16_w0.7")
    settings = {method: candidates[name].copy() for method, name in names.items()}
    for name, component in (("LSS", "Local"), ("CLS", "CLS"), ("CCS", "CCS"),
                            ("CAFe", "CAFe"), ("InstructionConfidence", "confidence")):
        settings[name] = {**settings["InsLen"], "diagnostic_component": component}
    return settings
