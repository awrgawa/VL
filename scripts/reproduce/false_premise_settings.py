"""Fix detector settings for each model across prompts and datasets."""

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
        names.update(
            InsLen="InsLen/paper_equations", GLSIM="GLSIM/i36_r34/paper/emitted/raw/v1.0_k16_w0.7"
        )
    settings = {method: candidates[name].copy() for method, name in names.items()}
    for name, component in (
        ("LSS", "Local"),
        ("CLS", "CLS"),
        ("CCS", "CCS"),
        ("CAFe", "CAFe"),
        ("InstructionConfidence", "confidence"),
    ):
        settings[name] = {**settings["InsLen"], "diagnostic_component": component}
    return settings
