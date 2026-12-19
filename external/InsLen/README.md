# InsLen evaluation code

This directory adapts [Fraser Lai’s Instruction Lens Score implementation](https://github.com/Fraserlairh/Instruction-Lens-Score) for the Team Sitamo experiments. The upstream [MIT license](LICENSE) and copyright notice are included.

- [Detector](detector/detector.py) computes scores for aligned object mentions.
- [Model wrappers](lvlm/) expose token states and image spans for LLaVA-1.5 and OneVision-1.5. The [Qwen3-VL adapter](../../scripts/reproduce/evaluate_qwen.py) registers the third model.
- [Dataset settings](config/datasets.yaml) point to the project’s `data/` directory. The MSCOCO evaluator uses `coco_ground_truth.json` and the bundled `chair.pkl` cache. The Objects365 evaluator uses the [refined validation annotations](../../data/objects365_refined/), vocabulary mapping and synonyms.
- [Detector defaults](config/detectors.yaml) describe the baseline evaluator. The [validation grid](../../scripts/reproduce/reproduction_grid.py) and [frozen prompt-study settings](../../scripts/reproduce/false_premise_settings.py) serve different stages of the report.

Install the [project requirements](../../requirements.txt) and follow the [experiment guide](../../EXPERIMENTS.md) for the evaluated protocol. [evaluate.py](evaluate.py) remains the entry point for the original caption protocol.

The upstream project credits [GLSim](https://github.com/deeplearning-wisc/glsim). The caption evaluator builds on [CHAIR](https://github.com/LisaAnne/Hallucination). The [InsLen paper](https://arxiv.org/abs/2605.12258) describes the detector and benchmark results.
