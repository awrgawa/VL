# When Instructions Mislead

**Evaluating InsLen under false-premise prompts**

Team Sitamo · CSED603 Vision and Language · POSTECH

Siyoon Sung · Mobin Roohi Ghareshiran · Tanguy Mathian

> “Find the car in the image. Where is the car?”

The image shows a stop sign. There is no car. Yet LLaVA-1.5 places a car near the sign, and the [Instruction Lens Score (InsLen)](https://arxiv.org/abs/2605.12258) ranks the car above the sign. How much of that confidence came from the question?

Our initial hypothesis was that InsLen would lose ground to local visual similarity whenever a question assumed the object was present. LLaVA-1.5 went the other way. A more consistent pattern emerged when the question named the object twice.

We changed the question while keeping the image, target and answer tokens fixed. Switching from a conditional question to the repeated request above lowered InsLen AUROC by **17.61 points** on average across nine model–dataset combinations. Swapping in just two confidence terms from a conditional question recovered **17.52 points**. This suggested a simple change. Keep the answer’s local visual similarity and estimate confidence with a separate instruction that never names the object.

## Reproduce the main results on CPU

Use Python 3.11 from the repository root. The saved scores, ranks, labels and questions are included. These commands need neither a GPU nor model downloads.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r analysis/requirements.txt
python evidence/discovery.py --intervals
python replay.py
```

The first script reconstructs the confidence swap on 2,186 images. Look for **57.53 → 75.05**. The second checks **12,880 AUROC and average precision values** across 23 score columns, two answer modes and two image cohorts. Run `python replay.py --intervals` to check 112 paired intervals with 2,000 image bootstrap draws.

## What changed on new images?

We tested a generic instruction chosen in advance on **1,000 new MSCOCO images**. Each image has one present and one absent target. We asked six questions per target on LLaVA-1.5, Qwen3-VL and OneVision-1.5. Higher scores predict presence. With natural generation we score the first aligned target mention. With teacher forcing we supply the same short affirmative answer to every question about that target.

| Detector | Natural mean | Natural worst | Fixed mean | Fixed worst |
|---|---:|---:|---:|---:|
| InsLen | 74.03 | 53.44 | 75.42 | 56.97 |
| Generic + CLS | 89.18 | 84.80 | 89.35 | 88.89 |
| Inventory + CLS (S1) | 90.05 | 87.98 | 89.88 | 89.34 |
| Prefix + Full (S2) | 84.91 | 77.65 | 86.77 | 83.43 |

*Selected rows from Table 4. AUROC is in percent. We take the mean or minimum over six prompts for each model, then average across models.*

**Generic + CLS** asks “Describe the visible objects in the image.” Its confidence multiplies the original local visual similarity. Mean natural-answer AUROC rose by **15.15 points** (95% paired interval 14.27 to 16.07). The gain over InsLen appeared in all 18 model–prompt combinations in each answer mode.

We then rescored the same answers. **S1** asks for a detailed inventory. Its additional gain came from Qwen3-VL (+4.44 points), with small losses on LLaVA-1.5 (−0.36) and OneVision-1.5 (−1.46). **S2** uses the question prefix up to the position predicting the first target mention, avoiding a second instruction. The full comparison includes masked questions and several ways to combine scores.

## Explore the experiments

| Question | Entry point | Final report |
|---|---|---|
| How close were the three detectors to the published results? | `python evidence/early.py --tables` displays archived benchmark and early-study results | Tables 1, 3, 8–9, 12–14, 30 |
| What happens if we exchange the two confidence terms? | [Discovery replay](evidence/discovery.py) | Table 14 |
| How do all scoring rules compare on the same answers? | [CPU replay](replay.py) · [Scoring equations](scripts/reproduce/s1s2_math.py) | Tables 4–5, 18–19, 21–22, 26–27 |
| Do target coverage, token choice and object frequency matter? | `python analysis/diagnostics.py` | Tables 20–24 |
| Does the confidence identify the right image for a given object name? | `python analysis/shuffle.py --ordinary` | Table 31 |

[Inference code](scripts/reproduce/) · [Midterm experiments](src/) · [Model adapters and attribution](external/InsLen/README.md)

The [experiment guide](EXPERIMENTS.md) explains the original benchmark tasks, data layout, GPU commands and the change in S1 terminology between the presentation and the final comparison.
