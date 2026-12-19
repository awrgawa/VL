# When Instructions Mislead

**Evaluating InsLen under False-Premise&nbsp;Prompts**

Siyoon Sung · Mobin Roohi Ghareshiran · Tanguy&nbsp;Mathian<br>
Team Sitamo · CSED603 · POSTECH

[Instruction Lens Score (InsLen)](https://arxiv.org/abs/2605.12258) estimates whether an object mentioned in a model’s answer is visible. Repeating the object’s name in the question can make InsLen rank an absent object above a visible one.

We rescored the models’ own answers with a separate prompt, “Describe the visible objects in the image.” On 1,000 new MSCOCO images, mean AUROC for object presence rose from **74.03 to 89.18** across three models.

<p align="center">
  <img src="https://s3.amazonaws.com/images.cocodataset.org/val2014/COCO_val2014_000000473171.jpg" width="56%" alt="A stop sign beside an empty street. No car is visible.">
  <img src="https://s3.amazonaws.com/images.cocodataset.org/val2014/COCO_val2014_000000486488.jpg" width="31.37%" alt="A tiled bathroom stall with a toilet and no visible sink.">
</p>

LLaVA-1.5 placed a car “near the stop sign” and a sink “in the corner of the bathroom.” InsLen ranked the car above the sign and the sink above the toilet. S1 corrected only the first ranking.

<details>
<summary>Example scores and photo credits</summary>

We asked about each object separately. LLaVA-1.5 described a car under both wordings. InsLen favored the sign under the conditional question and the car when each question named its target twice. S1 rescored the replies to the repeated prompt.

| Scoring condition | Sign / car | Toilet / sink |
|---|---:|---:|
| InsLen, conditional | **26.05** / 19.90 | 22.93 / **27.51** |
| InsLen, repeated | 25.53 / **33.38** | 23.88 / **33.47** |
| S1, repeated | **9.82** / 1.75 | 2.57 / **6.42** |

The visible object comes first. Bold marks the higher score in each pair. Scores are scaled by 10⁶, as in Figure 5 of our report.

MSCOCO 2014 validation images [473171](https://s3.amazonaws.com/images.cocodataset.org/val2014/COCO_val2014_000000473171.jpg) (Flickr 5199883873, [CC BY-NC 2.0](https://creativecommons.org/licenses/by-nc/2.0/)) and [486488](https://s3.amazonaws.com/images.cocodataset.org/val2014/COCO_val2014_000000486488.jpg) (Flickr 5960733104, [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/)).

</details>

## Repeated object names

We expected InsLen to lose ground to local visual similarity when a question assumed an object was present. On LLaVA-1.5, switching from “Is there a car in the image? If so, where?” to “Where is the car in the image?” narrowed InsLen’s deficit instead.

We also tried naming the object twice, as in “Find the car in the image. Where is the car?” We compared this wording with the conditional question on 2,186 images from MSCOCO, Objects365 and POPE. With answers held fixed, InsLen AUROC fell in all nine model–dataset pairs, from **75.14 to 57.53** on average.

InsLen weights visual and contextual similarity by two probabilities derived from the question. We kept the similarities from the repeated prompt and swapped in the two probabilities from the conditional question. Mean AUROC recovered to **75.05**.

## Scoring the same answers

- **Generic** multiplies local visual similarity by the highest probability of the target token across positions in the separate description prompt.
- **Inventory (S1)** applies the same formula after [asking for every visible object](scripts/reproduce/s1s2_worker.py#L25-L28), even those partly hidden.
- **Prefix (S2)** reuses the original question up to the position predicting the first mention. Given `Find the car`, S2 recomputes both InsLen terms using only `Find the`.

## MSCOCO results

We chose Generic before sampling 1,000 new images. On each image, LLaVA-1.5, Qwen3-VL and OneVision-1.5 answered six questions about a present object and six about an absent one. We then compared the other scoring rules on the same replies.

We scored **natural answers** at the first aligned mention of the target. For **fixed answers**, we used teacher forcing to supply the same affirmative sentence across all six questions about that target.

| Method | Natural answers | Fixed answers |
|---|---:|---:|
| InsLen | 74.03 (53.44) | 75.42 (56.97) |
| Generic | 89.18 (84.80) | 89.35 (88.89) |
| Inventory (S1) | 90.05 (87.98) | 89.88 (89.34) |
| Prefix (S2) | 84.91 (77.65) | 86.77 (83.43) |

*Mean AUROC (%) with worst-prompt AUROC in parentheses. We compute both over six prompts per model, then average across models. Selected methods from Table 4.*

Generic outperformed InsLen for every model and prompt in both modes. On natural answers, switching from Generic to Inventory helped only Qwen3-VL (+4.44 points). LLaVA-1.5 lost 0.36 points and OneVision-1.5 lost 1.46.

## CPU replay

Run from the repository root with Python 3.11. The saved scores and ranks are included.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install \
  -r analysis/requirements.txt
python evidence/discovery.py
python replay.py
```

The first script reproduces the confidence swap (57.53 → 75.05). The second lists mean and worst AUROC under `fresh / natural` and `fresh / fixed`. See [output keys and confidence intervals](EXPERIMENTS.md#cpu-analyses).

## Experiment code

For the benchmark reproduction, we selected settings for InsLen, GLSim and SVAR on validation images. Across three models and three datasets, 17 of 27 test AUROCs were within five points of the published values.

| Experiment | Code |
|---|---|
| Benchmark reproduction | [Captioning](scripts/reproduce/reproduce_caption.py) · [POPE](scripts/reproduce/reproduce_pope.py) · [Archived results](evidence/early.py) |
| Prompt wording and confidence swap | [Midterm study](src/) · [Three-model analysis](evidence/discovery.py) |
| Scoring the same answers | [Scoring equations](scripts/reproduce/s1s2_math.py) · [CPU replay](replay.py) |
| Robustness checks | [Token alignment and coverage](analysis/diagnostics.py) · [Within-class shuffle](analysis/shuffle.py) |

[Experiment guide](EXPERIMENTS.md) · [GPU inference](EXPERIMENTS.md#gpu-inference) · [Model adapters and upstream code](external/InsLen/README.md)

## Team contributions

- **Siyoon Sung** proposed the false-premise study, built the [evaluation pipeline](scripts/reproduce/run_false_premise_final.py) and compared scoring methods across all three models.
- **Mobin Roohi Ghareshiran** developed the first versions of S1 and S2 on LLaVA-1.5, worked with Tanguy on [GLSim for POPE](https://github.com/awrgawa/VL/blob/7ebedb9f7c28b0fe7094f0173e8a3c00be1a3196/scripts/reproduce/evaluate_pope_glsim_variants_v3_reviewed.py) and presented both talks.
- **Tanguy Mathian** implemented the [initial Qwen adapter](https://github.com/awrgawa/VL/blob/9b49bb9fd5bda55d076bc3ae3c20b669fb7c9ceb/external/InsLen/lvlm/QwenVL3.py), [normalization experiments](https://github.com/awrgawa/VL/commit/3d757f19cbfe9d15db3395add48d99268ed7638a) and [GLSim layer search](https://github.com/awrgawa/VL/blob/5b4ccd583555d876c610f6f51c19e766ca17b8ef/external/InsLen/util/glsim_sweep.py). He also drafted the final report.
