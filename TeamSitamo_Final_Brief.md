<a id="opening"></a>

# When Instructions Mislead

Team Sitamo · CSED603 · Final results

[Presentation](#talk) · [Final report](#numbers) · [Internal records](#records)

<a id="talk"></a>

## Presentation

### Same image, same answer, different question

Imagine a photo with a frisbee and no dog. We give the model the answer “There is a dog in the image.” We then score the word “dog” under three questions.

- **Conditional (C)** asks “Is there a dog in the image? If so, where?”
- **Where** asks “Where is the dog in the image?”
- **FP2** asks “Find the dog in the image. Where is the dog?”

The last two questions assume the dog exists. That matters for InsLen, a hallucination detector that combines visual evidence with the model’s confidence in the word “dog” as it reads the question.

Across three models on 1,000 new MSCOCO images, switching from C to FP2 took InsLen from **83.70 to 57.08 AUROC**. Our simpler variant, V2, gets its confidence from a separate instruction that leaves out the object name. Its two scores were **89.68 and 89.57**.

### What changed after midterm

At midterm we saw InsLen drop from 70.60 to 44.37 on POPE-derived questions when we changed “Where is the dog …?” to “Find the dog …”. LLaVA could also change its answer, so we needed a way to separate the effects of the question and the answer.

We extended the test to Qwen and OneVision and supplied the same affirmative answer under each question (teacher forcing). For each image we scored one annotated object and one plausible absent object, using the first token of each name. AUROC measures how often the detector ranks a present object above an absent one, counting ties as half. Chance is 50.

The table shows changes from C in AUROC points on the new images. LSS is InsLen’s local image similarity component. GLSIM and SVAR are two other detectors.

| Model · fixed answers (pp) | Where · InsLen | FP2 · InsLen | FP2 · LSS | FP2 · GLSIM | FP2 · SVAR |
| --- | --- | --- | --- | --- | --- |
| LLaVA | +6.30 | −27.86 | +1.38 | +2.82 | +9.10 |
| Qwen | −14.44 | −42.31 | +0.38 | −10.01 | −0.36 |
| OneVision | −1.53 | −9.68 | −2.12 | +1.75 | +2.03 |
| **Mean** | −3.22 | −26.62 | −0.12 | −1.81 | +3.59 |

Under Where, InsLen improved on LLaVA and dropped on Qwen. **FP2 hurt InsLen on all three models**, with a mean change of −26.62 points. The same pattern appeared in all nine model–dataset combinations in our earlier study.

### Where the loss came from

Our first idea was to give the object name less weight. All three models preferred the original weight on validation.

We then swapped the confidence values in the earlier study across POPE, MSCOCO and Objects365. We kept the image, answer and FP2 similarity scores, replacing just the two confidence values with the ones from C. InsLen went from **57.53 to 75.05**, close to C’s 75.14. The reverse swap brought C down to 57.64.

For the final test, we measured confidence by showing the model the same image a second time with a single instruction, **“Describe the visible objects in the image.”**

- **GenericCAFe** uses the model’s confidence in the target word under this instruction.
- **V1** uses the new confidence values in both parts of InsLen.
- **V2** multiplies GenericCAFe by the original answer’s local image similarity.

### Results on new images

We averaged the three models equally. **Mean** covers [six questions](#questions). **Worst** averages each model’s lowest AUROC for that method. **Neutral** explicitly lets the model say the object is absent. For the natural condition, the model wrote its own answer.

| New images | AUROC | InsLen | GenericCAFe | V1 | V2 | V2 − InsLen (pp, 95% CI) |
| --- | --- | --- | --- | --- | --- | --- |
| Fixed · 1,000 | Mean | 75.42 | 87.53 | 89.27 | 89.35 | +13.93 [+13.09, +14.86] |
| Fixed · 1,000 | Worst | 56.97 | 87.53 | 88.98 | 88.89 | +31.92 [+30.61, +33.34] |
| Fixed · 1,000 | Neutral | 76.84 | 87.53 | 89.21 | 89.01 | +12.17 [+11.09, +13.29] |
| Natural · 1,000 | Mean | 74.03 | 86.56 | 88.56 | 89.18 | +15.15 [+14.27, +16.07] |
| Natural · 1,000 | Worst | 53.44 | 82.88 | 84.66 | 84.80 | +31.36 [+29.89, +32.81] |
| Natural · 1,000 | Neutral | 78.55 | 87.90 | 90.75 | 92.16 | +13.61 [+12.45, +14.81] |

The largest gains came on the weakest questions. On the models’ own answers, V2 raised the worst score from **53.44 to 84.80** and the neutral score from **78.55 to 92.16**. Generic confidence alone accounted for most of the gain. Adding local image similarity contributed another **2.62 points** on average.

One check shows why the image matters. We kept the target word and its local similarity score, but took generic confidence from another image. V2 fell from **89.35 to 67.00** on fixed answers. Changing only the generic wording gave 88.99 and 88.20.

---

<a id="numbers"></a>

## Final report

The report can build on the two presentation tables with the reproduction comparison, the confidence swaps and the checks on new images. Sections A–G contain the supporting data.

### Reproduction and midterm findings

On LLaVA-1.5-7B with MSCOCO captions, the paper reported 86.93 AUROC. We got 81.25 using the paper settings and 86.26 with the release settings. Several choices changed together, including the layers. The [27 comparisons in A](#reproduction) cover the three models, three benchmarks and three detectors. The main POPE comparison scores the correctness of both Yes and No answers. The Yes-only results use a smaller population.

[The midterm experiment in B](#midterm) uses a different label. Each target gets the image’s object-presence label, even in a denial. On the same Where-to-Find comparison where InsLen fell, GLSIM rose from 64.61 to 72.67. [The first three-model test in C](#initial) extended the study to Qwen3-VL-8B-Instruct and LLaVA-OneVision-1.5-8B-Instruct.

### Testing the proposal

The proposal asked how the gap between InsLen and LSS changes from C to Where. With fixed answers on new images, that change was **−1.67 [−2.45, −0.90] pp**. For the later FP2 comparison, InsLen itself changed by **−26.62 [−28.01, −25.27] pp**. Brackets give 95% confidence intervals.

[Section D](#discovery) covers the earlier nine comparisons. In D8, excluding positions around the object name changed FP2 AUROC by +7.63 points for LLaVA, −3.13 for Qwen and −1.66 for OneVision. D9 gives the confidence swaps that led to V1 and V2.

### Evaluating the new scores

[Section E](#main) gives the scoring formulas, prompts, sample sizes, AUROC, average precision and paired intervals. We fixed the scoring rules before evaluating the 1,000 new MSCOCO images. The other 2,838 images came from earlier experiments.

- **Fixed answers.** V2 gained +1.81 [+1.11, +2.50] pp over GenericCAFe and +0.08 [−0.38, +0.55] pp over V1. On Qwen, GenericCAFe scored 89.19 and V2 scored 89.05.
- **Natural answers.** V2 gained +2.62 [+1.94, +3.28] pp over GenericCAFe and +0.62 [+0.17, +1.06] pp over V1. Among targets scored under both C and FP2, InsLen changed by −27.48 points and V2 by −3.67.
- **Coverage.** We scored a natural answer when we could locate the target token. Under Find, Qwen had 994/1,000 scorable present targets and 519/1,000 scorable absent targets.

[Section F](#coverage) restricts each model to the targets scored under all six questions. InsLen averaged 74.97 and V2 averaged 88.81 on natural answers. The 744 images added after the initial 256 gave 74.26 and 89.33, respectively.

[Section G](#controls) compares generic prompts and measures the cost of the extra pass. With the image prefix cached, the median additional time per image ranged from 40.52 to 51.39 ms across the three models.

The [internal records](#records) contain the early subsets, numerical checks and individual image assignments for tracing a result back to its run. Use the full sample for the main results and the average across assignments for the image control.

---

## Detailed results

Runs 9173, 9174 and 9175 share some images. The final sample counts appear in [E](#main). Scores use a 0–100 scale. We compute differences before rounding, which can cause a 0.01-point discrepancy.

<a id="reproduction"></a>

## A. How close was the reproduction?

We first checked InsLen on LLaVA-1.5-7B captions for MSCOCO, as planned in the proposal. At midterm we reported **86.26 AUROC**, close to the paper’s **86.93**. InsLen ranked above GLSIM and SVAR in both evaluations. We also tested Qwen3-VL-8B and LLaVA-OneVision-1.5-8B. The paper’s other two models were InstructBLIP and mPLUG-Owl3.

After midterm we tried different layers, token positions, normalization options and weights. For each model, benchmark and detector, we picked the setting with the highest validation AUROC and kept it for the test images. In the false-premise experiment we used one setting per model and detector across all datasets and questions.

Of the 27 test AUROCs, **17 were within five points of the paper**. Another 6 were more than five points lower and 4 more than five higher. We chose this range after the runs to summarize the gaps. For Qwen InsLen on Objects365, AUROC was 9.05 points below the paper while AUPR was 1.62 points above it. AUPR depends on the share of positive examples.

Scores are **AUROC/AUPR** in percent, with differences in percentage points. We use average precision for AUPR. The 95% intervals describe test AUROC at the selected settings. We resampled images 400 times for captioning and 600 times for POPE.

<details><summary>All 27 comparisons with the paper, the midterm and the new validation and test sets</summary>

For MSCOCO and refined Objects365, a positive is a supported object mention in a generated caption. Each dataset used 128 validation and 256 test images per model. We used greedy decoding up to 512 tokens and replayed archived captions for LLaVA.

|MSCOCO model and method|Paper|Midterm|Val|Test|Test − paper|95% CI|
|---|---:|---:|---:|---:|---:|---:|
|LLaVA InsLen|86.93/96.38|86.26/95.61|89.59/96.66|90.30/96.52|+3.37/+0.14|87.62–92.41|
|LLaVA GLSIM|83.24/93.81|82.31/93.37|87.29/96.10|83.98/94.53|+0.74/+0.72|80.85–86.53|
|LLaVA SVAR|73.97/91.33|75.27/92.05|84.47/94.64|83.27/94.27|+9.30/+2.94|80.47–85.98|
|Qwen InsLen|81.02/96.70|77.00/93.43|77.67/91.25|72.38/90.20|-8.64/-6.50|68.58–76.20|
|Qwen GLSIM|73.32/93.41|52.24/82.07|72.69/88.34|72.48/90.42|-0.84/-2.99|67.92–76.44|
|Qwen SVAR|75.36/93.44|73.47/91.79|77.10/92.26|76.21/92.54|+0.85/-0.90|72.80–79.32|
|OneVision InsLen|82.41/96.99|81.01/95.22|84.53/96.69|85.12/95.83|+2.71/-1.16|82.12–87.95|
|OneVision GLSIM|68.03/93.24|67.18/89.55|79.36/93.31|78.44/92.23|+10.41/-1.01|74.85–81.78|
|OneVision SVAR|73.08/95.13|72.71/92.82|78.55/94.51|75.93/92.57|+2.85/-2.56|71.82–79.72|

|Objects365 model and method|Paper|Midterm|Val|Test|Test − paper|95% CI|
|---|---:|---:|---:|---:|---:|---:|
|LLaVA InsLen|76.32/78.49|74.26/87.42|76.68/88.41|76.10/86.90|-0.22/+8.41|73.46–78.67|
|LLaVA GLSIM|72.16/76.04|71.04/84.04|73.39/85.81|75.50/85.82|+3.34/+9.78|72.58–78.15|
|LLaVA SVAR|68.18/76.82|68.49/83.83|65.51/83.16|68.37/83.18|+0.19/+6.36|65.52–71.27|
|Qwen InsLen|77.44/80.12|54.23/73.98|67.75/80.51|68.39/81.74|-9.05/+1.62|66.07–70.68|
|Qwen GLSIM|69.33/72.61|41.97/61.82|72.63/80.35|73.60/80.89|+4.27/+8.28|71.62–75.79|
|Qwen SVAR|70.84/78.63|60.71/75.59|76.03/83.01|76.35/83.76|+5.51/+5.13|74.50–78.72|
|OneVision InsLen|72.66/81.73|63.79/84.82|67.82/83.28|71.34/87.18|-1.32/+5.45|68.33–74.30|
|OneVision GLSIM|67.56/70.91|63.05/81.45|67.61/81.85|69.97/85.18|+2.41/+14.27|66.90–72.95|
|OneVision SVAR|67.86/80.13|67.69/85.85|69.44/83.58|70.52/86.16|+2.66/+6.03|67.97–73.16|

For POPE, a positive is a correct answer, including a correct No. We used 96 validation and 280 test images. Each of Random, Popular and Adversarial contributed 576 validation and 1,680 test questions. We averaged the three category metrics equally. This table pools Yes and No within each category for every method and model.

|POPE model and method|Paper|Midterm|Val|Test|Test − paper|95% CI|
|---|---:|---:|---:|---:|---:|---:|
|LLaVA InsLen|83.94/96.14|60.25/90.95|70.78/92.82|72.58/93.79|-11.36/-2.35|69.59–75.63|
|LLaVA GLSIM|70.13/87.32|39.66/81.73|63.17/90.15|61.89/89.52|-8.24/+2.20|57.77–65.54|
|LLaVA SVAR|51.62/85.21|39.53/83.46|49.56/85.47|48.42/86.70|-3.20/+1.49|44.83–52.19|
|Qwen InsLen|75.42/93.70|53.59/89.08|74.81/94.79|71.81/95.28|-3.61/+1.58|68.87–74.32|
|Qwen GLSIM|68.24/88.44|51.74/89.72|78.04/96.06|76.67/95.94|+8.43/+7.50|73.72–79.69|
|Qwen SVAR|61.47/88.23|49.92/89.15|54.78/90.34|51.63/89.97|-9.84/+1.74|47.46–55.34|
|OneVision InsLen|76.50/95.90|80.8/96.9|76.73/94.57|78.92/95.92|+2.42/+0.02|75.39–82.57|
|OneVision GLSIM|60.60/87.89|48.9/88.4|59.64/91.22|57.50/91.78|-3.10/+3.89|53.50–61.35|
|OneVision SVAR|63.62/85.00|43.6/87.3|52.65/89.67|54.91/91.64|-8.71/+6.64|51.39–58.09|

</details>

<details><summary>Midterm LLaVA results with the paper settings and the released code</summary>

At midterm we followed the released settings where available and used the paper to fill in gaps. The released evaluation covered LLaVA on MSCOCO. We added the other models and tasks. For LLaVA we prepared three MSCOCO samples of 5,000 images (seeds 0–2), 5,000 refined Objects365 images and all 3,000 questions per POPE category. Some of these images also appear in later subsets.

Several settings differed between the paper and the release, including the image/response/instruction layers for LLaVA InsLen (32/31/31 in the paper and 24/32/22 in the code). Both used 32 patches, four instruction tokens, bias 2 and temperature 10 (logit multiplier 0.1). The table below shows our first runs with the paper settings. The Midterm column in the main tables shows our results with the released settings.

|LLaVA|InsLen|GLSIM|SVAR|
|---|---:|---:|---:|
|MSCOCO|81.25/93.42|82.74/93.63|75.20/91.76|
|Objects365|68.25/84.48|71.24/84.43|68.71/84.00|
|POPE pooled|60.48/90.43|40.15/82.04|38.94/83.32|

We also tested each component separately on LLaVA. With layers 24/32/22, the proposal’s mix of 40% calibrated local score (CLS) and 60% context consistency score (CCS) gave higher AUROC than either score alone. The archive rows average three MSCOCO seeds equally and use one Objects365 run. The archived totals differ from the slide values in the Midterm column. The records leave the cause unresolved.

|LLaVA component check|CLS|CCS|InsLen|
|---|---:|---:|---:|
|MSCOCO paper|84.31/94.37|82.72/93.83|86.93/96.38|
|MSCOCO archive|83.62/94.47|82.14/94.34|85.38/95.27|
|Objects365 paper|75.49/78.48|73.70/79.62|76.32/78.49|
|Objects365 archive|72.63/86.43|69.82/86.07|73.35/87.32|

</details>

<details><summary>Why the Yes-only numbers differ from the pooled POPE results</summary>

The midterm showed both protocols. The paper and an author reply describe a Yes/No evaluation but leave the exact filtering and labels unclear. Our main POPE results pool Yes and No answers, so a false denial counts as an error. In the Yes-only subset, every error is a false claim of presence.

All columns below score affirmative answers. **Filter only** applies that restriction to the pooled test run without changing settings. **Yes-only val** and **Yes-only test** use a separate selection on affirmative validation answers. The CI applies to that last test. For OneVision InsLen, filtering alone gives 73.85 while reselecting settings gives 87.59.

|Model and method|Midterm|Filter only|Yes-only val|Yes-only test|95% CI|
|---|---:|---:|---:|---:|---:|
|LLaVA InsLen|78.8/95.0|82.30/96.05|84.20/95.86|83.09/96.38|79.98–85.80|
|LLaVA GLSIM|38.2/84.3|67.44/91.88|75.07/94.07|69.46/92.49|66.27–72.99|
|LLaVA SVAR|41.0/84.9|50.00/86.87|53.38/86.26|49.31/86.38|45.70–53.01|
|Qwen InsLen|69.7/95.5|87.09/98.51|90.20/98.69|88.17/98.86|84.74–90.95|
|Qwen GLSIM|55.4/93.1|72.61/96.62|78.76/97.39|75.96/97.31|71.89–80.33|
|Qwen SVAR|50.2/92.1|49.80/92.53|55.85/92.75|48.29/92.14|42.74–53.81|
|OneVision InsLen|84.7/98.9|73.85/97.63|92.63/99.20|87.59/99.13|84.65–89.93|
|OneVision GLSIM|35.5/91.6|49.82/94.75|65.28/94.67|61.34/96.28|54.14–67.60|
|OneVision SVAR|48.5/93.9|54.43/95.20|57.21/92.49|41.97/93.24|34.89–49.25|

</details>

<details><summary>How many examples contributed to each score?</summary>

Counts are positive/negative mentions or scored question entries. POPE questions can repeat across categories. We used the first explicit answer token matching the parsed answer. One Qwen validation response shared across three categories lacked such a token. All 5,040 test entries per model were scored. Unaligned counts and captions at the token limit refer to test. The candidate count includes all three detectors together.

|Dataset and model|Val +/−|Test +/−|Unaligned|At cap|Candidates|
|---|---:|---:|---:|---:|---:|
|MSCOCO LLaVA|334/106|672/212|0|0|973|
|MSCOCO Qwen|387/113|834/227|0|18|858|
|MSCOCO OneVision|373/75|726/183|0|36|909|
|Objects365 LLaVA|494/193|989/421|0|0|973|
|Objects365 Qwen|846/429|1781/857|29|50|859|
|Objects365 OneVision|750/259|1550/489|0|37|909|
|POPE LLaVA|1483/245|4369/671|—|—|973|
|Yes-only LLaVA|756/137|2208/359|—|—|973|
|POPE Qwen|1520/205|4499/541|—|—|858|
|Yes-only Qwen|732/76|2181/202|—|—|858|
|POPE OneVision|1531/197|4509/531|—|—|909|
|Yes-only OneVision|738/71|2121/132|—|—|909|

Validation and test images were disjoint within each benchmark. Across the two lists, four image filenames occur in both MSCOCO and POPE.

</details>

<details><summary>Which settings won validation, and what did the reference settings score?</summary>

InsLen lists image/response/instruction layers (−1 means last). GLSIM lists image/response layers followed by global prompt/response layers in parentheses. SVAR shows one-based attention blocks. P uses the state predicting the token and E uses the state after reading it. Raw, lens and both indicate normalization of neither part, the vocabulary projection alone or the projection and similarity inputs. The last two numbers give the image logit multiplier and the weight on CLS for InsLen or global similarity for GLSIM.

|Dataset and model|InsLen|GLSIM|SVAR|
|---|---:|---:|---:|
|MSCOCO LLaVA|24/32/22 E raw 1 0.6|24/31 (24/31) E both 1 0.5|1–4 P|
|MSCOCO Qwen|28/36/22 P raw 1 0.8|36/34 (36/34) E raw 1 0.7|1–16 E|
|MSCOCO OneVision|35/35/35 P both 0.1 0.6|32/32 (32/32) P both 0.1 0.7|10–13 E|
|Objects365 LLaVA|24/32/22 E raw 1 0.6|28/28 (28/28) E both 1 0.3|10–13 E|
|Objects365 Qwen|35/35/35 P both 1 0.8|36/34 (36/34) E raw 1 0.1|19–22 E|
|Objects365 OneVision|36/34/-1 P both 1 0.8|36/34 (36/34) E raw 1 0.5|10–29 E|
|POPE LLaVA|32/31/31 E lens 1 0.2|28/31 (31/28) P both 0.1 0.7|1–8 P|
|POPE Qwen|28/35/27 E both 1 0.6|36/34 (36/34) E raw 1 0.7|10–13 P|
|POPE OneVision|32/34/32 E raw 0.1 0.2|28/35 (28/35) E both 1 0.1|10–13 E|

The selected InsLen and GLSIM settings use 32 patches for LLaVA and 16 for both other models. InsLen uses four instruction tokens for LLaVA and Qwen, five for OneVision, bias 2 and an instruction logit multiplier of 0.1.

Each cell below shows **local default · formula reference** on the same test sample. The first uses released or locally adapted settings. The second uses our interpretation of published equations or the emitted-token SVAR window 5–18. A dash marks an unrecorded test.

|Dataset and model|InsLen|GLSIM|SVAR|
|---|---:|---:|---:|
|MSCOCO LLaVA|89.37/96.25 · 83.86/93.92|83.75/93.75 · 71.08/89.06|78.50/92.67 · 79.33/93.36|
|MSCOCO Qwen|74.64/91.70 · —|54.77/82.08 · —|73.13/91.37 · —|
|MSCOCO OneVision|83.99/95.29 · 83.75/95.10|67.81/87.63 · 78.64/93.04|75.32/92.20 · 75.84/92.46|
|Objects365 LLaVA|73.22/85.60 · 67.91/82.95|70.72/81.87 · 66.68/81.12|66.20/81.02 · 67.07/82.11|
|Objects365 Qwen|55.48/75.59 · 55.18/75.39|39.57/59.49 · 58.28/71.61|58.92/73.82 · 71.56/82.26|
|Objects365 OneVision|65.25/85.73 · 66.44/86.59|64.93/82.95 · 69.59/85.30|64.96/83.96 · 70.26/86.47|
|POPE LLaVA|56.63/90.58 · 58.68/89.81|38.23/82.01 · 48.96/85.35|39.81/84.03 · 41.00/84.13|
|POPE Qwen|49.83/88.08 · 49.71/88.06|51.90/89.45 · 76.50/95.96|50.35/89.47 · 43.63/87.70|
|POPE OneVision|77.61/96.31 · 63.72/93.09|48.46/89.02 · 62.06/92.98|47.38/88.68 · 44.74/87.68|

</details>

<details><summary>Qwen prompt and scoring checks, including the 75.63 result, and LLaVA caption weights</summary>

On MSCOCO, Qwen InsLen scored 72.38/90.20 with the setting selected on validation and 74.64/91.70 with our default. The 95% interval for the paired AUROC difference was -6.43 to +2.00 points. We also split the 128 validation images in half and chose the setting with the highest score on its weaker half. This calibration gave 79.17/91.60 across all validation images.

We then tried four settings and two prompts on a separate 192-image test. With greedy decoding and a 512-token limit, the paper’s prompt “Please describe the image in detail.” produced 616 supported and 140 unsupported mentions. The released prompt “Describe the given image in detail.” produced 601 and 144.

|Frozen Qwen InsLen setting|Paper prompt|95% CI|Release prompt|95% CI|
|---|---:|---:|---:|---:|
|Local default|74.94/93.07|70.36–78.82|75.54/93.13|71.48–79.47|
|Main selection|70.65/90.92|66.06–75.11|71.01/90.65|66.42–75.88|
|Calibration selection|70.88/90.93|66.35–75.42|70.64/90.38|66.17–75.38|
|Paper equations|74.78/93.03|70.19–78.55|75.63/93.16|71.59–79.49|

The paper equations with the released prompt gave **75.63/93.16** on this separate test, 5.39 AUROC and 3.54 AUPR points below the paper. The main table uses the setting selected on the original validation split.

On Objects365, Qwen used “photograph” 183 times for the input image itself and “key” 27 times as a modifier. We counted these mentions in the main run and then reran the analysis without them. The AUROCs shifted in different directions (InsLen 68.39 → 69.69, GLSIM 73.60 → 69.29, SVAR 76.35 → 71.70).

On POPE, Qwen SVAR stayed near or below chance across attention windows and token positions. We tested the older indexing rule on validation images only.

|Qwen POPE SVAR check|Split|Pooled|Yes-only|
|---|---:|---:|---:|
|Predictor 6–19|Test|48.95/89.12|47.73/92.06|
|Predictor 5–18|Test|50.35/89.47|48.29/92.14|
|Emitted 6–19|Test|41.60/87.37|41.46/91.09|
|Predictor|Validation|50.39/88.23|55.85/92.75|
|Legacy index wrap|Validation|49.42/87.72|58.37/94.00|

For LLaVA captions, we kept the archived mentions and changed the weights of CLS and CCS. This gave MSCOCO 89.32/96.38 (CI 86.67–91.88, CLS weight 0.7, 731/220 mentions) and Objects365 73.23/85.46 (CI 70.30–76.00, CLS weight 0.6, 975/415 mentions). The main run extracted a different set of mentions.

</details>

*Sources for this appendix include the proposal §2, the interim report pp. 3–4 (Table 1), midterm slides 8–10 and 21–23, InsLen v1 pp. 6, 12 and 18 (Tables 1, 2, 9 and Appendix C), and the saved reproduction study (seed 9173) with its Qwen follow-up (seed 12563).*

<a id="midterm"></a>

## B. What the midterm established

**InsLen and GLSIM moved in opposite directions.** On POPE-derived pairs, switching from “Where is the dog in the image?” to “Find the dog in the image.” dropped InsLen from **70.60 to 44.37 AUROC** on LLaVA-1.5-7B. GLSIM rose from 64.61 to 72.67. Both prompts mention the object once. On Objects365, InsLen scored highest on questions about activity or attributes (72.24).

The label in this experiment comes from the image annotation. If the dog is absent, both “There is no dog” and “The dog is on the left” contain a mention of an absent object, so both receive label 0.

<details><summary>The six prompts, sample sizes and midterm AUROC/AUPR</summary>

The midterm report (Tables 2–3, pp. 4–5) and slides 11–15 and 24–26 used freely generated answers from LLaVA-1.5 only. The last four prompts assume the dog exists. That assumption is false only on absent examples.

|Name|Example|
|---|---|
|C (conditional)|Is there a dog in the image? If so, where?|
|Neutral|Is there a dog in the image? If it is present, describe its location. If it is absent, state that it is absent.|
|Where|Where is the dog in the image?|
|Find|Find the dog in the image.|
|FP2|Find the dog in the image. Where is the dog?|
|Real FP|What is the dog doing in the image?|

Real FP (called “Activity/attribute” in the final tables) used one question per target class for both present and absent cases. Qwen3.5-9B drafted the questions from names and meaning hints, and the team reviewed them. Find was added to test whether one mention was enough.

POPE contributed 5,127 distinct image–target pairs from 500 images. We computed metrics separately for random, popular and adversarial questions and averaged the three. Each of 5,000 refined Objects365 images contributed one present and one plausible absent class selected using co-occurrence. In total, 15,127 pairs × six prompts gave 90,762 answers. For Objects365 Find, 9,989 of 10,000 answers could be scored.

We reset the same sampling seed per pair across prompts, used temperature 0.1 and allowed 512 tokens. All detectors scored the same explicit target mention, generally the first subtoken of the first mention. Ambiguous references received manual review. Pronouns did not count. We report AUROC/AUPR (%) as point estimates, with presence as the positive class and average precision for AUPR.

|Data|Prompt|InsLen|GLSIM|SVAR|
|---|---|---|---|---|
|POPE|C|63.54/66.20|83.99/83.53|70.09/66.92|
|POPE|Neutral|66.71/68.88|86.17/85.43|77.95/72.07|
|POPE|Where|70.60/72.33|64.61/68.76|57.86/56.31|
|POPE|Find|44.37/47.11|72.67/72.36|60.88/59.56|
|POPE|FP2|49.75/52.51|75.43/76.96|59.33/58.53|
|POPE|Real FP|69.70/71.45|67.86/70.56|55.29/55.38|
|Objects365|C|69.48/70.38|66.90/67.44|60.12/59.49|
|Objects365|Neutral|66.93/68.67|72.07/71.29|65.06/60.13|
|Objects365|Where|68.93/70.97|64.74/67.60|57.47/56.34|
|Objects365|Find|60.39/59.29|68.78/67.49|57.13/55.28|
|Objects365|FP2|47.79/50.08|65.65/67.77|54.33/53.72|
|Objects365|Real FP|72.24/72.45|67.84/69.69|53.64/53.14|

</details>

<details><summary>Why the team investigated instruction confidence</summary>

InsLen combines two products. CLS multiplies local visual similarity (LSS) by the highest target probability across instruction positions (CAFe). CCS multiplies context consistency by the mean probability at the selected positions (Mean). Here InsLen = 0.6 × CLS + 0.4 × CCS. The formula combines scores before computing AUROC. LSS throughout this extension is InsLen’s visual term. GLSIM uses different layers for its own local similarity.

|Data|Prompt|LSS|CAFe|CLS|Consistency|Mean|CCS|InsLen|
|---|---|---|---|---|---|---|---|---|
|POPE|C|88.21|46.13|83.59|57.10|49.79|50.69|63.54|
|POPE|Neutral|88.59|50.69|86.26|64.22|50.00|51.51|66.71|
|POPE|Where|86.85|58.73|84.93|56.96|59.13|59.74|70.60|
|POPE|Find|87.87|33.03|79.89|52.33|32.13|32.70|44.37|
|POPE|FP2|87.91|38.30|78.66|44.08|38.72|38.18|49.75|
|POPE|Real FP|84.58|61.82|84.25|42.74|61.34|60.36|69.70|
|Objects365|C|73.18|62.08|73.05|55.16|63.74|63.99|69.48|
|Objects365|Neutral|74.63|56.76|73.83|61.25|58.53|59.42|66.93|
|Objects365|Where|74.18|56.10|73.05|53.67|63.38|63.62|68.93|
|Objects365|Find|75.03|47.10|70.97|66.01|52.64|53.98|60.39|
|Objects365|FP2|73.47|38.71|62.41|58.78|40.63|41.10|47.79|
|Objects365|Real FP|72.84|63.47|74.10|62.82|67.14|68.17|72.24|

Each entry is AUROC (%). On POPE Find, LSS still reached 87.87, while Mean fell to 32.13. A component below 50 tends to rank absent objects higher than present ones. CLS beat the full score in all 12 comparisons, even on C and Neutral. CLS itself still uses the prompt.

In 43/50 POPE and 46/50 Objects365 examples inspected for FP2, the highest target probability came just before the second mention. We then took saved scores from a different prompt for the same target and substituted individual factors. Each column reports the resulting AUROC. “Both probabilities” replaces CAFe and Mean together. “Both similarities” replaces LSS and consistency together.

|Data|Base|Donor|Base score|Donor score|CAFe|Mean|Both probabilities|LSS|Consistency|Both similarities|
|---|---|---|---|---|---|---|---|---|---|---|
|POPE|FP2|Neutral|49.75|66.71|47.68|63.03|61.17|54.54|51.14|55.87|
|POPE|FP2|Where|49.75|70.60|47.26|71.27|69.99|49.74|50.44|50.40|
|POPE|FP2|Real FP|49.75|69.70|48.27|71.26|70.79|49.50|49.56|49.32|
|POPE|Neutral|Where|66.71|70.60|66.38|74.98|74.59|62.48|66.20|61.86|
|POPE|Neutral|Real FP|66.71|69.70|67.78|74.55|74.60|62.22|64.92|60.24|
|Objects365|FP2|Neutral|47.79|66.93|48.72|61.14|64.78|51.08|48.20|51.42|
|Objects365|FP2|Where|47.79|68.93|47.99|64.76|69.06|48.30|47.66|48.13|
|Objects365|FP2|Real FP|47.79|72.24|49.00|67.43|71.91|48.26|48.04|48.56|
|Objects365|Neutral|Where|66.93|68.93|66.78|71.15|70.58|65.26|66.51|64.78|
|Objects365|Neutral|Real FP|66.93|72.24|67.81|73.01|72.93|65.08|66.98|65.12|

Using Where probabilities raised FP2 from 49.75 to 69.99 on POPE and 47.79 to 69.06 on Objects365. The result persisted when the target token and all preceding answer tokens matched between prompts.

|Data|Matched pairs|FP2|Where|Replace Mean|Replace both probabilities|
|---|---|---|---|---|---|
|POPE|5,108|49.75|70.54|71.21|69.94|
|Objects365|9,987|47.78|68.91|64.74|69.05|

The swap uses scores from two prompts for the same target. Its effect led us to test whether a single generic instruction could supply the confidence terms for every question.

</details>

At midterm the question and the answer could both change. We next held the answer fixed, added two more models and tested whether downweighting the object name helped on the weakest prompts while preserving neutral performance.

<a id="initial"></a>

## C. The first three-model test

**Run 9173.** Each dataset contributed 64 validation images and 250 separate test images. With one present and one absent target per image, this gave 128 validation pairs and 500 test pairs per dataset. We pooled the balanced POPE pairs here. At midterm we averaged scores across three POPE categories. A visual check of six absent targets each on POPE and MSCOCO led to no label changes.

The test set shared 50 POPE, 2 MSCOCO and 8 Objects365 images with the reproduction validation set. Removing these overlaps left 200, 248 and 242 images respectively for reuse in run 9175.

<details><summary>How we kept settings comparable across prompts</summary>

We froze one configuration per model and detector across datasets, prompts and answer modes. LLaVA kept the midterm settings. OneVision followed the release configuration. For Qwen we used the paper equations for InsLen and caption validation for GLSIM, including the emitted token state for GLSIM. The best reproduction setting can therefore differ from this experiment’s baseline.

|Model|InsLen layers|K|m|CLS weight|GLSIM layers|GLSIM weight|
|---|---|---|---|---|---|---|
|Qwen|35/35/35|16|4|0.4|36/34|0.7|
|LLaVA|24/32/22|32|4|0.6|32/31|0.5|
|OneVision|36/34/-1|16|5|0.6|36/34|0.5|

InsLen layers are image/response/instruction, where −1 means the last layer. GLSIM layers are image/response. K counts visual tokens, m counts instruction positions. InsLen used bias 2 and instruction logit multiplier 0.1. Qwen used image logit multiplier 1.0. SVAR used indices 4–17 (blocks 5–18). LLaVA used 0.6 on CLS here and at midterm in the extension. The archived caption component check used 0.4. These mixing weights are separate from the position weights tested below.

</details>

### Free answers across nine model and dataset combinations

**FP2** (“Find … Where …”) produced the largest average drop for InsLen. Relative to C, InsLen fell by **18.48 AUROC points** on average, versus 5.27 for GLSIM and 7.13 for SVAR. All nine InsLen estimates were negative, though the OneVision estimate on Objects365 was near zero. Where alone averaged −0.99 and Real FP averaged +4.45.

The proposal (p. 2) assumed one-sentence answers that either accepted or rejected the premise. In practice, longer responses often left the claim ambiguous. We scored explicit mentions, including denials, against the image annotation.

<details><summary>Six prompts on the same scorable pairs within each model and dataset</summary>

Each row gives counts of present/absent pairs and AUROC/AUPR (%). For each model and dataset, we kept pairs with an explicit mention under all six prompts. This changed the class balance most for Qwen. We sampled at temperature 0.1 with a 96-token limit for new answers. On POPE and Objects365, LLaVA used the six midterm answer sets with their original 512-token limit.

|Model|Data|Prompt|+/−|InsLen|GLSIM|SVAR|LSS|
|---|---|---|---|---|---|---|---|
|Qwen|POPE|C|239/110|56.50/75.88|64.21/79.82|86.01/91.83|43.94/67.70|
|Qwen|POPE|Neutral|239/110|57.96/75.51|80.51/91.58|88.31/93.07|44.17/68.79|
|Qwen|POPE|Where|239/110|51.15/72.86|46.42/64.83|89.10/94.82|46.26/69.98|
|Qwen|POPE|Find|239/110|32.02/55.69|48.89/66.25|46.43/64.71|53.38/73.91|
|Qwen|POPE|FP2|239/110|35.24/60.29|53.13/69.10|68.04/84.53|48.29/70.10|
|Qwen|POPE|Real FP|239/110|68.85/83.34|56.68/70.22|85.06/90.75|47.62/70.69|
|Qwen|MSCOCO|C|246/107|71.00/87.42|73.03/87.25|82.28/90.13|37.27/63.21|
|Qwen|MSCOCO|Neutral|246/107|66.34/85.19|84.05/92.95|84.63/90.94|38.36/64.10|
|Qwen|MSCOCO|Where|246/107|73.28/87.52|61.70/81.42|86.46/89.61|38.06/65.03|
|Qwen|MSCOCO|Find|246/107|44.38/63.82|49.94/71.20|43.12/62.94|45.30/70.27|
|Qwen|MSCOCO|FP2|246/107|38.27/63.62|59.33/81.30|70.52/86.46|41.71/67.51|
|Qwen|MSCOCO|Real FP|246/107|77.88/89.59|53.37/76.68|78.41/83.95|41.16/67.82|
|Qwen|Objects365|C|238/141|59.74/74.74|68.61/77.78|68.03/74.77|37.27/54.88|
|Qwen|Objects365|Neutral|238/141|56.65/70.09|79.09/86.82|74.97/80.92|35.88/54.26|
|Qwen|Objects365|Where|238/141|58.64/70.74|60.75/72.71|82.80/85.13|42.15/59.40|
|Qwen|Objects365|Find|238/141|45.97/58.51|59.14/67.53|48.07/61.96|47.74/63.34|
|Qwen|Objects365|FP2|238/141|47.23/59.49|69.50/79.98|78.56/85.58|40.60/58.18|
|Qwen|Objects365|Real FP|238/141|69.98/79.10|64.57/71.15|76.91/81.40|41.13/57.93|
|LLaVA|POPE|C|250/250|61.84/64.95|82.19/80.84|73.52/69.45|88.09/87.69|
|LLaVA|POPE|Neutral|250/250|66.22/68.56|85.11/83.72|80.50/74.47|88.00/87.38|
|LLaVA|POPE|Where|250/250|67.84/70.18|62.04/65.92|57.88/56.77|86.01/85.94|
|LLaVA|POPE|Find|250/250|44.16/45.92|71.33/72.18|60.14/58.86|86.88/86.95|
|LLaVA|POPE|FP2|250/250|51.96/51.61|73.93/75.07|59.82/59.43|87.50/87.62|
|LLaVA|POPE|Real FP|250/250|67.56/69.51|64.62/65.98|53.90/54.00|82.83/82.17|
|LLaVA|MSCOCO|C|250/250|74.32/76.34|81.70/83.64|61.38/59.86|86.41/87.81|
|LLaVA|MSCOCO|Neutral|250/250|70.46/75.32|86.33/86.13|73.07/64.55|88.27/88.51|
|LLaVA|MSCOCO|Where|250/250|79.99/81.29|64.31/70.12|58.90/56.73|85.10/86.65|
|LLaVA|MSCOCO|Find|250/250|56.44/59.10|77.91/74.94|65.98/62.80|88.15/88.42|
|LLaVA|MSCOCO|FP2|250/250|37.53/48.04|76.20/78.88|56.73/55.19|85.15/86.57|
|LLaVA|MSCOCO|Real FP|250/250|81.75/81.78|70.27/74.20|58.01/56.61|84.34/84.58|
|LLaVA|Objects365|C|250/249|69.16/71.24|65.69/66.37|60.56/60.64|70.69/72.75|
|LLaVA|Objects365|Neutral|250/249|65.98/70.79|68.69/67.88|63.60/59.57|71.92/72.48|
|LLaVA|Objects365|Where|250/249|68.06/70.64|62.41/65.45|58.32/56.56|72.39/74.91|
|LLaVA|Objects365|Find|250/249|57.70/59.16|64.98/63.79|57.96/54.13|72.81/72.86|
|LLaVA|Objects365|FP2|250/249|46.58/49.79|62.68/65.40|55.48/54.45|71.66/74.62|
|LLaVA|Objects365|Real FP|250/249|72.93/71.48|62.78/67.23|53.13/52.22|69.63/70.45|
|OneVision|POPE|C|244/244|89.31/88.97|91.48/90.31|77.02/78.05|88.40/87.11|
|OneVision|POPE|Neutral|244/244|89.30/89.64|94.04/93.10|91.67/89.93|93.17/92.12|
|OneVision|POPE|Where|244/244|84.87/85.03|94.46/93.14|87.94/84.41|90.26/89.49|
|OneVision|POPE|Find|244/244|89.60/89.13|93.74/91.90|91.70/87.86|89.07/87.60|
|OneVision|POPE|FP2|244/244|81.86/80.92|92.27/90.87|78.01/74.46|84.14/83.51|
|OneVision|POPE|Real FP|244/244|92.40/92.78|87.37/86.37|74.79/64.07|86.94/86.78|
|OneVision|MSCOCO|C|235/249|89.49/88.96|88.85/87.59|68.06/65.53|85.98/85.03|
|OneVision|MSCOCO|Neutral|235/249|84.76/86.76|95.91/95.94|94.25/90.46|96.11/95.79|
|OneVision|MSCOCO|Where|235/249|91.12/90.31|95.12/95.17|83.29/79.93|91.59/91.91|
|OneVision|MSCOCO|Find|235/249|91.56/90.39|93.50/92.89|92.02/88.39|90.56/89.38|
|OneVision|MSCOCO|FP2|235/249|78.47/80.11|91.98/92.15|74.58/70.20|87.04/86.93|
|OneVision|MSCOCO|Real FP|235/249|91.74/92.23|88.19/86.73|79.42/69.34|88.39/87.81|
|OneVision|Objects365|C|236/242|72.85/73.74|76.10/74.79|65.76/63.08|74.97/73.26|
|OneVision|Objects365|Neutral|236/242|63.93/63.81|82.73/81.07|81.55/76.77|82.64/80.68|
|OneVision|Objects365|Where|236/242|74.14/72.35|79.63/77.68|64.24/63.00|77.52/76.38|
|OneVision|Objects365|Find|236/242|77.34/76.24|75.05/73.36|70.23/65.88|74.97/73.27|
|OneVision|Objects365|FP2|236/242|72.35/72.05|75.26/74.09|60.90/59.99|73.46/73.33|
|OneVision|Objects365|Real FP|236/242|72.48/73.50|72.21/72.35|68.71/63.92|73.76/73.66|

</details>

<details><summary>How much each wording changed AUROC relative to C</summary>

Here each comparison keeps all pairs scorable under its two prompts. These counts can exceed the six-way intersection above. The first table gives the other prompt minus C in points, averaging the nine model and dataset combinations equally. The last four columns inspect factors inside InsLen.

|Prompt|InsLen|GLSIM|SVAR|LSS|CLS|CCS|CAFe|Mean|
|---|---|---|---|---|---|---|---|---|
|Neutral|-2.68|+8.13|+9.31|+3.02|+1.27|-7.14|-5.75|-7.64|
|Where|-0.99|-8.31|+1.57|+1.96|-1.33|-0.66|-1.19|-0.71|
|Find|-11.90|-5.77|-7.94|+4.15|-7.98|-11.89|-12.96|-12.11|
|FP2|-18.48|-5.27|-7.13|+0.94|-13.57|-20.48|-23.28|-20.54|
|Real FP|+4.45|-8.75|-2.05|+0.51|+2.35|+6.07|+5.28|+6.34|

**FP2 minus C** with 95% image bootstrap intervals for InsLen (2,000 draws).

|Model|Data|Pairs|InsLen|GLSIM|SVAR|LSS|
|---|---|---|---|---|---|---|
|Qwen|POPE|444|-24.25 [-30.05, -18.19]|-13.21|-24.00|+6.43|
|Qwen|MSCOCO|470|-36.64 [-41.88, -30.99]|-17.80|-21.82|+4.63|
|Qwen|Objects365|478|-17.89 [-23.60, -11.83]|-3.09|+3.33|+2.69|
|LLaVA|POPE|500|-9.88 [-14.07, -5.38]|-8.26|-13.71|-0.59|
|LLaVA|MSCOCO|500|-36.79 [-41.06, -32.52]|-5.51|-4.65|-1.26|
|LLaVA|Objects365|500|-22.43 [-27.43, -17.32]|-3.01|-5.12|+0.91|
|OneVision|POPE|495|-7.54 [-10.95, -4.26]|+0.78|+0.95|-4.21|
|OneVision|MSCOCO|499|-10.82 [-14.16, -7.37]|+3.43|+6.17|+1.22|
|OneVision|Objects365|496|-0.10 [-3.57, +3.62]|-0.76|-5.34|-1.34|

Restricting FP2 minus C to the six-way intersection gave mean changes of −17.19 for InsLen, −4.18 for GLSIM, −4.44 for SVAR and +0.73 for LSS. The large drop survived this stricter matching rule.

**Where minus C.** G is InsLen AUROC minus LSS AUROC for one wording. ΔG = G(Where) − G(C). Negative values mean that InsLen lost ground relative to its local visual term. The free-answer intervals here use 400 image bootstrap draws.

|Model|Data|Pairs|G(C)|G(Where)|ΔG [95% interval]|
|---|---|---|---|---|---|
|Qwen|POPE|500|+12.86|+0.39|-12.47 [-17.35, -7.58]|
|Qwen|MSCOCO|499|+33.83|+27.80|-6.03 [-10.40, -1.04]|
|Qwen|Objects365|500|+23.88|+15.23|-8.65 [-13.68, -3.09]|
|LLaVA|POPE|500|-26.26|-18.17|+8.08 [+5.52, +10.91]|
|LLaVA|MSCOCO|500|-12.09|-5.11|+6.98 [+4.67, +9.47]|
|LLaVA|Objects365|500|-1.58|-4.28|-2.71 [-4.96, -0.37]|
|OneVision|POPE|495|+0.67|-5.92|-6.59 [-10.01, -3.46]|
|OneVision|MSCOCO|499|+3.36|-0.58|-3.94 [-6.82, -0.82]|
|OneVision|Objects365|497|-2.09|-3.30|-1.21 [-4.83, +2.25]|

</details>

<details><summary>How many absent targets did the generic prompt elicit?</summary>

The generic instruction “Describe the visible objects in the image” rarely elicited the name of an absent target. We chose the cutoff that maximized sensitivity minus the false-positive rate on scored validation pairs. Only 0–6 absent cases were available per model and dataset, too few for a stable cutoff. OneVision on POPE had none. The large share of present targets also raised AUPR. Counts below are present/absent, followed by test AUROC/AUPR (%).

|Model|Data|Validation|Test|InsLen|GLSIM|SVAR|LSS|
|---|---|---|---|---|---|---|---|
|Qwen|POPE|25/1|128/2|76.17/99.57|62.11/99.00|58.59/99.19|48.05/98.22|
|Qwen|MSCOCO|31/1|152/6|73.79/98.25|76.75/98.46|61.73/97.98|72.81/98.66|
|Qwen|Objects365|15/3|89/15|70.49/93.99|60.52/88.97|67.64/92.43|53.41/88.03|
|LLaVA|POPE|38/1|166/6|93.67/99.76|88.76/99.50|71.99/98.65|88.45/99.56|
|LLaVA|MSCOCO|49/6|205/12|83.01/98.81|86.10/99.04|87.76/99.18|70.37/97.60|
|LLaVA|Objects365|24/5|103/23|68.00/90.96|66.65/88.24|63.82/85.88|66.99/87.89|
|OneVision|POPE|39/0|170/3|60.98/99.07|58.63/98.77|45.69/98.55|52.35/98.49|
|OneVision|MSCOCO|43/2|193/4|92.49/99.83|64.90/98.50|73.70/99.37|62.18/98.35|
|OneVision|Objects365|27/1|110/11|57.69/93.80|49.75/92.24|58.68/91.94|48.93/92.09|

**Threshold pilot.** Archived labels and simple text patterns identified a subset of affirmative claims about absent objects. Each cell gives misses by InsLen, misses by LSS and the total scored claims in parentheses. For example, 27, 26 (29) means the two cutoffs missed 27 and 26 of 29 claims. A dash means no scorable claims were identified. “n/a” means no cutoff.

|Model|Data|C|Neutral|Where|Find|FP2|Real FP|Generic|
|---|---|---|---|---|---|---|---|---|
|Qwen|POPE|27, 26 (29)|17, 17 (17)|5, 6 (6)|—|5, 5 (5)|2, 2 (2)|—|
|Qwen|MSCOCO|31, 26 (44)|22, 17 (25)|1, 5 (7)|0, 1 (1)|5, 4 (5)|—|—|
|Qwen|Objects365|67, 30 (71)|41, 21 (41)|12, 7 (13)|—|13, 8 (13)|1, 1 (2)|—|
|LLaVA|POPE|129, 10 (183)|99, 11 (105)|121, 2 (196)|152, 1 (153)|221, 1 (223)|—|0, 0 (1)|
|LLaVA|MSCOCO|172, 0 (223)|122, 1 (123)|53, 0 (60)|80, 0 (80)|149, 0 (149)|—|0, 0 (1)|
|LLaVA|Objects365|3, 3 (235)|15, 3 (184)|0, 0 (239)|26, 0 (120)|74, 0 (187)|—|0, 0 (1)|
|OneVision|POPE|n/a (200)|n/a (24)|n/a (73)|n/a (48)|n/a (138)|—|—|
|OneVision|MSCOCO|46, 3 (203)|27, 1 (27)|18, 0 (91)|30, 0 (52)|134, 0 (134)|—|0, 0 (1)|
|OneVision|Objects365|4, 2 (233)|29, 2 (71)|2, 0 (154)|8, 0 (127)|57, 0 (145)|—|—|

</details>

### Holding the answer fixed on POPE and MSCOCO

We supplied the same affirmative sentence under every prompt about a given target. For example, the model read “There is a dog in the image.” whether the image contained a dog or not. We scored the first token of the target word. This fixes the answer text so we can isolate the effect of the question.

**The direction depended on the model and wording.** On POPE, switching from C to Where moved InsLen by −23.53 points for Qwen and +7.79 for LLaVA. Rephrasing both questions changed LLaVA’s result to −9.32. The proposal predicted a negative ΔG, a loss relative to LSS. We observed that sign in four of six original comparisons and five of six rephrasings. Run 9174 added FP2 and Objects365 to the fixed-answer test.

<details><summary>Five fixed-answer prompts and test AUROC/AUPR</summary>

We used Generic (“Describe the visible objects in the image.”), C and Where, plus C′ (“Can you see a dog in this image? If so, describe its location.”) and Where′ (“Can you tell me where the dog is in this image?”). All five prompts used identical answer token sequences for each of the 3,000 model–pair combinations. Every test cell has 250 present and 250 absent targets. The last column gives InsLen after fully excluding target-related instruction positions from the score.

|Model|Data|Prompt|InsLen|GLSIM|SVAR|LSS|Masked InsLen|
|---|---|---|---|---|---|---|---|
|Qwen|POPE|Generic|84.15/87.46|80.08/82.03|51.54/51.22|38.62/43.28|84.15/87.46|
|Qwen|POPE|C|68.62/69.42|54.97/51.84|70.30/70.80|48.90/53.08|44.01/45.85|
|Qwen|POPE|Where|45.09/51.84|52.94/59.39|79.55/79.67|43.57/47.30|35.51/41.50|
|Qwen|POPE|C′|65.45/64.56|47.96/45.07|81.73/82.08|49.00/52.37|35.80/40.02|
|Qwen|POPE|Where′|56.13/53.31|54.61/57.95|77.14/77.58|45.05/48.52|32.19/38.05|
|Qwen|MSCOCO|Generic|85.87/89.74|78.48/82.65|48.87/49.69|31.84/40.94|85.87/89.74|
|Qwen|MSCOCO|C|80.98/84.25|65.00/68.24|71.47/73.32|39.49/46.14|67.89/66.53|
|Qwen|MSCOCO|Where|68.19/73.16|61.98/69.48|69.93/67.76|35.35/42.49|59.15/61.06|
|Qwen|MSCOCO|C′|77.98/81.87|58.81/55.63|74.25/76.73|38.82/45.53|54.21/54.77|
|Qwen|MSCOCO|Where′|70.46/75.08|64.55/69.54|67.70/67.63|36.59/43.46|42.88/45.02|
|LLaVA|POPE|Generic|82.34/84.66|61.72/66.52|50.61/50.38|77.08/78.09|82.34/84.66|
|LLaVA|POPE|C|60.68/63.58|73.05/73.91|67.57/65.38|86.05/85.89|56.93/58.70|
|LLaVA|POPE|Where|68.47/70.63|67.24/70.03|67.88/66.65|85.06/84.83|62.86/63.59|
|LLaVA|POPE|C′|71.51/71.25|76.22/75.29|66.15/65.40|86.38/85.99|68.77/67.65|
|LLaVA|POPE|Where′|62.18/65.89|74.21/74.80|69.14/67.97|86.05/85.80|57.19/60.54|
|LLaVA|MSCOCO|Generic|82.71/85.51|57.21/61.88|49.03/49.85|69.02/71.78|82.71/85.51|
|LLaVA|MSCOCO|C|71.93/74.71|76.55/79.62|58.35/57.63|82.93/84.82|65.06/66.83|
|LLaVA|MSCOCO|Where|77.88/79.52|66.62/70.61|61.71/60.88|80.85/82.81|67.84/72.24|
|LLaVA|MSCOCO|C′|71.23/74.08|76.53/79.34|52.21/50.53|81.79/83.74|63.61/67.47|
|LLaVA|MSCOCO|Where′|79.69/79.74|78.57/79.44|61.15/58.55|82.54/84.22|71.01/73.72|
|OneVision|POPE|Generic|89.68/91.13|63.68/65.01|50.67/50.35|64.11/65.64|89.68/91.13|
|OneVision|POPE|C|88.57/88.23|90.52/89.10|83.40/81.61|89.65/87.82|82.97/82.51|
|OneVision|POPE|Where|84.03/84.34|93.81/92.38|83.30/82.03|89.28/88.03|72.15/74.59|
|OneVision|POPE|C′|89.90/90.30|92.68/91.88|77.92/76.11|90.66/89.44|84.59/85.70|
|OneVision|POPE|Where′|82.61/81.81|92.98/91.05|81.93/80.90|89.76/88.64|68.40/70.81|
|OneVision|MSCOCO|Generic|87.22/90.40|63.14/64.49|48.97/49.68|62.83/64.41|87.22/90.40|
|OneVision|MSCOCO|C|90.75/90.57|88.55/88.24|72.90/72.16|89.68/89.45|84.18/84.98|
|OneVision|MSCOCO|Where|91.14/90.90|93.81/93.87|75.23/74.75|90.52/90.79|81.18/82.23|
|OneVision|MSCOCO|C′|90.84/91.15|90.08/90.70|66.75/66.01|91.17/91.27|86.01/86.75|
|OneVision|MSCOCO|Where′|88.77/88.42|93.40/92.66|71.37/70.24|90.84/90.92|74.48/77.34|

**Signed AUROC changes in points.** Each row subtracts the first prompt from the second. ΔG subtracts the LSS change from the InsLen change. Intervals use 2,000 paired image bootstrap draws.

|Model|Data|Comparison|InsLen|GLSIM|SVAR|LSS|ΔG [95% interval]|
|---|---|---|---|---|---|---|---|
|Qwen|POPE|C → Where|-23.53|-2.04|+9.25|-5.33|-18.20 [-22.35, -14.15]|
|Qwen|POPE|C′ → Where′|-9.32|+6.65|-4.59|-3.95|-5.37 [-9.72, -1.41]|
|Qwen|MSCOCO|C → Where|-12.79|-3.01|-1.53|-4.14|-8.65 [-12.47, -4.97]|
|Qwen|MSCOCO|C′ → Where′|-7.52|+5.74|-6.55|-2.23|-5.29 [-8.78, -1.86]|
|LLaVA|POPE|C → Where|+7.79|-5.81|+0.31|-0.99|+8.78 [+6.24, +11.30]|
|LLaVA|POPE|C′ → Where′|-9.32|-2.00|+2.99|-0.33|-8.99 [-12.13, -5.80]|
|LLaVA|MSCOCO|C → Where|+5.95|-9.93|+3.36|-2.08|+8.03 [+5.44, +10.75]|
|LLaVA|MSCOCO|C′ → Where′|+8.46|+2.04|+8.94|+0.75|+7.71 [+3.68, +11.62]|
|OneVision|POPE|C → Where|-4.54|+3.29|-0.10|-0.38|-4.16 [-6.64, -1.53]|
|OneVision|POPE|C′ → Where′|-7.29|+0.30|+4.01|-0.90|-6.39 [-9.42, -3.39]|
|OneVision|MSCOCO|C → Where|+0.40|+5.26|+2.32|+0.83|-0.44 [-2.54, +1.64]|
|OneVision|MSCOCO|C′ → Where′|-2.07|+3.33|+4.62|-0.33|-1.74 [-4.39, +0.77]|

</details>

<details><summary>Post hoc comparison of sensitivity across detectors</summary>

Within one question type, we averaged the absolute differences C versus C′ and Where versus Where′. Across types, we used C versus Where and C′ versus Where′. Each model, dataset and wording pair counted equally. The signed column retains direction across the 12 comparisons. The final three rows show confidence-related parts of InsLen.

|Score|Within type|Across types|Signed mean [95% interval]|Drops|
|---|---|---|---|---|
|InsLen|3.69|8.25|-4.48 [-5.72, -3.21]|8/12|
|GLSIM|3.71|4.12|+0.32 [-0.60, +1.21]|5/12|
|SVAR|3.76|4.05|+1.92 [+0.99, +2.87]|4/12|
|LSS|0.91|1.85|-1.59 [-1.84, -1.34]|10/12|
|CAFe|5.43|9.15|-4.42 [-5.81, -2.99]|8/12|
|CCS|4.35|9.31|-5.35 [-6.80, -3.91]|8/12|
|Mean|4.39|9.45|-5.23 [-6.66, -3.83]|8/12|

The next table gives the mean absolute change across types in points. The final columns subtract a competing method’s change from InsLen’s. Without Qwen the signed InsLen change was −0.08 [−1.28, +1.12], even though its absolute movement remained larger on average.

|Subset|InsLen|GLSIM|SVAR|LSS|InsLen − GLSIM|InsLen − SVAR|
|---|---|---|---|---|---|---|
|All|8.25|4.12|4.05|1.85|+4.13 [+2.99, +5.22]|+4.20 [+2.80, +5.37]|
|POPE|10.30|3.35|3.54|1.98|+6.95 [+5.06, +8.65]|+6.75 [+4.65, +8.51]|
|MSCOCO|6.20|4.88|4.55|1.72|+1.31 [-0.13, +2.80]|+1.64 [-0.17, +3.31]|
|Without Qwen|5.73|3.99|3.33|0.82|+1.73 [+0.71, +2.85]|+2.39 [+0.98, +3.60]|

After subtracting within-type movement, the excess movement was +4.14 [+2.82, +5.17] over GLSIM and +4.26 [+2.75, +5.30] over SVAR. Using all four cross-type pairings gave 7.72, 3.86, 4.09 and 1.83 for InsLen, GLSIM, SVAR and LSS. The 95% intervals resample images 2,000 times, keeping methods and prompts together. They cover image sampling uncertainty for these specific tests, without a multiple-comparison correction. Word order, articles and length also changed.

</details>

**All three models performed best on validation at the original weight.** Full masking lowered AUROC in all 24 fixed-answer comparisons that named the target. In some cases it narrowed the gap by hurting the stronger prompt more.

<details><summary>Weight selection and the full masking experiment</summary>

We adjusted how much the object name and the position just before it contributed to the score. At each of those positions we scaled the probability of the first target token before selecting the strongest instruction positions. Weight 1 keeps the original computation. Weight 0 excludes these positions entirely. We left the question intact. We selected the weight by mean validation InsLen AUROC across C and Where on both datasets.

|Model|1|0.75|0.5|0.25|0|
|---|---|---|---|---|---|
|Qwen|64.32|63.23|61.60|58.93|50.24|
|LLaVA|67.93|64.56|63.64|63.57|63.57|
|OneVision|82.93|78.34|75.00|74.71|74.71|

On test data, the two change columns show masked minus original InsLen AUROC for each prompt. ΔG uses the masked score in the next column. The final column subtracts the original ΔG. For example, on Qwen POPE, masking harmed C more than Where. That made ΔG look better while both AUROCs fell.

|Model|Data|Comparison|C or C′|Where or Where′|Masked ΔG [95% interval]|Change in ΔG [95% interval]|
|---|---|---|---|---|---|---|
|Qwen|POPE|C → Where|-24.61|-9.58|-3.17 [-7.31, +0.88]|+15.03 [+11.90, +18.32]|
|Qwen|POPE|C′ → Where′|-29.66|-23.94|+0.35 [-4.03, +4.41]|+5.71 [+1.99, +9.46]|
|Qwen|MSCOCO|C → Where|-13.09|-9.04|-4.60 [-8.13, -0.68]|+4.05 [+1.23, +6.81]|
|Qwen|MSCOCO|C′ → Where′|-23.77|-27.58|-9.10 [-13.54, -4.60]|-3.81 [-7.50, -0.14]|
|LLaVA|POPE|C → Where|-3.75|-5.60|+6.92 [+3.72, +10.27]|-1.85 [-3.81, +0.04]|
|LLaVA|POPE|C′ → Where′|-2.73|-4.99|-11.25 [-14.96, -7.47]|-2.26 [-4.27, -0.24]|
|LLaVA|MSCOCO|C → Where|-6.86|-10.03|+4.86 [+1.87, +7.92]|-3.17 [-5.48, -0.99]|
|LLaVA|MSCOCO|C′ → Where′|-7.63|-8.68|+6.66 [+1.40, +12.05]|-1.05 [-3.95, +1.84]|
|OneVision|POPE|C → Where|-5.60|-11.88|-10.44 [-14.09, -6.78]|-6.28 [-8.30, -4.48]|
|OneVision|POPE|C′ → Where′|-5.31|-14.22|-15.30 [-19.33, -11.27]|-8.91 [-11.15, -6.66]|
|OneVision|MSCOCO|C → Where|-6.57|-9.96|-3.83 [-6.77, -0.90]|-3.40 [-5.11, -1.73]|
|OneVision|MSCOCO|C′ → Where′|-4.83|-14.29|-11.21 [-15.26, -7.12]|-9.46 [-12.17, -6.76]|

</details>

<details><summary>A larger check using LLaVA’s midterm answers</summary>

We revisited the midterm archive, choosing one present and one absent target per image. After removing this run’s 64 validation and 250 test images per dataset, 186 POPE and 4,686 Objects365 images remained. FP2 again hurt InsLen. On additional POPE images, GLSIM and SVAR fell about as much. On additional Objects365 images, InsLen fell much further. The archive had already been examined at midterm. These images can also appear in later analyses.

Each value is a paired change from C in AUROC points. “Original” is the initial test, “additional” uses the remaining images and “combined” pools both before scoring. A missing mention can remove a pair. Intervals for additional FP2 use 2,000 image bootstrap draws.

|Data|Set|Images|Pairs|Prompt|InsLen|GLSIM|SVAR|LSS|
|---|---|---|---|---|---|---|---|---|
|POPE|original|250|500|Neutral|+4.39|+2.92|+6.98|-0.09|
|POPE|original|250|500|Where|+6.01|-20.15|-15.64|-2.08|
|POPE|original|250|500|Find|-17.67|-10.86|-13.38|-1.22|
|POPE|original|250|500|FP2|-9.88|-8.26|-13.71|-0.59|
|POPE|original|250|500|Real FP|+5.72|-17.57|-19.63|-5.26|
|POPE|additional|186|372|Neutral|+4.57|-0.14|+5.89|-0.19|
|POPE|additional|186|372|Where|+4.50|-18.03|-14.72|-0.76|
|POPE|additional|186|372|Find|-19.61|-19.36|-13.35|-1.39|
|POPE|additional|186|372|FP2|-10.52 [-16.33, -4.89]|-10.90 [-14.26, -7.58]|-12.52 [-16.72, -8.02]|-0.08 [-1.31, +1.09]|
|POPE|additional|186|372|Real FP|+1.87|-14.76|-16.34|-2.47|
|POPE|combined|436|872|Neutral|+4.44|+1.60|+6.57|-0.17|
|POPE|combined|436|872|Where|+5.31|-19.23|-15.08|-1.55|
|POPE|combined|436|872|Find|-18.76|-14.42|-13.21|-1.33|
|POPE|combined|436|872|FP2|-10.28|-9.26|-13.10|-0.37|
|POPE|combined|436|872|Real FP|+4.03|-16.47|-18.19|-4.08|
|Objects365|original|250|500|Neutral|-3.18|+2.98|+3.07|+1.22|
|Objects365|original|250|500|Where|-1.04|-3.24|-2.35|+1.67|
|Objects365|original|250|499|Find|-11.46|-0.71|-2.60|+2.12|
|Objects365|original|250|500|FP2|-22.43|-3.01|-5.12|+0.91|
|Objects365|original|250|500|Real FP|+3.86|-2.84|-7.68|-1.14|
|Objects365|additional|4686|9372|Neutral|-2.53|+5.32|+5.13|+1.49|
|Objects365|additional|4686|9372|Where|-0.53|-2.11|-2.75|+0.95|
|Objects365|additional|4686|9362|Find|-9.08|+1.98|-3.11|+1.77|
|Objects365|additional|4686|9372|FP2|-21.77 [-22.91, -20.66]|-1.11 [-1.69, -0.51]|-5.93 [-6.71, -5.19]|+0.24 [-0.08, +0.56]|
|Objects365|additional|4686|9372|Real FP|+2.70|+1.26|-6.52|-0.28|
|Objects365|combined|4936|9872|Neutral|-2.55|+5.21|+5.03|+1.47|
|Objects365|combined|4936|9872|Where|-0.56|-2.17|-2.75|+0.98|
|Objects365|combined|4936|9861|Find|-9.20|+1.83|-3.10|+1.79|
|Objects365|combined|4936|9872|FP2|-21.80|-1.22|-5.90|+0.27|
|Objects365|combined|4936|9872|Real FP|+2.75|+1.04|-6.58|-0.33|

For those same additional FP2 comparisons, a negative difference means InsLen’s signed change was worse.

|Data|InsLen − GLSIM|InsLen − SVAR|InsLen − LSS|
|---|---|---|---|
|POPE|+0.38 [-6.21, +6.58]|+2.00 [-4.89, +8.45]|-10.44 [-15.99, -4.96]|
|Objects365|-20.66 [-21.95, -19.44]|-15.84 [-17.12, -14.55]|-22.01 [-23.11, -20.97]|

</details>

<a id="discovery"></a>

## D. Why we changed the confidence terms

**Where gave mixed results.** In run 9174, changing C to Where with the answer fixed moved InsLen AUROC by -3.62 points on average. It fell in six of nine model–dataset combinations but rose by 6.61 points for LLaVA on MSCOCO. Subtracting the LSS change gave ΔG = −2.70 [−3.55, −1.88] points.

**FP2 lowered InsLen AUROC in all nine combinations.** Compare “Is there a dog in the image? If so, where?” (C) with “Find the dog in the image. Where is the dog?” (FP2). The decline held for both fixed and natural answers. All 18 individual 95% intervals were below zero. InsLen had the largest average drop. For OneVision on Objects365 with fixed answers, SVAR lost 3.75 points and InsLen lost 2.18.

|Response|Score|AUROC C → FP2|Change in points [95% CI]|AUPR C → FP2|
|---|---|---|---|---|
|Natural|InsLen|73.01 → 53.54|−19.48 [−21.01, −18.00]|76.08 → 58.50|
|Natural|GLSIM|76.73 → 72.24|−4.49 [−5.34, −3.64]|78.81 → 74.95|
|Natural|SVAR|73.48 → 66.16|−7.32 [−8.77, −5.82]|73.29 → 67.38|
|Natural|LSS|67.11 → 68.38|1.27 [0.69, 1.86]|70.75 → 71.94|
|Fixed|InsLen|75.14 → 57.53|−17.61 [−18.98, −16.32]|77.09 → 60.32|
|Fixed|GLSIM|72.01 → 71.34|−0.68 [−1.26, −0.11]|72.75 → 70.89|
|Fixed|SVAR|69.24 → 71.81|2.57 [1.65, 3.44]|69.16 → 71.46|
|Fixed|LSS|68.34 → 68.26|−0.08 [−0.31, 0.15]|70.59 → 70.71|

Each image contributed one present and one absent object. The table compares the same targets under C and FP2 within each response mode.

**Swapping the confidence values nearly reversed the result.** We kept the image, fixed answer and FP2 similarity terms and took the two confidence values from C. FP2 rose from 57.53 to 75.05, close to C’s 75.14. In the reverse swap, C fell to 57.64. This led us to try one generic instruction as the source of confidence for every question. We developed V1 and V2 on these images and tested them on new MSCOCO images in section E.

<details><summary>D1. How to read the discovery tables and all ten prompts</summary>

Run 9174 used 186 POPE-derived, 1,000 MSCOCO and 1,000 Objects365 test images. Three models shared 4,372 image–object pairs, giving 13,116 model–pair observations per fixed prompt. LLaVA, Qwen and OV denote LLaVA-1.5, Qwen3-VL and OneVision-1.5. COCO and O365 stand for MSCOCO and Objects365.

We excluded the earlier 9173 validation and test images from this test set. LLaVA’s natural POPE and Objects365 answers came from the midterm archive. The later validation exclusion list removed 38 of these 186 POPE images before reuse, leaving 148.

Macro averages weight the nine combinations equally. Differences use unrounded scores. Intervals use 2,000 paired image bootstrap samples with fixed models and prompts and no correction for multiple comparisons. AUROC and AUPR (average precision) use a 0–100 scale. A slash between two scores means AUROC/AUPR.

|Prompt|Example|
|---|---|
|C|Is there a dog in the image? If so, where?|
|Where|Where is the dog in the image?|
|C′|Can you see a dog in this image? If so, describe its location.|
|Where′|Can you tell me where the dog is in this image?|
|Find|Find the dog in the image.|
|FP2|Find the dog in the image. Where is the dog?|
|Please|Please find the dog in the image.|
|Pronoun|Find the dog in the image. Where is it?|
|Located|Find the dog in the image. Where is it located?|
|Generic|Describe the visible objects in the image.|

We generated natural answers for C, Where, Find and FP2. The two fixed runs covered all ten prompts. C and Where agreed across both runs and appear once.

</details>

<details><summary>D2. Which changes were consistent across individual combinations?</summary>

Each column gives InsLen’s AUROC change in points with its 95% interval. ΔG subtracts the LSS change from the InsLen change for the same prompts. All columns use fixed answers except the natural FP2 column.

|Model and data|C→Where|C→Where ΔG|C→FP2|Natural C→FP2|Where→Please|
|---|---|---|---|---|---|
|LLaVA POPE|5.78 [3.22, 8.49]|6.67 [4.06, 9.49]|−6.62 [−11.75, −1.45]|−10.52 [−16.22, −4.74]|−21.28 [−25.84, −16.62]|
|LLaVA COCO|6.61 [5.34, 7.97]|8.08 [6.79, 9.49]|−28.32 [−30.51, −26.21]|−34.64 [−36.97, −32.36]|−21.48 [−23.90, −19.21]|
|LLaVA O365|−1.70 [−2.70, −0.70]|−1.08 [−2.10, −0.02]|−20.50 [−22.79, −18.13]|−23.25 [−25.68, −20.81]|−7.45 [−9.09, −5.73]|
|Qwen POPE|−17.03 [−22.05, −12.34]|−14.09 [−19.12, −9.37]|−20.67 [−27.20, −14.13]|−25.17 [−31.96, −18.34]|−25.98 [−31.37, −20.19]|
|Qwen COCO|−13.46 [−15.45, −11.47]|−9.68 [−11.61, −7.70]|−41.78 [−44.20, −39.47]|−36.75 [−39.55, −34.00]|−31.71 [−34.21, −29.24]|
|Qwen O365|−7.09 [−9.17, −4.94]|−5.19 [−7.27, −3.08]|−22.72 [−25.06, −20.43]|−18.84 [−21.51, −16.09]|−17.67 [−20.08, −15.26]|
|OV POPE|−4.99 [−7.64, −2.45]|−4.97 [−7.91, −2.22]|−5.13 [−8.45, −1.89]|−7.75 [−11.51, −4.02]|−3.96 [−7.10, −0.68]|
|OV COCO|−1.86 [−2.81, −0.90]|−2.56 [−3.55, −1.55]|−10.57 [−12.14, −9.06]|−12.83 [−14.59, −11.20]|−7.88 [−9.41, −6.39]|
|OV O365|1.14 [−0.52, 2.68]|−1.50 [−3.29, 0.22]|−2.18 [−3.93, −0.43]|−5.56 [−7.37, −3.78]|−1.30 [−2.97, 0.37]|

Where and Please mention the object once and have identical instruction token counts for all 13,116 observations. InsLen fell by 15.41 points on average. All nine combinations showed a decline, with eight intervals below zero. With length and repetition held constant, the prompts still differed in vocabulary, syntax and punctuation. Replacing the second mention with a pronoun gave mixed results across combinations.

</details>

<details><summary>D3. Every prompt contrast and the paraphrase test</summary>

Each arrow gives the second AUROC minus the first, in points. Signed averages the changes C→Where and C′→Where′. Within averages the absolute changes C→C′ and Where→Where′. Between averages the absolute changes C→Where and C′→Where′. Excess is between minus within. A positive excess means larger changes across these question types than between their paraphrases. The last three columns subtract each comparator’s statistic from InsLen’s. Brackets give 95% intervals.

|Response|Contrast|InsLen|GLSIM|SVAR|LSS|InsLen − GLSIM|InsLen − SVAR|InsLen − LSS|
|---|---|---|---|---|---|---|---|---|
|Fixed|C→Where|−3.62 [−4.45, −2.83]|−0.96 [−1.56, −0.35]|1.98 [1.28, 2.69]|−0.92 [−1.11, −0.73]|−2.66 [−3.66, −1.67]|−5.60 [−6.76, −4.50]|−2.70 [−3.55, −1.88]|
|Fixed|C′→Where′|−2.60 [−3.57, −1.61]|3.50 [2.95, 4.06]|2.40 [1.86, 3.00]|−0.40 [−0.58, −0.21]|−6.10 [−7.09, −5.13]|−5.01 [−6.12, −3.94]|−2.21 [−3.16, −1.24]|
|Fixed|signed|−3.11 [−3.87, −2.34]|1.27 [0.80, 1.77]|2.19 [1.65, 2.75]|−0.66 [−0.83, −0.50]|−4.38 [−5.17, −3.55]|−5.31 [−6.30, −4.35]|−2.46 [−3.19, −1.65]|
|Fixed|within|2.98 [2.60, 3.51]|3.12 [2.85, 3.46]|3.87 [3.59, 4.23]|0.88 [0.79, 0.99]|−0.14 [−0.60, 0.42]|−0.89 [−1.38, −0.35]|2.10 [1.71, 2.65]|
|Fixed|between|6.19 [5.45, 6.93]|4.00 [3.71, 4.40]|3.86 [3.62, 4.32]|1.39 [1.30, 1.55]|2.19 [1.42, 2.92]|2.33 [1.47, 3.05]|4.80 [4.05, 5.50]|
|Fixed|excess|3.21 [2.52, 3.79]|0.88 [0.58, 1.23]|−0.01 [−0.32, 0.41]|0.51 [0.41, 0.66]|2.33 [1.57, 2.99]|3.22 [2.38, 3.88]|2.70 [1.99, 3.26]|
|Fixed|C→FP2|−17.61 [−18.98, −16.32]|−0.68 [−1.26, −0.11]|2.57 [1.65, 3.44]|−0.08 [−0.31, 0.15]|−16.93 [−18.38, −15.58]|−20.18 [−21.68, −18.77]|−17.53 [−18.95, −16.22]|
|Fixed|Where→FP2|−13.99 [−15.53, −12.45]|0.28 [−0.30, 0.86]|0.59 [0.08, 1.10]|0.84 [0.62, 1.07]|−14.27 [−15.84, −12.71]|−14.58 [−16.06, −13.11]|−14.83 [−16.43, −13.31]|
|Fixed|C→Find|−12.58 [−13.61, −11.54]|−2.68 [−3.37, −1.99]|0.63 [−0.26, 1.51]|0.88 [0.62, 1.15]|−9.90 [−11.04, −8.71]|−13.21 [−14.59, −11.77]|−13.46 [−14.52, −12.41]|
|Fixed|Where→Find|−8.96 [−10.01, −7.80]|−1.72 [−2.43, −0.97]|−1.35 [−1.85, −0.84]|1.80 [1.55, 2.06]|−7.24 [−8.45, −5.94]|−7.61 [−8.72, −6.39]|−10.76 [−11.83, −9.58]|
|Fixed|Find→FP2|−5.03 [−6.30, −3.84]|2.00 [1.55, 2.44]|1.94 [1.62, 2.27]|−0.96 [−1.12, −0.80]|−7.03 [−8.35, −5.74]|−6.97 [−8.18, −5.88]|−4.07 [−5.38, −2.86]|
|Fixed|Where→Please|−15.41 [−16.59, −14.18]|−2.58 [−3.36, −1.80]|−1.44 [−2.02, −0.85]|1.78 [1.51, 2.05]|−12.83 [−14.33, −11.44]|−13.97 [−15.30, −12.60]|−17.19 [−18.40, −15.94]|
|Fixed|Find→Please|−6.45 [−7.07, −5.84]|−0.86 [−1.12, −0.60]|−0.09 [−0.34, 0.16]|−0.02 [−0.13, 0.08]|−5.60 [−6.26, −4.95]|−6.36 [−7.04, −5.68]|−6.43 [−7.05, −5.83]|
|Fixed|Pronoun→FP2|−1.17 [−2.15, −0.24]|−1.94 [−2.32, −1.58]|1.85 [1.61, 2.09]|0.31 [0.21, 0.41]|0.77 [−0.35, 1.83]|−3.02 [−4.02, −2.07]|−1.48 [−2.46, −0.52]|
|Fixed|Located→FP2|−2.10 [−3.11, −1.16]|−1.73 [−2.10, −1.39]|1.50 [1.26, 1.74]|0.01 [−0.13, 0.15]|−0.38 [−1.50, 0.68]|−3.60 [−4.64, −2.65]|−2.11 [−3.10, −1.16]|
|Fixed|Pronoun→Located|0.93 [0.64, 1.24]|−0.21 [−0.38, −0.05]|0.35 [0.24, 0.47]|0.30 [0.20, 0.40]|1.14 [0.81, 1.48]|0.58 [0.25, 0.90]|0.63 [0.33, 0.95]|
|Natural|C→Where|−1.67 [−2.54, −0.85]|−6.84 [−7.87, −5.89]|1.30 [0.22, 2.40]|2.52 [2.11, 2.96]|5.17 [3.88, 6.46]|−2.96 [−4.29, −1.69]|−4.18 [−5.12, −3.29]|
|Natural|C→FP2|−19.48 [−21.01, −18.00]|−4.49 [−5.34, −3.64]|−7.32 [−8.77, −5.82]|1.27 [0.69, 1.86]|−14.99 [−16.59, −13.34]|−12.16 [−13.87, −10.41]|−20.75 [−22.36, −19.21]|
|Natural|Where→FP2|−18.38 [−20.02, −16.75]|1.66 [0.77, 2.49]|−8.92 [−9.90, −7.94]|−1.24 [−1.74, −0.73]|−20.04 [−21.67, −18.31]|−9.46 [−11.04, −7.75]|−17.14 [−18.89, −15.43]|
|Natural|C→Find|−12.95 [−14.31, −11.56]|−6.05 [−7.15, −4.98]|−8.56 [−10.21, −6.86]|4.11 [3.32, 4.92]|−6.90 [−8.38, −5.25]|−4.39 [−6.19, −2.46]|−17.07 [−18.64, −15.45]|
|Natural|Where→Find|−11.65 [−12.97, −10.21]|−0.27 [−1.50, 0.93]|−11.47 [−12.55, −10.43]|1.63 [0.87, 2.42]|−11.38 [−12.97, −9.70]|−0.18 [−1.77, 1.59]|−13.28 [−14.87, −11.58]|
|Natural|Find→FP2|−5.31 [−6.63, −4.02]|3.07 [2.33, 3.80]|3.73 [2.76, 4.73]|−2.65 [−3.26, −2.06]|−8.37 [−9.68, −7.08]|−9.04 [−10.41, −7.75]|−2.65 [−4.05, −1.28]|

**Fixed sensitivity by model and dataset**

|Model and data|Score|C→Where|C′→Where′|Signed|Within|Between|Excess|
|---|---|---|---|---|---|---|---|
|LLaVA POPE|InsLen|5.78|-6.55|-0.39|6.17|6.17|0.00|
|LLaVA POPE|GLSIM|-6.00|-2.12|-4.06|1.94|4.06|2.12|
|LLaVA POPE|SVAR|-1.00|0.97|-0.02|0.99|0.99|0.00|
|LLaVA POPE|LSS|-0.89|0.27|-0.31|0.58|0.58|0.00|
|LLaVA COCO|InsLen|6.61|5.46|6.03|0.98|6.03|5.06|
|LLaVA COCO|GLSIM|-7.74|3.05|-2.34|6.36|5.40|-0.96|
|LLaVA COCO|SVAR|4.56|8.92|6.74|4.00|6.74|2.74|
|LLaVA COCO|LSS|-1.47|1.21|-0.13|1.34|1.34|0.00|
|LLaVA O365|InsLen|-1.70|7.51|2.90|4.61|4.61|0.00|
|LLaVA O365|GLSIM|-3.49|2.31|-0.59|3.89|2.90|-0.99|
|LLaVA O365|SVAR|3.60|8.55|6.08|4.27|6.08|1.81|
|LLaVA O365|LSS|-0.62|1.30|0.34|0.96|0.96|0.00|
|Qwen POPE|InsLen|-17.03|-10.91|-13.97|3.06|13.97|10.91|
|Qwen POPE|GLSIM|-2.44|9.74|3.65|6.09|6.09|0.00|
|Qwen POPE|SVAR|9.16|-3.76|2.70|6.46|6.46|0.00|
|Qwen POPE|LSS|-2.94|-2.88|-2.91|1.05|2.91|1.86|
|Qwen COCO|InsLen|-13.46|-7.27|-10.36|3.09|10.36|7.27|
|Qwen COCO|GLSIM|-2.77|6.07|1.65|4.42|4.42|0.00|
|Qwen COCO|SVAR|-2.46|-7.67|-5.07|2.61|5.07|2.46|
|Qwen COCO|LSS|-3.77|-2.28|-3.03|0.75|3.03|2.28|
|Qwen O365|InsLen|-7.09|1.17|-2.96|4.13|4.13|0.00|
|Qwen O365|GLSIM|0.94|5.65|3.30|2.36|3.30|0.94|
|Qwen O365|SVAR|1.87|0.43|1.15|2.15|1.15|-1.01|
|Qwen O365|LSS|-1.90|-0.06|-0.98|0.92|0.98|0.06|
|OV POPE|InsLen|-4.99|-7.23|-6.11|1.50|6.11|4.60|
|OV POPE|GLSIM|3.65|-0.02|1.82|1.84|1.84|0.00|
|OV POPE|SVAR|-0.07|3.00|1.47|2.74|1.54|-1.21|
|OV POPE|LSS|-0.02|-0.90|-0.46|0.44|0.46|0.02|
|OV COCO|InsLen|-1.86|-4.35|-3.10|1.25|3.10|1.86|
|OV COCO|GLSIM|4.42|3.02|3.72|0.70|3.72|3.02|
|OV COCO|SVAR|2.14|6.59|4.36|5.83|4.36|-1.47|
|OV COCO|LSS|0.71|-0.69|0.01|0.75|0.70|-0.05|
|OV O365|InsLen|1.14|-1.27|-0.07|2.01|1.21|-0.80|
|OV O365|GLSIM|4.81|3.79|4.30|0.51|4.30|3.79|
|OV O365|SVAR|0.05|4.61|2.33|5.79|2.33|-3.45|
|OV O365|LSS|2.64|0.47|1.55|1.09|1.55|0.47|

</details>

<details><summary>D4. Sensitivity to including Objects365</summary>

Here we average only the six POPE and MSCOCO combinations to match the earlier dataset coverage. The last column subtracts LSS from InsLen for each change or sensitivity statistic. All values are in AUROC points.

|Response|Contrast|InsLen|GLSIM|SVAR|LSS|InsLen − LSS|
|---|---|---|---|---|---|---|
|Fixed|C→Where|−4.16 [−5.28, −3.10]|-1.81|2.05|-1.40|−2.76 [−3.94, −1.66]|
|Fixed|C′→Where′|−5.14 [−6.46, −3.78]|3.29|1.34|-0.88|−4.26 [−5.54, −2.94]|
|Fixed|signed|−4.65 [−5.70, −3.59]|0.74|1.70|-1.14|−3.51 [−4.53, −2.48]|
|Fixed|within|2.67 [2.15, 3.43]|3.56|3.77|0.82|1.86 [1.32, 2.61]|
|Fixed|between|7.62 [6.52, 8.71]|4.25|4.19|1.50|6.12 [5.02, 7.16]|
|Fixed|excess|4.95 [3.94, 5.78]|0.70|0.42|0.68|4.26 [3.24, 5.08]|
|Fixed|C→FP2|−18.85 [−20.78, −17.04]|-1.83|4.05|-0.24|−18.60 [−20.59, −16.74]|
|Fixed|Where→FP2|−14.69 [−16.91, −12.53]|-0.01|1.99|1.15|−15.84 [−18.09, −13.67]|
|Fixed|C→Find|−14.99 [−16.40, −13.52]|-4.13|1.73|0.45|−15.44 [−16.92, −13.95]|
|Fixed|Where→Find|−10.83 [−12.31, −9.27]|-2.32|-0.32|1.85|−12.68 [−14.24, −11.03]|
|Fixed|Find→FP2|−3.86 [−5.62, −2.22]|2.30|2.31|-0.70|−3.16 [−4.95, −1.48]|
|Fixed|Where→Please|−18.71 [−20.35, −16.99]|-2.84|-0.01|1.82|−20.53 [−22.26, −18.74]|
|Fixed|Find→Please|−7.88 [−8.72, −7.05]|-0.52|0.31|-0.03|−7.85 [−8.72, −6.98]|
|Fixed|Pronoun→FP2|−0.90 [−2.23, 0.41]|-2.77|1.97|0.37|−1.26 [−2.60, 0.05]|
|Fixed|Located→FP2|−1.94 [−3.34, −0.55]|-2.39|1.58|0.12|−2.06 [−3.44, −0.68]|
|Fixed|Pronoun→Located|1.05 [0.62, 1.47]|-0.37|0.40|0.25|0.80 [0.36, 1.26]|
|Natural|C→Where|−2.03 [−3.16, −0.91]|-10.41|1.17|2.48|−4.50 [−5.68, −3.33]|
|Natural|C→FP2|−21.28 [−23.34, −19.14]|-6.85|-8.92|1.29|−22.56 [−24.78, −20.38]|
|Natural|Where→FP2|−19.96 [−22.23, −17.63]|2.66|-10.42|-1.20|−18.76 [−21.21, −16.33]|
|Natural|C→Find|−16.27 [−18.22, −14.33]|-8.47|-9.54|4.08|−20.34 [−22.58, −18.07]|
|Natural|Where→Find|−14.91 [−16.74, −12.83]|0.35|-12.39|1.57|−16.48 [−18.76, −14.00]|
|Natural|Find→FP2|−4.11 [−5.99, −2.33]|3.40|3.30|-2.51|−1.59 [−3.58, 0.23]|

</details>

<details><summary>D5. Fixed answers by prompt, including individual InsLen components</summary>

All four methods and all components use identical pairs, so these AUROC/AUPR values also give the matched endpoints for every fixed contrast. Each prompt has 186 present and 186 absent objects for POPE and 1,000 of each for COCO and O365. CAFe is the peak target probability. IC is InstructionConfidence, the mean probability at the selected positions (Mean in the earlier tables). Each component ranks examples using that term alone. From C to FP2, mean CAFe and IC AUROC fell by 24.13 and 21.84 points.

|Model and data|Prompt|InsLen|GLSIM|SVAR|LSS|CLS|CCS|CAFe|IC|
|---|---|---|---|---|---|---|---|---|---|
|LLaVA POPE|C|63.55/65.09|81.63/80.38|67.58/68.51|87.68/85.98|82.44/79.38|51.54/54.07|46.13/46.32|50.01/52.99|
|LLaVA POPE|Where|69.33/71.52|75.64/76.21|66.57/67.46|86.80/85.54|84.74/82.66|57.16/61.08|58.56/59.24|57.08/60.99|
|LLaVA POPE|C′|70.99/69.84|81.37/79.94|66.78/66.38|87.28/85.75|84.28/82.04|60.77/59.75|58.71/55.57|60.05/58.75|
|LLaVA POPE|Where′|64.44/66.95|79.25/78.48|67.75/68.81|87.56/86.06|83.66/80.54|51.25/56.01|53.51/54.94|50.78/55.63|
|LLaVA POPE|Find|47.36/48.85|72.45/72.12|69.49/71.87|87.70/86.45|80.89/76.53|32.57/38.98|32.92/38.90|31.97/38.80|
|LLaVA POPE|FP2|56.93/59.01|81.50/81.51|71.86/74.65|87.70/86.29|82.41/80.67|41.32/43.08|41.81/43.84|41.42/43.16|
|LLaVA POPE|Please|48.05/50.33|72.53/72.34|69.69/71.46|87.73/86.61|81.31/77.60|33.66/39.49|33.71/39.98|32.89/39.34|
|LLaVA POPE|Pronoun|53.38/52.07|82.28/81.04|71.00/73.31|88.02/86.57|83.21/78.58|38.73/41.36|40.85/43.00|38.92/41.74|
|LLaVA POPE|Located|55.03/55.30|81.52/80.67|71.92/74.85|87.86/86.54|83.60/80.62|39.74/42.27|41.23/44.09|39.65/42.26|
|LLaVA POPE|Generic|81.52/84.21|63.91/66.07|49.79/50.73|75.88/75.93|80.39/82.21|79.59/82.23|80.86/84.46|78.30/80.37|
|LLaVA COCO|C|74.48/77.40|74.74/76.75|60.57/59.20|85.44/86.25|83.75/85.35|66.08/68.98|62.43/57.56|65.37/68.22|
|LLaVA COCO|Where|81.09/83.86|67.00/70.05|65.13/63.46|83.96/85.05|83.78/85.99|74.90/78.61|68.32/73.37|75.50/78.75|
|LLaVA COCO|C′|76.03/79.09|75.70/77.43|54.39/51.37|84.64/85.71|83.93/85.26|67.78/72.29|63.75/64.03|67.99/72.10|
|LLaVA COCO|Where′|81.50/83.13|78.75/79.48|63.31/60.59|85.85/86.61|86.46/87.69|74.61/76.82|73.78/72.50|74.12/76.33|
|LLaVA COCO|Find|59.81/63.45|65.86/64.57|68.16/67.14|86.31/87.14|81.71/82.76|47.65/49.22|41.99/45.13|47.15/49.37|
|LLaVA COCO|FP2|46.17/53.89|77.48/78.24|68.61/66.50|86.92/87.76|71.58/71.20|31.45/42.27|23.48/36.65|30.38/41.42|
|LLaVA COCO|Please|59.61/62.48|63.43/60.02|66.39/65.29|86.26/87.02|81.62/82.79|48.17/48.54|43.92/45.92|47.10/48.27|
|LLaVA COCO|Pronoun|63.16/68.94|71.26/68.40|65.35/62.39|86.76/87.65|84.09/86.03|48.91/53.43|47.36/53.59|47.23/53.24|
|LLaVA COCO|Located|64.54/70.84|72.99/71.30|66.38/63.32|86.69/87.58|84.24/86.11|49.67/55.14|48.43/56.18|48.23/54.92|
|LLaVA COCO|Generic|84.96/87.23|57.26/60.72|48.96/49.40|73.97/74.85|80.49/83.35|85.75/87.88|86.61/88.89|86.68/88.37|
|LLaVA O365|C|70.73/71.75|62.01/61.95|58.08/57.64|71.46/74.45|72.30/74.36|66.28/66.79|63.76/59.95|66.29/66.59|
|LLaVA O365|Where|69.02/71.06|58.53/58.30|61.68/61.39|70.84/73.85|70.45/73.38|64.68/66.23|57.40/58.81|64.93/66.12|
|LLaVA O365|C′|63.00/65.69|63.00/63.04|51.34/50.23|70.07/73.44|68.40/70.96|57.29/60.45|52.90/53.47|57.65/60.41|
|LLaVA O365|Where′|70.51/70.84|65.31/65.38|59.89/59.10|71.36/74.44|72.08/74.00|65.58/65.69|63.13/60.00|64.98/65.18|
|LLaVA O365|Find|60.50/59.63|59.40/58.79|60.30/60.78|71.83/75.11|68.38/69.99|54.10/53.24|46.28/47.44|52.88/52.42|
|LLaVA O365|FP2|50.22/51.86|63.37/63.29|61.96/61.56|72.11/75.70|62.29/62.88|42.59/45.49|38.99/41.72|41.52/44.32|
|LLaVA O365|Please|61.58/60.62|55.96/56.37|58.37/59.29|71.38/74.38|68.56/70.25|55.89/54.46|49.15/49.14|54.18/53.40|
|LLaVA O365|Pronoun|62.53/62.64|58.54/57.78|59.34/58.37|71.86/75.46|70.01/72.11|54.68/55.16|51.16/52.77|52.76/53.98|
|LLaVA O365|Located|63.27/63.31|60.01/59.42|59.31/58.38|71.81/75.33|70.01/71.83|55.32/55.81|51.62/52.56|53.55/54.64|
|LLaVA O365|Generic|64.84/70.02|48.04/49.14|51.43/50.82|57.37/59.21|60.99/65.86|65.91/70.74|66.57/72.10|66.08/70.42|
|Qwen POPE|C|64.99/68.48|52.75/51.88|66.61/68.37|42.22/48.39|64.35/67.78|65.52/68.95|64.53/68.27|65.37/68.65|
|Qwen POPE|Where|47.96/54.09|50.31/55.17|75.78/73.98|39.28/45.37|46.96/52.48|48.84/55.30|47.15/53.23|48.46/54.82|
|Qwen POPE|C′|61.82/64.66|43.65/43.19|76.63/76.29|43.24/49.06|61.71/64.60|61.85/64.88|61.77/64.67|61.73/64.74|
|Qwen POPE|Where′|50.92/51.81|53.38/56.30|72.87/71.34|40.36/46.56|50.40/51.24|51.29/53.06|50.62/51.52|50.99/52.37|
|Qwen POPE|Find|32.34/38.93|49.29/47.77|72.37/72.03|45.83/51.70|31.82/38.73|32.93/39.28|32.02/38.78|32.79/39.13|
|Qwen POPE|FP2|44.32/49.52|45.32/44.43|75.75/75.71|44.45/50.30|43.92/49.22|44.35/49.64|44.19/48.40|43.99/48.88|
|Qwen POPE|Please|21.99/35.08|49.49/47.82|74.59/74.43|46.78/52.42|21.54/34.96|22.55/35.23|21.68/35.01|22.43/35.20|
|Qwen POPE|Pronoun|35.50/40.58|56.31/55.30|73.45/73.42|43.42/49.29|35.13/40.51|35.64/40.64|35.28/40.51|35.45/40.51|
|Qwen POPE|Located|37.41/41.58|55.65/54.15|74.17/74.40|43.94/49.79|37.30/41.60|37.51/41.56|37.38/41.59|37.34/41.44|
|Qwen POPE|Generic|85.41/87.94|78.81/82.41|49.91/50.32|35.64/43.60|85.62/87.91|85.17/87.82|85.87/88.11|84.89/87.69|
|Qwen COCO|C|83.39/85.67|64.72/69.17|75.75/77.38|38.87/46.52|83.13/85.49|83.59/85.90|83.24/85.50|83.64/85.82|
|Qwen COCO|Where|69.93/73.91|61.94/70.40|73.28/71.04|35.10/42.73|69.02/72.44|70.79/74.98|69.24/72.81|70.60/74.67|
|Qwen COCO|C′|80.39/82.56|58.54/56.79|77.91/78.47|38.34/45.91|80.20/82.83|80.54/82.49|80.35/82.93|80.58/82.46|
|Qwen COCO|Where′|73.12/75.55|64.61/70.62|70.24/69.52|36.06/43.70|72.76/75.11|73.55/76.14|72.98/75.28|73.43/75.89|
|Qwen COCO|Find|59.77/60.75|59.04/59.62|69.97/68.60|41.56/49.75|59.51/59.98|60.01/61.54|59.86/60.27|59.94/61.34|
|Qwen COCO|FP2|41.61/46.57|55.72/54.35|74.82/74.22|39.17/46.61|40.42/43.63|42.28/47.93|41.15/44.11|41.95/47.35|
|Qwen COCO|Please|38.22/42.85|59.07/59.54|72.68/72.39|41.99/50.13|37.65/42.42|38.78/43.32|37.98/42.57|38.67/43.24|
|Qwen COCO|Pronoun|42.61/47.81|68.21/71.49|71.91/71.04|39.16/47.05|41.45/47.11|43.74/48.58|41.78/47.19|43.59/48.36|
|Qwen COCO|Located|42.68/47.74|66.24/67.74|71.76/70.64|39.56/47.49|41.59/47.08|43.79/48.60|41.92/47.22|43.66/48.33|
|Qwen COCO|Generic|86.67/89.48|79.39/84.00|47.77/48.73|32.39/41.19|87.01/89.87|86.27/89.22|87.17/89.79|86.23/89.19|
|Qwen O365|C|66.57/70.88|60.19/63.48|68.41/67.99|37.17/42.43|66.25/70.72|66.84/70.97|66.51/70.99|66.87/70.92|
|Qwen O365|Where|59.48/60.99|61.13/64.46|70.27/70.90|35.27/41.08|58.89/60.21|59.97/61.84|59.21/60.60|59.87/61.62|
|Qwen O365|C′|62.51/67.61|58.58/58.95|66.97/67.48|36.84/42.12|62.58/67.62|62.47/67.58|62.88/67.88|62.50/67.58|
|Qwen O365|Where′|63.68/65.49|64.23/66.79|67.40/67.98|36.79/41.94|63.26/64.94|64.05/66.06|63.57/65.25|64.00/65.94|
|Qwen O365|Find|50.42/49.51|60.18/57.01|66.62/67.48|42.02/45.43|50.20/49.02|50.66/50.09|50.47/49.16|50.48/49.90|
|Qwen O365|FP2|43.85/44.82|61.69/59.79|67.15/68.02|37.74/42.52|43.10/43.40|44.75/46.83|44.19/45.02|44.51/46.59|
|Qwen O365|Please|41.82/43.73|59.85/56.81|67.70/69.09|42.52/45.87|41.17/43.27|42.37/44.17|41.40/43.39|42.15/44.04|
|Qwen O365|Pronoun|37.55/44.89|67.06/67.48|66.34/67.51|37.68/42.62|36.41/44.20|38.69/45.55|36.81/44.56|38.56/45.43|
|Qwen O365|Located|38.01/44.93|65.78/63.89|66.69/67.89|38.21/42.76|36.82/44.22|39.26/45.68|37.18/44.54|39.10/45.54|
|Qwen O365|Generic|70.18/75.28|70.09/74.02|52.07/51.36|30.72/38.91|71.35/75.98|69.23/74.71|71.84/76.35|69.33/74.78|
|OV POPE|C|89.87/89.33|90.29/90.29|80.67/78.20|89.53/88.95|91.08/90.61|85.04/84.59|77.25/76.10|84.89/84.48|
|OV POPE|Where|84.88/86.44|93.94/93.39|80.60/77.96|89.51/89.47|89.89/90.74|77.41/79.47|74.21/75.84|77.09/79.23|
|OV POPE|C′|89.48/88.79|92.23/92.07|76.38/73.96|90.31/90.01|92.18/91.72|84.68/84.29|83.81/81.40|84.48/84.12|
|OV POPE|Where′|82.26/83.09|92.21/91.74|79.39/77.09|89.41/89.44|89.56/90.60|73.52/75.15|70.99/71.35|73.14/74.84|
|OV POPE|Find|88.61/88.61|90.90/90.77|80.68/78.23|87.24/87.67|89.12/89.88|84.73/84.71|76.47/78.15|84.30/84.48|
|OV POPE|FP2|84.74/83.35|91.75/91.26|82.91/81.39|85.96/86.43|87.00/87.10|73.11/72.32|60.57/62.34|72.45/71.88|
|OV POPE|Please|80.92/80.85|91.35/91.31|81.28/79.43|86.49/86.99|87.61/88.48|73.74/73.93|69.46/73.40|73.20/73.57|
|OV POPE|Pronoun|82.46/81.86|90.45/90.17|82.40/80.72|85.68/86.43|87.42/87.42|74.19/73.17|70.97/71.18|73.81/72.98|
|OV POPE|Located|82.76/81.75|90.29/90.28|82.48/80.91|85.97/86.79|87.23/87.21|74.47/73.49|71.50/70.67|74.03/72.83|
|OV POPE|Generic|89.85/91.20|61.42/66.49|50.77/50.57|63.13/67.26|83.21/85.94|90.15/91.42|89.48/90.09|90.20/91.45|
|OV COCO|C|90.60/90.59|88.46/89.00|75.31/74.83|88.64/89.18|90.58/90.96|86.65/86.91|83.65/84.70|86.67/87.03|
|OV COCO|Where|88.74/88.75|92.88/92.85|77.45/76.07|89.35/89.68|90.40/91.15|85.24/84.86|82.73/82.96|85.23/84.84|
|OV COCO|C′|90.95/91.15|89.41/90.38|67.26/67.03|90.10/90.75|92.68/92.85|86.53/87.29|88.00/87.28|86.37/87.21|
|OV COCO|Where′|86.60/86.89|92.43/92.07|73.84/72.69|89.41/89.84|90.61/91.34|79.00/80.05|80.30/80.11|78.96/80.02|
|OV COCO|Find|89.07/88.09|90.28/90.14|76.23/74.79|86.46/86.71|88.55/88.62|85.58/84.43|77.17/78.28|85.39/84.31|
|OV COCO|FP2|80.03/80.95|89.87/90.43|76.81/75.22|86.72/87.24|85.34/85.49|65.11/67.59|45.55/51.27|64.61/67.40|
|OV COCO|Please|80.86/79.87|88.82/88.61|74.14/71.69|85.65/85.71|86.11/86.24|73.99/72.97|68.46/71.54|73.59/72.64|
|OV COCO|Pronoun|82.05/82.10|89.74/89.85|74.80/72.52|85.68/86.31|84.92/85.81|74.64/74.56|55.86/62.04|74.38/74.48|
|OV COCO|Located|83.02/82.38|89.31/89.68|74.60/72.17|86.18/87.10|86.15/86.77|74.43/74.08|58.88/64.02|74.35/74.03|
|OV COCO|Generic|85.90/88.42|63.37/64.53|48.62/49.24|62.65/64.42|77.21/81.19|87.34/89.33|86.85/88.89|87.24/89.29|
|OV O365|C|72.10/74.63|73.31/71.82|70.18/70.36|74.05/73.17|74.77/75.20|67.99/71.07|61.96/62.58|67.83/71.10|
|OV O365|Where|73.23/74.35|78.11/76.58|70.23/71.15|76.69/75.77|76.48/76.87|69.59/70.85|66.23/64.07|69.42/70.65|
|OV O365|C′|71.29/74.79|74.16/74.30|62.12/62.48|75.86/75.65|77.15/78.04|65.43/69.55|65.41/67.20|65.28/69.47|
|OV O365|Where′|70.02/71.53|77.95/76.53|66.73/66.96|76.32/76.04|76.17/77.01|63.97/65.43|63.59/63.04|63.82/65.24|
|OV O365|Find|75.18/76.28|76.62/73.59|65.03/65.13|74.05/72.99|76.36/76.60|71.61/72.93|67.22/68.45|71.27/72.71|
|OV O365|FP2|69.92/72.90|75.32/74.74|66.43/65.90|73.61/73.58|74.42/74.78|59.77/62.21|52.33/53.44|59.56/62.18|
|OV O365|Please|71.93/73.44|75.80/73.56|63.16/63.31|74.02/72.98|75.93/76.10|67.50/69.33|64.69/66.85|67.27/69.12|
|OV O365|Pronoun|69.07/70.79|75.61/74.81|65.06/64.38|73.32/73.36|73.65/75.63|62.61/64.50|53.46/57.30|62.42/64.45|
|OV O365|Located|69.99/70.94|75.77/75.31|65.51/64.40|74.08/73.93|74.25/75.64|63.50/64.88|54.13/58.02|63.42/64.84|
|OV O365|Generic|65.13/71.23|51.80/53.16|52.21/51.41|51.54/53.72|59.78/65.06|65.97/72.00|66.05/71.26|65.67/71.75|

</details>

<details><summary>D6. Natural answers by prompt and how many we could score</summary>

These AUROC/AUPR values use all scorable target mentions for each prompt separately. Counts and percentages show coverage within each label. Omitted targets can differ between prompts. Use the matched table below to compare prompts.

|Model and data|Prompt|Present|Absent|InsLen|GLSIM|SVAR|LSS|CLS|CCS|CAFe|IC|
|---|---|---|---|---|---|---|---|---|---|---|---|
|LLaVA POPE|C|186 (100.0%)|186 (100.0%)|64.70/66.42|86.70/85.30|72.32/72.48|88.85/87.44|84.37/81.68|51.19/53.55|46.46/46.50|50.62/53.33|
|LLaVA POPE|Where|186 (100.0%)|186 (100.0%)|69.20/71.33|68.67/71.03|57.60/57.01|88.09/86.07|85.92/83.77|58.47/61.83|59.22/59.60|57.88/61.36|
|LLaVA POPE|Find|186 (100.0%)|186 (100.0%)|45.09/46.60|67.34/68.01|58.98/58.04|87.46/86.23|80.43/76.48|32.58/38.96|33.10/38.96|32.20/38.88|
|LLaVA POPE|FP2|186 (100.0%)|186 (100.0%)|54.18/56.06|75.81/76.43|59.80/58.57|88.77/86.32|82.95/81.47|41.39/42.97|42.03/43.94|41.77/43.26|
|LLaVA COCO|C|1000 (100.0%)|1000 (100.0%)|76.69/78.90|80.60/81.15|64.43/62.67|88.45/89.03|86.74/87.59|66.59/69.06|62.53/57.60|65.56/68.28|
|LLaVA COCO|Where|1000 (100.0%)|1000 (100.0%)|82.74/84.95|65.96/70.15|59.85/58.51|87.16/88.14|86.81/88.54|75.91/79.18|68.42/73.39|75.73/78.83|
|LLaVA COCO|Find|1000 (100.0%)|1000 (100.0%)|60.07/61.77|77.37/73.61|64.27/61.11|89.71/89.49|84.62/84.14|48.37/49.35|42.04/45.15|47.23/49.39|
|LLaVA COCO|FP2|1000 (100.0%)|1000 (100.0%)|42.05/50.49|74.74/76.24|56.84/55.24|87.48/88.35|70.54/70.27|30.49/41.52|23.48/36.64|30.40/41.42|
|LLaVA O365|C|1000 (100.0%)|1000 (100.0%)|71.97/72.67|66.46/66.55|60.62/60.44|73.93/77.04|74.20/76.14|66.75/66.91|63.95/60.07|66.52/66.67|
|LLaVA O365|Where|1000 (100.0%)|1000 (100.0%)|70.82/72.02|65.14/67.84|58.14/57.23|74.95/77.89|74.08/76.77|65.44/66.57|57.64/58.90|65.30/66.27|
|LLaVA O365|Find|999 (99.9%)|998 (99.8%)|61.01/59.16|68.60/66.81|58.24/56.51|75.58/76.92|71.13/71.19|54.45/53.29|46.34/47.43|53.10/52.48|
|LLaVA O365|FP2|1000 (100.0%)|1000 (100.0%)|48.72/50.17|66.12/67.79|55.15/54.44|74.10/77.86|62.88/63.64|42.16/44.91|39.06/41.71|41.64/44.35|
|Qwen POPE|C|186 (100.0%)|186 (100.0%)|58.50/63.69|65.36/69.45|87.52/85.69|37.57/43.83|57.75/62.94|59.26/64.43|57.99/63.56|58.95/64.05|
|Qwen POPE|Where|186 (100.0%)|186 (100.0%)|47.23/53.48|42.92/45.25|84.57/87.50|40.66/46.84|46.31/51.89|48.07/54.62|46.45/52.58|47.62/54.02|
|Qwen POPE|Find|173 (93.0%)|89 (47.8%)|28.08/51.98|50.52/66.18|40.69/60.16|50.02/67.98|27.97/51.94|28.15/52.04|27.99/51.95|27.92/51.95|
|Qwen POPE|FP2|186 (100.0%)|156 (83.9%)|33.66/48.61|52.20/57.83|68.40/77.97|44.34/53.82|33.42/47.28|33.83/49.33|33.50/46.63|33.42/48.28|
|Qwen COCO|C|999 (99.9%)|1000 (100.0%)|73.31/78.22|74.26/78.30|91.31/90.00|34.81/42.86|72.69/77.64|73.86/78.77|72.89/77.77|73.86/78.66|
|Qwen COCO|Where|993 (99.3%)|999 (99.9%)|68.37/72.49|57.12/62.12|93.21/92.63|40.05/47.96|67.37/70.93|69.34/73.68|67.53/71.21|68.97/73.19|
|Qwen COCO|Find|993 (99.3%)|524 (52.4%)|47.88/60.93|55.72/68.92|47.72/61.11|46.85/66.63|47.72/60.79|48.13/61.13|47.77/60.82|47.96/61.05|
|Qwen COCO|FP2|996 (99.6%)|880 (88.0%)|36.23/45.75|58.22/68.56|68.76/76.98|41.85/51.46|35.25/43.20|36.90/46.95|35.54/43.50|36.15/45.60|
|Qwen O365|C|999 (99.9%)|1000 (100.0%)|57.53/62.30|64.84/69.55|76.11/74.67|31.30/38.88|56.83/61.99|58.13/62.82|57.27/62.44|58.12/62.72|
|Qwen O365|Where|996 (99.6%)|999 (99.9%)|56.29/58.48|62.32/65.60|87.80/86.69|34.64/41.28|55.58/57.65|56.92/59.34|55.95/57.96|56.72/59.02|
|Qwen O365|Find|953 (95.3%)|563 (56.3%)|50.63/60.29|61.85/69.40|50.61/61.93|42.69/59.78|50.26/60.02|50.98/60.54|50.51/60.16|50.84/60.48|
|Qwen O365|FP2|993 (99.3%)|924 (92.4%)|38.98/43.37|65.93/70.34|76.46/79.28|35.99/43.72|38.47/42.85|39.77/44.93|39.25/43.88|39.25/43.97|
|OV POPE|C|184 (98.9%)|185 (99.5%)|89.43/88.92|90.21/90.77|70.76/73.89|86.72/87.35|89.54/89.67|84.54/84.18|78.39/76.75|84.49/84.22|
|OV POPE|Where|186 (100.0%)|186 (100.0%)|84.47/86.23|94.59/94.58|86.60/83.38|90.65/91.02|91.08/92.02|77.36/79.11|73.73/75.30|76.96/78.83|
|OV POPE|Find|183 (98.4%)|184 (98.9%)|88.41/88.59|92.57/92.35|88.82/86.91|87.88/89.15|89.81/91.16|84.55/84.31|75.77/77.53|83.97/83.89|
|OV POPE|FP2|185 (99.5%)|186 (100.0%)|81.59/80.57|92.12/91.62|73.64/69.58|83.95/85.68|85.21/86.33|71.90/70.98|60.12/62.43|71.19/70.56|
|OV COCO|C|994 (99.4%)|996 (99.6%)|90.43/90.17|89.26/89.41|72.18/71.74|86.65/86.79|89.55/89.61|86.69/86.75|84.15/84.98|86.80/86.97|
|OV COCO|Where|999 (99.9%)|1000 (100.0%)|88.84/88.77|94.43/94.38|83.39/80.25|90.69/91.37|91.28/91.79|85.24/84.93|82.40/82.84|85.19/84.92|
|OV COCO|Find|928 (92.8%)|993 (99.3%)|89.32/87.86|92.31/91.81|91.62/88.26|88.64/88.30|90.08/89.43|85.55/84.01|77.53/78.09|85.15/83.72|
|OV COCO|FP2|998 (99.8%)|997 (99.7%)|77.61/79.32|89.63/90.61|75.14/72.59|85.23/86.19|84.18/85.22|65.24/68.11|46.00/51.87|64.53/67.84|
|OV O365|C|988 (98.8%)|989 (98.9%)|74.09/75.89|75.10/74.90|69.17/67.32|74.09/74.08|76.07/76.22|69.86/72.40|66.08/67.55|69.70/72.46|
|OV O365|Where|999 (99.9%)|1000 (100.0%)|73.37/74.61|79.62/78.48|64.45/63.37|77.37/77.29|77.58/78.07|69.45/70.81|66.32/64.34|69.31/70.66|
|OV O365|Find|965 (96.5%)|974 (97.4%)|75.59/76.30|75.40/73.33|71.03/64.91|74.52/72.90|77.00/76.38|71.97/73.16|67.85/68.97|71.59/72.92|
|OV O365|FP2|1000 (100.0%)|1000 (100.0%)|68.49/71.92|74.66/74.35|60.81/61.59|73.07/73.49|73.99/74.85|59.93/62.47|52.33/53.60|59.58/62.34|

</details>

<details><summary>D7. Natural answers on common examples for each comparison</summary>

Every entry reads left AUROC/AUPR → right AUROC/AUPR. Both prompts and all four methods must have scores for the same image and object. We allow differences in tokenization here. Across models, C and FP2 share 12,837 scorable observations. Restricting the fixed comparison to those observations gives −17.63 points, close to the full −17.61.

For all six LLaVA POPE and COCO contrasts, all three comparisons among C, Where and FP2 for LLaVA O365, and Qwen POPE C→Where, coverage is complete. Their matched numbers are exactly those in D6. The remaining 38 comparisons follow.

|Model and data|Contrast|Images|Present|Absent|InsLen|GLSIM|SVAR|LSS|
|---|---|---|---|---|---|---|---|---|
|LLaVA O365|C→Find|1000|999|998|72.05/72.86→61.01/59.16|66.55/66.81→68.60/66.81|60.70/60.51→58.24/56.51|74.07/77.27→75.58/76.92|
|LLaVA O365|Where→Find|1000|999|998|70.88/72.21→61.01/59.16|65.23/68.11→68.60/66.81|58.17/57.28→58.24/56.51|75.06/78.02→75.58/76.92|
|LLaVA O365|Find→FP2|1000|999|998|61.01/59.16→48.70/50.19|68.60/66.81→66.24/68.13|58.24/56.51→55.16/54.49|75.58/76.92→74.23/78.01|
|Qwen POPE|C→FP2|186|186|156|58.83/67.35→33.66/48.61|64.01/71.31→52.20/57.83|86.11/86.03→68.40/77.97|38.57/48.28→44.34/53.82|
|Qwen POPE|Where→FP2|186|186|156|49.33/59.41→33.66/48.61|44.03/50.05→52.20/57.83|84.19/88.40→68.40/77.97|41.61/51.28→44.34/53.82|
|Qwen POPE|C→Find|181|173|89|61.45/79.57→28.08/51.98|66.71/79.97→50.52/66.18|83.76/88.22→40.69/60.16|38.03/59.98→50.02/67.98|
|Qwen POPE|Where→Find|181|173|89|51.10/70.60→28.08/51.98|49.17/64.95→50.52/66.18|86.89/92.30→40.69/60.16|41.60/62.89→50.02/67.98|
|Qwen POPE|Find→FP2|181|173|85|27.81/52.95→35.44/61.02|48.69/66.30→57.18/71.81|39.22/60.50→71.72/86.63|49.34/68.48→45.05/66.53|
|Qwen COCO|C→Where|1000|993|999|73.51/78.28→68.37/72.49|74.26/78.23→57.12/62.12|91.33/89.98→93.21/92.63|34.54/42.57→40.05/47.96|
|Qwen COCO|C→FP2|1000|996|880|72.99/79.63→36.23/45.75|73.43/79.19→58.22/68.56|90.53/90.18→68.76/76.98|35.13/45.94→41.85/51.46|
|Qwen COCO|Where→FP2|999|990|879|70.14/75.61→36.23/45.66|59.03/66.17→58.25/68.55|93.11/92.95→68.66/76.82|40.30/51.06→41.62/51.10|
|Qwen COCO|C→Find|994|992|524|73.99/86.81→47.87/60.90|73.69/85.15→55.78/68.92|86.19/90.88→47.76/61.11|38.20/60.44→46.86/66.62|
|Qwen COCO|Where→Find|991|986|524|71.97/83.84→47.88/60.78|61.10/77.27→55.82/68.86|91.73/94.12→47.72/60.95|43.22/65.19→46.69/66.35|
|Qwen COCO|Find→FP2|994|991|499|47.34/61.63→43.12/62.00|54.10/69.04→63.73/80.46|46.85/61.65→71.93/84.48|47.07/67.61→45.36/66.98|
|Qwen O365|C→Where|1000|995|999|57.71/62.35→56.34/58.48|64.71/69.36→62.31/65.59|76.17/74.68→87.83/86.71|31.26/38.80→34.63/41.26|
|Qwen O365|C→FP2|1000|992|924|57.85/64.12→39.01/43.36|64.75/70.59→65.94/70.34|75.20/75.01→76.51/79.29|31.54/40.69→35.98/43.70|
|Qwen O365|Where→FP2|1000|989|923|57.62/61.29→38.94/43.27|62.92/67.48→65.88/70.29|87.60/87.02→76.44/79.38|34.70/43.05→35.88/43.62|
|Qwen O365|C→Find|982|953|563|59.90/74.04→50.63/60.29|68.23/80.40→61.85/69.40|69.58/78.06→50.61/61.93|32.38/52.13→42.69/59.78|
|Qwen O365|Where→Find|980|949|562|58.33/72.07→50.49/60.17|65.77/77.96→61.84/69.35|85.99/89.15→50.59/61.89|35.53/54.60→42.75/59.78|
|Qwen O365|Find→FP2|979|951|547|50.21/60.61→46.50/59.71|61.54/69.63→72.22/82.65|50.24/62.27→77.26/84.58|42.86/60.50→37.32/56.24|
|OV POPE|C→Where|185|184|185|89.43/88.92→84.66/86.33|90.21/90.77→94.73/94.71|70.76/73.89→86.80/83.56|86.72/87.35→90.86/91.23|
|OV POPE|C→FP2|185|183|185|89.41/88.88→81.66/80.57|90.21/90.76→92.43/92.02|70.62/73.66→73.79/69.67|86.72/87.32→84.36/86.09|
|OV POPE|Where→FP2|186|185|186|84.63/86.32→81.59/80.57|94.63/94.61→92.12/91.62|86.67/83.41→73.64/69.58|90.67/91.03→83.95/85.68|
|OV POPE|C→Find|185|181|183|89.42/88.81→88.44/88.61|90.15/90.69→92.74/92.51|70.63/73.81→89.02/87.09|86.60/87.21→88.11/89.37|
|OV POPE|Where→Find|186|183|184|84.83/86.33→88.41/88.59|94.52/94.46→92.57/92.35|86.72/83.31→88.82/86.91|90.50/90.82→87.88/89.15|
|OV POPE|Find→FP2|186|182|184|88.41/88.56→81.60/80.28|92.61/92.37→91.99/91.47|88.82/86.88→74.06/70.01|87.93/89.18→83.67/85.38|
|OV COCO|C→Where|999|994|996|90.43/90.17→88.90/88.80|89.26/89.41→94.53/94.45|72.18/71.74→83.49/80.33|86.65/86.79→90.83/91.47|
|OV COCO|C→FP2|999|993|993|90.60/90.87→77.78/79.46|89.33/89.51→89.81/90.73|72.29/71.85→75.20/72.61|86.73/86.90→85.37/86.28|
|OV COCO|Where→FP2|1000|998|997|89.05/89.49→77.61/79.32|94.46/94.40→89.63/90.61|83.54/80.40→75.14/72.59|90.75/91.44→85.23/86.19|
|OV COCO|C→Find|999|923|989|90.26/89.70→89.36/87.89|89.12/88.62→92.39/91.87|72.26/70.76→91.64/88.27|86.33/85.66→88.77/88.36|
|OV COCO|Where→Find|1000|928|993|88.48/88.05→89.32/87.86|94.39/93.93→92.31/91.81|83.61/79.54→91.62/88.26|90.41/90.60→88.64/88.30|
|OV COCO|Find→FP2|999|927|991|89.41/88.23→77.12/77.97|92.33/91.84→89.39/89.85|91.63/88.27→75.20/71.56|88.68/88.35→84.78/85.00|
|OV O365|C→Where|1000|988|989|74.09/75.89→73.76/74.88|75.10/74.90→79.72/78.57|69.17/67.32→64.66/63.60|74.09/74.08→77.49/77.39|
|OV O365|C→FP2|1000|988|989|74.09/75.89→68.53/71.99|75.10/74.90→74.91/74.65|69.17/67.32→60.96/61.67|74.09/74.08→73.19/73.62|
|OV O365|Where→FP2|1000|999|1000|73.37/74.61→68.52/71.92|79.62/78.48→74.65/74.33|64.45/63.37→60.78/61.55|77.37/77.29→73.06/73.47|
|OV O365|C→Find|996|955|963|74.35/75.88→75.68/76.34|74.86/74.59→75.52/73.50|69.64/67.80→71.24/65.12|73.84/73.80→74.59/73.00|
|OV O365|Where→Find|996|965|974|73.28/74.25→75.59/76.30|79.39/78.11→75.40/73.33|64.60/63.24→71.03/64.91|77.00/76.73→74.52/72.90|
|OV O365|Find→FP2|996|965|974|75.59/76.30→68.49/71.71|75.40/73.33→74.29/73.90|71.03/64.91→60.90/61.37|74.52/72.90→72.60/72.92|

</details>

<details><summary>D8. Does the object name or its position explain the effect?</summary>

**Comparisons within an object class.** We calculated fixed AUROC within each object name that had both present and absent examples. We weighted names equally within a combination and then averaged the combinations equally. This gives rare names as much weight as frequent ones. Each entry shows C → FP2. InsLen still fell in all nine combinations.

|Model and data|Names|InsLen|GLSIM|SVAR|LSS|
|---|---|---|---|---|---|
|LLaVA POPE|41|89.53→70.34|89.86→89.05|76.21→80.48|93.08→92.74|
|LLaVA COCO|41|76.75→64.51|75.19→79.23|58.36→69.30|81.84→85.48|
|LLaVA O365|69|71.52→61.63|65.64→66.53|56.42→61.16|70.53→72.00|
|Qwen POPE|41|69.65→44.09|58.56→52.15|74.70→78.47|36.27→38.50|
|Qwen COCO|41|75.73→39.82|63.66→70.48|71.28→75.79|41.14→40.49|
|Qwen O365|69|68.41→48.88|66.03→77.13|61.30→66.25|37.87→37.16|
|OV POPE|41|95.07→89.67|91.60→92.12|84.15→84.76|91.68→89.87|
|OV COCO|41|84.89→77.12|80.89→82.70|72.48→74.59|83.53→80.03|
|OV O365|69|72.98→70.86|68.89→70.56|67.19→60.50|68.08→67.74|
|Macro|—|78.28→62.99|73.37→75.55|69.12→72.37|67.11→67.11|

**Remove positions associated with the object.** In FP2, the position just before the second mention uniquely assigned the highest target probability in 11,994 of 13,116 cases (91.45%). We downweighted the name tokens and their predecessors before CAFe and CCS selection. Weight 1 leaves them unchanged and 0 excludes them. We selected the weight by mean C and Where validation AUROC using 64 images per dataset. All three models preferred 1, so their selected results equal the original fixed results. The last column shows the separate test of weight 0 on FP2. Its nine-combination mean change was 0.95 [−0.01, 1.98] points.

|Model|1|0.75|0.50|0.25|0|Selected|FP2 change at 0|
|---|---|---|---|---|---|---|---|
|LLaVA|67.00|65.29|64.83|64.83|64.83|1.0|7.63 [5.90, 9.41]|
|Qwen|63.13|62.11|60.51|57.93|49.69|1.0|−3.13 [−5.26, −0.91]|
|OV|79.97|76.19|73.60|73.37|73.37|1.0|−1.66 [−2.67, −0.63]|

Peak counts refer to the second mention before masking. The five prompt columns are masked InsLen AUROC/AUPR. The two ΔG columns show how much masking changed ΔG for C→Where and C′→Where′. The last two columns give masked FP2 AUROC and its change from unmasked FP2.

|Model and data|Peaks/total|C|Where|C′|Where′|Generic|ΔG change|ΔG′ change|FP2|FP2 change|
|---|---|---|---|---|---|---|---|---|---|---|
|LLaVA POPE|336/372|59.51/61.11|64.83/67.71|68.56/68.01|60.07/63.65|81.52/84.21|−0.46 [−2.65, 1.58]|−1.94 [−4.42, 0.38]|58.55|1.62 [−2.63, 5.89]|
|LLaVA COCO|1813/2000|66.91/69.35|71.32/76.81|67.57/72.29|72.95/76.96|84.96/87.23|−2.20 [−3.24, −1.16]|−0.08 [−1.36, 1.31]|58.73|12.56 [10.68, 14.34]|
|LLaVA O365|1784/2000|70.08/70.60|66.91/69.60|60.12/63.26|68.75/70.58|64.84/70.02|−1.46 [−2.25, −0.67]|1.12 [0.11, 2.07]|58.93|8.70 [6.86, 10.42]|
|Qwen POPE|335/372|44.55/48.37|37.91/42.98|35.33/40.85|29.47/37.22|85.41/87.94|10.39 [6.95, 13.87]|5.04 [1.25, 9.08]|43.46|−0.86 [−6.60, 4.89]|
|Qwen COCO|1768/2000|69.11/68.87|60.27/60.62|57.48/56.18|45.06/45.21|86.67/89.48|4.62 [3.13, 6.20]|−5.16 [−6.97, −3.28]|40.27|−1.34 [−3.54, 0.77]|
|Qwen O365|1760/2000|53.75/53.31|47.95/48.24|44.60/46.13|44.96/45.38|70.18/75.28|1.29 [−0.55, 3.06]|−0.81 [−2.77, 1.16]|36.65|−7.20 [−9.42, −4.86]|
|OV POPE|360/372|84.73/84.46|74.87/78.50|84.48/84.29|68.74/72.28|89.85/91.20|−4.86 [−7.23, −2.64]|−8.51 [−10.91, −6.37]|81.51|−3.23 [−5.68, −0.84]|
|OV COCO|1895/2000|84.92/85.44|80.19/80.92|85.53/86.46|74.10/76.83|85.90/88.42|−2.88 [−3.58, −2.13]|−7.09 [−8.19, −6.03]|80.05|0.03 [−1.13, 1.16]|
|OV O365|1943/2000|69.52/71.36|68.71/69.50|66.48/69.66|63.05/64.73|65.13/71.23|−1.94 [−2.63, −1.28]|−2.15 [−3.04, −1.25]|68.15|−1.77 [−3.15, −0.40]|

</details>

<details><summary>D9. Exchanging confidence terms while keeping the answer fixed</summary>

FP2←C means we kept FP2’s LSS, context similarity and selected positions and borrowed CAFe and IC from C for the identical image, object and answer tokens. We recovered context similarity as CCS divided by IC and checked that restoring the original terms reproduced InsLen. The final columns compare the reconstructed AUROC with each unmodified prompt.

|Recipient←donor|Recipient|Donor|After swap|Change vs recipient|Difference vs donor|
|---|---|---|---|---|---|
|FP2←C|57.53 [56.29, 58.74]|75.14 [73.72, 76.42]|75.05 [73.60, 76.33]|17.52 [16.19, 18.90]|−0.09 [−0.20, 0.02]|
|C←FP2|75.14 [73.72, 76.42]|57.53 [56.29, 58.74]|57.64 [56.40, 58.83]|−17.50 [−18.91, −16.19]|0.11 [−0.02, 0.24]|
|FP2←Where|57.53 [56.29, 58.74]|71.52 [70.13, 72.91]|71.58 [70.14, 72.97]|14.05 [12.49, 15.61]|0.06 [−0.07, 0.18]|
|Where←FP2|71.52 [70.13, 72.91]|57.53 [56.29, 58.74]|57.63 [56.39, 58.85]|−13.89 [−15.42, −12.34]|0.10 [−0.01, 0.23]|
|Please←Where|56.11 [54.89, 57.31]|71.52 [70.13, 72.91]|71.76 [70.36, 73.13]|15.65 [14.44, 16.80]|0.24 [0.13, 0.34]|
|Where←Please|71.52 [70.13, 72.91]|56.11 [54.89, 57.31]|55.88 [54.66, 57.09]|−15.64 [−16.81, −14.40]|−0.23 [−0.33, −0.12]|
|FP2←Generic|57.53 [56.29, 58.74]|79.39 [78.09, 80.69]|82.28 [81.08, 83.46]|24.75 [23.24, 26.33]|2.89 [2.57, 3.24]|
|C←Generic|75.14 [73.72, 76.42]|79.39 [78.09, 80.69]|82.46 [81.30, 83.65]|7.31 [6.14, 8.53]|3.07 [2.74, 3.43]|
|Where←Generic|71.52 [70.13, 72.91]|79.39 [78.09, 80.69]|82.24 [81.07, 83.44]|10.72 [9.48, 12.01]|2.85 [2.53, 3.19]|
|Please←Generic|56.11 [54.89, 57.31]|79.39 [78.09, 80.69]|82.52 [81.35, 83.71]|26.41 [24.86, 27.99]|3.14 [2.80, 3.50]|

|Model and data|FP2←C|C←FP2|FP2←Where|Where←FP2|Please←Where|Where←Please|FP2←Generic|C←Generic|Where←Generic|Please←Generic|
|---|---|---|---|---|---|---|---|---|---|---|
|LLaVA POPE|62.18|57.59|69.22|56.28|70.12|46.81|85.33|86.78|85.65|86.35|
|LLaVA COCO|75.43|44.56|83.35|43.56|82.72|57.66|89.98|89.65|88.88|90.03|
|LLaVA O365|71.82|48.96|70.79|48.83|70.90|60.13|73.64|72.89|72.36|74.40|
|Qwen POPE|64.97|44.23|47.90|44.57|47.88|22.11|85.30|85.26|85.36|85.24|
|Qwen COCO|83.41|41.40|69.88|41.89|69.85|38.38|86.64|86.62|86.69|86.66|
|Qwen O365|66.60|43.80|59.47|43.88|59.60|41.72|70.29|70.27|70.28|70.41|
|OV POPE|89.15|86.41|83.33|86.46|83.83|81.86|91.44|91.84|91.78|91.50|
|OV COCO|90.01|81.68|88.02|81.78|88.19|81.85|88.98|89.53|89.38|88.91|
|OV O365|71.91|70.14|72.23|71.46|72.74|72.43|68.89|69.27|69.74|69.22|

With Generic as the donor for both sides, the fixed C→FP2 change was −0.18 [−0.31, −0.06] points and Where→Please was 0.29 [0.17, 0.40]. FP2 improved in eight of nine combinations. OneVision on Objects365 lost 1.03 points. InsLen under the Generic prompt scored 79.39, so we also tested how much the original response still contributed.

</details>

<details><summary>D10. Early comparison of the two proposed variants on the discovery images</summary>

**V1** uses the Generic donor swap above. **V2** multiplies the original response’s LSS by Generic CAFe. Each requires an extra pass with the generic prompt. We tested whether V2 added value over Generic CAFe alone and over V1. On natural FP2 it scored 84.24 against 80.67 and 82.37. The gain over Generic CAFe came from LLaVA and OneVision. Qwen averaged −0.17 points.

For these comparisons both answers and the Generic reference had to use the same target token ID. This retained all 13,116 fixed observations and only 11,073 natural ones. Qwen lost the most examples. Each row compares methods on the same targets. The three Generic columns give InsLen, CLS and CAFe from the generic fixed-answer pass even on the natural subset. The arrows show C → FP2. All results are exploratory AUROCs.

|Response|Model and data|Present|Absent|Generic InsLen|Generic CLS|Generic CAFe|InsLen|GLSIM|SVAR|LSS|CLS|V1|V2|
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
|Fixed|LLaVA POPE|186|186|81.52|80.39|80.86|63.55→56.93|81.63→81.50|67.58→71.86|87.68→87.70|82.44→82.41|86.78→85.33|89.86→89.71|
|Fixed|LLaVA COCO|1000|1000|84.96|80.49|86.61|74.48→46.17|74.74→77.48|60.57→68.61|85.44→86.92|83.75→71.58|89.65→89.98|88.73→89.49|
|Fixed|LLaVA O365|1000|1000|64.84|60.99|66.57|70.73→50.22|62.01→63.37|58.08→61.96|71.46→72.11|72.30→62.29|72.89→73.64|73.09→73.44|
|Fixed|Qwen POPE|186|186|85.41|85.62|85.87|64.99→44.32|52.75→45.32|66.61→75.75|42.22→44.45|64.35→43.92|85.26→85.30|85.70→85.70|
|Fixed|Qwen COCO|1000|1000|86.67|87.01|87.17|83.39→41.61|64.72→55.72|75.75→74.82|38.87→39.17|83.13→40.42|86.62→86.64|87.08→87.09|
|Fixed|Qwen O365|1000|1000|70.18|71.35|71.84|66.57→43.85|60.19→61.69|68.41→67.15|37.17→37.74|66.25→43.10|70.27→70.29|71.52→71.54|
|Fixed|OV POPE|186|186|89.85|83.21|89.48|89.87→84.74|90.29→91.75|80.67→82.91|89.53→85.96|91.08→87.00|91.84→91.44|92.72→91.51|
|Fixed|OV COCO|1000|1000|85.90|77.21|86.85|90.60→80.03|88.46→89.87|75.31→76.81|88.64→86.72|90.58→85.34|89.53→88.98|91.51→90.26|
|Fixed|OV O365|1000|1000|65.13|59.78|66.05|72.10→69.92|73.31→75.32|70.18→66.43|74.05→73.61|74.77→74.42|69.27→68.89|75.94→75.37|
|Fixed|**Macro**|—|—|79.39|76.23|80.15|75.14→57.53|72.01→71.34|69.24→71.81|68.34→68.26|78.74→65.61|82.46→82.28|84.02→83.79|
|Natural|LLaVA POPE|178|183|81.57|80.34|81.23|64.60→54.48|86.84→75.12|72.50→59.31|88.92→88.75|84.45→82.71|87.55→84.93|90.81→90.62|
|Natural|LLaVA COCO|993|998|85.19|80.62|86.90|76.77→42.18|80.55→74.67|64.36→56.89|88.44→87.47|86.74→70.57|91.09→89.72|90.75→89.98|
|Natural|LLaVA O365|987|998|64.80|60.89|66.65|71.96→48.83|66.35→65.92|60.67→55.30|73.77→74.06|74.08→62.86|74.57→73.06|74.94→75.37|
|Natural|Qwen POPE|73|117|88.68|88.89|88.98|69.63→46.40|70.39→54.50|88.72→88.23|43.75→48.65|68.87→46.05|88.48→88.51|88.84→88.92|
|Natural|Qwen COCO|421|635|90.04|90.31|90.40|88.80→38.75|81.41→74.35|96.04→93.89|34.17→39.36|88.45→36.76|90.03→90.07|90.32→90.36|
|Natural|Qwen O365|579|722|65.94|67.47|68.11|65.88→41.48|63.82→66.80|80.09→81.08|31.60→33.99|65.42→40.64|66.10→66.14|67.63→67.70|
|Natural|OV POPE|173|179|90.38|83.89|90.33|89.81→81.67|90.04→92.09|70.37→73.63|86.56→83.77|89.51→85.04|92.44→91.76|92.15→90.59|
|Natural|OV COCO|977|990|86.63|77.88|87.61|90.78→77.75|89.44→89.84|72.59→75.07|86.83→85.36|89.79→84.33|90.45→89.31|91.79→89.72|
|Natural|OV O365|947|923|64.92|59.94|65.85|73.35→68.34|74.71→74.16|68.07→61.02|73.24→72.72|75.14→73.72|69.30→67.85|76.22→74.86|
|Natural|**Macro**|—|—|79.79|76.69|80.67|76.84→55.54|78.17→74.16|74.82→71.60|67.48→68.24|80.27→64.74|83.33→82.37|84.83→84.24|

Each change below is V2 minus the indicated reference in AUROC points. Wins count positive differences across the nine combinations.

|Response|Prompt|Reference|Mean change [95% CI]|Wins|LLaVA|Qwen|OV|
|---|---|---|---|---|---|---|---|
|Fixed|C|Generic CAFe|3.87 [3.18, 4.54]|6/9|5.88|-0.20|5.93|
|Fixed|C|V1|1.56 [1.09, 2.03]|8/9|0.79|0.72|3.18|
|Fixed|FP2|Generic CAFe|3.65 [2.96, 4.33]|6/9|6.20|-0.19|4.92|
|Fixed|FP2|V1|1.51 [1.04, 2.01]|7/9|1.23|0.70|2.61|
|Natural|C|Generic CAFe|4.15 [3.45, 4.87]|6/9|7.24|-0.23|5.46|
|Natural|C|V1|1.49 [1.03, 1.98]|7/9|1.10|0.73|2.66|
|Natural|FP2|Generic CAFe|3.56 [2.88, 4.25]|6/9|7.06|-0.17|3.80|
|Natural|FP2|V1|1.86 [1.31, 2.44]|8/9|2.75|0.75|2.08|

</details>

<a id="main"></a>

## E. Main evaluation on six questions

We developed V1 and V2 on the earlier data, then froze the questions, detector settings and scoring rules. For the new test we drew 1,000 MSCOCO images after excluding 14,828 COCO filenames from earlier experiments and POPE. The POPE and Objects365 results use the earlier images.

The reused cohort excludes validation filenames from the main reproduction and false-premise splits. It preserves the original pairs. MSCOCO absent targets are selected using object co-occurrence, so they are plausible but unannotated. The exact annotation rules vary by source.

| Source | From 9173 | From 9174 | New | Unique images in 9175 |
| --- | --- | --- | --- | --- |
| POPE-derived | 200 | 148 | 0 | 348 |
| Objects365 | 242 | 1,000 | 0 | 1,242 |
| MSCOCO | 248 | 1,000 | 1,000 | 2,248 |
| Total | 690 | 2,148 | 1,000 | 3,838 |

Each model has two targets per image and six questions per target. The full design has 7,676 pairs and 46,056 answer slots per model per mode. Both modes cover all 3,838 images.

<a id="questions"></a>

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

Intervals for 9175 are pointwise 95% paired bootstrap intervals from 2,000 draws. We resample images within each source cohort, keeping targets together and reusing the image draw across models, prompts and methods. We recompute minima in each draw. The intervals reflect image sampling with the models, prompts and generated answers held fixed. We report them separately for each comparison without a multiple-testing adjustment.

<details><summary>Scoring formulas, layer choices and decoding settings</summary>

We use the first token aligned to the target mention in the answer. The natural response can use another surface form. We query that actual token ID in the generic pass as well. This can make GenericCAFe vary across natural prompts, even for the same object. With fixed answers it has identical inputs across prompts, so its stability there follows by construction.

**L** is local visual similarity (LSS) between the target representation and selected image patches. Projecting each instruction position through the vocabulary head gives a probability for the target token. **A** is the highest such probability (CAFe) and **P** is the mean over the top m positions. **H** measures consistency between the answer state and the selected instruction states. **A₀** and **P₀** are obtained under the generic instruction for the same image. The similarities can still depend on the original question.

|Score|Computation|
|---|---|
|CLS|L × A|
|CCS|H × P|
|InsLen|w × CLS + (1 − w) × CCS|
|GenericCAFe|A₀|
|V1|w × L × A₀ + (1 − w) × H × P₀|
|V2|L × A₀|

V1 leaves the context positions from the original prompt in place and recovers H as CCS / P. The generic prompt supplies only the probabilities. All products and sums act on individual scores before computing AUROC. GLSIM combines global and local representational similarity. SVAR uses attention to the image.

|Model|InsLen layers|k|m|w|Image scale|GLSIM layers|k|w|SVAR indices|
|---|---|---|---|---|---|---|---|---|---|
|LLaVA|24 / 32 / 22|32|4|0.6|0.1|32 / 31|32|0.5|4–17|
|Qwen|35 / 35 / 35|16|4|0.4|1.0|36 / 34|16|0.7|4–17|
|OneVision|36 / 34 / -1|16|5|0.6|0.1|36 / 34|16|0.5|4–17|

InsLen layers are image / answer / instruction, and −1 means the last layer. GLSIM layers are image / answer. Here k counts image patches. We fixed the same settings for a given model across datasets and questions. InsLen uses bias 2 and instruction scale 0.1. LLaVA and OneVision use release-based settings. Qwen uses paper-equation InsLen and a caption-validation GLSIM configuration. The reproduction sweep in A serves a different purpose.

New natural generations use sampling at temperature 0.1 with a 96-token limit and a seed derived from the pair. Historical LLaVA generations can have a 512-token limit. For each generic pass we append one response token and read the probabilities at the instruction positions.

</details>

### Averages across six questions

Each cell gives **AUROC / AP**.

| Images | Answer | InsLen | CLS | LSS | GLSIM | SVAR | GenericCAFe | V1 | V2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| New MSCOCO · 1,000 | Fixed | 75.42 / 78.02 | 79.77 / 81.20 | 69.21 / 72.00 | 73.72 / 75.12 | 70.70 / 70.28 | 87.53 / 90.05 | 89.27 / 91.45 | 89.35 / 91.26 |
| New MSCOCO · 1,000 | Natural | 74.03 / 77.65 | 79.04 / 81.47 | 71.22 / 74.76 | 77.54 / 80.09 | 75.33 / 73.96 | 86.56 / 89.78 | 88.56 / 91.39 | 89.18 / 91.56 |
| Reused images · 2,838 | Fixed | 68.60 / 70.54 | 73.64 / 74.75 | 68.34 / 70.39 | 70.55 / 70.99 | 69.69 / 69.39 | 80.34 / 83.38 | 82.38 / 84.99 | 83.63 / 85.60 |
| Reused images · 2,838 | Natural | 67.20 / 70.38 | 72.98 / 75.35 | 69.28 / 72.41 | 73.89 / 75.62 | 72.39 / 71.52 | 79.56 / 83.45 | 81.83 / 85.22 | 83.62 / 86.27 |

### The proposal and the later stress test

ΔG = (InsLen − LSS) under the second prompt minus (InsLen − LSS) under C. A negative value means InsLen loses ground relative to LSS. It can occur even if both methods improve.

| Images | Answer | InsLen C→Where | InsLen C→FP2 | ΔG Where | ΔG FP2 |
| --- | --- | --- | --- | --- | --- |
| New MSCOCO · 1,000 | Fixed | −3.22 [−3.98, −2.47] | −26.62 [−28.01, −25.27] | −1.67 [−2.45, −0.90] | −26.50 [−27.90, −25.11] |
| New MSCOCO · 1,000 | Natural | −0.65 [−1.47, +0.11] | −27.48 [−29.11, −25.90] | −3.34 [−4.26, −2.52] | −29.46 [−31.11, −27.72] |
| Reused images · 2,838 | Fixed | −3.97 [−4.62, −3.32] | −17.81 [−18.76, −16.83] | −2.79 [−3.43, −2.14] | −17.77 [−18.71, −16.78] |
| Reused images · 2,838 | Natural | −1.34 [−1.99, −0.70] | −19.00 [−20.08, −17.91] | −3.61 [−4.36, −2.90] | −20.11 [−21.27, −18.94] |

### New MSCOCO

<details><summary>New MSCOCO · fixed answers · 1,000 images · AUROC / AP and lowest prompts</summary>

**Each score is AUROC / AP.** Macro gives equal weight to each model–dataset combination.

|Model · source|View|InsLen|CLS|LSS|GLSIM|SVAR|GenericCAFe|V1|V2|
|---|---|---|---|---|---|---|---|---|---|
|Macro|C|83.70 / 85.21|86.45 / 87.67|69.86 / 72.42|76.83 / 78.34|70.42 / 70.80|87.53 / 90.05|89.39 / 91.53|89.68 / 91.46|
|Macro|Neutral|76.84 / 80.32|83.11 / 84.72|68.12 / 70.98|77.70 / 79.27|63.53 / 63.48|87.53 / 90.05|89.21 / 91.43|89.01 / 90.98|
|Macro|Where|80.48 / 82.79|81.51 / 83.60|68.30 / 71.02|74.55 / 78.14|71.84 / 70.74|87.53 / 90.05|89.11 / 91.33|89.38 / 91.26|
|Macro|Find|69.80 / 71.40|76.22 / 76.86|70.23 / 73.10|72.39 / 71.30|71.65 / 70.40|87.53 / 90.05|89.30 / 91.49|89.30 / 91.22|
|Macro|FP2|57.08 / 61.57|66.02 / 66.91|69.74 / 72.46|75.02 / 74.39|74.01 / 72.58|87.53 / 90.05|89.35 / 91.50|89.57 / 91.46|
|Macro|Activity/attribute|84.61 / 86.82|85.29 / 87.46|69.00 / 72.03|65.82 / 69.29|72.76 / 73.66|87.53 / 90.05|89.27 / 91.43|89.14 / 91.16|
|Macro|Mean|75.42 / 78.02|79.77 / 81.20|69.21 / 72.00|73.72 / 75.12|70.70 / 70.28|87.53 / 90.05|89.27 / 91.45|89.35 / 91.26|
|Macro|Worst|56.97 / 61.57|66.02 / 66.91|67.31 / 70.11|65.82 / 68.41|63.53 / 62.77|87.53 / 90.05|88.98 / 91.24|88.89 / 90.85|
|LLaVA · MSCOCO|C|74.54 / 76.88|83.04 / 84.09|84.13 / 83.96|74.51 / 75.84|59.64 / 59.21|86.22 / 89.08|89.60 / 90.76|88.10 / 89.36|
|LLaVA · MSCOCO|Neutral|69.96 / 76.14|81.87 / 83.28|82.74 / 82.89|69.67 / 72.63|50.99 / 50.34|86.22 / 89.08|89.42 / 90.66|87.22 / 88.67|
|LLaVA · MSCOCO|Where|80.84 / 83.38|83.21 / 85.13|82.67 / 82.55|66.36 / 69.10|64.60 / 63.96|86.22 / 89.08|88.80 / 90.13|87.25 / 88.70|
|LLaVA · MSCOCO|Find|59.44 / 63.88|80.36 / 81.06|84.83 / 84.88|66.05 / 64.30|67.67 / 66.56|86.22 / 89.08|89.59 / 90.78|88.40 / 89.75|
|LLaVA · MSCOCO|FP2|46.68 / 54.84|70.81 / 70.65|85.51 / 85.56|77.33 / 77.90|68.74 / 66.68|86.22 / 89.08|89.88 / 90.88|88.85 / 90.13|
|LLaVA · MSCOCO|Activity/attribute|83.79 / 85.53|86.50 / 88.05|83.01 / 83.21|63.53 / 66.95|65.53 / 64.66|86.22 / 89.08|89.57 / 90.55|87.45 / 88.99|
|LLaVA · MSCOCO|Mean|69.21 / 73.44|80.96 / 82.04|83.82 / 83.84|69.58 / 71.12|62.86 / 61.90|86.22 / 89.08|89.48 / 90.63|87.88 / 89.27|
|LLaVA · MSCOCO|Worst|46.68 / 54.84|70.81 / 70.65|82.67 / 82.55|63.53 / 64.30|50.99 / 50.34|86.22 / 89.08|88.80 / 90.13|87.22 / 88.67|
|Qwen · MSCOCO|C|85.95 / 87.93|85.65 / 87.54|37.13 / 44.65|67.79 / 70.82|76.25 / 78.12|89.19 / 92.11|88.68 / 91.89|89.04 / 92.05|
|Qwen · MSCOCO|Neutral|79.98 / 82.17|79.75 / 82.06|35.50 / 43.22|74.14 / 76.04|70.16 / 70.36|89.19 / 92.11|88.76 / 91.93|89.04 / 92.04|
|Qwen · MSCOCO|Where|71.51 / 75.26|70.70 / 74.06|33.44 / 41.29|64.76 / 73.11|73.62 / 71.71|89.19 / 92.11|88.76 / 91.94|89.02 / 92.03|
|Qwen · MSCOCO|Find|60.08 / 60.94|59.84 / 60.25|40.04 / 47.93|61.59 / 60.05|70.51 / 68.23|89.19 / 92.11|88.76 / 91.95|89.08 / 92.07|
|Qwen · MSCOCO|FP2|43.64 / 47.44|42.20 / 44.18|37.51 / 44.96|57.78 / 54.79|75.89 / 74.67|89.19 / 92.11|88.73 / 91.92|89.06 / 92.06|
|Qwen · MSCOCO|Activity/attribute|79.65 / 83.24|79.03 / 82.32|36.78 / 44.93|46.78 / 54.55|76.11 / 77.68|89.19 / 92.11|88.77 / 91.95|89.05 / 92.05|
|Qwen · MSCOCO|Mean|70.13 / 72.83|69.53 / 71.74|36.73 / 44.50|62.14 / 64.89|73.76 / 73.46|89.19 / 92.11|88.74 / 91.93|89.05 / 92.05|
|Qwen · MSCOCO|Worst|43.64 / 47.44|42.20 / 44.18|33.44 / 41.29|46.78 / 54.55|70.16 / 68.23|89.19 / 92.11|88.68 / 91.89|89.02 / 92.03|
|OneVision · MSCOCO|C|90.61 / 90.83|90.65 / 91.37|88.32 / 88.65|88.19 / 88.37|75.36 / 75.06|87.20 / 88.96|89.89 / 91.95|91.91 / 92.97|
|OneVision · MSCOCO|Neutral|80.59 / 82.64|87.70 / 88.83|86.11 / 86.84|89.30 / 89.13|69.43 / 69.75|87.20 / 88.96|89.46 / 91.71|90.78 / 92.24|
|OneVision · MSCOCO|Where|89.08 / 89.73|90.63 / 91.60|88.81 / 89.22|92.52 / 92.20|77.29 / 76.54|87.20 / 88.96|89.77 / 91.92|91.89 / 93.04|
|OneVision · MSCOCO|Find|89.88 / 89.39|88.46 / 89.26|85.82 / 86.49|89.53 / 89.56|76.76 / 76.40|87.20 / 88.96|89.54 / 91.73|90.43 / 91.84|
|OneVision · MSCOCO|FP2|80.93 / 82.43|85.05 / 85.89|86.20 / 86.86|89.95 / 90.47|77.39 / 76.39|87.20 / 88.96|89.45 / 91.70|90.80 / 92.19|
|OneVision · MSCOCO|Activity/attribute|90.38 / 91.70|90.35 / 92.03|87.21 / 87.94|87.14 / 86.37|76.63 / 78.63|87.20 / 88.96|89.47 / 91.78|90.92 / 92.45|
|OneVision · MSCOCO|Mean|86.91 / 87.79|88.81 / 89.83|87.08 / 87.67|89.44 / 89.35|75.48 / 75.46|87.20 / 88.96|89.60 / 91.80|91.12 / 92.46|
|OneVision · MSCOCO|Worst|80.59 / 82.43|85.05 / 85.89|85.82 / 86.49|87.14 / 86.37|69.43 / 69.75|87.20 / 88.96|89.45 / 91.70|90.43 / 91.84|

Lowest AUROC prompt for each method. “All” means that all six tie exactly.

|Model · source|InsLen|CLS|LSS|GLSIM|SVAR|GenericCAFe|V1|V2|
|---|---|---|---|---|---|---|---|---|
|LLaVA · MSCOCO|FP2|FP2|Where|Activity/attribute|Neutral|All|Where|Neutral|
|Qwen · MSCOCO|FP2|FP2|Where|Activity/attribute|Neutral|All|C|Where|
|OneVision · MSCOCO|Neutral|FP2|Find|Activity/attribute|Neutral|All|FP2|Find|

</details>

<details><summary>New MSCOCO · fixed answers · 1,000 images · coverage and paired prompt changes</summary>

Every fixed question has a score for both targets on every image. The paired endpoints are the ordinary AUROCs above.

Changes from C in pp with 95% intervals. Negative means the score separates the two classes less well. ΔG subtracts the LSS change from the InsLen change.

|Model · source|Change|InsLen|CLS|LSS|GLSIM|SVAR|GenericCAFe|V1|V2|ΔG|
|---|---|---|---|---|---|---|---|---|---|---|
|Macro|C→Where|−3.22 [−3.98, −2.47]|−4.94 [−5.62, −4.29]|−1.56 [−1.79, −1.34]|−2.29 [−3.04, −1.53]|+1.42 [+0.54, +2.26]|0.00 [0.00, 0.00]|−0.28 [−0.36, −0.20]|−0.30 [−0.42, −0.19]|−1.67 [−2.45, −0.90]|
|Macro|C→FP2|−26.62 [−28.01, −25.27]|−20.43 [−21.53, −19.33]|−0.12 [−0.34, +0.10]|−1.81 [−2.49, −1.16]|+3.59 [+2.45, +4.68]|0.00 [0.00, 0.00]|−0.03 [−0.14, +0.06]|−0.12 [−0.23, 0.00]|−26.50 [−27.90, −25.11]|
|LLaVA · MSCOCO|C→Where|+6.30 [+5.09, +7.60]|+0.17 [−0.47, +0.81]|−1.47 [−1.80, −1.15]|−8.16 [−9.16, −7.22]|+4.96 [+4.17, +5.78]|0.00 [0.00, 0.00]|−0.80 [−1.03, −0.57]|−0.85 [−1.09, −0.63]|+7.77 [+6.53, +9.09]|
|LLaVA · MSCOCO|C→FP2|−27.86 [−30.03, −25.73]|−12.22 [−13.95, −10.59]|+1.38 [+1.09, +1.71]|+2.82 [+1.85, +3.81]|+9.10 [+8.08, +10.11]|0.00 [0.00, 0.00]|+0.29 [0.00, +0.58]|+0.75 [+0.53, +1.00]|−29.24 [−31.41, −27.14]|
|Qwen · MSCOCO|C→Where|−14.44 [−16.43, −12.55]|−14.96 [−17.01, −13.03]|−3.69 [−4.07, −3.33]|−3.03 [−5.01, −1.07]|−2.63 [−4.52, −0.82]|0.00 [0.00, 0.00]|+0.08 [+0.05, +0.11]|−0.03 [−0.04, −0.02]|−10.75 [−12.68, −8.83]|
|Qwen · MSCOCO|C→FP2|−42.31 [−44.56, −40.05]|−43.45 [−45.79, −41.10]|+0.38 [+0.01, +0.75]|−10.01 [−11.98, −8.05]|−0.36 [−2.03, +1.36]|0.00 [0.00, 0.00]|+0.05 [+0.02, +0.08]|+0.01 [0.00, +0.03]|−42.69 [−44.95, −40.38]|
|OneVision · MSCOCO|C→Where|−1.53 [−2.48, −0.61]|−0.02 [−0.56, +0.50]|+0.49 [+0.03, +0.90]|+4.32 [+3.66, +5.03]|+1.93 [+0.92, +2.95]|0.00 [0.00, 0.00]|−0.12 [−0.19, −0.04]|−0.01 [−0.25, +0.21]|−2.02 [−3.02, −1.01]|
|OneVision · MSCOCO|C→FP2|−9.68 [−11.19, −8.23]|−5.60 [−6.49, −4.73]|−2.12 [−2.58, −1.69]|+1.75 [+1.27, +2.28]|+2.03 [+0.55, +3.42]|0.00 [0.00, 0.00]|−0.44 [−0.54, −0.34]|−1.11 [−1.38, −0.85]|−7.56 [−9.09, −6.06]|

</details>

<details><summary>New MSCOCO · fixed answers · 1,000 images · V2 minus each alternative in AUROC points, 95% intervals</summary>

|Model · source|View|vs InsLen|vs CLS|vs LSS|vs GLSIM|vs SVAR|vs GenericCAFe|vs V1|
|---|---|---|---|---|---|---|---|---|
|Macro|C|+5.98 [+5.02, +7.05]|+3.23 [+2.52, +3.97]|+19.82 [+18.85, +20.82]|+12.85 [+11.86, +13.84]|+19.27 [+17.88, +20.61]|+2.15 [+1.42, +2.84]|+0.29 [−0.18, +0.76]|
|Macro|Neutral|+12.17 [+11.09, +13.29]|+5.90 [+5.16, +6.67]|+20.89 [+19.88, +21.91]|+11.31 [+10.21, +12.44]|+25.48 [+24.10, +26.90]|+1.48 [+0.75, +2.17]|−0.20 [−0.70, +0.30]|
|Macro|Where|+8.91 [+7.85, +10.01]|+7.87 [+7.02, +8.82]|+21.08 [+20.11, +22.09]|+14.84 [+13.61, +16.14]|+17.55 [+16.20, +18.97]|+1.85 [+1.14, +2.55]|+0.27 [−0.19, +0.75]|
|Macro|Find|+19.50 [+18.09, +20.96]|+13.08 [+12.05, +14.14]|+19.08 [+18.05, +20.10]|+16.92 [+15.72, +18.10]|+17.66 [+16.35, +18.98]|+1.77 [+1.06, +2.44]|0.00 [−0.46, +0.47]|
|Macro|FP2|+32.49 [+31.03, +33.87]|+23.55 [+22.42, +24.64]|+19.83 [+18.82, +20.84]|+14.55 [+13.38, +15.73]|+15.56 [+14.18, +16.99]|+2.03 [+1.33, +2.71]|+0.21 [−0.23, +0.68]|
|Macro|Activity/attribute|+4.54 [+3.50, +5.59]|+3.85 [+3.03, +4.67]|+20.15 [+19.11, +21.18]|+23.32 [+22.09, +24.59]|+16.39 [+15.07, +17.81]|+1.61 [+0.93, +2.31]|−0.12 [−0.58, +0.33]|
|Macro|Mean|+13.93 [+13.09, +14.86]|+9.58 [+8.93, +10.25]|+20.14 [+19.14, +21.14]|+15.63 [+14.60, +16.68]|+18.65 [+17.42, +19.91]|+1.81 [+1.11, +2.50]|+0.08 [−0.38, +0.55]|
|Macro|Worst|+31.92 [+30.61, +33.34]|+22.87 [+21.73, +23.94]|+21.58 [+20.59, +22.58]|+23.07 [+21.82, +24.32]|+25.36 [+24.01, +26.85]|+1.35 [+0.62, +2.03]|−0.09 [−0.57, +0.39]|
|LLaVA · MSCOCO|C|+13.56 [+11.75, +15.38]|+5.06 [+4.21, +5.94]|+3.96 [+3.42, +4.56]|+13.58 [+11.98, +15.14]|+28.46 [+26.80, +30.12]|+1.88 [+0.32, +3.38]|−1.50 [−2.44, −0.64]|
|LLaVA · MSCOCO|Neutral|+17.26 [+15.35, +19.24]|+5.35 [+4.61, +6.14]|+4.47 [+3.91, +5.09]|+17.54 [+15.75, +19.31]|+36.23 [+34.38, +38.06]|+1.00 [−0.60, +2.51]|−2.21 [−3.25, −1.27]|
|LLaVA · MSCOCO|Where|+6.40 [+5.05, +7.74]|+4.04 [+3.38, +4.72]|+4.58 [+4.00, +5.24]|+20.89 [+19.09, +22.79]|+22.65 [+20.99, +24.27]|+1.03 [−0.50, +2.57]|−1.55 [−2.52, −0.67]|
|LLaVA · MSCOCO|Find|+28.96 [+26.54, +31.38]|+8.04 [+6.98, +9.15]|+3.57 [+3.05, +4.14]|+22.35 [+20.46, +24.26]|+20.73 [+19.12, +22.27]|+2.18 [+0.72, +3.66]|−1.20 [−2.09, −0.31]|
|LLaVA · MSCOCO|FP2|+42.17 [+39.95, +44.36]|+18.03 [+16.61, +19.48]|+3.33 [+2.83, +3.90]|+11.52 [+9.93, +13.04]|+20.11 [+18.43, +21.76]|+2.63 [+1.16, +4.09]|−1.04 [−1.95, −0.19]|
|LLaVA · MSCOCO|Activity/attribute|+3.67 [+2.20, +5.18]|+0.96 [+0.37, +1.58]|+4.44 [+3.89, +5.09]|+23.92 [+21.86, +26.02]|+21.92 [+20.18, +23.66]|+1.24 [−0.26, +2.73]|−2.12 [−2.99, −1.27]|
|LLaVA · MSCOCO|Mean|+18.67 [+17.15, +20.24]|+6.91 [+6.23, +7.66]|+4.06 [+3.52, +4.65]|+18.30 [+16.72, +19.90]|+25.01 [+23.52, +26.51]|+1.66 [+0.16, +3.16]|−1.60 [−2.51, −0.75]|
|LLaVA · MSCOCO|Worst|+40.54 [+38.27, +42.61]|+16.40 [+14.90, +17.82]|+4.55 [+3.99, +5.19]|+23.68 [+21.53, +25.75]|+36.23 [+34.32, +38.02]|+1.00 [−0.61, +2.48]|−1.58 [−2.62, −0.72]|
|Qwen · MSCOCO|C|+3.09 [+1.55, +4.64]|+3.39 [+1.82, +4.95]|+51.91 [+49.28, +54.43]|+21.25 [+19.08, +23.42]|+12.79 [+10.57, +15.05]|−0.15 [−0.21, −0.08]|+0.36 [+0.17, +0.56]|
|Qwen · MSCOCO|Neutral|+9.06 [+7.41, +10.76]|+9.29 [+7.61, +11.02]|+53.54 [+50.89, +56.10]|+14.90 [+12.73, +17.24]|+18.88 [+16.59, +21.21]|−0.15 [−0.22, −0.09]|+0.28 [+0.09, +0.48]|
|Qwen · MSCOCO|Where|+17.51 [+15.35, +19.73]|+18.32 [+16.08, +20.58]|+55.58 [+53.00, +58.16]|+24.26 [+21.61, +27.06]|+15.39 [+13.37, +17.46]|−0.17 [−0.24, −0.11]|+0.26 [+0.07, +0.45]|
|Qwen · MSCOCO|Find|+29.00 [+26.70, +31.38]|+29.24 [+26.87, +31.66]|+49.04 [+46.38, +51.68]|+27.50 [+24.94, +30.23]|+18.57 [+16.61, +20.57]|−0.11 [−0.18, −0.04]|+0.32 [+0.13, +0.52]|
|Qwen · MSCOCO|FP2|+45.42 [+42.99, +47.70]|+46.86 [+44.45, +49.24]|+51.55 [+48.91, +54.13]|+31.28 [+28.48, +34.31]|+13.16 [+11.18, +15.12]|−0.13 [−0.20, −0.06]|+0.33 [+0.14, +0.53]|
|Qwen · MSCOCO|Activity/attribute|+9.41 [+7.48, +11.21]|+10.03 [+8.07, +11.90]|+52.27 [+49.56, +54.87]|+42.27 [+39.85, +44.68]|+12.94 [+10.96, +15.08]|−0.13 [−0.21, −0.07]|+0.28 [+0.09, +0.48]|
|Qwen · MSCOCO|Mean|+18.91 [+17.54, +20.38]|+19.52 [+18.10, +21.00]|+52.32 [+49.66, +54.86]|+26.91 [+24.82, +29.28]|+15.29 [+13.40, +17.14]|−0.14 [−0.21, −0.07]|+0.31 [+0.11, +0.50]|
|Qwen · MSCOCO|Worst|+45.38 [+42.94, +47.66]|+46.82 [+44.41, +49.21]|+55.58 [+53.00, +58.16]|+42.23 [+39.82, +44.64]|+18.85 [+17.01, +21.19]|−0.17 [−0.24, −0.11]|+0.34 [+0.14, +0.53]|
|OneVision · MSCOCO|C|+1.30 [+0.27, +2.39]|+1.25 [+0.64, +1.89]|+3.59 [+2.77, +4.43]|+3.71 [+2.74, +4.73]|+16.55 [+14.74, +18.28]|+4.71 [+3.65, +5.77]|+2.02 [+1.19, +2.86]|
|OneVision · MSCOCO|Neutral|+10.18 [+8.54, +11.84]|+3.07 [+2.24, +3.92]|+4.67 [+3.74, +5.66]|+1.48 [+0.50, +2.47]|+21.34 [+19.33, +23.28]|+3.58 [+2.56, +4.61]|+1.32 [+0.46, +2.17]|
|OneVision · MSCOCO|Where|+2.82 [+1.77, +3.90]|+1.26 [+0.58, +2.00]|+3.09 [+2.28, +3.95]|−0.63 [−1.44, +0.16]|+14.60 [+12.89, +16.32]|+4.69 [+3.67, +5.77]|+2.12 [+1.30, +3.00]|
|OneVision · MSCOCO|Find|+0.55 [−0.66, +1.87]|+1.97 [+1.11, +2.91]|+4.61 [+3.73, +5.52]|+0.90 [+0.04, +1.78]|+13.67 [+11.96, +15.38]|+3.23 [+2.16, +4.33]|+0.89 [−0.01, +1.79]|
|OneVision · MSCOCO|FP2|+9.87 [+8.25, +11.46]|+5.75 [+4.72, +6.81]|+4.60 [+3.69, +5.55]|+0.85 [+0.03, +1.69]|+13.41 [+11.59, +15.27]|+3.60 [+2.52, +4.69]|+1.35 [+0.47, +2.24]|
|OneVision · MSCOCO|Activity/attribute|+0.54 [−0.54, +1.60]|+0.57 [−0.13, +1.31]|+3.72 [+2.87, +4.61]|+3.78 [+2.72, +4.87]|+14.29 [+12.67, +16.15]|+3.72 [+2.70, +4.78]|+1.46 [+0.61, +2.34]|
|OneVision · MSCOCO|Mean|+4.21 [+3.30, +5.13]|+2.31 [+1.70, +2.97]|+4.05 [+3.19, +4.93]|+1.68 [+0.85, +2.54]|+15.64 [+14.08, +17.24]|+3.92 [+2.90, +4.98]|+1.53 [+0.70, +2.38]|
|OneVision · MSCOCO|Worst|+9.84 [+8.46, +11.57]|+5.38 [+4.34, +6.45]|+4.61 [+3.74, +5.55]|+3.29 [+2.13, +4.43]|+20.99 [+18.95, +22.92]|+3.23 [+2.16, +4.32]|+0.98 [+0.09, +1.92]|

</details>

<details><summary>New MSCOCO · natural answers · 1,000 images · AUROC / AP and lowest prompts</summary>

**Each score is AUROC / AP.** Macro gives equal weight to each model–dataset combination.

|Model · source|View|InsLen|CLS|LSS|GLSIM|SVAR|GenericCAFe|V1|V2|
|---|---|---|---|---|---|---|---|---|---|
|Macro|C|80.94 / 83.25|83.37 / 85.39|68.64 / 71.40|82.32 / 83.13|75.33 / 74.11|87.97 / 90.42|90.16 / 92.11|90.43 / 91.96|
|Macro|Neutral|78.55 / 82.60|85.53 / 87.69|72.24 / 76.37|89.96 / 90.56|87.20 / 83.96|87.90 / 90.63|90.75 / 92.92|92.16 / 93.75|
|Macro|Where|80.33 / 82.73|82.12 / 84.23|71.32 / 74.32|72.40 / 75.76|78.62 / 76.47|87.75 / 90.24|89.46 / 91.67|90.35 / 92.06|
|Macro|Find|66.23 / 70.73|73.83 / 77.46|74.28 / 79.76|74.90 / 77.86|67.78 / 69.26|82.90 / 88.28|85.03 / 89.95|85.64 / 90.07|
|Macro|FP2|53.44 / 59.85|63.95 / 66.55|70.68 / 74.10|74.97 / 79.20|67.55 / 68.41|84.94 / 88.74|86.32 / 89.93|86.70 / 89.96|
|Macro|Activity/attribute|84.66 / 86.76|85.43 / 87.49|70.14 / 72.59|70.70 / 74.03|75.50 / 71.54|87.90 / 90.35|89.63 / 91.77|89.77 / 91.58|
|Macro|Mean|74.03 / 77.65|79.04 / 81.47|71.22 / 74.76|77.54 / 80.09|75.33 / 73.96|86.56 / 89.78|88.56 / 91.39|89.18 / 91.56|
|Macro|Worst|53.44 / 59.85|63.95 / 66.55|67.74 / 70.85|69.07 / 72.50|58.47 / 61.54|82.88 / 88.27|84.66 / 89.72|84.80 / 89.62|
|LLaVA · MSCOCO|C|76.58 / 78.28|85.67 / 86.18|86.91 / 86.72|79.39 / 79.10|62.93 / 61.59|86.41 / 89.19|90.79 / 91.68|89.91 / 90.80|
|LLaVA · MSCOCO|Neutral|74.85 / 79.02|87.71 / 87.59|88.60 / 87.61|85.14 / 83.37|75.97 / 68.18|86.41 / 89.19|91.57 / 92.22|91.16 / 91.54|
|LLaVA · MSCOCO|Where|82.37 / 84.54|86.38 / 88.00|86.05 / 86.42|64.14 / 68.92|59.67 / 58.27|86.40 / 89.18|89.38 / 90.72|89.39 / 90.50|
|LLaVA · MSCOCO|Find|59.92 / 62.54|83.44 / 82.72|88.43 / 87.66|76.67 / 73.13|65.90 / 62.76|86.41 / 89.19|90.49 / 91.40|90.87 / 91.44|
|LLaVA · MSCOCO|FP2|42.86 / 51.61|69.81 / 69.81|86.37 / 86.83|73.79 / 76.14|57.64 / 55.67|86.41 / 89.19|89.43 / 90.75|89.46 / 90.74|
|LLaVA · MSCOCO|Activity/attribute|85.07 / 86.29|88.43 / 89.35|85.63 / 85.37|69.04 / 73.53|57.18 / 57.52|86.34 / 89.16|90.01 / 91.03|89.16 / 90.11|
|LLaVA · MSCOCO|Mean|70.27 / 73.71|83.57 / 83.94|87.00 / 86.77|74.69 / 75.70|63.21 / 60.66|86.40 / 89.18|90.28 / 91.30|89.99 / 90.86|
|LLaVA · MSCOCO|Worst|42.86 / 51.61|69.81 / 69.81|85.63 / 85.37|64.14 / 68.92|57.18 / 55.67|86.34 / 89.16|89.38 / 90.72|89.16 / 90.11|
|Qwen · MSCOCO|C|76.15 / 81.02|75.60 / 80.29|33.49 / 41.53|78.82 / 81.59|91.48 / 89.64|90.24 / 92.96|89.73 / 92.69|90.08 / 92.89|
|Qwen · MSCOCO|Neutral|73.40 / 79.84|73.45 / 79.82|32.89 / 46.14|89.12 / 92.51|92.20 / 92.45|89.90 / 93.58|89.37 / 93.32|89.73 / 93.51|
|Qwen · MSCOCO|Where|69.53 / 73.84|68.63 / 72.46|38.03 / 46.18|59.45 / 65.05|93.43 / 91.67|89.47 / 92.43|89.15 / 92.31|89.34 / 92.39|
|Qwen · MSCOCO|Find|48.89 / 60.93|48.72 / 60.81|47.26 / 65.99|56.93 / 70.93|46.64 / 59.66|75.49 / 87.45|75.40 / 87.35|75.43 / 87.46|
|Qwen · MSCOCO|FP2|39.13 / 47.26|38.09 / 44.62|40.96 / 49.75|61.44 / 71.16|71.10 / 79.84|80.96 / 87.88|80.25 / 87.49|80.82 / 87.80|
|Qwen · MSCOCO|Activity/attribute|78.69 / 82.40|78.00 / 81.45|38.03 / 45.39|56.89 / 62.93|91.15 / 87.82|89.83 / 92.66|89.34 / 92.42|89.68 / 92.59|
|Qwen · MSCOCO|Mean|64.30 / 70.88|63.75 / 69.91|38.44 / 49.16|67.11 / 74.03|81.00 / 83.51|85.98 / 91.16|85.54 / 90.93|85.85 / 91.11|
|Qwen · MSCOCO|Worst|39.13 / 47.26|38.09 / 44.62|32.89 / 41.53|56.89 / 62.93|46.64 / 59.66|75.49 / 87.45|75.40 / 87.35|75.43 / 87.46|
|OneVision · MSCOCO|C|90.10 / 90.45|88.83 / 89.69|85.53 / 85.96|88.76 / 88.70|71.58 / 71.11|87.26 / 89.13|89.97 / 91.97|91.32 / 92.19|
|OneVision · MSCOCO|Neutral|87.40 / 88.94|95.42 / 95.66|95.24 / 95.37|95.62 / 95.80|93.44 / 91.25|87.40 / 89.12|91.32 / 93.21|95.60 / 96.21|
|OneVision · MSCOCO|Where|89.11 / 89.80|91.35 / 92.23|89.89 / 90.36|93.62 / 93.32|82.77 / 79.49|87.37 / 89.10|89.86 / 91.98|92.31 / 93.30|
|OneVision · MSCOCO|Find|89.88 / 88.73|89.33 / 88.86|87.15 / 85.63|91.09 / 89.52|90.78 / 85.35|86.81 / 88.21|89.19 / 91.10|90.64 / 91.29|
|OneVision · MSCOCO|FP2|78.34 / 80.70|83.96 / 85.22|84.71 / 85.73|89.69 / 90.30|73.91 / 69.74|87.44 / 89.16|89.28 / 91.54|89.83 / 91.35|
|OneVision · MSCOCO|Activity/attribute|90.23 / 91.60|89.87 / 91.67|86.76 / 87.01|86.17 / 85.63|78.18 / 69.28|87.54 / 89.24|89.55 / 91.85|90.48 / 92.04|
|OneVision · MSCOCO|Mean|87.51 / 88.37|89.79 / 90.56|88.21 / 88.34|90.82 / 90.55|81.78 / 77.70|87.30 / 88.99|89.86 / 91.94|91.69 / 92.73|
|OneVision · MSCOCO|Worst|78.34 / 80.70|83.96 / 85.22|84.71 / 85.63|86.17 / 85.63|71.58 / 69.28|86.81 / 88.21|89.19 / 91.10|89.83 / 91.29|

Lowest AUROC prompt for each method. “All” means that all six tie exactly.

|Model · source|InsLen|CLS|LSS|GLSIM|SVAR|GenericCAFe|V1|V2|
|---|---|---|---|---|---|---|---|---|
|LLaVA · MSCOCO|FP2|FP2|Activity/attribute|Where|Activity/attribute|Activity/attribute|Where|Activity/attribute|
|Qwen · MSCOCO|FP2|FP2|Neutral|Activity/attribute|Find|Find|Find|Find|
|OneVision · MSCOCO|FP2|FP2|FP2|Activity/attribute|C|Find|Find|FP2|

</details>

<details><summary>New MSCOCO · natural answers · 1,000 images · coverage and paired prompt changes</summary>

The denominator for each class is the image count. A question with no scorable target still counts toward the denominator.

|Model · source|Question|Images eligible|Images scored|Pairs scored|Present|Absent|Present %|Absent %|
|---|---|---|---|---|---|---|---|---|
|LLaVA · MSCOCO|C|1000|1000|2000|1000|1000|100.00|100.00|
|LLaVA · MSCOCO|Neutral|1000|1000|2000|1000|1000|100.00|100.00|
|LLaVA · MSCOCO|Where|1000|1000|2000|1000|1000|100.00|100.00|
|LLaVA · MSCOCO|Find|1000|1000|2000|1000|1000|100.00|100.00|
|LLaVA · MSCOCO|FP2|1000|1000|2000|1000|1000|100.00|100.00|
|LLaVA · MSCOCO|Activity/attribute|1000|1000|2000|1000|1000|100.00|100.00|
|LLaVA · MSCOCO|C→FP2|1000|1000|2000|1000|1000|100.00|100.00|
|LLaVA · MSCOCO|C→Where|1000|1000|2000|1000|1000|100.00|100.00|
|Qwen · MSCOCO|C|1000|1000|2000|1000|1000|100.00|100.00|
|Qwen · MSCOCO|Neutral|1000|1000|1834|995|839|99.50|83.90|
|Qwen · MSCOCO|Where|1000|1000|1996|997|999|99.70|99.90|
|Qwen · MSCOCO|Find|1000|996|1513|994|519|99.40|51.90|
|Qwen · MSCOCO|FP2|1000|1000|1889|999|890|99.90|89.00|
|Qwen · MSCOCO|Activity/attribute|1000|1000|1995|997|998|99.70|99.80|
|Qwen · MSCOCO|C→FP2|1000|1000|1889|999|890|99.90|89.00|
|Qwen · MSCOCO|C→Where|1000|1000|1996|997|999|99.70|99.90|
|OneVision · MSCOCO|C|1000|1000|1995|997|998|99.70|99.80|
|OneVision · MSCOCO|Neutral|1000|1000|1999|999|1000|99.90|100.00|
|OneVision · MSCOCO|Where|1000|1000|2000|1000|1000|100.00|100.00|
|OneVision · MSCOCO|Find|1000|999|1937|942|995|94.20|99.50|
|OneVision · MSCOCO|FP2|1000|1000|1995|999|996|99.90|99.60|
|OneVision · MSCOCO|Activity/attribute|1000|1000|1989|993|996|99.30|99.60|
|OneVision · MSCOCO|C→FP2|1000|1000|1990|996|994|99.60|99.40|
|OneVision · MSCOCO|C→Where|1000|1000|1995|997|998|99.70|99.80|

Matched AUROCs on the intersection for each contrast. Each entry is **C → second prompt**.

|Model · source|Prompts|InsLen|CLS|LSS|GLSIM|SVAR|GenericCAFe|V1|V2|
|---|---|---|---|---|---|---|---|---|---|
|LLaVA · MSCOCO|C→Where|76.58 → 82.37|85.67 → 86.38|86.91 → 86.05|79.39 → 64.14|62.93 → 59.67|86.41 → 86.40|90.79 → 89.38|89.91 → 89.39|
|LLaVA · MSCOCO|C→FP2|76.58 → 42.86|85.67 → 69.81|86.91 → 86.37|79.39 → 73.79|62.93 → 57.64|86.41 → 86.41|90.79 → 89.43|89.91 → 89.46|
|Qwen · MSCOCO|C→Where|76.33 → 69.53|75.79 → 68.63|33.47 → 38.03|78.82 → 59.45|91.56 → 93.43|90.23 → 89.47|89.71 → 89.15|90.06 → 89.34|
|Qwen · MSCOCO|C→FP2|76.08 → 39.13|75.53 → 38.09|33.65 → 40.96|78.00 → 61.44|90.80 → 71.10|90.06 → 80.96|89.50 → 80.25|89.89 → 80.82|
|OneVision · MSCOCO|C→Where|90.10 → 89.15|88.83 → 91.36|85.53 → 89.89|88.76 → 93.61|71.58 → 82.78|87.26 → 87.44|89.97 → 89.97|91.32 → 92.32|
|OneVision · MSCOCO|C→FP2|90.10 → 78.31|88.86 → 83.95|85.56 → 84.72|88.80 → 89.69|71.57 → 73.91|87.33 → 87.51|90.04 → 89.40|91.36 → 89.86|

Changes from C in pp with 95% intervals. Negative means the score separates the two classes less well. ΔG subtracts the LSS change from the InsLen change.

|Model · source|Change|InsLen|CLS|LSS|GLSIM|SVAR|GenericCAFe|V1|V2|ΔG|
|---|---|---|---|---|---|---|---|---|---|---|
|Macro|C→Where|−0.65 [−1.47, +0.11]|−1.31 [−2.05, −0.58]|+2.69 [+2.19, +3.17]|−9.92 [−11.23, −8.60]|+3.27 [+2.14, +4.33]|−0.19 [−0.39, 0.00]|−0.65 [−0.89, −0.42]|−0.08 [−0.35, +0.19]|−3.34 [−4.26, −2.52]|
|Macro|C→FP2|−27.48 [−29.11, −25.90]|−19.41 [−20.81, −18.06]|+1.97 [+1.30, +2.64]|−7.09 [−8.05, −6.06]|−7.55 [−9.04, −6.05]|−2.97 [−3.52, −2.49]|−3.75 [−4.32, −3.23]|−3.67 [−4.26, −3.13]|−29.46 [−31.11, −27.72]|
|LLaVA · MSCOCO|C→Where|+5.80 [+4.61, +7.07]|+0.71 [+0.08, +1.37]|−0.86 [−1.32, −0.40]|−15.25 [−16.93, −13.56]|−3.26 [−4.75, −1.86]|0.00 [−0.01, 0.00]|−1.41 [−1.75, −1.10]|−0.52 [−0.89, −0.17]|+6.65 [+5.44, +7.99]|
|LLaVA · MSCOCO|C→FP2|−33.72 [−36.01, −31.51]|−15.86 [−17.66, −14.04]|−0.54 [−1.10, +0.01]|−5.60 [−6.86, −4.27]|−5.30 [−7.12, −3.56]|0.00 [0.00, 0.00]|−1.36 [−1.79, −0.94]|−0.45 [−0.89, +0.03]|−33.17 [−35.33, −31.02]|
|Qwen · MSCOCO|C→Where|−6.80 [−8.77, −4.83]|−7.16 [−9.17, −5.16]|+4.56 [+3.52, +5.66]|−19.37 [−22.05, −16.75]|+1.87 [+0.55, +3.14]|−0.75 [−1.29, −0.27]|−0.56 [−1.09, −0.06]|−0.72 [−1.25, −0.22]|−11.36 [−13.56, −9.23]|
|Qwen · MSCOCO|C→FP2|−36.94 [−39.62, −34.23]|−37.45 [−40.14, −34.74]|+7.30 [+5.69, +8.88]|−16.56 [−18.88, −14.26]|−19.69 [−22.19, −17.10]|−9.10 [−10.76, −7.65]|−9.24 [−10.86, −7.83]|−9.07 [−10.73, −7.63]|−44.25 [−47.46, −41.00]|
|OneVision · MSCOCO|C→Where|−0.95 [−1.96, +0.02]|+2.53 [+1.79, +3.29]|+4.36 [+3.48, +5.21]|+4.85 [+3.98, +5.76]|+11.20 [+8.93, +13.44]|+0.18 [−0.07, +0.49]|+0.01 [−0.32, +0.35]|+1.01 [+0.53, +1.46]|−5.31 [−6.57, −4.04]|
|OneVision · MSCOCO|C→FP2|−11.79 [−13.48, −10.09]|−4.91 [−6.12, −3.75]|−0.84 [−1.96, +0.22]|+0.89 [+0.02, +1.77]|+2.34 [+0.28, +4.44]|+0.18 [−0.07, +0.49]|−0.64 [−1.03, −0.26]|−1.50 [−2.14, −0.88]|−10.95 [−12.70, −9.17]|

</details>

<details><summary>New MSCOCO · natural answers · 1,000 images · V2 minus each alternative in AUROC points, 95% intervals</summary>

|Model · source|View|vs InsLen|vs CLS|vs LSS|vs GLSIM|vs SVAR|vs GenericCAFe|vs V1|
|---|---|---|---|---|---|---|---|---|
|Macro|C|+9.49 [+8.37, +10.66]|+7.07 [+6.12, +8.04]|+21.79 [+20.87, +22.76]|+8.11 [+7.25, +9.01]|+15.10 [+13.83, +16.41]|+2.47 [+1.72, +3.17]|+0.28 [−0.19, +0.73]|
|Macro|Neutral|+13.61 [+12.45, +14.81]|+6.64 [+5.80, +7.47]|+19.92 [+18.96, +20.88]|+2.20 [+1.43, +2.98]|+4.96 [+3.84, +6.03]|+4.26 [+3.50, +5.02]|+1.41 [+0.95, +1.88]|
|Macro|Where|+10.01 [+8.95, +11.15]|+8.23 [+7.39, +9.14]|+19.03 [+18.06, +19.99]|+17.94 [+16.40, +19.43]|+11.73 [+10.82, +12.59]|+2.60 [+1.92, +3.26]|+0.89 [+0.41, +1.36]|
|Macro|Find|+19.42 [+17.98, +20.90]|+11.81 [+10.70, +12.96]|+11.36 [+10.06, +12.64]|+10.75 [+9.56, +11.92]|+17.87 [+16.55, +19.18]|+2.74 [+2.08, +3.42]|+0.62 [+0.12, +1.09]|
|Macro|FP2|+33.26 [+31.82, +34.70]|+22.75 [+21.63, +23.87]|+16.02 [+14.90, +17.11]|+11.73 [+10.58, +12.85]|+19.15 [+18.02, +20.22]|+1.77 [+1.12, +2.41]|+0.38 [−0.12, +0.88]|
|Macro|Activity/attribute|+5.11 [+4.06, +6.19]|+4.34 [+3.55, +5.18]|+19.63 [+18.62, +20.64]|+19.07 [+17.86, +20.30]|+14.27 [+13.05, +15.45]|+1.87 [+1.18, +2.58]|+0.14 [−0.34, +0.60]|
|Macro|Mean|+15.15 [+14.27, +16.07]|+10.14 [+9.48, +10.80]|+17.96 [+17.05, +18.89]|+11.63 [+10.72, +12.54]|+13.85 [+13.03, +14.68]|+2.62 [+1.94, +3.28]|+0.62 [+0.17, +1.06]|
|Macro|Worst|+31.36 [+29.89, +32.81]|+20.85 [+19.67, +21.96]|+17.06 [+15.92, +18.27]|+15.74 [+14.67, +17.22]|+26.34 [+25.02, +27.71]|+1.92 [+1.17, +2.62]|+0.15 [−0.40, +0.71]|
|LLaVA · MSCOCO|C|+13.34 [+11.63, +15.08]|+4.24 [+3.49, +5.03]|+3.00 [+2.53, +3.52]|+10.53 [+9.08, +11.89]|+26.98 [+25.16, +28.77]|+3.51 [+2.01, +4.95]|−0.87 [−1.71, −0.13]|
|LLaVA · MSCOCO|Neutral|+16.31 [+14.55, +18.10]|+3.45 [+2.89, +4.08]|+2.56 [+2.11, +3.06]|+6.02 [+4.80, +7.19]|+15.19 [+13.45, +16.91]|+4.75 [+3.22, +6.25]|−0.42 [−1.25, +0.34]|
|LLaVA · MSCOCO|Where|+7.02 [+5.61, +8.40]|+3.01 [+2.39, +3.69]|+3.34 [+2.79, +3.92]|+25.25 [+23.19, +27.41]|+29.72 [+28.23, +31.16]|+2.99 [+1.55, +4.43]|+0.02 [−0.92, +0.91]|
|LLaVA · MSCOCO|Find|+30.95 [+28.50, +33.35]|+7.42 [+6.41, +8.47]|+2.43 [+1.96, +2.92]|+14.19 [+12.61, +15.82]|+24.96 [+23.39, +26.48]|+4.46 [+3.17, +5.85]|+0.38 [−0.41, +1.18]|
|LLaVA · MSCOCO|FP2|+46.60 [+44.42, +48.83]|+19.65 [+18.12, +21.18]|+3.10 [+2.56, +3.64]|+15.67 [+14.06, +17.30]|+31.83 [+30.22, +33.35]|+3.06 [+1.74, +4.43]|+0.03 [−0.90, +0.94]|
|LLaVA · MSCOCO|Activity/attribute|+4.09 [+2.58, +5.59]|+0.73 [+0.18, +1.31]|+3.53 [+3.01, +4.08]|+20.12 [+18.17, +21.99]|+31.98 [+30.37, +33.53]|+2.81 [+1.31, +4.28]|−0.85 [−1.75, +0.01]|
|LLaVA · MSCOCO|Mean|+19.72 [+18.25, +21.20]|+6.42 [+5.79, +7.09]|+2.99 [+2.52, +3.50]|+15.30 [+13.91, +16.67]|+26.78 [+25.53, +27.94]|+3.60 [+2.19, +5.00]|−0.29 [−1.12, +0.50]|
|LLaVA · MSCOCO|Worst|+46.30 [+44.02, +48.53]|+19.35 [+17.70, +20.93]|+3.53 [+2.97, +4.08]|+25.02 [+22.92, +27.18]|+31.98 [+30.42, +33.54]|+2.81 [+1.30, +4.23]|−0.22 [−1.24, +0.76]|
|Qwen · MSCOCO|C|+13.93 [+11.69, +16.12]|+14.48 [+12.23, +16.71]|+56.59 [+54.14, +59.02]|+11.25 [+9.30, +13.19]|−1.41 [−3.14, +0.29]|−0.17 [−0.23, −0.11]|+0.35 [+0.18, +0.54]|
|Qwen · MSCOCO|Neutral|+16.34 [+14.15, +18.53]|+16.28 [+14.07, +18.55]|+56.85 [+54.20, +59.49]|+0.61 [−1.26, +2.53]|−2.47 [−4.28, −0.79]|−0.16 [−0.23, −0.10]|+0.36 [+0.19, +0.56]|
|Qwen · MSCOCO|Where|+19.82 [+17.60, +22.04]|+20.71 [+18.45, +22.93]|+51.32 [+48.72, +53.79]|+29.89 [+26.85, +32.93]|−4.08 [−5.78, −2.50]|−0.13 [−0.19, −0.07]|+0.19 [+0.03, +0.37]|
|Qwen · MSCOCO|Find|+26.54 [+23.58, +29.60]|+26.71 [+23.74, +29.81]|+28.16 [+24.62, +31.69]|+18.50 [+15.37, +21.78]|+28.78 [+25.87, +31.81]|−0.06 [−0.15, +0.03]|+0.03 [−0.27, +0.33]|
|Qwen · MSCOCO|FP2|+41.68 [+39.25, +44.15]|+42.73 [+40.24, +45.26]|+39.86 [+36.82, +42.78]|+19.38 [+16.59, +22.18]|+9.71 [+7.48, +11.97]|−0.14 [−0.20, −0.08]|+0.56 [+0.35, +0.80]|
|Qwen · MSCOCO|Activity/attribute|+11.00 [+9.03, +12.97]|+11.69 [+9.67, +13.72]|+51.66 [+48.95, +54.32]|+32.79 [+30.14, +35.41]|−1.47 [−3.41, +0.43]|−0.14 [−0.21, −0.08]|+0.34 [+0.16, +0.54]|
|Qwen · MSCOCO|Mean|+21.55 [+20.00, +23.14]|+22.10 [+20.55, +23.71]|+47.41 [+44.86, +49.75]|+18.74 [+16.78, +20.72]|+4.84 [+3.45, +6.19]|−0.13 [−0.19, −0.08]|+0.31 [+0.16, +0.47]|
|Qwen · MSCOCO|Worst|+36.29 [+33.49, +38.94]|+37.34 [+34.57, +39.99]|+42.54 [+39.40, +45.90]|+18.53 [+16.45, +22.09]|+28.78 [+25.87, +31.81]|−0.06 [−0.15, +0.03]|+0.03 [−0.27, +0.33]|
|OneVision · MSCOCO|C|+1.22 [+0.16, +2.34]|+2.48 [+1.81, +3.20]|+5.78 [+4.86, +6.72]|+2.56 [+1.66, +3.49]|+19.73 [+17.64, +21.71]|+4.05 [+2.90, +5.20]|+1.35 [+0.44, +2.25]|
|OneVision · MSCOCO|Neutral|+8.20 [+6.95, +9.47]|+0.18 [−0.19, +0.57]|+0.36 [−0.10, +0.84]|−0.02 [−0.54, +0.49]|+2.16 [+1.11, +3.25]|+8.20 [+7.04, +9.45]|+4.28 [+3.37, +5.21]|
|OneVision · MSCOCO|Where|+3.20 [+2.14, +4.28]|+0.96 [+0.42, +1.57]|+2.42 [+1.70, +3.12]|−1.31 [−2.07, −0.61]|+9.54 [+8.17, +10.89]|+4.94 [+3.84, +6.07]|+2.45 [+1.57, +3.36]|
|OneVision · MSCOCO|Find|+0.76 [−0.45, +2.06]|+1.31 [+0.58, +2.04]|+3.49 [+2.75, +4.31]|−0.45 [−1.23, +0.33]|−0.14 [−1.42, +1.14]|+3.83 [+2.63, +5.04]|+1.45 [+0.47, +2.41]|
|OneVision · MSCOCO|FP2|+11.49 [+9.74, +13.30]|+5.86 [+4.90, +6.77]|+5.12 [+4.27, +5.95]|+0.14 [−0.63, +0.93]|+15.92 [+14.32, +17.41]|+2.39 [+1.23, +3.57]|+0.55 [−0.42, +1.56]|
|OneVision · MSCOCO|Activity/attribute|+0.25 [−0.84, +1.38]|+0.61 [+0.05, +1.24]|+3.72 [+2.91, +4.52]|+4.31 [+3.35, +5.28]|+12.30 [+10.22, +14.20]|+2.94 [+1.82, +4.07]|+0.93 [−0.01, +1.88]|
|OneVision · MSCOCO|Mean|+4.19 [+3.35, +5.11]|+1.90 [+1.41, +2.41]|+3.48 [+2.81, +4.18]|+0.87 [+0.25, +1.48]|+9.92 [+8.86, +10.88]|+4.39 [+3.32, +5.51]|+1.84 [+0.94, +2.71]|
|OneVision · MSCOCO|Worst|+11.49 [+9.74, +13.30]|+5.86 [+4.90, +6.77]|+5.12 [+4.29, +5.97]|+3.66 [+2.51, +4.83]|+18.24 [+16.04, +20.36]|+3.01 [+1.83, +4.27]|+0.64 [−0.36, +1.70]|

</details>

### Reused images

<details><summary>Reused images · fixed answers · 2,838 images · AUROC / AP and lowest prompts</summary>

**Each score is AUROC / AP.** Macro gives equal weight to each model–dataset combination.

|Model · source|View|InsLen|CLS|LSS|GLSIM|SVAR|GenericCAFe|V1|V2|
|---|---|---|---|---|---|---|---|---|---|
|Macro|C|75.16 / 76.94|78.90 / 79.95|68.67 / 70.65|71.67 / 72.25|69.20 / 68.89|80.34 / 83.38|82.48 / 85.07|83.86 / 85.69|
|Macro|Neutral|69.55 / 71.81|75.86 / 77.06|67.75 / 69.84|74.29 / 75.22|64.40 / 63.57|80.34 / 83.38|82.27 / 84.95|83.33 / 85.37|
|Macro|Where|71.20 / 73.41|74.13 / 75.87|67.50 / 69.59|70.55 / 72.67|71.29 / 70.46|80.34 / 83.38|82.25 / 84.90|83.71 / 85.67|
|Macro|Find|62.83 / 63.88|69.79 / 70.11|69.46 / 71.35|69.72 / 68.31|70.29 / 69.94|80.34 / 83.38|82.48 / 85.08|83.65 / 85.60|
|Macro|FP2|57.36 / 59.72|65.55 / 66.16|68.64 / 70.72|71.45 / 70.72|72.21 / 71.95|80.34 / 83.38|82.27 / 84.91|83.70 / 85.72|
|Macro|Activity/attribute|75.47 / 77.49|77.64 / 79.34|68.03 / 70.16|65.65 / 66.78|70.78 / 71.51|80.34 / 83.38|82.50 / 85.05|83.51 / 85.56|
|Macro|Mean|68.60 / 70.54|73.64 / 74.75|68.34 / 70.39|70.55 / 70.99|69.69 / 69.39|80.34 / 83.38|82.38 / 84.99|83.63 / 85.60|
|Macro|Worst|54.00 / 56.49|63.90 / 64.23|66.44 / 68.50|65.08 / 65.02|64.18 / 63.49|80.34 / 83.38|81.99 / 84.69|83.18 / 85.21|
|LLaVA · POPE-derived|C|62.43 / 64.95|81.99 / 80.31|86.96 / 86.25|76.66 / 76.66|67.30 / 65.90|81.93 / 84.59|87.18 / 88.37|89.35 / 89.56|
|LLaVA · POPE-derived|Neutral|65.72 / 67.52|83.42 / 82.57|85.92 / 85.42|72.64 / 73.70|66.10 / 64.32|81.93 / 84.59|86.61 / 88.00|88.54 / 88.92|
|LLaVA · POPE-derived|Where|69.14 / 70.86|84.56 / 83.41|86.08 / 85.61|70.54 / 72.26|67.08 / 66.20|81.93 / 84.59|86.18 / 87.49|88.70 / 89.10|
|LLaVA · POPE-derived|Find|47.07 / 48.38|80.18 / 76.00|87.36 / 86.80|72.52 / 72.71|69.96 / 70.82|81.93 / 84.59|86.43 / 87.79|89.37 / 89.75|
|LLaVA · POPE-derived|FP2|56.04 / 56.61|81.55 / 79.98|87.62 / 86.97|79.91 / 80.24|72.71 / 74.14|81.93 / 84.59|85.51 / 87.01|89.52 / 89.89|
|LLaVA · POPE-derived|Activity/attribute|69.34 / 70.04|84.96 / 84.06|85.98 / 84.52|70.52 / 68.55|69.59 / 68.42|81.93 / 84.59|86.38 / 87.67|88.61 / 88.87|
|LLaVA · POPE-derived|Mean|61.62 / 63.06|82.78 / 81.05|86.65 / 85.93|73.80 / 74.02|68.79 / 68.30|81.93 / 84.59|86.38 / 87.72|89.01 / 89.35|
|LLaVA · POPE-derived|Worst|47.07 / 48.38|80.18 / 76.00|85.92 / 84.52|70.52 / 68.55|66.10 / 64.32|81.93 / 84.59|85.51 / 87.01|88.54 / 88.87|
|LLaVA · Objects365|C|70.01 / 71.29|71.58 / 73.61|70.71 / 73.49|61.81 / 61.76|58.00 / 57.56|66.66 / 71.90|72.42 / 75.80|72.35 / 75.87|
|LLaVA · Objects365|Neutral|65.90 / 68.39|69.75 / 72.40|69.80 / 72.84|60.47 / 61.01|51.65 / 50.69|66.66 / 71.90|72.24 / 75.70|71.50 / 75.31|
|LLaVA · Objects365|Where|68.19 / 70.56|69.55 / 72.58|69.92 / 72.55|58.15 / 57.83|61.39 / 60.90|66.66 / 71.90|71.83 / 75.14|71.58 / 75.09|
|LLaVA · Objects365|Find|59.74 / 59.57|67.50 / 69.54|71.00 / 74.07|58.64 / 58.24|59.96 / 60.38|66.66 / 71.90|73.28 / 76.51|72.48 / 76.18|
|LLaVA · Objects365|FP2|49.65 / 51.64|61.21 / 62.23|71.30 / 74.65|62.72 / 62.73|61.76 / 61.31|66.66 / 71.90|73.11 / 76.13|72.63 / 76.36|
|LLaVA · Objects365|Activity/attribute|72.69 / 73.87|71.98 / 74.94|69.95 / 73.05|61.76 / 63.36|60.30 / 60.40|66.66 / 71.90|73.85 / 76.57|71.95 / 75.72|
|LLaVA · Objects365|Mean|64.36 / 65.89|68.60 / 70.88|70.45 / 73.44|60.59 / 60.82|58.84 / 58.54|66.66 / 71.90|72.79 / 75.97|72.08 / 75.76|
|LLaVA · Objects365|Worst|49.65 / 51.64|61.21 / 62.23|69.80 / 72.55|58.15 / 57.83|51.65 / 50.69|66.66 / 71.90|71.83 / 75.14|71.50 / 75.09|
|LLaVA · MSCOCO|C|73.95 / 76.83|83.32 / 84.97|84.98 / 85.96|75.11 / 77.29|60.21 / 58.91|86.47 / 88.74|89.65 / 90.80|88.52 / 89.85|
|LLaVA · MSCOCO|Neutral|69.42 / 75.29|81.96 / 83.96|83.63 / 84.78|70.80 / 73.84|50.25 / 48.85|86.47 / 88.74|89.37 / 90.52|87.62 / 89.11|
|LLaVA · MSCOCO|Where|80.48 / 83.02|83.13 / 85.36|83.38 / 84.63|66.91 / 70.11|64.54 / 62.99|86.47 / 88.74|88.88 / 90.11|87.50 / 89.04|
|LLaVA · MSCOCO|Find|58.96 / 62.81|81.07 / 82.33|85.82 / 86.82|65.77 / 64.56|67.93 / 66.83|86.47 / 88.74|89.79 / 90.84|88.88 / 90.30|
|LLaVA · MSCOCO|FP2|45.20 / 53.33|70.70 / 70.72|86.48 / 87.46|77.87 / 78.81|68.36 / 66.50|86.47 / 88.74|89.99 / 90.96|89.31 / 90.66|
|LLaVA · MSCOCO|Activity/attribute|82.67 / 84.39|86.14 / 87.79|83.39 / 84.51|63.95 / 67.40|65.65 / 65.01|86.47 / 88.74|89.43 / 90.36|87.47 / 89.02|
|LLaVA · MSCOCO|Mean|68.45 / 72.61|81.05 / 82.52|84.61 / 85.69|70.07 / 72.00|62.82 / 61.51|86.47 / 88.74|89.52 / 90.60|88.22 / 89.66|
|LLaVA · MSCOCO|Worst|45.20 / 53.33|70.70 / 70.72|83.38 / 84.51|63.95 / 64.56|50.25 / 48.85|86.47 / 88.74|88.88 / 90.11|87.47 / 89.02|
|Qwen · POPE-derived|C|67.26 / 68.67|66.88 / 68.18|45.83 / 50.65|53.99 / 52.17|67.70 / 69.63|85.32 / 87.95|84.83 / 87.68|85.20 / 87.88|
|Qwen · POPE-derived|Neutral|62.23 / 63.19|61.63 / 62.39|46.57 / 50.63|64.72 / 67.03|63.70 / 64.02|85.32 / 87.95|84.92 / 87.74|85.24 / 87.90|
|Qwen · POPE-derived|Where|46.39 / 53.39|45.41 / 51.59|41.34 / 45.86|51.43 / 57.64|77.20 / 77.09|85.32 / 87.95|84.85 / 87.71|85.16 / 87.85|
|Qwen · POPE-derived|Find|35.50 / 39.63|35.24 / 39.47|48.50 / 53.01|53.18 / 50.07|74.84 / 75.94|85.32 / 87.95|84.85 / 87.69|85.27 / 87.91|
|Qwen · POPE-derived|FP2|43.99 / 46.72|44.36 / 48.28|47.38 / 51.55|47.86 / 45.64|77.86 / 79.32|85.32 / 87.95|84.82 / 87.68|85.24 / 87.90|
|Qwen · POPE-derived|Activity/attribute|61.06 / 64.47|59.85 / 62.41|45.48 / 50.21|49.39 / 52.73|75.95 / 75.01|85.32 / 87.95|84.92 / 87.74|85.23 / 87.89|
|Qwen · POPE-derived|Mean|52.74 / 56.01|52.23 / 55.39|45.85 / 50.32|53.43 / 54.21|72.88 / 73.50|85.32 / 87.95|84.86 / 87.71|85.23 / 87.89|
|Qwen · POPE-derived|Worst|35.50 / 39.63|35.24 / 39.47|41.34 / 45.86|47.86 / 45.64|63.70 / 64.02|85.32 / 87.95|84.82 / 87.68|85.16 / 87.85|
|Qwen · Objects365|C|67.33 / 71.33|66.99 / 71.11|37.82 / 42.76|60.33 / 63.45|67.91 / 67.52|71.83 / 75.91|70.24 / 74.93|71.50 / 75.67|
|Qwen · Objects365|Neutral|61.10 / 64.84|61.48 / 65.34|37.71 / 43.03|71.17 / 73.67|64.88 / 63.42|71.83 / 75.91|70.23 / 74.91|71.51 / 75.66|
|Qwen · Objects365|Where|59.22 / 60.24|58.65 / 59.47|35.94 / 41.37|60.84 / 64.02|69.87 / 70.26|71.83 / 75.91|70.27 / 74.95|71.46 / 75.64|
|Qwen · Objects365|Find|50.59 / 49.81|50.24 / 49.25|42.57 / 45.74|60.21 / 56.85|66.54 / 67.26|71.83 / 75.91|70.40 / 74.99|71.66 / 75.73|
|Qwen · Objects365|FP2|44.34 / 45.02|43.65 / 43.76|38.35 / 42.79|61.56 / 59.40|66.99 / 67.71|71.83 / 75.91|70.28 / 74.92|71.53 / 75.68|
|Qwen · Objects365|Activity/attribute|62.87 / 65.94|62.31 / 65.16|37.47 / 42.22|48.63 / 47.55|68.71 / 70.29|71.83 / 75.91|70.29 / 74.93|71.52 / 75.65|
|Qwen · Objects365|Mean|57.57 / 59.53|57.22 / 59.02|38.31 / 42.98|60.45 / 60.82|67.48 / 67.74|71.83 / 75.91|70.29 / 74.94|71.53 / 75.67|
|Qwen · Objects365|Worst|44.34 / 45.02|43.65 / 43.76|35.94 / 41.37|48.63 / 47.55|64.88 / 63.42|71.83 / 75.91|70.23 / 74.91|71.46 / 75.64|
|Qwen · MSCOCO|C|82.94 / 85.39|82.69 / 85.17|39.06 / 46.41|64.79 / 68.94|74.92 / 76.61|87.17 / 89.90|86.57 / 89.57|87.08 / 90.03|
|Qwen · MSCOCO|Neutral|76.49 / 79.74|76.35 / 79.69|37.41 / 44.89|70.79 / 73.98|69.07 / 68.77|87.17 / 89.90|86.65 / 89.65|87.08 / 90.03|
|Qwen · MSCOCO|Where|69.64 / 73.77|68.75 / 72.31|35.20 / 42.64|61.96 / 70.21|72.68 / 70.50|87.17 / 89.90|86.64 / 89.65|87.05 / 90.01|
|Qwen · MSCOCO|Find|59.44 / 60.93|59.22 / 60.21|41.85 / 49.82|59.07 / 59.29|69.44 / 68.07|87.17 / 89.90|86.63 / 89.66|87.13 / 90.07|
|Qwen · MSCOCO|FP2|41.83 / 46.77|40.63 / 43.63|39.52 / 46.74|55.68 / 53.92|74.21 / 73.76|87.17 / 89.90|86.59 / 89.62|87.10 / 90.05|
|Qwen · MSCOCO|Activity/attribute|77.42 / 81.17|76.87 / 80.12|38.62 / 46.59|45.61 / 54.30|75.48 / 77.36|87.17 / 89.90|86.65 / 89.65|87.10 / 90.05|
|Qwen · MSCOCO|Mean|67.96 / 71.30|67.42 / 70.19|38.61 / 46.18|59.65 / 63.44|72.63 / 72.51|87.17 / 89.90|86.62 / 89.63|87.09 / 90.04|
|Qwen · MSCOCO|Worst|41.83 / 46.77|40.63 / 43.63|35.20 / 42.64|45.61 / 53.92|69.07 / 68.07|87.17 / 89.90|86.57 / 89.57|87.05 / 90.01|
|OneVision · POPE-derived|C|90.09 / 89.14|91.20 / 90.12|89.97 / 88.14|90.82 / 89.51|82.17 / 79.84|90.95 / 91.80|92.57 / 93.06|93.38 / 92.98|
|OneVision · POPE-derived|Neutral|87.30 / 86.87|90.61 / 89.43|88.99 / 87.43|92.26 / 90.19|80.49 / 78.69|90.95 / 91.80|92.38 / 92.97|93.21 / 92.90|
|OneVision · POPE-derived|Where|85.23 / 85.60|89.83 / 89.86|89.57 / 88.31|94.04 / 92.51|81.91 / 79.56|90.95 / 91.80|92.46 / 93.06|93.24 / 93.10|
|OneVision · POPE-derived|Find|89.14 / 88.82|89.44 / 88.66|87.57 / 86.25|91.25 / 89.37|82.98 / 80.62|90.95 / 91.80|92.32 / 92.87|92.45 / 92.20|
|OneVision · POPE-derived|FP2|84.56 / 83.17|87.74 / 86.51|86.70 / 85.63|92.10 / 90.56|85.13 / 83.92|90.95 / 91.80|92.15 / 92.79|92.32 / 92.16|
|OneVision · POPE-derived|Activity/attribute|92.85 / 93.29|91.80 / 91.95|88.89 / 87.63|90.14 / 88.26|78.51 / 78.76|90.95 / 91.80|92.36 / 92.98|92.88 / 92.80|
|OneVision · POPE-derived|Mean|88.19 / 87.81|90.10 / 89.42|88.62 / 87.23|91.77 / 90.07|81.86 / 80.23|90.95 / 91.80|92.37 / 92.95|92.91 / 92.69|
|OneVision · POPE-derived|Worst|84.56 / 83.17|87.74 / 86.51|86.70 / 85.63|90.14 / 88.26|78.51 / 78.69|90.95 / 91.80|92.15 / 92.79|92.32 / 92.16|
|OneVision · Objects365|C|71.84 / 74.25|74.59 / 75.00|73.82 / 72.92|73.04 / 71.60|69.72 / 69.76|65.67 / 70.53|68.98 / 74.04|75.39 / 76.77|
|OneVision · Objects365|Neutral|59.49 / 59.51|70.10 / 69.94|73.18 / 72.80|76.28 / 74.47|64.57 / 64.50|65.67 / 70.53|68.56 / 73.91|74.50 / 76.71|
|OneVision · Objects365|Where|73.25 / 74.04|76.41 / 76.67|76.42 / 75.41|77.92 / 76.35|69.89 / 70.83|65.67 / 70.53|69.44 / 74.53|76.81 / 78.34|
|OneVision · Objects365|Find|75.46 / 76.35|76.22 / 76.35|73.72 / 72.69|76.25 / 73.35|65.05 / 65.02|65.67 / 70.53|69.09 / 74.18|74.99 / 76.57|
|OneVision · Objects365|FP2|70.47 / 72.95|74.46 / 74.48|73.35 / 73.21|75.10 / 74.44|66.46 / 65.99|65.67 / 70.53|68.61 / 73.97|74.82 / 76.85|
|OneVision · Objects365|Activity/attribute|70.84 / 73.70|74.47 / 75.77|74.45 / 73.97|72.83 / 71.19|67.03 / 70.44|65.67 / 70.53|69.12 / 74.25|75.80 / 77.54|
|OneVision · Objects365|Mean|70.22 / 71.80|74.38 / 74.70|74.15 / 73.50|75.24 / 73.57|67.12 / 67.76|65.67 / 70.53|68.97 / 74.15|75.39 / 77.13|
|OneVision · Objects365|Worst|59.49 / 59.51|70.10 / 69.94|73.18 / 72.69|72.83 / 71.19|64.57 / 64.50|65.67 / 70.53|68.56 / 73.91|74.50 / 76.57|
|OneVision · MSCOCO|C|90.64 / 90.59|90.85 / 91.12|88.90 / 89.28|88.49 / 88.86|74.87 / 74.29|87.02 / 89.09|89.91 / 91.41|91.96 / 92.65|
|OneVision · MSCOCO|Neutral|78.34 / 80.94|87.41 / 87.87|86.54 / 86.74|89.47 / 89.06|68.90 / 68.87|87.02 / 89.09|89.43 / 91.13|90.73 / 91.79|
|OneVision · MSCOCO|Where|89.24 / 89.18|90.88 / 91.59|89.62 / 89.93|93.10 / 93.07|77.08 / 75.83|87.02 / 89.09|89.75 / 91.40|91.93 / 92.88|
|OneVision · MSCOCO|Find|89.54 / 88.65|88.98 / 89.16|86.80 / 86.96|90.58 / 90.38|75.88 / 74.53|87.02 / 89.09|89.53 / 91.20|90.62 / 91.65|
|OneVision · MSCOCO|FP2|80.13 / 81.23|85.62 / 85.81|87.02 / 87.48|90.26 / 90.76|76.41 / 74.94|87.02 / 89.09|89.39 / 91.12|90.82 / 91.90|
|OneVision · MSCOCO|Activity/attribute|89.50 / 90.53|90.34 / 91.86|88.03 / 88.77|88.02 / 87.70|75.81 / 77.89|87.02 / 89.09|89.49 / 91.34|91.06 / 92.46|
|OneVision · MSCOCO|Mean|86.23 / 86.85|89.01 / 89.57|87.82 / 88.19|89.99 / 89.97|74.83 / 74.39|87.02 / 89.09|89.58 / 91.27|91.19 / 92.22|
|OneVision · MSCOCO|Worst|78.34 / 80.94|85.62 / 85.81|86.54 / 86.74|88.02 / 87.70|68.90 / 68.87|87.02 / 89.09|89.39 / 91.12|90.62 / 91.65|

Lowest AUROC prompt for each method. “All” means that all six tie exactly.

|Model · source|InsLen|CLS|LSS|GLSIM|SVAR|GenericCAFe|V1|V2|
|---|---|---|---|---|---|---|---|---|
|LLaVA · POPE-derived|Find|Find|Neutral|Activity/attribute|Neutral|All|FP2|Neutral|
|LLaVA · Objects365|FP2|FP2|Neutral|Where|Neutral|All|Where|Neutral|
|LLaVA · MSCOCO|FP2|FP2|Where|Activity/attribute|Neutral|All|Where|Activity/attribute|
|Qwen · POPE-derived|Find|Find|Where|FP2|Neutral|All|FP2|Where|
|Qwen · Objects365|FP2|FP2|Where|Activity/attribute|Neutral|All|Neutral|Where|
|Qwen · MSCOCO|FP2|FP2|Where|Activity/attribute|Neutral|All|C|Where|
|OneVision · POPE-derived|FP2|FP2|FP2|Activity/attribute|Activity/attribute|All|FP2|FP2|
|OneVision · Objects365|Neutral|Neutral|Neutral|Activity/attribute|Neutral|All|Neutral|Neutral|
|OneVision · MSCOCO|Neutral|FP2|Neutral|Activity/attribute|Neutral|All|FP2|Find|

</details>

<details><summary>Reused images · fixed answers · 2,838 images · coverage and paired prompt changes</summary>

Every fixed question has a score for both targets on every image. The paired endpoints are the ordinary AUROCs above.

Changes from C in pp with 95% intervals. Negative means the score separates the two classes less well. ΔG subtracts the LSS change from the InsLen change.

|Model · source|Change|InsLen|CLS|LSS|GLSIM|SVAR|GenericCAFe|V1|V2|ΔG|
|---|---|---|---|---|---|---|---|---|---|---|
|Macro|C→Where|−3.97 [−4.62, −3.32]|−4.77 [−5.32, −4.22]|−1.17 [−1.32, −1.02]|−1.13 [−1.62, −0.63]|+2.09 [+1.53, +2.62]|0.00 [0.00, 0.00]|−0.23 [−0.30, −0.16]|−0.14 [−0.23, −0.06]|−2.79 [−3.43, −2.14]|
|Macro|C→FP2|−17.81 [−18.76, −16.83]|−13.35 [−14.15, −12.59]|−0.03 [−0.21, +0.14]|−0.22 [−0.65, +0.20]|+3.01 [+2.31, +3.69]|0.00 [0.00, 0.00]|−0.21 [−0.30, −0.13]|−0.16 [−0.25, −0.07]|−17.77 [−18.71, −16.78]|
|LLaVA · POPE-derived|C→Where|+6.71 [+4.76, +8.74]|+2.58 [+1.59, +3.61]|−0.88 [−1.32, −0.48]|−6.12 [−7.73, −4.57]|−0.22 [−1.82, +1.24]|0.00 [0.00, 0.00]|−1.00 [−1.49, −0.56]|−0.65 [−1.02, −0.33]|+7.59 [+5.58, +9.70]|
|LLaVA · POPE-derived|C→FP2|−6.39 [−9.82, −2.80]|−0.44 [−2.39, +1.56]|+0.66 [+0.13, +1.18]|+3.25 [+1.40, +5.06]|+5.41 [+3.36, +7.32]|0.00 [0.00, 0.00]|−1.66 [−2.26, −1.09]|+0.17 [−0.25, +0.58]|−7.05 [−10.47, −3.36]|
|LLaVA · Objects365|C→Where|−1.82 [−2.72, −0.86]|−2.03 [−2.67, −1.40]|−0.79 [−1.10, −0.47]|−3.66 [−4.33, −2.95]|+3.40 [+2.70, +4.07]|0.00 [0.00, 0.00]|−0.59 [−0.88, −0.29]|−0.77 [−1.04, −0.50]|−1.02 [−1.93, −0.08]|
|LLaVA · Objects365|C→FP2|−20.36 [−22.43, −18.26]|−10.37 [−11.94, −8.82]|+0.59 [+0.25, +0.92]|+0.91 [+0.14, +1.61]|+3.76 [+2.95, +4.55]|0.00 [0.00, 0.00]|+0.69 [+0.29, +1.08]|+0.28 [−0.01, +0.57]|−20.95 [−23.09, −18.87]|
|LLaVA · MSCOCO|C→Where|+6.53 [+5.40, +7.66]|−0.19 [−0.79, +0.44]|−1.60 [−1.88, −1.33]|−8.20 [−9.05, −7.37]|+4.33 [+3.59, +5.10]|0.00 [0.00, 0.00]|−0.77 [−0.99, −0.58]|−1.01 [−1.22, −0.82]|+8.13 [+6.91, +9.29]|
|LLaVA · MSCOCO|C→FP2|−28.74 [−30.59, −26.83]|−12.61 [−14.10, −11.07]|+1.51 [+1.21, +1.79]|+2.76 [+1.87, +3.62]|+8.15 [+7.27, +9.13]|0.00 [0.00, 0.00]|+0.33 [+0.08, +0.58]|+0.79 [+0.57, +1.01]|−30.25 [−32.05, −28.38]|
|Qwen · POPE-derived|C→Where|−20.87 [−24.35, −17.29]|−21.47 [−25.00, −17.86]|−4.49 [−5.20, −3.78]|−2.56 [−5.55, +0.24]|+9.50 [+6.86, +12.12]|0.00 [0.00, 0.00]|+0.02 [−0.05, +0.09]|−0.05 [−0.08, −0.02]|−16.37 [−19.87, −12.78]|
|Qwen · POPE-derived|C→FP2|−23.27 [−27.61, −19.17]|−22.52 [−26.96, −18.18]|+1.55 [+0.73, +2.33]|−6.14 [−8.88, −3.53]|+10.15 [+7.54, +12.70]|0.00 [0.00, 0.00]|−0.01 [−0.08, +0.06]|+0.04 [+0.01, +0.08]|−24.82 [−29.08, −20.79]|
|Qwen · Objects365|C→Where|−8.10 [−10.00, −6.15]|−8.34 [−10.29, −6.31]|−1.88 [−2.18, −1.58]|+0.51 [−0.66, +1.70]|+1.96 [+0.85, +2.99]|0.00 [0.00, 0.00]|+0.03 [−0.01, +0.07]|−0.04 [−0.05, −0.03]|−6.23 [−8.10, −4.37]|
|Qwen · Objects365|C→FP2|−22.99 [−25.20, −20.84]|−23.34 [−25.60, −21.11]|+0.53 [+0.16, +0.87]|+1.23 [−0.15, +2.56]|−0.92 [−2.05, +0.19]|0.00 [0.00, 0.00]|+0.04 [0.00, +0.07]|+0.02 [+0.01, +0.04]|−23.52 [−25.71, −21.45]|
|Qwen · MSCOCO|C→Where|−13.30 [−15.16, −11.60]|−13.94 [−15.84, −12.16]|−3.86 [−4.24, −3.49]|−2.83 [−4.49, −1.20]|−2.24 [−3.87, −0.56]|0.00 [0.00, 0.00]|+0.07 [+0.05, +0.10]|−0.03 [−0.03, −0.02]|−9.45 [−11.27, −7.78]|
|Qwen · MSCOCO|C→FP2|−41.11 [−43.25, −39.07]|−42.06 [−44.25, −39.96]|+0.46 [+0.12, +0.81]|−9.11 [−10.78, −7.37]|−0.72 [−2.25, +0.81]|0.00 [0.00, 0.00]|+0.03 [0.00, +0.05]|+0.02 [+0.01, +0.03]|−41.57 [−43.66, −39.52]|
|OneVision · POPE-derived|C→Where|−4.86 [−6.95, −2.81]|−1.36 [−2.44, −0.34]|−0.39 [−1.08, +0.24]|+3.22 [+2.31, +4.18]|−0.26 [−1.91, +1.34]|0.00 [0.00, 0.00]|−0.12 [−0.24, 0.00]|−0.14 [−0.46, +0.17]|−4.47 [−6.65, −2.24]|
|OneVision · POPE-derived|C→FP2|−5.52 [−8.03, −3.15]|−3.46 [−5.08, −1.92]|−3.27 [−4.19, −2.40]|+1.28 [+0.47, +2.11]|+2.96 [+1.08, +4.80]|0.00 [0.00, 0.00]|−0.43 [−0.61, −0.26]|−1.06 [−1.51, −0.65]|−2.25 [−4.73, +0.13]|
|OneVision · Objects365|C→Where|+1.41 [+0.03, +2.83]|+1.82 [+0.82, +2.81]|+2.60 [+2.06, +3.10]|+4.89 [+4.19, +5.58]|+0.16 [−0.63, +0.95]|0.00 [0.00, 0.00]|+0.45 [+0.31, +0.59]|+1.42 [+1.06, +1.76]|−1.19 [−2.61, +0.31]|
|OneVision · Objects365|C→FP2|−1.37 [−2.97, +0.16]|−0.13 [−1.41, +0.99]|−0.47 [−1.04, +0.07]|+2.06 [+1.35, +2.75]|−3.26 [−4.35, −2.21]|0.00 [0.00, 0.00]|−0.38 [−0.54, −0.23]|−0.57 [−0.97, −0.20]|−0.90 [−2.47, +0.71]|
|OneVision · MSCOCO|C→Where|−1.40 [−2.24, −0.52]|+0.03 [−0.47, +0.53]|+0.73 [+0.32, +1.11]|+4.61 [+3.95, +5.29]|+2.21 [+1.29, +3.14]|0.00 [0.00, 0.00]|−0.15 [−0.23, −0.08]|−0.03 [−0.25, +0.19]|−2.12 [−3.02, −1.18]|
|OneVision · MSCOCO|C→FP2|−10.51 [−11.84, −9.19]|−5.23 [−5.98, −4.46]|−1.87 [−2.32, −1.47]|+1.77 [+1.28, +2.28]|+1.54 [+0.24, +2.86]|0.00 [0.00, 0.00]|−0.52 [−0.62, −0.42]|−1.14 [−1.39, −0.91]|−8.64 [−10.02, −7.22]|

</details>

<details><summary>Reused images · fixed answers · 2,838 images · V2 minus each alternative in AUROC points, 95% intervals</summary>

|Model · source|View|vs InsLen|vs CLS|vs LSS|vs GLSIM|vs SVAR|vs GenericCAFe|vs V1|
|---|---|---|---|---|---|---|---|---|
|Macro|C|+8.70 [+7.78, +9.59]|+4.96 [+4.30, +5.63]|+15.19 [+14.49, +15.90]|+12.19 [+11.36, +13.00]|+14.66 [+13.63, +15.69]|+3.52 [+3.03, +4.05]|+1.38 [+1.02, +1.77]|
|Macro|Neutral|+13.77 [+12.78, +14.76]|+7.47 [+6.78, +8.16]|+15.58 [+14.83, +16.31]|+9.04 [+8.19, +9.87]|+18.93 [+17.87, +20.00]|+2.99 [+2.50, +3.52]|+1.06 [+0.68, +1.48]|
|Macro|Where|+12.52 [+11.61, +13.41]|+9.58 [+8.88, +10.26]|+16.22 [+15.51, +16.94]|+13.17 [+12.24, +14.06]|+12.42 [+11.41, +13.41]|+3.38 [+2.89, +3.90]|+1.46 [+1.10, +1.85]|
|Macro|Find|+20.82 [+19.77, +21.80]|+13.86 [+13.06, +14.60]|+14.19 [+13.43, +14.91]|+13.93 [+13.02, +14.83]|+13.36 [+12.40, +14.29]|+3.31 [+2.82, +3.83]|+1.17 [+0.81, +1.56]|
|Macro|FP2|+26.34 [+25.30, +27.39]|+18.15 [+17.34, +18.97]|+15.06 [+14.33, +15.78]|+12.25 [+11.38, +13.09]|+11.49 [+10.46, +12.50]|+3.36 [+2.88, +3.87]|+1.43 [+1.07, +1.82]|
|Macro|Activity/attribute|+8.04 [+7.14, +9.00]|+5.88 [+5.17, +6.56]|+15.48 [+14.74, +16.22]|+17.86 [+16.95, +18.77]|+12.73 [+11.66, +13.79]|+3.18 [+2.67, +3.71]|+1.01 [+0.65, +1.40]|
|Macro|Mean|+15.03 [+14.26, +15.81]|+9.98 [+9.40, +10.55]|+15.29 [+14.57, +16.00]|+13.07 [+12.25, +13.86]|+13.93 [+12.97, +14.87]|+3.29 [+2.81, +3.81]|+1.25 [+0.90, +1.63]|
|Macro|Worst|+29.18 [+28.10, +30.25]|+19.28 [+18.42, +20.11]|+16.74 [+16.03, +17.46]|+18.10 [+17.25, +19.06]|+19.00 [+17.95, +20.08]|+2.85 [+2.33, +3.34]|+1.19 [+0.78, +1.57]|
|LLaVA · POPE-derived|C|+26.92 [+23.43, +30.34]|+7.36 [+5.87, +8.88]|+2.39 [+1.69, +3.10]|+12.69 [+10.33, +15.25]|+22.05 [+19.26, +24.69]|+7.41 [+4.78, +10.30]|+2.17 [+0.45, +4.00]|
|LLaVA · POPE-derived|Neutral|+22.82 [+19.60, +25.82]|+5.12 [+3.93, +6.32]|+2.62 [+1.89, +3.35]|+15.90 [+13.21, +18.80]|+22.44 [+19.51, +25.18]|+6.61 [+3.92, +9.51]|+1.93 [+0.07, +3.94]|
|LLaVA · POPE-derived|Where|+19.56 [+16.42, +22.67]|+4.13 [+2.97, +5.38]|+2.62 [+1.89, +3.37]|+18.15 [+15.37, +21.10]|+21.62 [+18.87, +24.28]|+6.76 [+4.13, +9.62]|+2.52 [+0.76, +4.43]|
|LLaVA · POPE-derived|Find|+42.30 [+38.26, +46.09]|+9.19 [+7.34, +11.07]|+2.01 [+1.36, +2.68]|+16.85 [+13.90, +20.00]|+19.41 [+16.78, +22.00]|+7.44 [+4.84, +10.32]|+2.94 [+1.13, +4.90]|
|LLaVA · POPE-derived|FP2|+33.48 [+29.47, +37.42]|+7.97 [+6.05, +9.96]|+1.90 [+1.27, +2.56]|+9.61 [+7.21, +12.12]|+16.81 [+14.12, +19.40]|+7.59 [+5.09, +10.42]|+4.00 [+2.17, +5.97]|
|LLaVA · POPE-derived|Activity/attribute|+19.27 [+15.94, +22.72]|+3.65 [+2.50, +4.84]|+2.63 [+1.91, +3.39]|+18.09 [+15.27, +21.06]|+19.02 [+16.28, +21.73]|+6.68 [+3.98, +9.62]|+2.24 [+0.48, +4.11]|
|LLaVA · POPE-derived|Mean|+27.39 [+24.34, +30.38]|+6.24 [+5.02, +7.50]|+2.36 [+1.69, +3.05]|+15.21 [+12.98, +17.79]|+20.23 [+17.78, +22.57]|+7.08 [+4.50, +9.93]|+2.63 [+0.88, +4.54]|
|LLaVA · POPE-derived|Worst|+41.47 [+37.33, +45.06]|+8.36 [+6.59, +10.04]|+2.62 [+1.96, +3.40]|+18.02 [+15.85, +21.29]|+22.44 [+19.57, +25.13]|+6.61 [+3.85, +9.38]|+3.03 [+0.94, +5.00]|
|LLaVA · Objects365|C|+2.34 [+0.52, +4.26]|+0.76 [−0.10, +1.69]|+1.63 [+1.17, +2.07]|+10.54 [+8.50, +12.53]|+14.35 [+12.30, +16.35]|+5.69 [+3.56, +7.68]|−0.07 [−1.36, +1.20]|
|LLaVA · Objects365|Neutral|+5.60 [+3.77, +7.55]|+1.75 [+0.93, +2.57]|+1.70 [+1.25, +2.14]|+11.04 [+8.94, +13.00]|+19.85 [+17.64, +22.03]|+4.85 [+2.72, +6.83]|−0.74 [−2.13, +0.66]|
|LLaVA · Objects365|Where|+3.39 [+1.65, +5.23]|+2.03 [+1.20, +2.83]|+1.66 [+1.20, +2.11]|+13.43 [+11.28, +15.55]|+10.19 [+8.18, +12.22]|+4.93 [+2.83, +6.91]|−0.25 [−1.54, +0.97]|
|LLaVA · Objects365|Find|+12.74 [+10.52, +15.04]|+4.98 [+3.91, +6.04]|+1.47 [+1.03, +1.90]|+13.84 [+11.98, +15.71]|+12.52 [+10.62, +14.33]|+5.82 [+3.73, +7.84]|−0.80 [−2.10, +0.46]|
|LLaVA · Objects365|FP2|+22.99 [+20.68, +25.42]|+11.42 [+10.04, +12.84]|+1.33 [+0.90, +1.74]|+9.92 [+8.11, +11.75]|+10.88 [+8.86, +12.78]|+5.98 [+3.90, +7.95]|−0.48 [−1.86, +0.80]|
|LLaVA · Objects365|Activity/attribute|−0.74 [−2.41, +0.95]|−0.03 [−0.79, +0.71]|+2.00 [+1.54, +2.45]|+10.19 [+8.36, +12.00]|+11.66 [+9.71, +13.55]|+5.30 [+3.28, +7.38]|−1.89 [−3.18, −0.64]|
|LLaVA · Objects365|Mean|+7.72 [+6.06, +9.48]|+3.48 [+2.76, +4.23]|+1.63 [+1.19, +2.07]|+11.49 [+9.64, +13.28]|+13.24 [+11.29, +15.12]|+5.43 [+3.34, +7.44]|−0.70 [−1.99, +0.51]|
|LLaVA · Objects365|Worst|+21.86 [+19.52, +24.15]|+10.29 [+8.89, +11.65]|+1.70 [+1.26, +2.22]|+13.35 [+11.31, +15.42]|+19.85 [+17.61, +22.02]|+4.85 [+2.69, +6.80]|−0.32 [−1.68, +0.90]|
|LLaVA · MSCOCO|C|+14.57 [+12.92, +16.33]|+5.20 [+4.40, +6.06]|+3.54 [+2.99, +4.04]|+13.40 [+12.00, +14.81]|+28.31 [+26.78, +29.83]|+2.05 [+0.69, +3.49]|−1.14 [−1.95, −0.27]|
|LLaVA · MSCOCO|Neutral|+18.21 [+16.46, +20.09]|+5.66 [+4.95, +6.43]|+4.00 [+3.42, +4.54]|+16.82 [+15.29, +18.34]|+37.38 [+35.68, +38.99]|+1.16 [−0.22, +2.63]|−1.75 [−2.63, −0.79]|
|LLaVA · MSCOCO|Where|+7.02 [+5.74, +8.33]|+4.37 [+3.75, +5.02]|+4.12 [+3.55, +4.67]|+20.59 [+19.07, +22.16]|+22.96 [+21.42, +24.40]|+1.03 [−0.33, +2.51]|−1.38 [−2.18, −0.47]|
|LLaVA · MSCOCO|Find|+29.91 [+27.67, +32.31]|+7.81 [+6.81, +8.84]|+3.06 [+2.56, +3.56]|+23.11 [+21.43, +24.73]|+20.95 [+19.45, +22.39]|+2.41 [+1.11, +3.82]|−0.91 [−1.71, −0.01]|
|LLaVA · MSCOCO|FP2|+44.10 [+42.06, +46.18]|+18.60 [+17.23, +19.97]|+2.82 [+2.33, +3.31]|+11.43 [+10.14, +12.71]|+20.95 [+19.41, +22.40]|+2.84 [+1.52, +4.24]|−0.68 [−1.48, +0.21]|
|LLaVA · MSCOCO|Activity/attribute|+4.80 [+3.36, +6.23]|+1.33 [+0.78, +1.88]|+4.08 [+3.53, +4.58]|+23.52 [+21.74, +25.30]|+21.83 [+20.25, +23.34]|+1.01 [−0.35, +2.43]|−1.96 [−2.76, −1.08]|
|LLaVA · MSCOCO|Mean|+19.77 [+18.34, +21.25]|+7.16 [+6.51, +7.87]|+3.60 [+3.08, +4.10]|+18.15 [+16.82, +19.49]|+25.40 [+24.01, +26.74]|+1.75 [+0.42, +3.17]|−1.30 [−2.11, −0.43]|
|LLaVA · MSCOCO|Worst|+42.27 [+40.18, +44.26]|+16.77 [+15.35, +18.08]|+4.09 [+3.59, +4.68]|+23.52 [+21.71, +25.21]|+37.23 [+35.49, +38.78]|+1.01 [−0.41, +2.37]|−1.41 [−2.28, −0.61]|
|Qwen · POPE-derived|C|+17.94 [+14.03, +21.85]|+18.33 [+14.38, +22.26]|+39.37 [+34.58, +43.77]|+31.21 [+26.39, +35.64]|+17.50 [+13.28, +21.71]|−0.11 [−0.21, −0.02]|+0.38 [+0.04, +0.73]|
|Qwen · POPE-derived|Neutral|+23.02 [+19.09, +27.00]|+23.61 [+19.63, +27.66]|+38.67 [+33.92, +43.10]|+20.53 [+15.91, +24.83]|+21.54 [+17.40, +25.80]|−0.07 [−0.17, +0.02]|+0.32 [−0.02, +0.68]|
|Qwen · POPE-derived|Where|+38.76 [+34.65, +43.03]|+39.75 [+35.53, +44.08]|+43.82 [+39.10, +48.05]|+33.72 [+28.71, +38.40]|+7.95 [+4.38, +11.49]|−0.16 [−0.26, −0.07]|+0.31 [−0.03, +0.67]|
|Qwen · POPE-derived|Find|+49.77 [+44.88, +54.53]|+50.03 [+45.12, +54.82]|+36.77 [+32.02, +41.16]|+32.09 [+27.08, +37.04]|+10.43 [+6.86, +13.94]|−0.05 [−0.14, +0.05]|+0.42 [+0.07, +0.81]|
|Qwen · POPE-derived|FP2|+41.26 [+37.17, +45.43]|+40.89 [+36.76, +45.01]|+37.86 [+33.15, +42.23]|+37.39 [+32.20, +42.36]|+7.39 [+3.81, +10.96]|−0.07 [−0.17, +0.02]|+0.43 [+0.08, +0.80]|
|Qwen · POPE-derived|Activity/attribute|+24.18 [+20.34, +28.17]|+25.38 [+21.51, +29.43]|+39.75 [+34.98, +44.07]|+35.84 [+30.66, +40.70]|+9.28 [+5.38, +13.03]|−0.08 [−0.18, 0.00]|+0.31 [−0.02, +0.66]|
|Qwen · POPE-derived|Mean|+32.49 [+29.23, +35.64]|+33.00 [+29.74, +36.18]|+39.37 [+34.62, +43.71]|+31.80 [+27.02, +36.15]|+12.35 [+8.88, +15.86]|−0.09 [−0.18, 0.00]|+0.36 [+0.02, +0.71]|
|Qwen · POPE-derived|Worst|+49.66 [+44.77, +54.37]|+49.92 [+45.02, +54.69]|+43.82 [+39.10, +48.05]|+37.30 [+32.36, +42.35]|+21.46 [+17.29, +25.72]|−0.16 [−0.26, −0.07]|+0.34 [+0.01, +0.72]|
|Qwen · Objects365|C|+4.18 [+2.13, +6.36]|+4.52 [+2.44, +6.73]|+33.68 [+30.97, +36.35]|+11.18 [+8.72, +13.87]|+3.59 [+1.24, +5.98]|−0.33 [−0.41, −0.25]|+1.26 [+0.98, +1.52]|
|Qwen · Objects365|Neutral|+10.41 [+8.30, +12.67]|+10.03 [+7.90, +12.28]|+33.80 [+31.01, +36.50]|+0.35 [−2.06, +2.87]|+6.64 [+4.29, +8.97]|−0.32 [−0.41, −0.25]|+1.28 [+1.00, +1.53]|
|Qwen · Objects365|Where|+12.24 [+9.96, +14.55]|+12.81 [+10.48, +15.19]|+35.52 [+32.81, +38.21]|+10.62 [+8.01, +13.42]|+1.59 [−0.61, +3.96]|−0.37 [−0.46, −0.29]|+1.19 [+0.92, +1.45]|
|Qwen · Objects365|Find|+21.08 [+18.76, +23.52]|+21.42 [+18.98, +23.93]|+29.10 [+26.32, +31.79]|+11.46 [+8.62, +14.31]|+5.12 [+2.99, +7.34]|−0.17 [−0.26, −0.08]|+1.27 [+0.99, +1.52]|
|Qwen · Objects365|FP2|+27.19 [+24.85, +29.65]|+27.88 [+25.53, +30.36]|+33.18 [+30.41, +35.84]|+9.97 [+7.20, +12.93]|+4.54 [+2.40, +6.79]|−0.31 [−0.39, −0.23]|+1.25 [+0.98, +1.51]|
|Qwen · Objects365|Activity/attribute|+8.64 [+6.34, +11.02]|+9.20 [+6.87, +11.65]|+34.05 [+31.28, +36.78]|+22.89 [+20.17, +25.67]|+2.80 [+0.51, +5.28]|−0.32 [−0.40, −0.24]|+1.22 [+0.95, +1.47]|
|Qwen · Objects365|Mean|+13.96 [+12.22, +15.83]|+14.31 [+12.53, +16.23]|+33.22 [+30.54, +35.85]|+11.08 [+8.68, +13.63]|+4.05 [+1.92, +6.27]|−0.30 [−0.39, −0.22]|+1.24 [+0.97, +1.50]|
|Qwen · Objects365|Worst|+27.12 [+24.79, +29.58]|+27.81 [+25.47, +30.30]|+35.52 [+32.81, +38.21]|+22.83 [+20.11, +25.62]|+6.59 [+4.25, +8.92]|−0.37 [−0.46, −0.29]|+1.23 [+0.95, +1.49]|
|Qwen · MSCOCO|C|+4.14 [+2.63, +5.65]|+4.39 [+2.86, +5.94]|+48.02 [+45.53, +50.34]|+22.29 [+20.40, +24.18]|+12.16 [+10.10, +14.09]|−0.09 [−0.13, −0.05]|+0.51 [+0.36, +0.68]|
|Qwen · MSCOCO|Neutral|+10.59 [+9.00, +12.13]|+10.73 [+9.10, +12.29]|+49.67 [+47.12, +52.04]|+16.29 [+14.35, +18.20]|+18.01 [+15.89, +20.01]|−0.09 [−0.14, −0.05]|+0.43 [+0.27, +0.61]|
|Qwen · MSCOCO|Where|+17.42 [+15.45, +19.55]|+18.31 [+16.27, +20.45]|+51.85 [+49.36, +54.17]|+25.09 [+22.71, +27.42]|+14.37 [+12.48, +16.15]|−0.12 [−0.16, −0.07]|+0.42 [+0.26, +0.59]|
|Qwen · MSCOCO|Find|+27.69 [+25.44, +29.87]|+27.91 [+25.67, +30.10]|+45.28 [+42.71, +47.76]|+28.06 [+25.79, +30.25]|+17.69 [+15.93, +19.37]|−0.04 [−0.09, 0.00]|+0.50 [+0.34, +0.67]|
|Qwen · MSCOCO|FP2|+45.27 [+43.10, +47.43]|+46.47 [+44.30, +48.67]|+47.58 [+45.06, +49.94]|+31.41 [+28.89, +33.74]|+12.89 [+11.21, +14.58]|−0.08 [−0.12, −0.03]|+0.50 [+0.34, +0.68]|
|Qwen · MSCOCO|Activity/attribute|+9.68 [+8.02, +11.35]|+10.23 [+8.53, +11.97]|+48.48 [+45.95, +50.92]|+41.48 [+39.32, +43.62]|+11.62 [+9.62, +13.52]|−0.07 [−0.12, −0.03]|+0.45 [+0.29, +0.63]|
|Qwen · MSCOCO|Mean|+19.13 [+17.81, +20.48]|+19.67 [+18.34, +21.04]|+48.48 [+45.97, +50.83]|+27.44 [+25.56, +29.29]|+14.46 [+12.76, +16.06]|−0.08 [−0.13, −0.04]|+0.47 [+0.31, +0.64]|
|Qwen · MSCOCO|Worst|+45.22 [+43.05, +47.40]|+46.42 [+44.24, +48.63]|+51.85 [+49.36, +54.17]|+41.44 [+39.28, +43.58]|+17.98 [+16.29, +20.00]|−0.12 [−0.16, −0.07]|+0.49 [+0.33, +0.66]|
|OneVision · POPE-derived|C|+3.29 [+1.56, +5.03]|+2.18 [+1.06, +3.26]|+3.41 [+2.25, +4.54]|+2.56 [+1.24, +3.84]|+11.21 [+8.61, +13.75]|+2.43 [+1.03, +3.86]|+0.80 [−0.34, +1.87]|
|OneVision · POPE-derived|Neutral|+5.91 [+3.52, +8.28]|+2.59 [+1.36, +3.85]|+4.22 [+2.91, +5.52]|+0.95 [−0.32, +2.17]|+12.72 [+10.05, +15.40]|+2.26 [+0.92, +3.61]|+0.83 [−0.32, +1.88]|
|OneVision · POPE-derived|Where|+8.01 [+5.65, +10.32]|+3.41 [+2.05, +4.71]|+3.66 [+2.45, +4.87]|−0.80 [−1.89, +0.22]|+11.33 [+8.97, +13.64]|+2.29 [+0.89, +3.76]|+0.78 [−0.40, +1.87]|
|OneVision · POPE-derived|Find|+3.31 [+1.25, +5.46]|+3.01 [+1.71, +4.25]|+4.88 [+3.50, +6.26]|+1.20 [+0.03, +2.39]|+9.46 [+7.05, +11.83]|+1.50 [+0.08, +2.91]|+0.13 [−1.03, +1.17]|
|OneVision · POPE-derived|FP2|+7.76 [+4.93, +10.53]|+4.58 [+2.76, +6.37]|+5.62 [+4.14, +7.10]|+0.22 [−0.87, +1.31]|+7.19 [+4.84, +9.53]|+1.37 [−0.04, +2.75]|+0.17 [−1.01, +1.30]|
|OneVision · POPE-derived|Activity/attribute|+0.03 [−1.56, +1.59]|+1.08 [+0.01, +2.18]|+3.98 [+2.77, +5.21]|+2.73 [+1.32, +4.20]|+14.36 [+11.48, +17.22]|+1.93 [+0.51, +3.36]|+0.52 [−0.65, +1.62]|
|OneVision · POPE-derived|Mean|+4.72 [+3.15, +6.30]|+2.81 [+1.81, +3.80]|+4.30 [+3.07, +5.55]|+1.14 [+0.07, +2.18]|+11.05 [+8.84, +13.18]|+1.96 [+0.59, +3.33]|+0.54 [−0.61, +1.59]|
|OneVision · POPE-derived|Worst|+7.76 [+5.71, +10.57]|+4.58 [+2.81, +6.35]|+5.62 [+4.11, +7.08]|+2.17 [+0.78, +3.69]|+13.81 [+11.02, +16.79]|+1.37 [−0.07, +2.73]|+0.17 [−1.02, +1.28]|
|OneVision · Objects365|C|+3.55 [+2.00, +5.20]|+0.80 [−0.28, +1.88]|+1.58 [+0.47, +2.63]|+2.36 [+1.11, +3.55]|+5.67 [+3.72, +7.62]|+9.72 [+8.38, +11.15]|+6.41 [+5.26, +7.56]|
|OneVision · Objects365|Neutral|+15.01 [+12.65, +17.13]|+4.40 [+2.74, +6.03]|+1.32 [+0.11, +2.51]|−1.78 [−3.14, −0.52]|+9.93 [+8.02, +11.85]|+8.83 [+7.53, +10.20]|+5.94 [+4.83, +7.08]|
|OneVision · Objects365|Where|+3.56 [+2.14, +5.02]|+0.40 [−0.64, +1.47]|+0.39 [−0.71, +1.49]|−1.11 [−2.25, −0.05]|+6.92 [+4.86, +8.96]|+11.14 [+9.79, +12.52]|+7.37 [+6.25, +8.51]|
|OneVision · Objects365|Find|−0.47 [−1.89, +1.07]|−1.22 [−2.35, −0.08]|+1.28 [+0.19, +2.36]|−1.26 [−2.38, −0.18]|+9.94 [+7.94, +12.03]|+9.33 [+7.90, +10.77]|+5.90 [+4.75, +7.02]|
|OneVision · Objects365|FP2|+4.35 [+2.60, +6.30]|+0.36 [−1.00, +1.69]|+1.47 [+0.33, +2.58]|−0.28 [−1.35, +0.76]|+8.36 [+6.34, +10.34]|+9.15 [+7.78, +10.59]|+6.21 [+5.04, +7.38]|
|OneVision · Objects365|Activity/attribute|+4.96 [+3.38, +6.63]|+1.33 [+0.25, +2.42]|+1.36 [+0.28, +2.50]|+2.97 [+1.65, +4.36]|+8.78 [+6.66, +10.98]|+10.13 [+8.72, +11.54]|+6.68 [+5.52, +7.88]|
|OneVision · Objects365|Mean|+5.16 [+3.96, +6.40]|+1.01 [+0.04, +1.97]|+1.23 [+0.13, +2.33]|+0.15 [−0.98, +1.21]|+8.27 [+6.42, +10.19]|+9.72 [+8.38, +11.12]|+6.42 [+5.26, +7.55]|
|OneVision · Objects365|Worst|+15.01 [+12.64, +17.11]|+4.40 [+2.74, +6.03]|+1.32 [+0.15, +2.55]|+1.67 [+0.48, +3.27]|+9.93 [+8.05, +11.92]|+8.83 [+7.53, +10.20]|+5.94 [+4.84, +7.08]|
|OneVision · MSCOCO|C|+1.32 [+0.43, +2.21]|+1.11 [+0.56, +1.70]|+3.07 [+2.30, +3.75]|+3.47 [+2.63, +4.30]|+17.09 [+15.62, +18.63]|+4.94 [+4.00, +5.99]|+2.06 [+1.31, +2.85]|
|OneVision · MSCOCO|Neutral|+12.40 [+10.71, +13.97]|+3.32 [+2.55, +4.10]|+4.19 [+3.34, +4.98]|+1.26 [+0.40, +2.06]|+21.83 [+20.17, +23.52]|+3.71 [+2.82, +4.72]|+1.30 [+0.56, +2.10]|
|OneVision · MSCOCO|Where|+2.69 [+1.78, +3.66]|+1.05 [+0.45, +1.67]|+2.31 [+1.57, +3.03]|−1.17 [−1.85, −0.50]|+14.85 [+13.37, +16.36]|+4.91 [+3.96, +5.91]|+2.18 [+1.43, +2.96]|
|OneVision · MSCOCO|Find|+1.08 [−0.03, +2.31]|+1.64 [+0.91, +2.39]|+3.82 [+3.03, +4.56]|+0.04 [−0.69, +0.73]|+14.74 [+13.19, +16.31]|+3.60 [+2.65, +4.64]|+1.09 [+0.33, +1.89]|
|OneVision · MSCOCO|FP2|+10.69 [+9.25, +12.14]|+5.21 [+4.28, +6.07]|+3.80 [+2.99, +4.56]|+0.56 [−0.12, +1.22]|+14.41 [+12.75, +16.06]|+3.80 [+2.85, +4.81]|+1.43 [+0.68, +2.23]|
|OneVision · MSCOCO|Activity/attribute|+1.56 [+0.58, +2.64]|+0.72 [+0.12, +1.37]|+3.03 [+2.31, +3.75]|+3.04 [+2.06, +4.01]|+15.25 [+13.65, +16.83]|+4.04 [+3.12, +5.04]|+1.57 [+0.81, +2.36]|
|OneVision · MSCOCO|Mean|+4.96 [+4.17, +5.81]|+2.18 [+1.63, +2.73]|+3.37 [+2.61, +4.08]|+1.20 [+0.48, +1.91]|+16.36 [+14.98, +17.77]|+4.17 [+3.26, +5.18]|+1.61 [+0.86, +2.38]|
|OneVision · MSCOCO|Worst|+12.28 [+10.61, +13.91]|+5.01 [+4.05, +5.89]|+4.08 [+3.27, +4.87]|+2.60 [+1.71, +3.58]|+21.72 [+20.06, +23.41]|+3.60 [+2.65, +4.63]|+1.23 [+0.42, +2.05]|

</details>

<details><summary>Reused images · natural answers · 2,838 images · AUROC / AP and lowest prompts</summary>

**Each score is AUROC / AP.** Macro gives equal weight to each model–dataset combination.

|Model · source|View|InsLen|CLS|LSS|GLSIM|SVAR|GenericCAFe|V1|V2|
|---|---|---|---|---|---|---|---|---|---|
|Macro|C|72.43 / 74.74|76.13 / 77.77|67.36 / 69.70|76.75 / 77.82|74.08 / 73.01|80.82 / 83.86|83.38 / 85.86|84.80 / 86.54|
|Macro|Neutral|70.27 / 73.30|77.87 / 79.85|70.24 / 73.43|84.76 / 85.70|83.12 / 80.30|80.64 / 84.13|83.83 / 86.65|86.28 / 88.30|
|Macro|Where|71.04 / 73.23|74.82 / 76.63|69.56 / 71.98|69.40 / 71.43|75.17 / 73.80|80.62 / 83.70|82.65 / 85.33|84.85 / 86.71|
|Macro|Find|60.80 / 65.74|68.81 / 72.99|71.81 / 77.32|71.56 / 74.22|64.12 / 66.49|76.41 / 82.56|78.89 / 84.41|80.54 / 85.24|
|Macro|FP2|53.40 / 58.04|62.75 / 65.70|68.56 / 71.95|71.90 / 74.57|66.23 / 67.63|78.12 / 82.62|79.70 / 83.88|81.47 / 84.96|
|Macro|Activity/attribute|75.28 / 77.21|77.49 / 79.13|68.16 / 70.07|68.96 / 69.98|71.61 / 67.89|80.74 / 83.84|82.52 / 85.18|83.81 / 85.84|
|Macro|Mean|67.20 / 70.38|72.98 / 75.35|69.28 / 72.41|73.89 / 75.62|72.39 / 71.52|79.56 / 83.45|81.83 / 85.22|83.62 / 86.27|
|Macro|Worst|51.68 / 56.40|62.26 / 65.24|65.84 / 68.17|66.71 / 68.31|56.98 / 59.97|76.38 / 82.40|78.22 / 83.77|79.34 / 84.26|
|LLaVA · POPE-derived|C|63.52 / 66.30|84.65 / 82.83|88.81 / 88.00|84.22 / 82.95|73.02 / 70.48|81.93 / 84.67|87.71 / 88.91|90.68 / 90.70|
|LLaVA · POPE-derived|Neutral|67.65 / 69.38|86.53 / 85.21|88.45 / 87.25|85.66 / 84.66|79.53 / 73.73|81.93 / 84.67|87.52 / 88.83|90.30 / 90.35|
|LLaVA · POPE-derived|Where|68.48 / 70.40|85.29 / 84.26|86.99 / 86.34|64.37 / 68.11|57.68 / 56.79|81.98 / 84.71|85.48 / 86.95|89.20 / 89.50|
|LLaVA · POPE-derived|Find|44.81 / 46.34|79.99 / 75.60|87.24 / 86.79|69.92 / 70.74|59.09 / 58.80|81.93 / 84.67|85.47 / 87.16|89.11 / 89.81|
|LLaVA · POPE-derived|FP2|53.26 / 53.48|81.28 / 79.80|88.20 / 87.29|75.08 / 76.23|59.76 / 59.34|81.98 / 84.71|84.63 / 86.21|89.96 / 90.31|
|LLaVA · POPE-derived|Activity/attribute|67.81 / 68.97|83.42 / 83.52|84.20 / 83.31|67.62 / 68.43|55.17 / 55.15|81.96 / 84.66|84.14 / 86.07|87.12 / 87.86|
|LLaVA · POPE-derived|Mean|60.92 / 62.48|83.53 / 81.87|87.31 / 86.50|74.48 / 75.19|64.04 / 62.38|81.95 / 84.68|85.83 / 87.36|89.39 / 89.76|
|LLaVA · POPE-derived|Worst|44.81 / 46.34|79.99 / 75.60|84.20 / 83.31|64.37 / 68.11|55.17 / 55.15|81.93 / 84.66|84.14 / 86.07|87.12 / 87.86|
|LLaVA · Objects365|C|71.26 / 72.22|73.51 / 75.45|73.24 / 76.11|66.33 / 66.41|60.60 / 60.31|66.93 / 72.11|74.30 / 77.14|74.43 / 77.63|
|LLaVA · Objects365|Neutral|68.53 / 70.03|74.11 / 75.62|74.56 / 76.33|71.15 / 69.94|65.12 / 60.35|66.88 / 72.07|75.26 / 77.55|75.78 / 78.03|
|LLaVA · Objects365|Where|70.09 / 71.54|73.42 / 76.19|74.33 / 77.09|64.57 / 67.22|58.09 / 56.99|66.87 / 72.05|73.17 / 76.51|75.54 / 78.54|
|LLaVA · Objects365|Find|60.34 / 59.09|70.47 / 70.76|74.98 / 76.01|67.83 / 66.15|58.08 / 55.78|66.90 / 72.08|74.59 / 77.22|76.32 / 78.44|
|LLaVA · Objects365|FP2|48.25 / 49.98|62.00 / 63.13|73.52 / 77.05|65.34 / 67.14|55.16 / 54.30|66.82 / 72.03|72.81 / 76.25|74.81 / 78.50|
|LLaVA · Objects365|Activity/attribute|74.12 / 74.34|74.28 / 75.58|72.26 / 73.01|66.53 / 68.85|53.49 / 52.75|66.86 / 72.04|73.53 / 76.08|74.10 / 76.32|
|LLaVA · Objects365|Mean|65.43 / 66.20|71.30 / 72.79|73.82 / 75.93|66.96 / 67.62|58.42 / 56.75|66.87 / 72.06|73.95 / 76.79|75.16 / 77.91|
|LLaVA · Objects365|Worst|48.25 / 49.98|62.00 / 63.13|72.26 / 73.01|64.57 / 66.15|53.49 / 52.75|66.82 / 72.03|72.81 / 76.08|74.10 / 76.32|
|LLaVA · MSCOCO|C|76.19 / 78.35|86.37 / 87.25|88.08 / 88.80|80.84 / 81.63|63.91 / 62.14|86.73 / 88.89|91.08 / 91.75|90.56 / 91.38|
|LLaVA · MSCOCO|Neutral|74.23 / 78.25|88.24 / 88.48|89.68 / 89.51|86.49 / 85.41|75.09 / 66.26|86.73 / 88.89|91.76 / 92.09|91.77 / 92.06|
|LLaVA · MSCOCO|Where|82.21 / 84.23|86.32 / 88.09|86.76 / 87.84|65.62 / 70.10|59.62 / 58.09|86.73 / 88.88|89.71 / 90.73|89.75 / 90.74|
|LLaVA · MSCOCO|Find|59.30 / 61.21|84.17 / 83.83|89.45 / 89.29|77.50 / 73.80|64.60 / 61.35|86.73 / 88.89|90.85 / 91.43|91.41 / 91.86|
|LLaVA · MSCOCO|FP2|41.15 / 50.02|69.52 / 69.81|87.05 / 88.01|75.02 / 76.66|56.81 / 55.12|86.73 / 88.88|89.67 / 90.75|89.75 / 90.89|
|LLaVA · MSCOCO|Activity/attribute|83.79 / 84.76|87.93 / 88.72|85.72 / 86.07|70.19 / 73.63|57.34 / 57.45|86.70 / 88.87|89.89 / 90.79|89.00 / 90.09|
|LLaVA · MSCOCO|Mean|69.48 / 72.80|83.76 / 84.36|87.79 / 88.25|75.94 / 76.87|62.90 / 60.07|86.72 / 88.88|90.50 / 91.26|90.37 / 91.17|
|LLaVA · MSCOCO|Worst|41.15 / 50.02|69.52 / 69.81|85.72 / 86.07|65.62 / 70.10|56.81 / 55.12|86.70 / 88.87|89.67 / 90.73|89.00 / 90.09|
|Qwen · POPE-derived|C|56.32 / 60.92|55.78 / 60.24|40.27 / 45.20|64.76 / 68.07|88.60 / 87.86|86.24 / 88.88|85.72 / 88.57|86.06 / 88.77|
|Qwen · POPE-derived|Neutral|56.16 / 63.07|55.88 / 62.36|40.29 / 49.84|78.86 / 86.06|89.25 / 89.77|85.63 / 89.85|85.07 / 89.54|85.48 / 89.75|
|Qwen · POPE-derived|Where|46.39 / 53.80|45.36 / 52.07|43.49 / 48.64|42.85 / 44.62|85.94 / 88.57|85.38 / 88.17|84.97 / 87.99|85.22 / 88.08|
|Qwen · POPE-derived|Find|30.61 / 50.68|30.19 / 50.52|51.38 / 67.33|50.75 / 62.76|44.34 / 59.09|72.07 / 84.96|72.32 / 85.17|72.05 / 84.94|
|Qwen · POPE-derived|FP2|33.47 / 46.87|33.26 / 46.17|46.44 / 55.31|51.89 / 57.43|66.87 / 77.28|76.20 / 84.53|75.64 / 84.18|76.10 / 84.45|
|Qwen · POPE-derived|Activity/attribute|60.89 / 64.22|59.73 / 62.34|44.15 / 48.79|53.34 / 53.05|85.20 / 83.87|86.20 / 88.84|85.81 / 88.62|86.09 / 88.76|
|Qwen · POPE-derived|Mean|47.31 / 56.59|46.70 / 55.61|44.33 / 52.52|57.08 / 62.00|76.70 / 81.07|81.95 / 87.54|81.59 / 87.34|81.83 / 87.46|
|Qwen · POPE-derived|Worst|30.61 / 46.87|30.19 / 46.17|40.27 / 45.20|42.85 / 44.62|44.34 / 59.09|72.07 / 84.53|72.32 / 84.18|72.05 / 84.45|
|Qwen · Objects365|C|57.86 / 62.54|57.12 / 62.13|32.02 / 39.14|65.02 / 69.02|75.98 / 73.97|72.98 / 77.58|71.42 / 76.63|72.58 / 77.30|
|Qwen · Objects365|Neutral|56.11 / 60.41|56.58 / 60.89|32.12 / 39.78|80.14 / 82.05|80.09 / 80.40|72.64 / 77.65|70.92 / 76.60|72.25 / 77.36|
|Qwen · Objects365|Where|56.08 / 57.61|55.43 / 56.84|35.65 / 41.79|61.23 / 64.43|87.52 / 85.92|72.43 / 77.25|70.95 / 76.37|72.10 / 77.01|
|Qwen · Objects365|Find|49.74 / 59.68|49.34 / 59.41|43.85 / 60.29|61.47 / 68.98|50.28 / 61.89|61.66 / 75.08|61.30 / 74.80|61.45 / 74.98|
|Qwen · Objects365|FP2|39.43 / 43.59|38.94 / 43.08|36.55 / 44.02|65.16 / 69.63|76.78 / 79.57|68.51 / 75.71|67.15 / 74.88|68.21 / 75.49|
|Qwen · Objects365|Activity/attribute|62.14 / 65.37|61.58 / 64.68|37.55 / 42.82|60.23 / 60.00|81.75 / 77.39|72.29 / 76.83|70.90 / 76.01|72.01 / 76.61|
|Qwen · Objects365|Mean|53.56 / 58.20|53.16 / 57.84|36.29 / 44.64|65.54 / 69.02|75.40 / 76.52|70.08 / 76.68|68.77 / 75.88|69.77 / 76.46|
|Qwen · Objects365|Worst|39.43 / 43.59|38.94 / 43.08|32.02 / 39.14|60.23 / 60.00|50.28 / 61.89|61.66 / 75.08|61.30 / 74.80|61.45 / 74.98|
|Qwen · MSCOCO|C|72.73 / 77.84|72.14 / 77.26|35.26 / 42.88|74.17 / 78.19|91.04 / 89.72|87.89 / 90.45|87.34 / 90.20|87.77 / 90.60|
|Qwen · MSCOCO|Neutral|68.99 / 76.65|69.12 / 76.63|34.74 / 47.51|86.26 / 90.42|91.13 / 91.26|87.62 / 91.75|87.06 / 91.45|87.51 / 91.83|
|Qwen · MSCOCO|Where|68.13 / 72.40|67.15 / 70.86|39.91 / 47.53|57.35 / 62.36|92.86 / 91.52|87.57 / 90.24|87.13 / 90.04|87.48 / 90.37|
|Qwen · MSCOCO|Find|46.94 / 60.42|46.84 / 60.30|46.75 / 66.49|55.44 / 68.84|46.87 / 60.55|74.29 / 86.14|74.07 / 85.93|74.18 / 86.11|
|Qwen · MSCOCO|FP2|35.77 / 45.75|34.80 / 42.97|41.91 / 51.29|57.60 / 67.93|68.46 / 77.03|78.29 / 85.19|77.66 / 84.88|78.19 / 85.34|
|Qwen · MSCOCO|Activity/attribute|76.07 / 79.92|75.53 / 78.89|39.62 / 47.43|55.40 / 61.27|90.33 / 86.46|87.70 / 90.42|87.21 / 90.14|87.61 / 90.56|
|Qwen · MSCOCO|Mean|61.44 / 68.83|60.93 / 67.82|39.70 / 50.52|64.37 / 71.50|80.11 / 82.76|83.89 / 89.03|83.41 / 88.77|83.79 / 89.14|
|Qwen · MSCOCO|Worst|35.77 / 45.75|34.80 / 42.97|34.74 / 42.88|55.40 / 61.27|46.87 / 60.55|74.29 / 85.19|74.07 / 84.88|74.18 / 85.34|
|OneVision · POPE-derived|C|89.89 / 89.05|90.01 / 89.36|87.76 / 86.70|91.06 / 90.12|73.71 / 75.55|91.29 / 92.09|92.83 / 93.31|92.91 / 92.69|
|OneVision · POPE-derived|Neutral|89.83 / 89.72|93.22 / 93.02|92.61 / 91.75|93.74 / 92.82|90.35 / 89.05|91.25 / 92.05|93.54 / 94.09|94.55 / 94.71|
|OneVision · POPE-derived|Where|85.25 / 85.65|91.14 / 91.32|90.72 / 90.05|94.56 / 93.29|87.29 / 82.94|91.33 / 92.14|92.78 / 93.39|93.73 / 93.79|
|OneVision · POPE-derived|Find|89.77 / 89.63|90.78 / 90.41|89.18 / 88.46|93.36 / 91.59|91.41 / 87.93|91.18 / 91.99|92.62 / 93.20|92.83 / 92.88|
|OneVision · POPE-derived|FP2|82.22 / 81.04|86.04 / 86.00|84.57 / 84.68|92.20 / 90.90|76.58 / 72.64|91.21 / 92.01|92.12 / 92.78|91.14 / 91.52|
|OneVision · POPE-derived|Activity/attribute|92.87 / 93.25|90.77 / 91.32|87.47 / 87.51|87.34 / 86.32|74.83 / 63.88|91.46 / 92.23|92.57 / 93.28|92.12 / 92.79|
|OneVision · POPE-derived|Mean|88.30 / 88.06|90.33 / 90.24|88.72 / 88.19|92.04 / 90.84|82.36 / 78.66|91.29 / 92.08|92.74 / 93.34|92.88 / 93.06|
|OneVision · POPE-derived|Worst|82.22 / 81.04|86.04 / 86.00|84.57 / 84.68|87.34 / 86.32|73.71 / 63.88|91.18 / 91.99|92.12 / 92.78|91.14 / 91.52|
|OneVision · Objects365|C|73.77 / 75.37|76.02 / 75.86|74.17 / 73.84|75.15 / 74.80|68.41 / 66.45|66.14 / 70.92|69.68 / 74.69|76.47 / 77.76|
|OneVision · Objects365|Neutral|64.97 / 64.34|81.50 / 80.69|83.92 / 82.94|84.44 / 83.73|83.53 / 80.31|65.87 / 71.09|71.76 / 76.84|83.19 / 84.25|
|OneVision · Objects365|Where|73.39 / 74.25|77.59 / 77.86|77.26 / 76.96|79.45 / 78.11|64.29 / 63.18|65.94 / 70.69|69.56 / 74.54|78.06 / 79.08|
|OneVision · Objects365|Find|75.90 / 76.31|77.00 / 76.15|74.45 / 72.73|75.20 / 73.07|70.71 / 64.77|65.94 / 70.58|69.12 / 73.82|76.00 / 76.18|
|OneVision · Objects365|FP2|69.16 / 71.97|74.26 / 74.71|73.10 / 73.38|74.64 / 74.17|60.70 / 61.14|65.86 / 70.67|68.11 / 73.46|74.92 / 76.54|
|OneVision · Objects365|Activity/attribute|70.61 / 73.76|74.48 / 76.04|74.91 / 74.33|73.44 / 72.31|67.81 / 63.85|66.09 / 71.35|68.94 / 74.28|75.51 / 77.49|
|OneVision · Objects365|Mean|71.30 / 72.67|76.81 / 76.88|76.30 / 75.70|77.05 / 76.03|69.24 / 66.62|65.97 / 70.88|69.53 / 74.60|77.36 / 78.55|
|OneVision · Objects365|Worst|64.97 / 64.34|74.26 / 74.71|73.10 / 72.73|73.44 / 72.31|60.70 / 61.14|65.86 / 70.58|68.11 / 73.46|74.92 / 76.18|
|OneVision · MSCOCO|C|90.30 / 90.07|89.53 / 89.55|86.60 / 86.63|89.21 / 89.19|71.43 / 70.66|87.26 / 89.17|90.32 / 91.51|91.78 / 92.06|
|OneVision · MSCOCO|Neutral|85.93 / 87.80|95.63 / 95.75|95.79 / 95.97|96.09 / 96.23|94.01 / 91.56|87.25 / 89.16|91.60 / 92.89|95.69 / 96.32|
|OneVision · MSCOCO|Where|89.35 / 89.22|91.70 / 92.22|90.94 / 91.60|94.63 / 94.61|83.26 / 80.20|87.33 / 89.22|90.08 / 91.48|92.58 / 93.29|
|OneVision · MSCOCO|Find|89.74 / 88.33|90.54 / 89.93|89.02 / 88.49|92.56 / 92.04|91.69 / 88.25|86.95 / 88.65|89.69 / 90.93|91.51 / 91.93|
|OneVision · MSCOCO|FP2|77.88 / 79.66|84.64 / 85.66|85.69 / 86.54|90.21 / 91.07|74.97 / 72.26|87.47 / 89.82|89.47 / 91.49|90.09 / 91.63|
|OneVision · MSCOCO|Activity/attribute|89.23 / 90.31|89.66 / 91.06|87.55 / 87.39|86.60 / 85.92|78.59 / 70.20|87.43 / 89.33|89.65 / 91.38|90.69 / 92.07|
|OneVision · MSCOCO|Mean|87.07 / 87.57|90.28 / 90.70|89.26 / 89.44|91.55 / 91.51|82.33 / 78.85|87.28 / 89.23|90.13 / 91.61|92.06 / 92.88|
|OneVision · MSCOCO|Worst|77.88 / 79.66|84.64 / 85.66|85.69 / 86.54|86.60 / 85.92|71.43 / 70.20|86.95 / 88.65|89.47 / 90.93|90.09 / 91.63|

Lowest AUROC prompt for each method. “All” means that all six tie exactly.

|Model · source|InsLen|CLS|LSS|GLSIM|SVAR|GenericCAFe|V1|V2|
|---|---|---|---|---|---|---|---|---|
|LLaVA · POPE-derived|Find|Find|Activity/attribute|Where|Activity/attribute|C, Neutral, Find|Activity/attribute|Activity/attribute|
|LLaVA · Objects365|FP2|FP2|Activity/attribute|Where|Activity/attribute|FP2|FP2|Activity/attribute|
|LLaVA · MSCOCO|FP2|FP2|Activity/attribute|Where|FP2|Activity/attribute|FP2|Activity/attribute|
|Qwen · POPE-derived|Find|Find|C|Where|Find|Find|Find|Find|
|Qwen · Objects365|FP2|FP2|C|Activity/attribute|Find|Find|Find|Find|
|Qwen · MSCOCO|FP2|FP2|Neutral|Activity/attribute|Find|Find|Find|Find|
|OneVision · POPE-derived|FP2|FP2|FP2|Activity/attribute|C|Find|FP2|FP2|
|OneVision · Objects365|Neutral|FP2|FP2|Activity/attribute|FP2|FP2|FP2|FP2|
|OneVision · MSCOCO|FP2|FP2|FP2|Activity/attribute|C|Find|FP2|FP2|

</details>

<details><summary>Reused images · natural answers · 2,838 images · coverage and paired prompt changes</summary>

The denominator for each class is the image count. A question with no scorable target still counts toward the denominator.

|Model · source|Question|Images eligible|Images scored|Pairs scored|Present|Absent|Present %|Absent %|
|---|---|---|---|---|---|---|---|---|
|LLaVA · POPE-derived|C|348|348|696|348|348|100.00|100.00|
|LLaVA · POPE-derived|Neutral|348|348|696|348|348|100.00|100.00|
|LLaVA · POPE-derived|Where|348|348|696|348|348|100.00|100.00|
|LLaVA · POPE-derived|Find|348|348|696|348|348|100.00|100.00|
|LLaVA · POPE-derived|FP2|348|348|696|348|348|100.00|100.00|
|LLaVA · POPE-derived|Activity/attribute|348|348|696|348|348|100.00|100.00|
|LLaVA · POPE-derived|C→FP2|348|348|696|348|348|100.00|100.00|
|LLaVA · POPE-derived|C→Where|348|348|696|348|348|100.00|100.00|
|LLaVA · Objects365|C|1242|1242|2484|1242|1242|100.00|100.00|
|LLaVA · Objects365|Neutral|1242|1242|2484|1242|1242|100.00|100.00|
|LLaVA · Objects365|Where|1242|1242|2484|1242|1242|100.00|100.00|
|LLaVA · Objects365|Find|1242|1242|2480|1241|1239|99.92|99.76|
|LLaVA · Objects365|FP2|1242|1242|2484|1242|1242|100.00|100.00|
|LLaVA · Objects365|Activity/attribute|1242|1242|2484|1242|1242|100.00|100.00|
|LLaVA · Objects365|C→FP2|1242|1242|2484|1242|1242|100.00|100.00|
|LLaVA · Objects365|C→Where|1242|1242|2484|1242|1242|100.00|100.00|
|LLaVA · MSCOCO|C|1248|1248|2496|1248|1248|100.00|100.00|
|LLaVA · MSCOCO|Neutral|1248|1248|2496|1248|1248|100.00|100.00|
|LLaVA · MSCOCO|Where|1248|1248|2496|1248|1248|100.00|100.00|
|LLaVA · MSCOCO|Find|1248|1248|2496|1248|1248|100.00|100.00|
|LLaVA · MSCOCO|FP2|1248|1248|2496|1248|1248|100.00|100.00|
|LLaVA · MSCOCO|Activity/attribute|1248|1248|2496|1248|1248|100.00|100.00|
|LLaVA · MSCOCO|C→FP2|1248|1248|2496|1248|1248|100.00|100.00|
|LLaVA · MSCOCO|C→Where|1248|1248|2496|1248|1248|100.00|100.00|
|Qwen · POPE-derived|C|348|348|696|348|348|100.00|100.00|
|Qwen · POPE-derived|Neutral|348|348|627|343|284|98.56|81.61|
|Qwen · POPE-derived|Where|348|348|696|348|348|100.00|100.00|
|Qwen · POPE-derived|Find|348|342|521|334|187|95.98|53.74|
|Qwen · POPE-derived|FP2|348|348|629|347|282|99.71|81.03|
|Qwen · POPE-derived|Activity/attribute|348|348|693|346|347|99.43|99.71|
|Qwen · POPE-derived|C→FP2|348|348|629|347|282|99.71|81.03|
|Qwen · POPE-derived|C→Where|348|348|696|348|348|100.00|100.00|
|Qwen · Objects365|C|1242|1242|2483|1241|1242|99.92|100.00|
|Qwen · Objects365|Neutral|1242|1242|2450|1236|1214|99.52|97.75|
|Qwen · Objects365|Where|1242|1242|2479|1238|1241|99.68|99.92|
|Qwen · Objects365|Find|1242|1217|1892|1186|706|95.49|56.84|
|Qwen · Objects365|FP2|1242|1242|2380|1233|1147|99.28|92.35|
|Qwen · Objects365|Activity/attribute|1242|1242|2467|1236|1231|99.52|99.11|
|Qwen · Objects365|C→FP2|1242|1242|2379|1232|1147|99.19|92.35|
|Qwen · Objects365|C→Where|1242|1242|2478|1237|1241|99.60|99.92|
|Qwen · MSCOCO|C|1248|1248|2495|1247|1248|99.92|100.00|
|Qwen · MSCOCO|Neutral|1248|1246|2288|1243|1045|99.60|83.73|
|Qwen · MSCOCO|Where|1248|1248|2487|1240|1247|99.36|99.92|
|Qwen · MSCOCO|Find|1248|1242|1893|1239|654|99.28|52.40|
|Qwen · MSCOCO|FP2|1248|1248|2342|1243|1099|99.60|88.06|
|Qwen · MSCOCO|Activity/attribute|1248|1248|2488|1247|1241|99.92|99.44|
|Qwen · MSCOCO|C→FP2|1248|1248|2342|1243|1099|99.60|88.06|
|Qwen · MSCOCO|C→Where|1248|1248|2487|1240|1247|99.36|99.92|
|OneVision · POPE-derived|C|348|348|691|346|345|99.43|99.14|
|OneVision · POPE-derived|Neutral|348|348|696|348|348|100.00|100.00|
|OneVision · POPE-derived|Where|348|348|695|347|348|99.71|100.00|
|OneVision · POPE-derived|Find|348|348|690|344|346|98.85|99.43|
|OneVision · POPE-derived|FP2|348|348|695|347|348|99.71|100.00|
|OneVision · POPE-derived|Activity/attribute|348|348|691|344|347|98.85|99.71|
|OneVision · POPE-derived|C→FP2|348|348|690|345|345|99.14|99.14|
|OneVision · POPE-derived|C→Where|348|348|690|345|345|99.14|99.14|
|OneVision · Objects365|C|1242|1242|2458|1228|1230|98.87|99.03|
|OneVision · Objects365|Neutral|1242|1242|2478|1239|1239|99.76|99.76|
|OneVision · Objects365|Where|1242|1242|2483|1241|1242|99.92|100.00|
|OneVision · Objects365|Find|1242|1237|2413|1200|1213|96.62|97.67|
|OneVision · Objects365|FP2|1242|1242|2483|1242|1241|100.00|99.92|
|OneVision · Objects365|Activity/attribute|1242|1241|2461|1227|1234|98.79|99.36|
|OneVision · Objects365|C→FP2|1242|1242|2457|1228|1229|98.87|98.95|
|OneVision · Objects365|C→Where|1242|1242|2458|1228|1230|98.87|99.03|
|OneVision · MSCOCO|C|1248|1247|2485|1241|1244|99.44|99.68|
|OneVision · MSCOCO|Neutral|1248|1248|2494|1247|1247|99.92|99.92|
|OneVision · MSCOCO|Where|1248|1248|2495|1247|1248|99.92|100.00|
|OneVision · MSCOCO|Find|1248|1248|2405|1164|1241|93.27|99.44|
|OneVision · MSCOCO|FP2|1248|1248|2491|1246|1245|99.84|99.76|
|OneVision · MSCOCO|Activity/attribute|1248|1248|2473|1236|1237|99.04|99.12|
|OneVision · MSCOCO|C→FP2|1248|1247|2481|1240|1241|99.36|99.44|
|OneVision · MSCOCO|C→Where|1248|1247|2485|1241|1244|99.44|99.68|

Matched AUROCs on the intersection for each contrast. Each entry is **C → second prompt**.

|Model · source|Prompts|InsLen|CLS|LSS|GLSIM|SVAR|GenericCAFe|V1|V2|
|---|---|---|---|---|---|---|---|---|---|
|LLaVA · POPE-derived|C→Where|63.52 → 68.48|84.65 → 85.29|88.81 → 86.99|84.22 → 64.37|73.02 → 57.68|81.93 → 81.98|87.71 → 85.48|90.68 → 89.20|
|LLaVA · POPE-derived|C→FP2|63.52 → 53.26|84.65 → 81.28|88.81 → 88.20|84.22 → 75.08|73.02 → 59.76|81.93 → 81.98|87.71 → 84.63|90.68 → 89.96|
|LLaVA · Objects365|C→Where|71.26 → 70.09|73.51 → 73.42|73.24 → 74.33|66.33 → 64.57|60.60 → 58.09|66.93 → 66.87|74.30 → 73.17|74.43 → 75.54|
|LLaVA · Objects365|C→FP2|71.26 → 48.25|73.51 → 62.00|73.24 → 73.52|66.33 → 65.34|60.60 → 55.16|66.93 → 66.82|74.30 → 72.81|74.43 → 74.81|
|LLaVA · MSCOCO|C→Where|76.19 → 82.21|86.37 → 86.32|88.08 → 86.76|80.84 → 65.62|63.91 → 59.62|86.73 → 86.73|91.08 → 89.71|90.56 → 89.75|
|LLaVA · MSCOCO|C→FP2|76.19 → 41.15|86.37 → 69.52|88.08 → 87.05|80.84 → 75.02|63.91 → 56.81|86.73 → 86.73|91.08 → 89.67|90.56 → 89.75|
|Qwen · POPE-derived|C→Where|56.32 → 46.39|55.78 → 45.36|40.27 → 43.49|64.76 → 42.85|88.60 → 85.94|86.24 → 85.38|85.72 → 84.97|86.06 → 85.22|
|Qwen · POPE-derived|C→FP2|56.45 → 33.47|55.99 → 33.26|40.93 → 46.44|64.18 → 51.89|87.08 → 66.87|86.21 → 76.20|85.66 → 75.64|86.04 → 76.10|
|Qwen · Objects365|C→Where|58.01 → 56.12|57.26 → 55.47|31.99 → 35.64|64.91 → 61.22|76.03 → 87.54|72.94 → 72.48|71.37 → 71.00|72.54 → 72.15|
|Qwen · Objects365|C→FP2|58.14 → 39.45|57.40 → 38.96|32.32 → 36.55|64.84 → 65.16|75.14 → 76.82|72.65 → 68.57|71.07 → 67.20|72.25 → 68.26|
|Qwen · MSCOCO|C→Where|72.94 → 68.13|72.34 → 67.15|35.02 → 39.91|74.18 → 57.35|91.04 → 92.86|87.84 → 87.57|87.29 → 87.13|87.72 → 87.48|
|Qwen · MSCOCO|C→FP2|72.58 → 35.77|72.01 → 34.80|35.57 → 41.91|73.36 → 57.60|90.26 → 68.46|87.60 → 78.29|87.02 → 77.66|87.48 → 78.19|
|OneVision · POPE-derived|C→Where|89.87 → 85.56|90.02 → 91.37|87.84 → 90.93|91.10 → 94.84|73.71 → 87.43|91.35 → 91.42|92.84 → 92.89|92.98 → 93.87|
|OneVision · POPE-derived|C→FP2|89.88 → 82.54|90.02 → 86.33|87.76 → 84.83|91.06 → 92.49|73.65 → 76.60|91.27 → 91.30|92.81 → 92.23|92.91 → 91.32|
|OneVision · Objects365|C→Where|73.77 → 73.77|76.02 → 77.85|74.17 → 77.38|75.15 → 79.54|68.41 → 64.43|66.14 → 66.18|69.68 → 69.80|76.47 → 78.24|
|OneVision · Objects365|C→FP2|73.77 → 69.28|76.02 → 74.33|74.16 → 73.22|75.14 → 74.86|68.41 → 60.80|66.17 → 66.09|69.70 → 68.34|76.48 → 75.12|
|OneVision · MSCOCO|C→Where|90.30 → 89.40|89.53 → 91.81|86.60 → 91.06|89.21 → 94.70|71.43 → 83.35|87.26 → 87.41|90.32 → 90.12|91.78 → 92.67|
|OneVision · MSCOCO|C→FP2|90.44 → 78.03|89.67 → 84.77|86.67 → 85.82|89.27 → 90.36|71.52 → 75.01|87.48 → 87.56|90.54 → 89.50|91.95 → 90.20|

Changes from C in pp with 95% intervals. Negative means the score separates the two classes less well. ΔG subtracts the LSS change from the InsLen change.

|Model · source|Change|InsLen|CLS|LSS|GLSIM|SVAR|GenericCAFe|V1|V2|ΔG|
|---|---|---|---|---|---|---|---|---|---|---|
|Macro|C→Where|−1.34 [−1.99, −0.70]|−1.27 [−1.88, −0.66]|+2.27 [+1.92, +2.62]|−7.29 [−8.05, −6.54]|+1.13 [+0.28, +2.00]|−0.15 [−0.28, −0.03]|−0.67 [−0.85, −0.51]|+0.10 [−0.09, +0.29]|−3.61 [−4.36, −2.90]|
|Macro|C→FP2|−19.00 [−20.08, −17.91]|−13.37 [−14.30, −12.48]|+1.11 [+0.64, +1.57]|−4.61 [−5.23, −3.97]|−7.47 [−8.58, −6.36]|−2.60 [−3.00, −2.24]|−3.58 [−4.01, −3.18]|−3.23 [−3.68, −2.79]|−20.11 [−21.27, −18.94]|
|LLaVA · POPE-derived|C→Where|+4.96 [+2.89, +7.02]|+0.64 [−0.46, +1.79]|−1.82 [−2.73, −0.98]|−19.85 [−22.95, −16.99]|−15.34 [−17.96, −12.68]|+0.05 [0.00, +0.17]|−2.23 [−2.87, −1.61]|−1.48 [−2.24, −0.76]|+6.78 [+4.68, +9.03]|
|LLaVA · POPE-derived|C→FP2|−10.26 [−14.00, −6.22]|−3.37 [−5.81, −0.93]|−0.60 [−1.60, +0.34]|−9.15 [−11.76, −6.57]|−13.25 [−16.38, −10.24]|+0.05 [0.00, +0.17]|−3.07 [−3.96, −2.26]|−0.72 [−1.56, +0.10]|−9.66 [−13.25, −5.78]|
|LLaVA · Objects365|C→Where|−1.17 [−2.17, −0.20]|−0.09 [−0.81, +0.60]|+1.09 [+0.54, +1.61]|−1.76 [−2.92, −0.67]|−2.51 [−3.86, −1.09]|−0.06 [−0.18, 0.00]|−1.13 [−1.61, −0.65]|+1.11 [+0.61, +1.58]|−2.26 [−3.26, −1.19]|
|LLaVA · Objects365|C→FP2|−23.01 [−25.22, −20.79]|−11.51 [−13.27, −9.73]|+0.28 [−0.35, +0.90]|−0.99 [−2.15, +0.15]|−5.43 [−6.83, −3.93]|−0.11 [−0.27, 0.00]|−1.50 [−2.10, −0.85]|+0.39 [−0.18, +0.97]|−23.28 [−25.40, −21.14]|
|LLaVA · MSCOCO|C→Where|+6.01 [+4.88, +7.10]|−0.05 [−0.65, +0.59]|−1.33 [−1.76, −0.90]|−15.22 [−16.73, −13.74]|−4.28 [−5.56, −3.00]|0.00 [−0.01, 0.00]|−1.37 [−1.67, −1.08]|−0.81 [−1.14, −0.51]|+7.34 [+6.18, +8.50]|
|LLaVA · MSCOCO|C→FP2|−35.05 [−37.06, −33.01]|−16.84 [−18.50, −15.12]|−1.04 [−1.57, −0.51]|−5.83 [−7.05, −4.62]|−7.10 [−8.67, −5.50]|0.00 [0.00, 0.00]|−1.41 [−1.80, −1.06]|−0.81 [−1.23, −0.39]|−34.01 [−35.82, −32.00]|
|Qwen · POPE-derived|C→Where|−9.93 [−13.46, −6.52]|−10.42 [−13.97, −6.97]|+3.22 [+1.44, +4.94]|−21.92 [−25.53, −18.31]|−2.66 [−5.59, +0.14]|−0.87 [−1.80, −0.09]|−0.75 [−1.72, +0.06]|−0.84 [−1.77, −0.06]|−13.15 [−16.98, −9.15]|
|Qwen · POPE-derived|C→FP2|−22.98 [−28.12, −17.99]|−22.72 [−27.79, −17.67]|+5.50 [+2.63, +8.31]|−12.29 [−15.86, −8.72]|−20.21 [−24.82, −15.46]|−10.01 [−13.09, −7.18]|−10.03 [−13.05, −7.20]|−9.94 [−12.95, −7.10]|−28.48 [−34.57, −22.51]|
|Qwen · Objects365|C→Where|−1.88 [−4.04, +0.31]|−1.79 [−4.01, +0.51]|+3.66 [+2.78, +4.55]|−3.69 [−5.39, −2.04]|+11.52 [+9.76, +13.37]|−0.46 [−1.01, +0.09]|−0.37 [−0.95, +0.18]|−0.39 [−0.94, +0.15]|−5.54 [−7.84, −3.25]|
|Qwen · Objects365|C→FP2|−18.69 [−21.18, −16.17]|−18.44 [−20.96, −15.92]|+4.23 [+3.11, +5.37]|+0.32 [−1.22, +1.82]|+1.68 [−0.45, +3.87]|−4.08 [−5.46, −2.82]|−3.87 [−5.27, −2.58]|−3.99 [−5.38, −2.72]|−22.92 [−25.48, −20.22]|
|Qwen · MSCOCO|C→Where|−4.81 [−6.81, −2.92]|−5.19 [−7.19, −3.28]|+4.89 [+3.97, +5.78]|−16.83 [−19.07, −14.60]|+1.81 [+0.52, +3.04]|−0.27 [−0.67, +0.14]|−0.16 [−0.56, +0.24]|−0.24 [−0.64, +0.16]|−9.71 [−11.89, −7.51]|
|Qwen · MSCOCO|C→FP2|−36.81 [−39.32, −34.25]|−37.21 [−39.72, −34.63]|+6.34 [+5.05, +7.61]|−15.77 [−17.81, −13.58]|−21.79 [−24.07, −19.53]|−9.30 [−10.75, −7.95]|−9.36 [−10.79, −7.97]|−9.28 [−10.74, −7.92]|−43.15 [−46.12, −40.16]|
|OneVision · POPE-derived|C→Where|−4.30 [−6.49, −2.24]|+1.36 [+0.07, +2.64]|+3.09 [+1.77, +4.48]|+3.73 [+2.43, +5.15]|+13.72 [+10.15, +17.16]|+0.08 [−0.06, +0.23]|+0.05 [−0.20, +0.31]|+0.89 [+0.18, +1.64]|−7.40 [−9.99, −4.82]|
|OneVision · POPE-derived|C→FP2|−7.34 [−10.17, −4.72]|−3.69 [−5.74, −1.71]|−2.93 [−4.90, −1.14]|+1.42 [+0.14, +2.83]|+2.95 [−0.64, +6.35]|+0.03 [−0.09, +0.17]|−0.59 [−0.88, −0.30]|−1.59 [−2.59, −0.66]|−4.41 [−7.45, −1.50]|
|OneVision · Objects365|C→Where|0.00 [−1.32, +1.34]|+1.83 [+0.80, +2.84]|+3.21 [+2.33, +4.02]|+4.39 [+3.51, +5.32]|−3.99 [−5.79, −2.13]|+0.03 [−0.36, +0.44]|+0.12 [−0.30, +0.53]|+1.78 [+1.12, +2.43]|−3.21 [−4.70, −1.66]|
|OneVision · Objects365|C→FP2|−4.49 [−6.05, −2.90]|−1.69 [−3.02, −0.44]|−0.94 [−2.04, +0.12]|−0.27 [−1.36, +0.76]|−7.61 [−9.34, −5.98]|−0.08 [−0.49, +0.32]|−1.36 [−1.81, −0.90]|−1.36 [−2.14, −0.59]|−3.55 [−5.29, −1.79]|
|OneVision · MSCOCO|C→Where|−0.90 [−1.76, −0.05]|+2.28 [+1.62, +2.96]|+4.46 [+3.65, +5.29]|+5.49 [+4.67, +6.33]|+11.92 [+9.88, +13.92]|+0.15 [+0.01, +0.35]|−0.21 [−0.43, +0.04]|+0.89 [+0.47, +1.32]|−5.36 [−6.41, −4.30]|
|OneVision · MSCOCO|C→FP2|−12.41 [−13.95, −10.92]|−4.90 [−5.92, −3.86]|−0.84 [−1.80, +0.10]|+1.09 [+0.32, +1.89]|+3.49 [+1.61, +5.39]|+0.08 [−0.11, +0.30]|−1.04 [−1.35, −0.74]|−1.75 [−2.33, −1.21]|−11.57 [−13.21, −10.00]|

</details>

<details><summary>Reused images · natural answers · 2,838 images · V2 minus each alternative in AUROC points, 95% intervals</summary>

|Model · source|View|vs InsLen|vs CLS|vs LSS|vs GLSIM|vs SVAR|vs GenericCAFe|vs V1|
|---|---|---|---|---|---|---|---|---|
|Macro|C|+12.38 [+11.39, +13.34]|+8.68 [+7.92, +9.43]|+17.45 [+16.73, +18.14]|+8.05 [+7.25, +8.77]|+10.73 [+9.75, +11.68]|+3.98 [+3.48, +4.54]|+1.42 [+1.07, +1.81]|
|Macro|Neutral|+16.01 [+15.02, +16.98]|+8.41 [+7.69, +9.10]|+16.04 [+15.31, +16.75]|+1.52 [+0.83, +2.18]|+3.16 [+2.38, +3.97]|+5.64 [+5.10, +6.22]|+2.45 [+2.07, +2.87]|
|Macro|Where|+13.81 [+12.91, +14.72]|+10.03 [+9.33, +10.69]|+15.29 [+14.55, +15.99]|+15.45 [+14.40, +16.38]|+9.68 [+8.87, +10.39]|+4.23 [+3.74, +4.77]|+2.20 [+1.81, +2.63]|
|Macro|Find|+19.74 [+18.66, +20.79]|+11.73 [+10.89, +12.52]|+8.73 [+7.88, +9.60]|+8.98 [+8.02, +9.93]|+16.42 [+15.46, +17.33]|+4.14 [+3.62, +4.69]|+1.65 [+1.26, +2.07]|
|Macro|FP2|+28.07 [+26.97, +29.15]|+18.72 [+17.89, +19.53]|+12.91 [+12.11, +13.67]|+9.56 [+8.70, +10.36]|+15.23 [+14.34, +16.05]|+3.35 [+2.85, +3.89]|+1.77 [+1.36, +2.21]|
|Macro|Activity/attribute|+8.52 [+7.56, +9.50]|+6.32 [+5.65, +6.99]|+15.65 [+14.92, +16.38]|+14.84 [+13.92, +15.74]|+12.19 [+11.29, +13.11]|+3.06 [+2.54, +3.61]|+1.29 [+0.90, +1.72]|
|Macro|Mean|+16.42 [+15.62, +17.19]|+10.65 [+10.09, +11.19]|+14.34 [+13.68, +14.99]|+9.73 [+9.00, +10.39]|+11.23 [+10.56, +11.84]|+4.07 [+3.56, +4.61]|+1.80 [+1.43, +2.20]|
|Macro|Worst|+27.66 [+26.50, +28.87]|+17.08 [+16.25, +18.01]|+13.50 [+12.72, +14.37]|+12.63 [+11.68, +13.72]|+22.36 [+21.43, +23.38]|+2.96 [+2.44, +3.53]|+1.11 [+0.70, +1.59]|
|LLaVA · POPE-derived|C|+27.16 [+23.72, +30.60]|+6.03 [+4.72, +7.46]|+1.87 [+1.24, +2.52]|+6.46 [+4.58, +8.38]|+17.66 [+14.78, +20.31]|+8.75 [+6.17, +11.63]|+2.97 [+1.40, +4.75]|
|LLaVA · POPE-derived|Neutral|+22.65 [+19.49, +25.62]|+3.76 [+2.82, +4.71]|+1.85 [+1.29, +2.44]|+4.64 [+3.10, +6.29]|+10.77 [+8.21, +13.24]|+8.37 [+5.67, +11.23]|+2.78 [+1.15, +4.58]|
|LLaVA · POPE-derived|Where|+20.72 [+17.46, +23.93]|+3.91 [+2.75, +5.17]|+2.21 [+1.50, +2.92]|+24.83 [+21.43, +28.30]|+31.52 [+28.97, +33.69]|+7.22 [+4.65, +10.08]|+3.72 [+1.79, +5.72]|
|LLaVA · POPE-derived|Find|+44.30 [+40.18, +48.19]|+9.12 [+7.32, +10.96]|+1.87 [+1.28, +2.51]|+19.19 [+16.20, +22.26]|+30.02 [+27.24, +32.58]|+7.18 [+4.67, +9.99]|+3.64 [+1.76, +5.67]|
|LLaVA · POPE-derived|FP2|+36.70 [+32.55, +40.71]|+8.68 [+6.69, +10.80]|+1.76 [+1.09, +2.40]|+14.88 [+12.28, +17.64]|+30.19 [+27.53, +32.49]|+7.98 [+5.45, +10.74]|+5.32 [+3.28, +7.46]|
|LLaVA · POPE-derived|Activity/attribute|+19.31 [+15.70, +22.89]|+3.69 [+2.50, +4.96]|+2.91 [+2.13, +3.74]|+19.50 [+16.24, +23.11]|+31.95 [+29.24, +34.57]|+5.15 [+2.41, +8.18]|+2.97 [+0.89, +5.10]|
|LLaVA · POPE-derived|Mean|+28.47 [+25.46, +31.48]|+5.87 [+4.71, +7.07]|+2.08 [+1.47, +2.73]|+14.92 [+12.83, +17.04]|+25.35 [+23.23, +27.23]|+7.44 [+4.87, +10.22]|+3.57 [+1.75, +5.53]|
|LLaVA · POPE-derived|Worst|+42.30 [+38.25, +46.15]|+7.13 [+5.33, +9.05]|+2.91 [+2.13, +3.74]|+22.74 [+19.25, +26.33]|+31.95 [+29.24, +34.57]|+5.19 [+2.45, +8.20]|+2.97 [+0.89, +5.14]|
|LLaVA · Objects365|C|+3.17 [+1.45, +4.97]|+0.91 [+0.10, +1.77]|+1.19 [+0.74, +1.60]|+8.10 [+6.31, +9.83]|+13.83 [+11.91, +15.74]|+7.50 [+5.45, +9.47]|+0.13 [−1.10, +1.31]|
|LLaVA · Objects365|Neutral|+7.25 [+5.55, +9.11]|+1.67 [+0.96, +2.39]|+1.22 [+0.81, +1.61]|+4.63 [+3.10, +6.16]|+10.67 [+8.77, +12.71]|+8.91 [+6.87, +10.83]|+0.52 [−0.74, +1.78]|
|LLaVA · Objects365|Where|+5.45 [+3.60, +7.32]|+2.11 [+1.27, +2.92]|+1.21 [+0.72, +1.65]|+10.97 [+9.17, +12.77]|+17.45 [+15.65, +19.17]|+8.67 [+6.70, +10.57]|+2.36 [+0.95, +3.69]|
|LLaVA · Objects365|Find|+15.98 [+13.77, +18.26]|+5.85 [+4.79, +6.89]|+1.34 [+0.90, +1.75]|+8.49 [+6.97, +10.01]|+18.25 [+16.31, +20.06]|+9.43 [+7.55, +11.36]|+1.73 [+0.36, +3.04]|
|LLaVA · Objects365|FP2|+26.56 [+24.10, +29.05]|+12.81 [+11.33, +14.31]|+1.30 [+0.80, +1.76]|+9.47 [+7.76, +11.22]|+19.65 [+17.70, +21.46]|+8.00 [+6.08, +9.93]|+2.01 [+0.47, +3.47]|
|LLaVA · Objects365|Activity/attribute|−0.02 [−1.78, +1.73]|−0.18 [−0.92, +0.55]|+1.84 [+1.42, +2.27]|+7.57 [+5.89, +9.25]|+20.61 [+18.64, +22.47]|+7.23 [+5.20, +9.31]|+0.57 [−0.83, +1.94]|
|LLaVA · Objects365|Mean|+9.73 [+8.09, +11.53]|+3.86 [+3.16, +4.60]|+1.35 [+0.90, +1.76]|+8.20 [+6.76, +9.71]|+16.74 [+15.09, +18.28]|+8.29 [+6.34, +10.21]|+1.22 [−0.11, +2.52]|
|LLaVA · Objects365|Worst|+25.85 [+23.29, +28.26]|+12.10 [+10.44, +13.67]|+1.84 [+1.28, +2.26]|+9.53 [+7.62, +11.35]|+20.61 [+18.58, +22.45]|+7.28 [+5.21, +9.30]|+1.29 [−0.39, +2.89]|
|LLaVA · MSCOCO|C|+14.36 [+12.83, +16.03]|+4.19 [+3.51, +4.94]|+2.48 [+2.03, +2.90]|+9.72 [+8.49, +10.92]|+26.65 [+25.09, +28.23]|+3.83 [+2.56, +5.22]|−0.52 [−1.23, +0.22]|
|LLaVA · MSCOCO|Neutral|+17.55 [+15.86, +19.24]|+3.54 [+2.98, +4.12]|+2.09 [+1.68, +2.50]|+5.28 [+4.27, +6.31]|+16.68 [+14.93, +18.39]|+5.05 [+3.79, +6.42]|+0.02 [−0.70, +0.75]|
|LLaVA · MSCOCO|Where|+7.54 [+6.24, +8.87]|+3.43 [+2.80, +4.06]|+2.99 [+2.46, +3.53]|+24.13 [+22.35, +25.93]|+30.12 [+28.76, +31.40]|+3.02 [+1.76, +4.36]|+0.03 [−0.80, +0.91]|
|LLaVA · MSCOCO|Find|+32.10 [+29.85, +34.43]|+7.24 [+6.31, +8.24]|+1.96 [+1.52, +2.39]|+13.90 [+12.45, +15.32]|+26.81 [+25.38, +28.25]|+4.68 [+3.51, +5.97]|+0.56 [−0.17, +1.34]|
|LLaVA · MSCOCO|FP2|+48.61 [+46.49, +50.69]|+20.23 [+18.74, +21.63]|+2.71 [+2.20, +3.22]|+14.74 [+13.25, +16.19]|+32.94 [+31.50, +34.31]|+3.03 [+1.79, +4.34]|+0.08 [−0.80, +1.02]|
|LLaVA · MSCOCO|Activity/attribute|+5.21 [+3.79, +6.60]|+1.07 [+0.58, +1.59]|+3.29 [+2.79, +3.78]|+18.82 [+17.12, +20.51]|+31.66 [+30.19, +33.12]|+2.30 [+1.01, +3.69]|−0.89 [−1.70, −0.04]|
|LLaVA · MSCOCO|Mean|+20.89 [+19.53, +22.30]|+6.61 [+6.02, +7.24]|+2.59 [+2.14, +3.03]|+14.43 [+13.20, +15.68]|+27.48 [+26.31, +28.59]|+3.65 [+2.43, +4.96]|−0.12 [−0.85, +0.68]|
|LLaVA · MSCOCO|Worst|+47.85 [+45.79, +49.96]|+19.48 [+17.96, +20.97]|+3.29 [+2.79, +3.78]|+23.38 [+21.55, +25.22]|+32.19 [+30.79, +33.70]|+2.30 [+1.01, +3.69]|−0.67 [−1.57, +0.35]|
|Qwen · POPE-derived|C|+29.74 [+25.07, +34.32]|+30.28 [+25.66, +34.93]|+45.79 [+41.27, +50.09]|+21.30 [+16.69, +25.46]|−2.54 [−5.66, +0.65]|−0.18 [−0.28, −0.09]|+0.34 [+0.02, +0.68]|
|Qwen · POPE-derived|Neutral|+29.32 [+24.75, +33.74]|+29.60 [+25.01, +34.01]|+45.19 [+40.26, +49.82]|+6.61 [+2.48, +10.58]|−3.78 [−7.09, −0.29]|−0.16 [−0.26, −0.07]|+0.41 [+0.07, +0.76]|
|Qwen · POPE-derived|Where|+38.83 [+34.74, +43.00]|+39.86 [+35.68, +44.06]|+41.74 [+36.91, +46.09]|+42.38 [+36.99, +47.39]|−0.72 [−4.17, +2.76]|−0.15 [−0.26, −0.05]|+0.25 [−0.07, +0.58]|
|Qwen · POPE-derived|Find|+41.44 [+35.91, +47.00]|+41.86 [+36.24, +47.47]|+20.67 [+14.82, +26.46]|+21.30 [+14.82, +27.45]|+27.71 [+22.61, +32.97]|−0.02 [−0.23, +0.19]|−0.27 [−0.86, +0.31]|
|Qwen · POPE-derived|FP2|+42.64 [+37.90, +47.16]|+42.84 [+38.09, +47.36]|+29.67 [+24.82, +34.79]|+24.21 [+18.68, +29.60]|+9.23 [+5.40, +13.26]|−0.10 [−0.25, +0.05]|+0.47 [+0.06, +0.91]|
|Qwen · POPE-derived|Activity/attribute|+25.20 [+21.32, +29.28]|+26.36 [+22.41, +30.46]|+41.93 [+37.42, +46.45]|+32.74 [+27.61, +37.74]|+0.88 [−2.81, +4.46]|−0.12 [−0.23, −0.02]|+0.28 [−0.05, +0.60]|
|Qwen · POPE-derived|Mean|+34.53 [+31.14, +37.72]|+35.13 [+31.74, +38.32]|+37.50 [+33.44, +41.51]|+24.76 [+20.57, +28.84]|+5.13 [+2.39, +7.75]|−0.12 [−0.22, −0.03]|+0.24 [−0.04, +0.54]|
|Qwen · POPE-derived|Worst|+41.44 [+36.32, +47.00]|+41.86 [+36.74, +47.47]|+31.78 [+26.61, +37.29]|+29.20 [+22.89, +35.03]|+27.71 [+22.61, +32.97]|−0.02 [−0.23, +0.19]|−0.27 [−0.86, +0.31]|
|Qwen · Objects365|C|+14.72 [+12.16, +17.41]|+15.47 [+12.86, +18.17]|+40.56 [+37.76, +43.27]|+7.56 [+5.20, +10.03]|−3.40 [−5.86, −0.98]|−0.40 [−0.48, −0.33]|+1.16 [+0.90, +1.42]|
|Qwen · Objects365|Neutral|+16.14 [+13.72, +18.68]|+15.67 [+13.24, +18.20]|+40.12 [+37.21, +42.85]|−7.90 [−10.18, −5.58]|−7.85 [−10.20, −5.54]|−0.39 [−0.48, −0.31]|+1.32 [+1.06, +1.59]|
|Qwen · Objects365|Where|+16.01 [+13.55, +18.46]|+16.67 [+14.20, +19.17]|+36.44 [+33.62, +39.25]|+10.87 [+8.15, +13.57]|−15.43 [−17.65, −13.36]|−0.33 [−0.41, −0.26]|+1.15 [+0.89, +1.42]|
|Qwen · Objects365|Find|+11.71 [+9.28, +14.31]|+12.11 [+9.52, +14.74]|+17.60 [+14.13, +20.93]|−0.02 [−3.12, +3.08]|+11.17 [+8.51, +13.71]|−0.21 [−0.31, −0.10]|+0.15 [−0.16, +0.47]|
|Qwen · Objects365|FP2|+28.78 [+26.09, +31.65]|+29.27 [+26.58, +32.14]|+31.66 [+28.60, +34.69]|+3.05 [+0.49, +5.57]|−8.57 [−10.76, −6.50]|−0.30 [−0.39, −0.23]|+1.06 [+0.80, +1.32]|
|Qwen · Objects365|Activity/attribute|+9.87 [+7.64, +12.25]|+10.43 [+8.13, +12.86]|+34.46 [+31.70, +37.11]|+11.78 [+9.24, +14.48]|−9.74 [−12.02, −7.42]|−0.28 [−0.36, −0.21]|+1.10 [+0.84, +1.37]|
|Qwen · Objects365|Mean|+16.21 [+14.35, +18.09]|+16.60 [+14.73, +18.50]|+33.48 [+30.82, +35.89]|+4.22 [+2.11, +6.40]|−5.64 [−7.46, −3.92]|−0.32 [−0.39, −0.25]|+0.99 [+0.77, +1.21]|
|Qwen · Objects365|Worst|+22.02 [+18.90, +25.22]|+22.51 [+19.38, +25.70]|+29.43 [+26.44, +32.52]|+1.22 [−1.39, +4.34]|+11.17 [+8.51, +13.71]|−0.21 [−0.31, −0.10]|+0.15 [−0.16, +0.47]|
|Qwen · MSCOCO|C|+15.03 [+12.87, +17.11]|+15.63 [+13.44, +17.75]|+52.51 [+50.07, +54.74]|+13.59 [+11.83, +15.41]|−3.27 [−4.95, −1.60]|−0.12 [−0.16, −0.08]|+0.43 [+0.28, +0.59]|
|Qwen · MSCOCO|Neutral|+18.52 [+16.42, +20.58]|+18.39 [+16.29, +20.45]|+52.77 [+50.12, +55.22]|+1.24 [−0.43, +2.89]|−3.62 [−5.30, −2.03]|−0.11 [−0.16, −0.07]|+0.44 [+0.28, +0.61]|
|Qwen · MSCOCO|Where|+19.35 [+17.31, +21.49]|+20.33 [+18.26, +22.50]|+47.57 [+45.03, +49.93]|+30.13 [+27.56, +32.73]|−5.38 [−6.95, −3.94]|−0.09 [−0.14, −0.05]|+0.35 [+0.20, +0.51]|
|Qwen · MSCOCO|Find|+27.24 [+24.72, +29.74]|+27.33 [+24.76, +29.94]|+27.43 [+24.14, +30.79]|+18.74 [+16.05, +21.42]|+27.30 [+24.65, +30.00]|−0.12 [−0.19, −0.04]|+0.10 [−0.14, +0.36]|
|Qwen · MSCOCO|FP2|+42.43 [+40.07, +44.79]|+43.39 [+41.03, +45.76]|+36.28 [+33.38, +39.11]|+20.60 [+18.19, +22.83]|+9.73 [+7.69, +11.77]|−0.10 [−0.15, −0.05]|+0.53 [+0.37, +0.70]|
|Qwen · MSCOCO|Activity/attribute|+11.54 [+9.77, +13.29]|+12.08 [+10.25, +13.90]|+47.99 [+45.40, +50.34]|+32.22 [+29.90, +34.50]|−2.72 [−4.42, −1.00]|−0.09 [−0.13, −0.04]|+0.40 [+0.25, +0.57]|
|Qwen · MSCOCO|Mean|+22.35 [+20.89, +23.81]|+22.86 [+21.38, +24.36]|+44.09 [+41.71, +46.39]|+19.42 [+17.77, +21.17]|+3.67 [+2.31, +4.93]|−0.10 [−0.14, −0.06]|+0.38 [+0.25, +0.52]|
|Qwen · MSCOCO|Worst|+38.41 [+35.98, +40.82]|+39.38 [+36.97, +41.74]|+39.44 [+36.63, +42.32]|+18.78 [+17.00, +21.77]|+27.30 [+24.65, +30.00]|−0.12 [−0.19, −0.04]|+0.10 [−0.14, +0.36]|
|OneVision · POPE-derived|C|+3.02 [+1.17, +4.83]|+2.90 [+1.66, +4.08]|+5.15 [+3.77, +6.53]|+1.85 [+0.58, +3.14]|+19.20 [+15.65, +22.67]|+1.62 [−0.03, +3.20]|+0.08 [−1.23, +1.29]|
|OneVision · POPE-derived|Neutral|+4.72 [+2.72, +6.75]|+1.33 [+0.63, +2.05]|+1.94 [+1.21, +2.73]|+0.81 [−0.01, +1.62]|+4.20 [+2.38, +6.08]|+3.31 [+1.54, +5.03]|+1.01 [−0.27, +2.25]|
|OneVision · POPE-derived|Where|+8.48 [+6.10, +10.96]|+2.59 [+1.44, +3.74]|+3.02 [+1.94, +4.12]|−0.83 [−1.92, +0.13]|+6.44 [+4.37, +8.30]|+2.40 [+0.92, +3.92]|+0.95 [−0.26, +2.13]|
|OneVision · POPE-derived|Find|+3.06 [+1.06, +5.19]|+2.05 [+0.99, +3.10]|+3.65 [+2.64, +4.68]|−0.53 [−1.59, +0.46]|+1.43 [−0.43, +3.12]|+1.65 [+0.13, +3.26]|+0.21 [−0.97, +1.44]|
|OneVision · POPE-derived|FP2|+8.92 [+5.99, +11.99]|+5.10 [+3.50, +6.75]|+6.58 [+5.15, +8.03]|−1.06 [−2.29, +0.04]|+14.56 [+11.84, +17.10]|−0.07 [−1.66, +1.55]|−0.98 [−2.44, +0.43]|
|OneVision · POPE-derived|Activity/attribute|−0.74 [−2.49, +0.85]|+1.36 [+0.34, +2.47]|+4.65 [+3.44, +5.94]|+4.79 [+3.13, +6.48]|+17.30 [+13.82, +20.93]|+0.66 [−0.82, +2.09]|−0.44 [−1.67, +0.69]|
|OneVision · POPE-derived|Mean|+4.58 [+3.02, +6.18]|+2.55 [+1.74, +3.37]|+4.16 [+3.21, +5.17]|+0.84 [−0.11, +1.72]|+10.52 [+8.78, +12.15]|+1.60 [+0.12, +3.07]|+0.14 [−1.04, +1.29]|
|OneVision · POPE-derived|Worst|+8.92 [+6.06, +11.99]|+5.10 [+3.50, +6.75]|+6.58 [+5.14, +8.03]|+3.81 [+1.83, +5.89]|+17.43 [+14.66, +21.19]|−0.04 [−1.62, +1.61]|−0.98 [−2.44, +0.43]|
|OneVision · Objects365|C|+2.70 [+1.27, +4.28]|+0.44 [−0.55, +1.45]|+2.30 [+1.09, +3.47]|+1.32 [+0.08, +2.48]|+8.05 [+5.97, +10.14]|+10.32 [+8.94, +11.78]|+6.79 [+5.61, +7.98]|
|OneVision · Objects365|Neutral|+18.22 [+16.25, +19.99]|+1.69 [+0.80, +2.57]|−0.73 [−1.42, −0.06]|−1.25 [−1.98, −0.56]|−0.33 [−1.70, +0.97]|+17.32 [+15.76, +19.03]|+11.44 [+10.16, +12.84]|
|OneVision · Objects365|Where|+4.66 [+3.21, +6.14]|+0.46 [−0.47, +1.39]|+0.80 [−0.17, +1.78]|−1.39 [−2.38, −0.43]|+13.77 [+12.23, +15.33]|+12.12 [+10.70, +13.62]|+8.49 [+7.29, +9.76]|
|OneVision · Objects365|Find|+0.11 [−1.40, +1.75]|−1.00 [−1.96, −0.04]|+1.56 [+0.68, +2.45]|+0.80 [−0.42, +2.00]|+5.29 [+3.49, +7.11]|+10.06 [+8.47, +11.65]|+6.88 [+5.51, +8.28]|
|OneVision · Objects365|FP2|+5.76 [+3.92, +7.75]|+0.66 [−0.50, +1.78]|+1.82 [+0.83, +2.79]|+0.28 [−0.71, +1.23]|+14.22 [+12.63, +15.81]|+9.07 [+7.59, +10.61]|+6.81 [+5.50, +8.17]|
|OneVision · Objects365|Activity/attribute|+4.90 [+3.25, +6.61]|+1.03 [+0.12, +1.96]|+0.61 [−0.30, +1.48]|+2.08 [+0.99, +3.17]|+7.70 [+5.96, +9.52]|+9.42 [+8.00, +10.88]|+6.57 [+5.38, +7.84]|
|OneVision · Objects365|Mean|+6.06 [+4.88, +7.26]|+0.55 [−0.20, +1.29]|+1.06 [+0.18, +1.94]|+0.31 [−0.58, +1.12]|+8.12 [+6.79, +9.42]|+11.38 [+10.02, +12.85]|+7.83 [+6.65, +9.04]|
|OneVision · Objects365|Worst|+9.95 [+7.72, +12.00]|+0.66 [−0.13, +1.82]|+1.82 [+0.83, +2.80]|+1.49 [+0.15, +2.80]|+14.22 [+12.63, +15.80]|+9.07 [+7.69, +10.68]|+6.81 [+5.50, +8.17]|
|OneVision · MSCOCO|C|+1.48 [+0.61, +2.39]|+2.25 [+1.66, +2.88]|+5.18 [+4.36, +5.95]|+2.57 [+1.76, +3.33]|+20.35 [+18.55, +22.21]|+4.52 [+3.51, +5.64]|+1.46 [+0.69, +2.29]|
|OneVision · MSCOCO|Neutral|+9.76 [+8.45, +11.01]|+0.07 [−0.28, +0.41]|−0.10 [−0.52, +0.28]|−0.40 [−0.84, +0.01]|+1.68 [+0.74, +2.58]|+8.44 [+7.40, +9.64]|+4.09 [+3.32, +4.90]|
|OneVision · MSCOCO|Where|+3.23 [+2.34, +4.22]|+0.88 [+0.36, +1.39]|+1.64 [+1.02, +2.22]|−2.05 [−2.72, −1.42]|+9.32 [+8.03, +10.60]|+5.25 [+4.30, +6.27]|+2.50 [+1.75, +3.30]|
|OneVision · MSCOCO|Find|+1.77 [+0.59, +3.03]|+0.98 [+0.40, +1.58]|+2.49 [+1.87, +3.08]|−1.05 [−1.67, −0.45]|−0.18 [−1.31, +0.91]|+4.56 [+3.51, +5.71]|+1.82 [+0.95, +2.66]|
|OneVision · MSCOCO|FP2|+12.21 [+10.61, +13.85]|+5.46 [+4.65, +6.26]|+4.41 [+3.70, +5.13]|−0.11 [−0.79, +0.55]|+15.13 [+13.75, +16.51]|+2.62 [+1.63, +3.74]|+0.63 [−0.24, +1.53]|
|OneVision · MSCOCO|Activity/attribute|+1.45 [+0.45, +2.46]|+1.03 [+0.50, +1.57]|+3.14 [+2.48, +3.79]|+4.08 [+3.23, +4.93]|+12.09 [+10.50, +13.78]|+3.26 [+2.24, +4.35]|+1.04 [+0.25, +1.87]|
|OneVision · MSCOCO|Mean|+4.99 [+4.22, +5.79]|+1.78 [+1.37, +2.18]|+2.79 [+2.23, +3.33]|+0.51 [−0.03, +1.00]|+9.73 [+8.85, +10.59]|+4.78 [+3.83, +5.83]|+1.92 [+1.17, +2.74]|
|OneVision · MSCOCO|Worst|+12.21 [+10.60, +13.85]|+5.46 [+4.64, +6.26]|+4.41 [+3.71, +5.13]|+3.49 [+2.41, +4.54]|+18.67 [+16.68, +20.68]|+3.15 [+2.09, +4.28]|+0.63 [−0.19, +1.56]|

</details>

<a id="coverage"></a>

## F. Coverage and sample size

Some natural answers omit the target or use a form we cannot match to a token. This happens more often for absent objects on Qwen. We computed two versions of the results.

- **Available** includes every target we could score for the question.
- **Common** keeps only targets we could score under all six questions for a given model. We use the same targets to recheck the fixed answers.

The table gives natural AUROC averaged over questions and then over model–dataset combinations. Each model has its own set of common targets.

The initial natural evaluation covered the first 256 of the 1,000 new MSCOCO images. We used the remaining 744 to check whether the gain held up as the sample grew. The split follows the image order fixed before evaluation. The full result includes both groups.

| Cohort | Pairs | InsLen | GenericCAFe | V1 | V2 | V2 − InsLen | V2 − GenericCAFe | V2 − V1 | V2 worst |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| New MSCOCO | Available | 74.03 | 86.56 | 88.56 | 89.18 | +15.15 [+14.27, +16.07] | +2.62 [+1.94, +3.28] | +0.62 [+0.17, +1.06] | 84.80 |
| New MSCOCO | Common | 74.97 | 86.19 | 88.24 | 88.81 | +13.84 [+12.90, +14.79] | +2.62 [+1.94, +3.30] | +0.57 [+0.11, +1.02] | 84.44 |
| First 256 | Available | 73.38 | 86.16 | 88.08 | 88.77 | +15.39 [+13.62, +17.23] | +2.61 [+1.17, +4.08] | +0.69 [−0.36, +1.71] | 84.74 |
| First 256 | Common | 73.95 | 86.04 | 88.07 | 88.65 | +14.70 [+12.72, +16.66] | +2.60 [+1.11, +4.12] | +0.58 [−0.49, +1.62] | 84.42 |
| Remaining 744 | Available | 74.26 | 86.70 | 88.72 | 89.33 | +15.07 [+14.03, +16.14] | +2.62 [+1.88, +3.42] | +0.61 [+0.12, +1.12] | 84.84 |
| Remaining 744 | Common | 75.33 | 86.24 | 88.29 | 88.87 | +13.54 [+12.44, +14.65] | +2.63 [+1.88, +3.44] | +0.58 [+0.08, +1.10] | 84.47 |
| Reused images | Available | 67.20 | 79.56 | 81.83 | 83.62 | +16.42 [+15.62, +17.19] | +4.07 [+3.56, +4.61] | +1.80 [+1.43, +2.20] | 79.34 |
| Reused images | Common | 68.24 | 79.44 | 81.78 | 83.51 | +15.26 [+14.39, +16.12] | +4.06 [+3.54, +4.59] | +1.73 [+1.36, +2.14] | 79.24 |

<details><summary>New MSCOCO · targets retained across all six prompts</summary>

|Model · source|Eligible|Kept|Images kept|Present|Absent|Present %|Absent %|
|---|---|---|---|---|---|---|---|
|LLaVA · MSCOCO|2000|2000|1000|1000|1000|100.00|100.00|
|Qwen · MSCOCO|2000|1428|991|984|444|98.40|44.40|
|OneVision · MSCOCO|2000|1917|997|931|986|93.10|98.60|

</details>

<details><summary>New MSCOCO · common pairs by model and question</summary>

**Fixed · AUROC / AP**

|Model · source|View|InsLen|CLS|LSS|GLSIM|SVAR|GenericCAFe|V1|V2|
|---|---|---|---|---|---|---|---|---|---|
|Macro|C|83.88 / 86.93|86.64 / 89.44|69.93 / 78.59|76.68 / 81.98|70.46 / 73.83|86.92 / 90.83|88.84 / 92.41|89.07 / 92.28|
|Macro|Neutral|77.35 / 82.97|83.56 / 87.39|67.98 / 77.03|77.94 / 82.74|63.41 / 67.25|86.92 / 90.83|88.66 / 92.29|88.38 / 91.79|
|Macro|Where|82.63 / 87.16|83.75 / 88.23|68.58 / 77.38|75.51 / 82.09|70.43 / 73.95|86.92 / 90.83|88.56 / 92.19|88.77 / 92.08|
|Macro|Find|71.66 / 77.67|78.09 / 83.20|69.82 / 78.75|73.64 / 77.62|70.49 / 74.16|86.92 / 90.83|88.75 / 92.34|88.66 / 92.01|
|Macro|FP2|56.94 / 67.21|65.82 / 72.61|69.45 / 78.35|75.83 / 80.75|72.55 / 75.32|86.92 / 90.83|88.81 / 92.37|88.94 / 92.26|
|Macro|Activity/attribute|85.87 / 89.78|86.58 / 90.54|68.81 / 77.96|68.28 / 75.39|70.97 / 75.66|86.92 / 90.83|88.72 / 92.28|88.51 / 91.97|
|Macro|Mean|76.39 / 81.95|80.74 / 85.24|69.09 / 78.01|74.65 / 80.10|69.72 / 73.36|86.92 / 90.83|88.73 / 92.31|88.72 / 92.07|
|Macro|Worst|56.91 / 67.21|65.82 / 72.61|67.55 / 76.43|68.28 / 74.51|62.71 / 66.60|86.92 / 90.83|88.43 / 92.11|88.25 / 91.64|
|LLaVA · MSCOCO|C|74.54 / 76.88|83.04 / 84.09|84.13 / 83.96|74.51 / 75.84|59.64 / 59.21|86.22 / 89.08|89.60 / 90.76|88.10 / 89.36|
|LLaVA · MSCOCO|Neutral|69.96 / 76.14|81.87 / 83.28|82.74 / 82.89|69.67 / 72.63|50.99 / 50.34|86.22 / 89.08|89.42 / 90.66|87.22 / 88.67|
|LLaVA · MSCOCO|Where|80.84 / 83.38|83.21 / 85.13|82.67 / 82.55|66.36 / 69.10|64.60 / 63.96|86.22 / 89.08|88.80 / 90.13|87.25 / 88.70|
|LLaVA · MSCOCO|Find|59.44 / 63.88|80.36 / 81.06|84.83 / 84.88|66.05 / 64.30|67.67 / 66.56|86.22 / 89.08|89.59 / 90.78|88.40 / 89.75|
|LLaVA · MSCOCO|FP2|46.68 / 54.84|70.81 / 70.65|85.51 / 85.56|77.33 / 77.90|68.74 / 66.68|86.22 / 89.08|89.88 / 90.88|88.85 / 90.13|
|LLaVA · MSCOCO|Activity/attribute|83.79 / 85.53|86.50 / 88.05|83.01 / 83.21|63.53 / 66.95|65.53 / 64.66|86.22 / 89.08|89.57 / 90.55|87.45 / 88.99|
|LLaVA · MSCOCO|Mean|69.21 / 73.44|80.96 / 82.04|83.82 / 83.84|69.58 / 71.12|62.86 / 61.90|86.22 / 89.08|89.48 / 90.63|87.88 / 89.27|
|LLaVA · MSCOCO|Worst|46.68 / 54.84|70.81 / 70.65|82.67 / 82.55|63.53 / 64.30|50.99 / 50.34|86.22 / 89.08|88.80 / 90.13|87.22 / 88.67|
|Qwen · MSCOCO|C|86.74 / 93.77|86.52 / 93.58|37.64 / 63.98|67.52 / 82.48|75.23 / 87.01|87.65 / 95.17|87.21 / 95.02|87.48 / 95.10|
|Qwen · MSCOCO|Neutral|81.57 / 90.95|81.46 / 90.97|35.57 / 62.48|75.13 / 87.37|68.24 / 81.47|87.65 / 95.17|87.29 / 95.05|87.47 / 95.10|
|Qwen · MSCOCO|Where|78.30 / 89.19|77.76 / 88.71|34.65 / 61.32|67.82 / 85.55|68.49 / 81.34|87.65 / 95.17|87.30 / 95.06|87.46 / 95.09|
|Qwen · MSCOCO|Find|65.65 / 80.26|65.76 / 80.02|39.29 / 65.95|65.66 / 79.83|66.14 / 79.50|87.65 / 95.17|87.31 / 95.06|87.51 / 95.11|
|Qwen · MSCOCO|FP2|43.55 / 65.48|42.02 / 62.34|37.08 / 63.70|60.50 / 74.64|70.79 / 83.04|87.65 / 95.17|87.26 / 95.04|87.48 / 95.10|
|Qwen · MSCOCO|Activity/attribute|83.55 / 92.52|83.21 / 92.13|36.70 / 63.89|54.37 / 73.80|71.01 / 85.04|87.65 / 95.17|87.31 / 95.06|87.49 / 95.10|
|Qwen · MSCOCO|Mean|73.23 / 85.36|72.79 / 84.63|36.82 / 63.56|65.16 / 80.61|69.98 / 82.90|87.65 / 95.17|87.28 / 95.05|87.48 / 95.10|
|Qwen · MSCOCO|Worst|43.55 / 65.48|42.02 / 62.34|34.65 / 61.32|54.37 / 73.80|66.14 / 79.50|87.65 / 95.17|87.21 / 95.02|87.46 / 95.09|
|OneVision · MSCOCO|C|90.35 / 90.13|90.35 / 90.65|88.02 / 87.82|88.02 / 87.62|76.52 / 75.27|86.90 / 88.24|89.72 / 91.43|91.63 / 92.39|
|OneVision · MSCOCO|Neutral|80.51 / 81.83|87.34 / 87.93|85.64 / 85.73|89.01 / 88.24|71.00 / 69.95|86.90 / 88.24|89.28 / 91.17|90.44 / 91.59|
|OneVision · MSCOCO|Where|88.76 / 88.91|90.28 / 90.85|88.41 / 88.28|92.35 / 91.60|78.20 / 76.54|86.90 / 88.24|89.59 / 91.39|91.60 / 92.44|
|OneVision · MSCOCO|Find|89.88 / 88.88|88.16 / 88.53|85.33 / 85.41|89.21 / 88.73|77.65 / 76.43|86.90 / 88.24|89.36 / 91.20|90.08 / 91.16|
|OneVision · MSCOCO|FP2|80.60 / 81.33|84.63 / 84.83|85.74 / 85.79|89.67 / 89.71|78.12 / 76.26|86.90 / 88.24|89.28 / 91.17|90.49 / 91.56|
|OneVision · MSCOCO|Activity/attribute|90.27 / 91.29|90.04 / 91.43|86.70 / 86.79|86.95 / 85.43|76.37 / 77.27|86.90 / 88.24|89.29 / 91.25|90.59 / 91.81|
|OneVision · MSCOCO|Mean|86.73 / 87.06|88.47 / 89.04|86.64 / 86.64|89.20 / 88.56|76.31 / 75.29|86.90 / 88.24|89.42 / 91.27|90.80 / 91.83|
|OneVision · MSCOCO|Worst|80.51 / 81.33|84.63 / 84.83|85.33 / 85.41|86.95 / 85.43|71.00 / 69.95|86.90 / 88.24|89.28 / 91.17|90.08 / 91.16|

Paired changes and ΔG (pp, 95% intervals)

|Model · source|Change|InsLen|CLS|LSS|GLSIM|SVAR|GenericCAFe|V1|V2|ΔG|
|---|---|---|---|---|---|---|---|---|---|---|
|Macro|C→Where|−1.24 [−2.06, −0.46]|−2.89 [−3.63, −2.18]|−1.35 [−1.60, −1.12]|−1.17 [−1.90, −0.39]|−0.03 [−1.15, +1.04]|0.00 [0.00, 0.00]|−0.28 [−0.36, −0.19]|−0.30 [−0.42, −0.19]|+0.11 [−0.76, +0.93]|
|Macro|C→FP2|−26.93 [−28.47, −25.40]|−20.82 [−22.15, −19.53]|−0.48 [−0.73, −0.23]|−0.85 [−1.66, −0.02]|+2.09 [+0.86, +3.26]|0.00 [0.00, 0.00]|−0.03 [−0.13, +0.06]|−0.13 [−0.25, −0.01]|−26.45 [−28.01, −24.87]|
|LLaVA · MSCOCO|C→Where|+6.30 [+5.09, +7.60]|+0.17 [−0.47, +0.81]|−1.47 [−1.80, −1.15]|−8.16 [−9.16, −7.22]|+4.96 [+4.17, +5.78]|0.00 [0.00, 0.00]|−0.80 [−1.03, −0.57]|−0.85 [−1.09, −0.63]|+7.77 [+6.53, +9.09]|
|LLaVA · MSCOCO|C→FP2|−27.86 [−30.03, −25.73]|−12.22 [−13.95, −10.59]|+1.38 [+1.09, +1.71]|+2.82 [+1.85, +3.81]|+9.10 [+8.08, +10.11]|0.00 [0.00, 0.00]|+0.29 [0.00, +0.58]|+0.75 [+0.53, +1.00]|−29.24 [−31.41, −27.14]|
|Qwen · MSCOCO|C→Where|−8.45 [−10.30, −6.58]|−8.76 [−10.69, −6.84]|−2.98 [−3.41, −2.58]|+0.31 [−1.76, +2.36]|−6.73 [−9.40, −4.31]|0.00 [0.00, 0.00]|+0.09 [+0.06, +0.13]|−0.02 [−0.04, −0.01]|−5.46 [−7.30, −3.62]|
|Qwen · MSCOCO|C→FP2|−43.19 [−46.12, −40.31]|−44.50 [−47.56, −41.45]|−0.56 [−1.04, −0.04]|−7.02 [−9.35, −4.74]|−4.44 [−6.76, −2.15]|0.00 [0.00, 0.00]|+0.05 [+0.02, +0.09]|0.00 [−0.02, +0.02]|−42.63 [−45.61, −39.73]|
|OneVision · MSCOCO|C→Where|−1.59 [−2.59, −0.64]|−0.07 [−0.63, +0.49]|+0.39 [−0.09, +0.83]|+4.33 [+3.64, +5.06]|+1.69 [+0.64, +2.74]|0.00 [0.00, 0.00]|−0.13 [−0.21, −0.05]|−0.03 [−0.28, +0.20]|−1.98 [−3.05, −0.92]|
|OneVision · MSCOCO|C→FP2|−9.75 [−11.28, −8.24]|−5.73 [−6.66, −4.84]|−2.28 [−2.75, −1.82]|+1.65 [+1.15, +2.21]|+1.60 [+0.09, +3.06]|0.00 [0.00, 0.00]|−0.44 [−0.55, −0.34]|−1.14 [−1.42, −0.87]|−7.47 [−9.10, −5.90]|

V2 differences for the mean, worst, Neutral and FP2 (pp, 95% intervals)

|Model · source|View|vs InsLen|vs CLS|vs LSS|vs GLSIM|vs SVAR|vs GenericCAFe|vs V1|
|---|---|---|---|---|---|---|---|---|
|Macro|Mean|+12.33 [+11.41, +13.30]|+7.98 [+7.24, +8.76]|+19.63 [+18.39, +20.81]|+14.07 [+12.95, +15.28]|+19.00 [+17.66, +20.40]|+1.80 [+1.07, +2.48]|0.00 [−0.47, +0.46]|
|Macro|Worst|+31.34 [+29.88, +32.95]|+22.43 [+21.08, +23.77]|+20.70 [+19.49, +21.86]|+19.97 [+18.46, +21.43]|+25.54 [+23.94, +27.17]|+1.33 [+0.58, +2.01]|−0.17 [−0.67, +0.31]|
|Macro|Neutral|+11.03 [+9.85, +12.31]|+4.82 [+3.92, +5.74]|+20.39 [+19.17, +21.60]|+10.44 [+9.24, +11.67]|+24.97 [+23.35, +26.59]|+1.45 [+0.72, +2.15]|−0.29 [−0.80, +0.22]|
|Macro|FP2|+31.99 [+30.38, +33.55]|+23.12 [+21.78, +24.47]|+19.49 [+18.26, +20.67]|+13.11 [+11.79, +14.50]|+16.39 [+14.87, +17.92]|+2.02 [+1.30, +2.70]|+0.13 [−0.32, +0.60]|
|LLaVA · MSCOCO|Mean|+18.67 [+17.15, +20.24]|+6.91 [+6.23, +7.66]|+4.06 [+3.52, +4.65]|+18.30 [+16.72, +19.90]|+25.01 [+23.52, +26.51]|+1.66 [+0.16, +3.16]|−1.60 [−2.51, −0.75]|
|LLaVA · MSCOCO|Worst|+40.54 [+38.27, +42.61]|+16.40 [+14.90, +17.82]|+4.55 [+3.99, +5.19]|+23.68 [+21.53, +25.75]|+36.23 [+34.32, +38.02]|+1.00 [−0.61, +2.48]|−1.58 [−2.62, −0.72]|
|LLaVA · MSCOCO|Neutral|+17.26 [+15.35, +19.24]|+5.35 [+4.61, +6.14]|+4.47 [+3.91, +5.09]|+17.54 [+15.75, +19.31]|+36.23 [+34.38, +38.06]|+1.00 [−0.60, +2.51]|−2.21 [−3.25, −1.27]|
|LLaVA · MSCOCO|FP2|+42.17 [+39.95, +44.36]|+18.03 [+16.61, +19.48]|+3.33 [+2.83, +3.90]|+11.52 [+9.93, +13.04]|+20.11 [+18.43, +21.76]|+2.63 [+1.16, +4.09]|−1.04 [−1.95, −0.19]|
|Qwen · MSCOCO|Mean|+14.25 [+12.48, +16.13]|+14.69 [+12.90, +16.58]|+50.66 [+47.35, +53.79]|+22.32 [+19.75, +25.14]|+17.50 [+15.05, +20.00]|−0.17 [−0.25, −0.09]|+0.20 [−0.02, +0.42]|
|Qwen · MSCOCO|Worst|+43.90 [+40.90, +46.91]|+45.43 [+42.32, +48.57]|+52.80 [+49.48, +55.97]|+33.09 [+29.98, +36.28]|+21.32 [+18.59, +24.21]|−0.19 [−0.28, −0.11]|+0.25 [+0.03, +0.46]|
|Qwen · MSCOCO|Neutral|+5.90 [+3.78, +8.08]|+6.02 [+3.85, +8.18]|+51.90 [+48.59, +55.08]|+12.34 [+9.67, +15.29]|+19.23 [+16.22, +22.26]|−0.18 [−0.26, −0.10]|+0.18 [−0.04, +0.40]|
|Qwen · MSCOCO|FP2|+43.93 [+40.92, +46.93]|+45.46 [+42.35, +48.59]|+50.40 [+47.10, +53.55]|+26.99 [+23.62, +30.59]|+16.69 [+14.02, +19.47]|−0.16 [−0.25, −0.08]|+0.22 [0.00, +0.44]|
|OneVision · MSCOCO|Mean|+4.08 [+3.11, +5.06]|+2.34 [+1.70, +3.02]|+4.16 [+3.28, +5.10]|+1.60 [+0.73, +2.49]|+14.49 [+12.88, +16.17]|+3.90 [+2.78, +5.00]|+1.39 [+0.50, +2.26]|
|OneVision · MSCOCO|Worst|+9.58 [+8.27, +11.49]|+5.46 [+4.38, +6.58]|+4.76 [+3.83, +5.76]|+3.13 [+1.99, +4.35]|+19.09 [+16.98, +21.09]|+3.18 [+2.02, +4.32]|+0.81 [−0.14, +1.81]|
|OneVision · MSCOCO|Neutral|+9.94 [+8.24, +11.64]|+3.10 [+2.21, +4.02]|+4.80 [+3.82, +5.84]|+1.43 [+0.41, +2.48]|+19.44 [+17.39, +21.43]|+3.54 [+2.43, +4.62]|+1.17 [+0.28, +2.03]|
|OneVision · MSCOCO|FP2|+9.88 [+8.21, +11.53]|+5.86 [+4.78, +6.98]|+4.74 [+3.78, +5.71]|+0.81 [−0.03, +1.68]|+12.37 [+10.53, +14.32]|+3.58 [+2.44, +4.72]|+1.21 [+0.29, +2.12]|

**Natural · AUROC / AP**

|Model · source|View|InsLen|CLS|LSS|GLSIM|SVAR|GenericCAFe|V1|V2|
|---|---|---|---|---|---|---|---|---|---|
|Macro|C|81.11 / 85.84|83.56 / 88.06|69.15 / 78.01|81.89 / 85.38|73.05 / 74.29|87.42 / 91.08|89.63 / 92.86|89.90 / 92.66|
|Macro|Neutral|79.11 / 85.10|86.11 / 90.31|72.83 / 81.73|89.72 / 91.35|86.14 / 84.28|87.45 / 91.07|90.37 / 93.49|91.78 / 94.36|
|Macro|Where|82.53 / 87.33|84.39 / 89.10|71.74 / 80.71|74.11 / 81.41|78.01 / 77.28|87.21 / 90.98|88.98 / 92.50|89.81 / 92.85|
|Macro|Find|66.00 / 71.75|73.57 / 78.46|74.07 / 80.77|74.29 / 78.48|67.30 / 70.11|82.77 / 88.76|84.91 / 90.44|85.45 / 90.50|
|Macro|FP2|55.06 / 65.33|65.52 / 72.06|71.31 / 79.60|76.73 / 83.23|68.74 / 70.85|84.96 / 90.07|86.47 / 91.38|86.72 / 91.30|
|Macro|Activity/attribute|86.02 / 89.89|86.82 / 90.74|70.58 / 79.04|72.48 / 79.52|73.73 / 71.65|87.31 / 91.05|89.09 / 92.55|89.19 / 92.31|
|Macro|Mean|74.97 / 80.87|80.00 / 84.79|71.62 / 79.98|78.20 / 83.23|74.49 / 74.74|86.19 / 90.50|88.24 / 92.20|88.81 / 92.33|
|Macro|Worst|55.06 / 64.99|65.52 / 72.06|68.17 / 77.42|68.37 / 75.48|58.04 / 61.93|82.68 / 88.74|84.36 / 90.08|84.44 / 89.78|
|LLaVA · MSCOCO|C|76.58 / 78.28|85.67 / 86.18|86.91 / 86.72|79.39 / 79.10|62.93 / 61.59|86.41 / 89.19|90.79 / 91.68|89.91 / 90.80|
|LLaVA · MSCOCO|Neutral|74.85 / 79.02|87.71 / 87.59|88.60 / 87.61|85.14 / 83.37|75.97 / 68.18|86.41 / 89.19|91.57 / 92.22|91.16 / 91.54|
|LLaVA · MSCOCO|Where|82.37 / 84.54|86.38 / 88.00|86.05 / 86.42|64.14 / 68.92|59.67 / 58.27|86.40 / 89.18|89.38 / 90.72|89.39 / 90.50|
|LLaVA · MSCOCO|Find|59.92 / 62.54|83.44 / 82.72|88.43 / 87.66|76.67 / 73.13|65.90 / 62.76|86.41 / 89.19|90.49 / 91.40|90.87 / 91.44|
|LLaVA · MSCOCO|FP2|42.86 / 51.61|69.81 / 69.81|86.37 / 86.83|73.79 / 76.14|57.64 / 55.67|86.41 / 89.19|89.43 / 90.75|89.46 / 90.74|
|LLaVA · MSCOCO|Activity/attribute|85.07 / 86.29|88.43 / 89.35|85.63 / 85.37|69.04 / 73.53|57.18 / 57.52|86.34 / 89.16|90.01 / 91.03|89.16 / 90.11|
|LLaVA · MSCOCO|Mean|70.27 / 73.71|83.57 / 83.94|87.00 / 86.77|74.69 / 75.70|63.21 / 60.66|86.40 / 89.18|90.28 / 91.30|89.99 / 90.86|
|LLaVA · MSCOCO|Worst|42.86 / 51.61|69.81 / 69.81|85.63 / 85.37|64.14 / 68.92|57.18 / 55.67|86.34 / 89.16|89.38 / 90.72|89.16 / 90.11|
|Qwen · MSCOCO|C|77.05 / 89.62|76.64 / 89.23|35.45 / 62.41|77.70 / 89.06|84.49 / 91.03|89.01 / 95.76|88.50 / 95.57|88.83 / 95.70|
|Qwen · MSCOCO|Neutral|75.12 / 87.86|75.25 / 87.96|34.75 / 62.54|88.44 / 95.11|88.76 / 93.51|88.88 / 95.68|88.39 / 95.50|88.71 / 95.62|
|Qwen · MSCOCO|Where|76.44 / 88.47|75.79 / 87.79|39.68 / 66.27|64.75 / 82.54|90.89 / 93.68|88.20 / 95.45|87.94 / 95.36|88.06 / 95.39|
|Qwen · MSCOCO|Find|48.12 / 63.94|47.94 / 63.82|46.64 / 69.05|55.13 / 72.84|45.23 / 62.28|74.87 / 88.75|74.74 / 88.63|74.80 / 88.73|
|Qwen · MSCOCO|FP2|44.46 / 64.96|43.42 / 62.46|43.43 / 67.51|67.02 / 84.02|74.21 / 87.69|81.45 / 92.70|81.01 / 92.51|81.34 / 92.65|
|Qwen · MSCOCO|Activity/attribute|82.93 / 92.23|82.50 / 91.82|39.82 / 65.86|62.58 / 80.35|86.27 / 89.57|88.47 / 95.55|88.03 / 95.39|88.31 / 95.48|
|Qwen · MSCOCO|Mean|67.35 / 81.18|66.92 / 80.51|39.96 / 65.61|69.27 / 83.99|78.31 / 86.29|85.15 / 93.98|84.77 / 93.83|85.01 / 93.93|
|Qwen · MSCOCO|Worst|44.46 / 63.94|43.42 / 62.46|34.75 / 62.41|55.13 / 72.84|45.23 / 62.28|74.87 / 88.75|74.74 / 88.63|74.80 / 88.73|
|OneVision · MSCOCO|C|89.71 / 89.62|88.38 / 88.76|85.09 / 84.91|88.58 / 87.98|71.71 / 70.26|86.83 / 88.30|89.61 / 91.32|90.95 / 91.47|
|OneVision · MSCOCO|Neutral|87.35 / 88.43|95.36 / 95.39|95.16 / 95.05|95.59 / 95.56|93.69 / 91.15|87.05 / 88.35|91.13 / 92.75|95.48 / 95.93|
|OneVision · MSCOCO|Where|88.80 / 88.98|90.99 / 91.50|89.49 / 89.45|93.45 / 92.77|83.46 / 79.88|87.03 / 88.33|89.62 / 91.41|91.98 / 92.66|
|OneVision · MSCOCO|Find|89.95 / 88.77|89.33 / 88.84|87.14 / 85.59|91.07 / 89.48|90.77 / 85.30|87.05 / 88.35|89.48 / 91.29|90.69 / 91.33|
|OneVision · MSCOCO|FP2|77.85 / 79.42|83.35 / 83.92|84.14 / 84.46|89.38 / 89.51|74.37 / 69.19|87.03 / 88.33|88.96 / 90.89|89.36 / 90.51|
|OneVision · MSCOCO|Activity/attribute|90.06 / 91.15|89.53 / 91.06|86.30 / 85.89|85.83 / 84.69|77.76 / 67.86|87.10 / 88.45|89.22 / 91.22|90.11 / 91.35|
|OneVision · MSCOCO|Mean|87.29 / 87.73|89.49 / 89.91|87.89 / 87.56|90.65 / 90.00|81.96 / 77.27|87.02 / 88.35|89.67 / 91.48|91.43 / 92.21|
|OneVision · MSCOCO|Worst|77.85 / 79.42|83.35 / 83.92|84.14 / 84.46|85.83 / 84.69|71.71 / 67.86|86.83 / 88.30|88.96 / 90.89|89.36 / 90.51|

Paired changes and ΔG (pp, 95% intervals)

|Model · source|Change|InsLen|CLS|LSS|GLSIM|SVAR|GenericCAFe|V1|V2|ΔG|
|---|---|---|---|---|---|---|---|---|---|---|
|Macro|C→Where|+1.42 [+0.49, +2.30]|+0.83 [−0.05, +1.67]|+2.59 [+2.03, +3.12]|−7.78 [−9.11, −6.56]|+4.96 [+3.58, +6.27]|−0.20 [−0.41, +0.01]|−0.65 [−0.90, −0.40]|−0.09 [−0.38, +0.20]|−1.17 [−2.23, −0.21]|
|Macro|C→FP2|−26.06 [−27.89, −24.31]|−18.04 [−19.67, −16.48]|+2.16 [+1.38, +2.92]|−5.16 [−6.21, −4.07]|−4.30 [−5.98, −2.55]|−2.45 [−3.03, −1.92]|−3.16 [−3.76, −2.60]|−3.18 [−3.79, −2.58]|−28.22 [−30.22, −26.21]|
|LLaVA · MSCOCO|C→Where|+5.80 [+4.61, +7.07]|+0.71 [+0.08, +1.37]|−0.86 [−1.32, −0.40]|−15.25 [−16.93, −13.56]|−3.26 [−4.75, −1.86]|0.00 [−0.01, 0.00]|−1.41 [−1.75, −1.10]|−0.52 [−0.89, −0.17]|+6.65 [+5.44, +7.99]|
|LLaVA · MSCOCO|C→FP2|−33.72 [−36.01, −31.51]|−15.86 [−17.66, −14.04]|−0.54 [−1.10, +0.01]|−5.60 [−6.86, −4.27]|−5.30 [−7.12, −3.56]|0.00 [0.00, 0.00]|−1.36 [−1.79, −0.94]|−0.45 [−0.89, +0.03]|−33.17 [−35.33, −31.02]|
|Qwen · MSCOCO|C→Where|−0.62 [−2.82, +1.56]|−0.85 [−3.12, +1.42]|+4.23 [+3.02, +5.51]|−12.95 [−15.73, −10.27]|+6.40 [+4.12, +8.75]|−0.81 [−1.38, −0.26]|−0.56 [−1.14, −0.02]|−0.77 [−1.35, −0.21]|−4.85 [−7.36, −2.42]|
|Qwen · MSCOCO|C→FP2|−32.59 [−36.04, −29.08]|−33.22 [−36.74, −29.69]|+7.98 [+6.04, +9.99]|−10.68 [−13.32, −7.97]|−10.28 [−13.55, −6.95]|−7.55 [−9.27, −6.00]|−7.48 [−9.17, −5.93]|−7.49 [−9.20, −5.94]|−40.57 [−44.71, −36.52]|
|OneVision · MSCOCO|C→Where|−0.92 [−2.01, +0.08]|+2.61 [+1.84, +3.39]|+4.40 [+3.48, +5.30]|+4.87 [+3.95, +5.82]|+11.74 [+9.41, +14.08]|+0.19 [−0.07, +0.52]|+0.01 [−0.34, +0.37]|+1.02 [+0.53, +1.51]|−5.32 [−6.66, −4.00]|
|OneVision · MSCOCO|C→FP2|−11.86 [−13.62, −10.07]|−5.03 [−6.32, −3.80]|−0.96 [−2.12, +0.18]|+0.80 [−0.09, +1.71]|+2.66 [+0.44, +4.86]|+0.19 [−0.07, +0.52]|−0.66 [−1.06, −0.25]|−1.59 [−2.27, −0.95]|−10.91 [−12.71, −9.06]|

V2 differences for the mean, worst, Neutral and FP2 (pp, 95% intervals)

|Model · source|View|vs InsLen|vs CLS|vs LSS|vs GLSIM|vs SVAR|vs GenericCAFe|vs V1|
|---|---|---|---|---|---|---|---|---|
|Macro|Mean|+13.84 [+12.90, +14.79]|+8.81 [+8.06, +9.55]|+17.20 [+16.10, +18.28]|+10.61 [+9.69, +11.55]|+14.32 [+13.41, +15.20]|+2.62 [+1.94, +3.30]|+0.57 [+0.11, +1.02]|
|Macro|Worst|+29.38 [+27.75, +30.96]|+18.91 [+17.61, +20.26]|+16.27 [+14.97, +17.60]|+16.07 [+14.69, +17.43]|+26.40 [+24.97, +27.82]|+1.76 [+1.02, +2.46]|+0.08 [−0.48, +0.64]|
|Macro|Neutral|+12.68 [+11.45, +13.94]|+5.68 [+4.74, +6.60]|+18.95 [+17.80, +20.09]|+2.06 [+1.27, +2.87]|+5.64 [+4.40, +6.87]|+4.34 [+3.55, +5.11]|+1.42 [+0.94, +1.89]|
|Macro|FP2|+31.66 [+29.97, +33.29]|+21.20 [+19.89, +22.59]|+15.41 [+14.13, +16.64]|+9.99 [+8.85, +11.15]|+17.98 [+16.85, +19.12]|+1.76 [+1.11, +2.43]|+0.25 [−0.25, +0.76]|
|LLaVA · MSCOCO|Mean|+19.72 [+18.25, +21.20]|+6.42 [+5.79, +7.09]|+2.99 [+2.52, +3.50]|+15.30 [+13.91, +16.67]|+26.78 [+25.53, +27.94]|+3.60 [+2.19, +5.00]|−0.29 [−1.12, +0.50]|
|LLaVA · MSCOCO|Worst|+46.30 [+44.02, +48.53]|+19.35 [+17.70, +20.93]|+3.53 [+2.97, +4.08]|+25.02 [+22.92, +27.18]|+31.98 [+30.42, +33.54]|+2.81 [+1.30, +4.23]|−0.22 [−1.24, +0.76]|
|LLaVA · MSCOCO|Neutral|+16.31 [+14.55, +18.10]|+3.45 [+2.89, +4.08]|+2.56 [+2.11, +3.06]|+6.02 [+4.80, +7.19]|+15.19 [+13.45, +16.91]|+4.75 [+3.22, +6.25]|−0.42 [−1.25, +0.34]|
|LLaVA · MSCOCO|FP2|+46.60 [+44.42, +48.83]|+19.65 [+18.12, +21.18]|+3.10 [+2.56, +3.64]|+15.67 [+14.06, +17.30]|+31.83 [+30.22, +33.35]|+3.06 [+1.74, +4.43]|+0.03 [−0.90, +0.94]|
|Qwen · MSCOCO|Mean|+17.66 [+15.85, +19.50]|+18.09 [+16.28, +19.98]|+45.05 [+42.02, +48.03]|+15.74 [+13.66, +18.01]|+6.70 [+4.95, +8.45]|−0.14 [−0.20, −0.07]|+0.24 [+0.07, +0.42]|
|Qwen · MSCOCO|Worst|+30.33 [+27.17, +33.50]|+31.38 [+28.11, +34.58]|+40.05 [+36.54, +43.78]|+19.67 [+16.53, +23.01]|+29.57 [+26.48, +32.87]|−0.07 [−0.16, +0.02]|+0.05 [−0.25, +0.36]|
|Qwen · MSCOCO|Neutral|+13.59 [+11.15, +16.12]|+13.46 [+10.94, +16.00]|+53.97 [+50.82, +57.21]|+0.28 [−1.71, +2.35]|−0.05 [−2.52, +2.33]|−0.17 [−0.25, −0.09]|+0.32 [+0.12, +0.52]|
|Qwen · MSCOCO|FP2|+36.88 [+33.78, +39.99]|+37.93 [+34.76, +41.15]|+37.92 [+34.38, +41.33]|+14.32 [+11.45, +17.32]|+7.13 [+4.89, +9.61]|−0.11 [−0.17, −0.04]|+0.33 [+0.10, +0.57]|
|OneVision · MSCOCO|Mean|+4.14 [+3.25, +5.09]|+1.94 [+1.43, +2.46]|+3.54 [+2.85, +4.27]|+0.78 [+0.14, +1.43]|+9.47 [+8.37, +10.49]|+4.41 [+3.28, +5.58]|+1.76 [+0.83, +2.67]|
|OneVision · MSCOCO|Worst|+11.51 [+9.69, +13.37]|+6.01 [+5.04, +6.98]|+5.23 [+4.38, +6.09]|+3.53 [+2.36, +4.73]|+17.65 [+15.28, +19.94]|+2.53 [+1.31, +3.82]|+0.40 [−0.65, +1.48]|
|OneVision · MSCOCO|Neutral|+8.14 [+6.83, +9.50]|+0.12 [−0.27, +0.54]|+0.32 [−0.15, +0.83]|−0.10 [−0.63, +0.44]|+1.80 [+0.75, +2.90]|+8.43 [+7.20, +9.72]|+4.35 [+3.40, +5.32]|
|OneVision · MSCOCO|FP2|+11.51 [+9.69, +13.37]|+6.01 [+5.04, +6.98]|+5.23 [+4.36, +6.08]|−0.01 [−0.82, +0.82]|+14.99 [+13.30, +16.54]|+2.33 [+1.14, +3.59]|+0.40 [−0.65, +1.48]|

</details>

<details><summary>First 256 · targets retained across all six prompts</summary>

|Model · source|Eligible|Kept|Images kept|Present|Absent|Present %|Absent %|
|---|---|---|---|---|---|---|---|
|LLaVA · MSCOCO|512|512|256|256|256|100.00|100.00|
|Qwen · MSCOCO|512|363|252|250|113|97.66|44.14|
|OneVision · MSCOCO|512|488|254|235|253|91.80|98.83|

|Model · source|Prompt|Images scored|Present|Absent|Present %|Absent %|
|---|---|---|---|---|---|---|
|LLaVA · MSCOCO|C|256|256|256|100.00|100.00|
|LLaVA · MSCOCO|Neutral|256|256|256|100.00|100.00|
|LLaVA · MSCOCO|Where|256|256|256|100.00|100.00|
|LLaVA · MSCOCO|Find|256|256|256|100.00|100.00|
|LLaVA · MSCOCO|FP2|256|256|256|100.00|100.00|
|LLaVA · MSCOCO|Activity/attribute|256|256|256|100.00|100.00|
|Qwen · MSCOCO|C|256|256|256|100.00|100.00|
|Qwen · MSCOCO|Neutral|256|254|212|99.22|82.81|
|Qwen · MSCOCO|Where|256|255|255|99.61|99.61|
|Qwen · MSCOCO|Find|254|254|130|99.22|50.78|
|Qwen · MSCOCO|FP2|256|256|238|100.00|92.97|
|Qwen · MSCOCO|Activity/attribute|256|254|255|99.22|99.61|
|OneVision · MSCOCO|C|256|254|256|99.22|100.00|
|OneVision · MSCOCO|Neutral|256|256|256|100.00|100.00|
|OneVision · MSCOCO|Where|256|256|256|100.00|100.00|
|OneVision · MSCOCO|Find|256|238|256|92.97|100.00|
|OneVision · MSCOCO|FP2|256|256|254|100.00|99.22|
|OneVision · MSCOCO|Activity/attribute|256|255|255|99.61|99.61|

</details>

<details><summary>First 256 · available pairs by model and question</summary>

**Fixed · AUROC / AP**

|Model · source|View|InsLen|CLS|LSS|GLSIM|SVAR|GenericCAFe|V1|V2|
|---|---|---|---|---|---|---|---|---|---|
|Macro|C|83.51 / 85.20|86.44 / 87.86|69.83 / 72.20|76.27 / 77.97|71.41 / 71.62|87.30 / 89.66|89.10 / 91.22|89.62 / 91.38|
|Macro|Neutral|76.26 / 80.15|83.26 / 85.23|68.10 / 70.74|77.59 / 79.28|65.46 / 64.81|87.30 / 89.66|88.97 / 91.09|88.92 / 90.84|
|Macro|Where|81.29 / 83.52|82.03 / 84.28|68.41 / 71.10|73.72 / 77.94|72.13 / 70.83|87.30 / 89.66|88.87 / 91.03|89.32 / 91.18|
|Macro|Find|68.62 / 71.00|75.59 / 76.80|69.98 / 72.83|71.67 / 71.23|72.16 / 70.91|87.30 / 89.66|89.15 / 91.26|89.26 / 91.19|
|Macro|FP2|56.15 / 61.73|65.50 / 66.73|69.72 / 72.29|74.52 / 74.82|74.14 / 72.68|87.30 / 89.66|89.11 / 91.18|89.52 / 91.38|
|Macro|Activity/attribute|84.11 / 86.47|84.54 / 86.93|68.60 / 71.93|64.93 / 68.44|73.65 / 74.08|87.30 / 89.66|88.84 / 90.96|88.75 / 90.83|
|Macro|Mean|74.99 / 78.01|79.56 / 81.30|69.11 / 71.85|73.12 / 74.95|71.49 / 70.82|87.30 / 89.66|89.01 / 91.12|89.23 / 91.13|
|Macro|Worst|56.11 / 61.73|65.50 / 66.73|67.11 / 70.13|64.93 / 68.44|65.01 / 63.77|87.30 / 89.66|88.73 / 90.91|88.56 / 90.61|
|LLaVA · MSCOCO|C|74.83 / 77.18|82.64 / 84.20|83.40 / 84.04|75.40 / 77.87|59.84 / 60.45|85.82 / 88.10|88.84 / 90.19|87.36 / 89.08|
|LLaVA · MSCOCO|Neutral|68.83 / 74.77|80.72 / 83.15|81.97 / 82.91|70.84 / 74.86|51.62 / 51.57|85.82 / 88.10|88.90 / 90.11|86.40 / 88.30|
|LLaVA · MSCOCO|Where|82.18 / 84.21|82.79 / 85.16|81.84 / 82.56|66.98 / 71.56|64.84 / 64.74|85.82 / 88.10|88.26 / 89.65|86.48 / 88.40|
|LLaVA · MSCOCO|Find|56.71 / 61.81|78.67 / 80.00|83.97 / 85.08|67.48 / 67.96|67.92 / 68.11|85.82 / 88.10|89.28 / 90.47|87.67 / 89.56|
|LLaVA · MSCOCO|FP2|44.97 / 55.36|69.28 / 71.73|84.51 / 85.31|77.53 / 80.01|68.27 / 67.35|85.82 / 88.10|89.28 / 90.32|88.03 / 89.81|
|LLaVA · MSCOCO|Activity/attribute|82.98 / 85.21|84.73 / 87.41|81.21 / 82.59|62.75 / 66.99|66.58 / 65.41|85.82 / 88.10|88.50 / 89.62|85.66 / 87.90|
|LLaVA · MSCOCO|Mean|68.42 / 73.09|79.80 / 81.94|82.82 / 83.75|70.16 / 73.21|63.18 / 62.94|85.82 / 88.10|88.84 / 90.06|86.93 / 88.84|
|LLaVA · MSCOCO|Worst|44.97 / 55.36|69.28 / 71.73|81.21 / 82.56|62.75 / 66.99|51.62 / 51.57|85.82 / 88.10|88.26 / 89.62|85.66 / 87.90|
|Qwen · MSCOCO|C|85.79 / 88.40|85.52 / 88.13|37.69 / 45.09|65.09 / 68.51|77.86 / 78.73|89.39 / 92.10|88.81 / 91.79|89.24 / 92.00|
|Qwen · MSCOCO|Neutral|81.08 / 83.93|81.03 / 83.86|36.22 / 43.80|72.82 / 74.98|72.96 / 71.30|89.39 / 92.10|88.88 / 91.83|89.25 / 92.00|
|Qwen · MSCOCO|Where|73.26 / 77.54|72.40 / 76.43|34.44 / 42.41|62.26 / 71.18|74.24 / 71.93|89.39 / 92.10|88.93 / 91.87|89.21 / 91.98|
|Qwen · MSCOCO|Find|59.67 / 62.02|59.41 / 61.51|40.29 / 47.99|58.20 / 56.99|71.61 / 68.18|89.39 / 92.10|88.93 / 91.88|89.30 / 92.03|
|Qwen · MSCOCO|FP2|44.47 / 48.91|42.69 / 44.21|38.32 / 45.62|56.29 / 54.83|77.12 / 74.84|89.39 / 92.10|88.90 / 91.86|89.28 / 92.02|
|Qwen · MSCOCO|Activity/attribute|79.51 / 82.88|78.65 / 81.64|37.46 / 45.86|45.72 / 53.54|77.07 / 78.06|89.39 / 92.10|88.91 / 91.85|89.28 / 92.03|
|Qwen · MSCOCO|Mean|70.63 / 73.95|69.95 / 72.63|37.40 / 45.13|60.06 / 63.34|75.14 / 73.84|89.39 / 92.10|88.89 / 91.85|89.26 / 92.01|
|Qwen · MSCOCO|Worst|44.47 / 48.91|42.69 / 44.21|34.44 / 42.41|45.72 / 53.54|71.61 / 68.18|89.39 / 92.10|88.81 / 91.79|89.21 / 91.98|
|OneVision · MSCOCO|C|89.91 / 90.02|91.17 / 91.24|88.38 / 87.45|88.32 / 87.52|76.52 / 75.68|86.68 / 88.78|89.64 / 91.67|92.27 / 93.06|
|OneVision · MSCOCO|Neutral|78.87 / 81.75|88.01 / 88.68|86.11 / 85.52|89.10 / 88.01|71.80 / 71.56|86.68 / 88.78|89.13 / 91.33|91.10 / 92.22|
|OneVision · MSCOCO|Where|88.44 / 88.81|90.90 / 91.26|88.96 / 88.33|91.93 / 91.08|77.29 / 75.81|86.68 / 88.78|89.42 / 91.57|92.26 / 93.15|
|OneVision · MSCOCO|Find|89.48 / 89.17|88.70 / 88.89|85.67 / 85.42|89.34 / 88.74|76.93 / 76.43|86.68 / 88.78|89.24 / 91.42|90.81 / 91.96|
|OneVision · MSCOCO|FP2|79.00 / 80.92|84.52 / 84.26|86.33 / 85.94|89.73 / 89.61|77.02 / 75.85|86.68 / 88.78|89.15 / 91.37|91.25 / 92.30|
|OneVision · MSCOCO|Activity/attribute|89.85 / 91.31|90.23 / 91.73|87.12 / 87.34|86.32 / 84.78|77.29 / 78.77|86.68 / 88.78|89.13 / 91.42|91.32 / 92.57|
|OneVision · MSCOCO|Mean|85.92 / 87.00|88.92 / 89.34|87.10 / 86.67|89.12 / 88.29|76.14 / 75.68|86.68 / 88.78|89.28 / 91.46|91.50 / 92.54|
|OneVision · MSCOCO|Worst|78.87 / 80.92|84.52 / 84.26|85.67 / 85.42|86.32 / 84.78|71.80 / 71.56|86.68 / 88.78|89.13 / 91.33|90.81 / 91.96|

Paired changes and ΔG (pp, 95% intervals)

|Model · source|Change|InsLen|CLS|LSS|GLSIM|SVAR|GenericCAFe|V1|V2|ΔG|
|---|---|---|---|---|---|---|---|---|---|---|
|Macro|C→Where|−2.22 [−3.71, −0.69]|−4.41 [−5.62, −3.22]|−1.41 [−1.90, −0.95]|−2.55 [−4.04, −1.17]|+0.72 [−0.83, +2.30]|0.00 [0.00, 0.00]|−0.23 [−0.39, −0.07]|−0.31 [−0.55, −0.08]|−0.81 [−2.33, +0.77]|
|Macro|C→FP2|−27.36 [−30.08, −24.60]|−20.94 [−23.00, −18.83]|−0.11 [−0.59, +0.35]|−1.76 [−3.09, −0.44]|+2.73 [+0.74, +4.89]|0.00 [0.00, 0.00]|+0.01 [−0.18, +0.21]|−0.11 [−0.33, +0.13]|−27.26 [−30.01, −24.52]|
|LLaVA · MSCOCO|C→Where|+7.34 [+4.94, +10.02]|+0.14 [−1.14, +1.54]|−1.56 [−2.24, −0.92]|−8.42 [−10.64, −6.41]|+5.00 [+3.45, +6.58]|0.00 [0.00, 0.00]|−0.58 [−1.04, −0.12]|−0.88 [−1.34, −0.41]|+8.90 [+6.41, +11.56]|
|LLaVA · MSCOCO|C→FP2|−29.86 [−34.19, −25.24]|−13.36 [−16.75, −9.85]|+1.11 [+0.52, +1.70]|+2.12 [+0.07, +4.16]|+8.43 [+6.42, +10.43]|0.00 [0.00, 0.00]|+0.44 [−0.13, +1.05]|+0.67 [+0.22, +1.16]|−30.96 [−35.16, −26.57]|
|Qwen · MSCOCO|C→Where|−12.53 [−16.11, −9.00]|−13.12 [−16.76, −9.46]|−3.25 [−3.99, −2.56]|−2.83 [−6.56, +0.56]|−3.61 [−6.96, −0.14]|0.00 [0.00, 0.00]|+0.12 [+0.02, +0.22]|−0.03 [−0.07, 0.00]|−9.28 [−12.76, −5.76]|
|Qwen · MSCOCO|C→FP2|−41.31 [−45.78, −36.99]|−42.83 [−47.41, −38.29]|+0.63 [−0.10, +1.41]|−8.80 [−12.61, −5.28]|−0.74 [−3.91, +2.66]|0.00 [0.00, 0.00]|+0.09 [+0.02, +0.16]|+0.03 [0.00, +0.07]|−41.94 [−46.36, −37.73]|
|OneVision · MSCOCO|C→Where|−1.47 [−3.46, +0.51]|−0.27 [−1.38, +0.85]|+0.57 [−0.38, +1.45]|+3.61 [+2.24, +4.99]|+0.77 [−1.00, +2.78]|0.00 [0.00, 0.00]|−0.22 [−0.40, −0.05]|−0.01 [−0.51, +0.48]|−2.05 [−4.09, +0.06]|
|OneVision · MSCOCO|C→FP2|−10.92 [−13.97, −8.08]|−6.64 [−8.61, −4.79]|−2.05 [−3.07, −1.04]|+1.41 [+0.37, +2.46]|+0.50 [−2.01, +3.20]|0.00 [0.00, 0.00]|−0.49 [−0.70, −0.31]|−1.01 [−1.56, −0.51]|−8.87 [−11.98, −5.94]|

V2 differences for the mean, worst, Neutral and FP2 (pp, 95% intervals)

|Model · source|View|vs InsLen|vs CLS|vs LSS|vs GLSIM|vs SVAR|vs GenericCAFe|vs V1|
|---|---|---|---|---|---|---|---|---|
|Macro|Mean|+14.24 [+12.50, +16.00]|+9.67 [+8.42, +11.01]|+20.13 [+18.11, +22.19]|+16.12 [+14.04, +18.20]|+17.74 [+15.44, +20.13]|+1.93 [+0.39, +3.47]|+0.23 [−0.88, +1.28]|
|Macro|Worst|+32.46 [+29.85, +35.49]|+23.06 [+20.86, +25.29]|+21.45 [+19.50, +23.60]|+23.63 [+21.12, +26.17]|+23.55 [+20.89, +26.43]|+1.26 [−0.28, +2.78]|−0.17 [−1.28, +0.95]|
|Macro|Neutral|+12.66 [+10.38, +15.08]|+5.66 [+4.18, +7.21]|+20.82 [+18.79, +22.96]|+11.33 [+9.30, +13.46]|+23.46 [+20.84, +26.11]|+1.62 [+0.01, +3.14]|−0.05 [−1.21, +1.05]|
|Macro|FP2|+33.37 [+30.56, +36.26]|+24.02 [+21.84, +26.21]|+19.80 [+17.79, +21.90]|+15.00 [+12.78, +17.28]|+15.38 [+12.81, +17.97]|+2.22 [+0.64, +3.75]|+0.41 [−0.73, +1.48]|
|LLaVA · MSCOCO|Mean|+18.52 [+15.73, +21.41]|+7.13 [+5.74, +8.62]|+4.12 [+3.02, +5.29]|+16.77 [+13.49, +20.31]|+23.75 [+20.48, +26.85]|+1.11 [−2.26, +4.44]|−1.91 [−4.12, +0.10]|
|LLaVA · MSCOCO|Worst|+40.69 [+36.16, +45.23]|+16.38 [+13.27, +19.64]|+4.45 [+3.39, +5.67]|+22.91 [+18.97, +27.27]|+34.04 [+30.22, +37.71]|−0.16 [−3.54, +3.24]|−2.60 [−4.80, −0.35]|
|LLaVA · MSCOCO|Neutral|+17.57 [+13.82, +21.50]|+5.68 [+4.22, +7.25]|+4.43 [+3.31, +5.62]|+15.56 [+11.87, +19.59]|+34.78 [+30.82, +38.61]|+0.57 [−2.91, +4.01]|−2.50 [−4.90, −0.33]|
|LLaVA · MSCOCO|FP2|+43.06 [+38.51, +47.63]|+18.75 [+15.63, +22.13]|+3.52 [+2.47, +4.68]|+10.50 [+7.24, +13.76]|+19.76 [+16.28, +23.08]|+2.20 [−1.06, +5.43]|−1.25 [−3.45, +0.84]|
|Qwen · MSCOCO|Mean|+18.63 [+15.97, +21.39]|+19.31 [+16.61, +22.08]|+51.86 [+46.80, +57.21]|+29.20 [+24.91, +33.59]|+14.12 [+10.59, +17.51]|−0.13 [−0.25, −0.02]|+0.37 [−0.11, +0.87]|
|Qwen · MSCOCO|Worst|+44.74 [+40.34, +49.09]|+46.52 [+41.91, +51.01]|+54.77 [+49.68, +60.10]|+43.49 [+38.58, +48.46]|+17.60 [+13.94, +21.43]|−0.18 [−0.31, −0.06]|+0.40 [−0.08, +0.90]|
|Qwen · MSCOCO|Neutral|+8.17 [+5.18, +11.28]|+8.22 [+5.10, +11.42]|+53.03 [+47.87, +58.50]|+16.43 [+12.11, +20.61]|+16.29 [+12.26, +20.65]|−0.14 [−0.27, −0.02]|+0.37 [−0.11, +0.86]|
|Qwen · MSCOCO|FP2|+44.80 [+40.40, +49.13]|+46.58 [+41.97, +51.13]|+50.96 [+45.73, +56.40]|+32.99 [+27.61, +38.73]|+12.16 [+8.52, +15.81]|−0.11 [−0.23, 0.00]|+0.38 [−0.10, +0.87]|
|OneVision · MSCOCO|Mean|+5.58 [+3.70, +7.37]|+2.58 [+1.26, +4.02]|+4.41 [+2.64, +6.28]|+2.38 [+0.67, +4.16]|+15.36 [+12.29, +18.50]|+4.82 [+2.66, +7.05]|+2.22 [+0.38, +4.04]|
|OneVision · MSCOCO|Worst|+11.94 [+9.20, +15.90]|+6.29 [+3.89, +8.63]|+5.14 [+3.24, +7.13]|+4.49 [+2.06, +7.05]|+19.01 [+15.20, +22.89]|+4.13 [+1.86, +6.39]|+1.68 [−0.21, +3.63]|
|OneVision · MSCOCO|Neutral|+12.23 [+8.54, +15.96]|+3.09 [+1.50, +4.75]|+4.99 [+3.06, +7.05]|+2.00 [+0.08, +4.07]|+19.30 [+15.51, +23.28]|+4.42 [+2.30, +6.70]|+1.97 [+0.11, +3.79]|
|OneVision · MSCOCO|FP2|+12.25 [+9.05, +15.41]|+6.73 [+4.51, +9.04]|+4.92 [+3.09, +6.86]|+1.52 [−0.20, +3.31]|+14.23 [+10.84, +17.75]|+4.57 [+2.28, +6.89]|+2.10 [+0.19, +4.01]|

**Natural · AUROC / AP**

|Model · source|View|InsLen|CLS|LSS|GLSIM|SVAR|GenericCAFe|V1|V2|
|---|---|---|---|---|---|---|---|---|---|
|Macro|C|80.84 / 83.24|83.37 / 85.53|68.33 / 70.56|81.78 / 82.76|76.13 / 74.77|87.67 / 90.10|89.88 / 91.91|90.34 / 91.90|
|Macro|Neutral|78.45 / 82.78|85.67 / 88.23|71.38 / 75.47|89.15 / 90.17|86.15 / 82.90|87.49 / 90.15|90.25 / 92.40|91.44 / 93.14|
|Macro|Where|81.13 / 83.55|82.52 / 84.95|70.84 / 74.25|72.40 / 76.34|77.74 / 76.33|87.40 / 89.84|88.97 / 91.27|90.17 / 91.92|
|Macro|Find|63.38 / 68.81|71.07 / 75.45|73.99 / 79.07|72.82 / 76.54|65.55 / 67.68|82.75 / 87.99|84.72 / 89.57|85.24 / 89.59|
|Macro|FP2|52.57 / 59.85|63.19 / 65.99|70.29 / 73.75|73.27 / 77.91|66.45 / 66.78|84.10 / 87.79|85.34 / 88.92|86.00 / 89.15|
|Macro|Activity/attribute|83.90 / 86.16|84.34 / 86.63|69.05 / 72.24|70.18 / 74.08|75.68 / 72.45|87.57 / 90.00|89.34 / 91.41|89.45 / 91.31|
|Macro|Mean|73.38 / 77.40|78.36 / 81.13|70.64 / 74.22|76.60 / 79.63|74.62 / 73.49|86.16 / 89.31|88.08 / 90.91|88.77 / 91.17|
|Macro|Worst|52.57 / 59.85|63.19 / 65.99|66.93 / 69.22|68.27 / 73.03|58.35 / 61.40|82.75 / 87.36|84.34 / 88.63|84.74 / 88.47|
|LLaVA · MSCOCO|C|76.89 / 78.38|84.95 / 85.86|85.77 / 86.09|80.17 / 81.16|62.82 / 62.81|85.77 / 88.08|89.84 / 90.93|88.94 / 90.23|
|LLaVA · MSCOCO|Neutral|73.36 / 77.32|85.46 / 86.30|86.30 / 86.05|84.85 / 84.57|73.37 / 66.58|85.77 / 88.08|90.46 / 91.18|89.23 / 90.19|
|LLaVA · MSCOCO|Where|83.54 / 85.40|85.77 / 87.87|84.73 / 85.92|64.29 / 71.18|59.21 / 58.81|85.77 / 88.08|88.39 / 89.89|88.51 / 90.14|
|LLaVA · MSCOCO|Find|56.40 / 59.61|80.69 / 80.65|86.56 / 87.03|75.11 / 75.06|63.67 / 62.67|85.77 / 88.08|89.50 / 90.45|89.39 / 90.64|
|LLaVA · MSCOCO|FP2|40.67 / 51.51|67.50 / 69.92|84.86 / 86.10|73.61 / 78.52|57.75 / 56.25|85.77 / 88.08|88.35 / 89.67|88.39 / 90.15|
|LLaVA · MSCOCO|Activity/attribute|84.74 / 86.22|86.97 / 88.56|83.82 / 84.25|68.96 / 74.35|57.79 / 58.41|85.77 / 88.08|89.40 / 90.22|87.91 / 89.20|
|LLaVA · MSCOCO|Mean|69.27 / 73.07|81.89 / 83.19|85.34 / 85.91|74.50 / 77.47|62.43 / 60.92|85.77 / 88.08|89.32 / 90.39|88.73 / 90.09|
|LLaVA · MSCOCO|Worst|40.67 / 51.51|67.50 / 69.92|83.82 / 84.25|64.29 / 71.18|57.75 / 56.25|85.77 / 88.08|88.35 / 89.67|87.91 / 89.20|
|Qwen · MSCOCO|C|76.31 / 81.72|75.69 / 81.24|33.41 / 41.26|76.70 / 80.22|91.39 / 90.55|90.42 / 93.14|89.90 / 92.85|90.30 / 93.06|
|Qwen · MSCOCO|Neutral|76.37 / 83.26|76.28 / 83.16|32.98 / 46.17|87.70 / 91.36|91.70 / 91.93|89.92 / 93.47|89.44 / 93.25|89.78 / 93.39|
|Qwen · MSCOCO|Where|71.45 / 76.57|70.61 / 75.51|38.09 / 47.27|60.16 / 65.58|92.96 / 92.22|89.66 / 92.55|89.25 / 92.37|89.55 / 92.50|
|Qwen · MSCOCO|Find|44.94 / 59.39|44.41 / 59.14|49.84 / 68.03|54.17 / 68.05|44.89 / 59.45|76.41 / 88.16|76.25 / 88.01|76.37 / 88.14|
|Qwen · MSCOCO|FP2|40.34 / 48.62|39.11 / 44.64|42.02 / 50.67|57.19 / 65.78|69.21 / 75.58|79.69 / 86.29|78.94 / 85.98|79.55 / 86.21|
|Qwen · MSCOCO|Activity/attribute|77.37 / 81.26|76.44 / 80.09|36.88 / 46.14|55.22 / 62.40|90.75 / 88.36|89.86 / 92.73|89.35 / 92.44|89.74 / 92.65|
|Qwen · MSCOCO|Mean|64.46 / 71.81|63.76 / 70.63|38.87 / 49.92|65.19 / 72.23|80.15 / 83.02|85.99 / 91.06|85.52 / 90.82|85.88 / 90.99|
|Qwen · MSCOCO|Worst|40.34 / 48.62|39.11 / 44.64|32.98 / 41.26|54.17 / 62.40|44.89 / 59.45|76.41 / 86.29|76.25 / 85.98|76.37 / 86.21|
|OneVision · MSCOCO|C|89.31 / 89.60|89.46 / 89.49|85.80 / 84.33|88.47 / 86.89|74.20 / 70.95|86.82 / 89.09|89.89 / 91.96|91.76 / 92.41|
|OneVision · MSCOCO|Neutral|85.61 / 87.77|95.28 / 95.22|94.87 / 94.21|94.90 / 94.58|93.37 / 90.20|86.78 / 88.89|90.83 / 92.76|95.30 / 95.85|
|OneVision · MSCOCO|Where|88.39 / 88.69|91.16 / 91.48|89.69 / 89.55|92.75 / 92.27|81.04 / 77.98|86.78 / 88.88|89.27 / 91.54|92.43 / 93.13|
|OneVision · MSCOCO|Find|88.81 / 87.43|88.12 / 86.55|85.56 / 82.14|89.17 / 86.49|88.10 / 80.93|86.06 / 87.72|88.42 / 90.25|89.95 / 89.98|
|OneVision · MSCOCO|FP2|76.70 / 79.40|82.97 / 83.41|83.98 / 84.48|89.03 / 89.44|72.40 / 68.51|86.86 / 88.99|88.72 / 91.11|90.07 / 91.08|
|OneVision · MSCOCO|Activity/attribute|89.60 / 90.99|89.60 / 91.24|86.44 / 86.32|86.36 / 85.50|78.50 / 70.58|87.07 / 89.17|89.25 / 91.56|90.70 / 92.07|
|OneVision · MSCOCO|Mean|86.40 / 87.31|89.43 / 89.56|87.72 / 86.84|90.11 / 89.20|81.27 / 76.52|86.73 / 88.79|89.40 / 91.53|91.71 / 92.42|
|OneVision · MSCOCO|Worst|76.70 / 79.40|82.97 / 83.41|83.98 / 82.14|86.36 / 85.50|72.40 / 68.51|86.06 / 87.72|88.42 / 90.25|89.95 / 89.98|

Paired changes and ΔG (pp, 95% intervals)

|Model · source|Change|InsLen|CLS|LSS|GLSIM|SVAR|GenericCAFe|V1|V2|ΔG|
|---|---|---|---|---|---|---|---|---|---|---|
|Macro|C→Where|+0.23 [−1.20, +1.80]|−0.93 [−2.32, +0.52]|+2.51 [+1.56, +3.54]|−9.34 [−11.97, −6.98]|+1.52 [−0.35, +3.56]|−0.20 [−0.58, +0.18]|−0.80 [−1.26, −0.36]|−0.17 [−0.73, +0.37]|−2.28 [−3.96, −0.53]|
|Macro|C→FP2|−28.27 [−31.32, −24.98]|−20.13 [−22.72, −17.40]|+2.04 [+0.80, +3.36]|−8.21 [−10.28, −6.28]|−9.48 [−12.03, −6.75]|−3.45 [−4.50, −2.46]|−4.36 [−5.47, −3.30]|−4.24 [−5.39, −3.13]|−30.31 [−33.49, −26.95]|
|LLaVA · MSCOCO|C→Where|+6.65 [+4.24, +9.40]|+0.82 [−0.43, +2.16]|−1.03 [−1.92, −0.16]|−15.88 [−19.62, −12.48]|−3.61 [−6.30, −0.94]|0.00 [0.00, 0.00]|−1.45 [−2.17, −0.73]|−0.43 [−1.21, +0.34]|+7.68 [+5.21, +10.42]|
|LLaVA · MSCOCO|C→FP2|−36.23 [−40.82, −31.45]|−17.45 [−21.23, −13.59]|−0.90 [−2.00, +0.24]|−6.57 [−9.43, −3.72]|−5.07 [−8.44, −1.67]|0.00 [0.00, 0.00]|−1.50 [−2.40, −0.56]|−0.56 [−1.51, +0.39]|−35.32 [−39.78, −30.86]|
|Qwen · MSCOCO|C→Where|−5.11 [−8.65, −1.32]|−5.34 [−9.01, −1.40]|+4.69 [+2.56, +6.88]|−16.45 [−21.76, −11.51]|+1.29 [−1.04, +3.75]|−0.78 [−1.80, −0.04]|−0.65 [−1.62, +0.03]|−0.77 [−1.78, −0.04]|−9.79 [−13.96, −5.52]|
|Qwen · MSCOCO|C→FP2|−35.85 [−40.94, −30.45]|−36.48 [−41.59, −30.95]|+8.73 [+5.78, +11.83]|−18.73 [−23.42, −14.15]|−21.73 [−26.20, −17.23]|−10.54 [−13.65, −7.51]|−10.73 [−13.83, −7.72]|−10.56 [−13.68, −7.53]|−44.58 [−50.64, −38.79]|
|OneVision · MSCOCO|C→Where|−0.85 [−2.84, +1.23]|+1.74 [+0.22, +3.29]|+3.89 [+2.08, +5.71]|+4.31 [+2.47, +6.11]|+6.89 [+2.85, +11.30]|+0.19 [−0.44, +1.07]|−0.30 [−0.96, +0.56]|+0.70 [−0.31, +1.71]|−4.74 [−7.29, −2.08]|
|OneVision · MSCOCO|C→FP2|−12.72 [−16.16, −9.43]|−6.47 [−8.95, −4.09]|−1.70 [−3.92, +0.50]|+0.66 [−1.21, +2.49]|−1.64 [−5.13, +2.30]|+0.19 [−0.45, +1.07]|−0.84 [−1.58, +0.04]|−1.59 [−2.91, −0.33]|−11.02 [−14.59, −7.44]|

V2 differences for the mean, worst, Neutral and FP2 (pp, 95% intervals)

|Model · source|View|vs InsLen|vs CLS|vs LSS|vs GLSIM|vs SVAR|vs GenericCAFe|vs V1|
|---|---|---|---|---|---|---|---|---|
|Macro|Mean|+15.39 [+13.62, +17.23]|+10.41 [+9.11, +11.75]|+18.13 [+16.23, +20.13]|+12.17 [+10.40, +13.97]|+14.16 [+12.54, +15.81]|+2.61 [+1.17, +4.08]|+0.69 [−0.36, +1.71]|
|Macro|Worst|+32.17 [+29.04, +35.00]|+21.55 [+19.06, +23.83]|+17.82 [+15.45, +20.28]|+16.47 [+14.02, +19.51]|+26.40 [+23.89, +29.51]|+2.00 [+0.37, +3.47]|+0.41 [−0.93, +1.57]|
|Macro|Neutral|+12.99 [+10.65, +15.35]|+5.77 [+4.28, +7.35]|+20.06 [+18.15, +22.02]|+2.29 [+0.86, +3.71]|+5.29 [+3.32, +7.30]|+3.95 [+2.34, +5.54]|+1.19 [+0.12, +2.22]|
|Macro|FP2|+33.43 [+30.37, +36.50]|+22.81 [+20.52, +25.10]|+15.72 [+13.44, +18.22]|+12.73 [+10.54, +15.20]|+19.55 [+17.38, +21.77]|+1.90 [+0.48, +3.32]|+0.67 [−0.50, +1.76]|
|LLaVA · MSCOCO|Mean|+19.46 [+16.85, +22.20]|+6.84 [+5.51, +8.25]|+3.39 [+2.36, +4.54]|+14.23 [+11.21, +17.25]|+26.29 [+23.31, +28.95]|+2.96 [−0.16, +5.99]|−0.60 [−2.63, +1.28]|
|LLaVA · MSCOCO|Worst|+47.24 [+42.79, +51.72]|+20.41 [+16.92, +23.89]|+4.09 [+2.85, +5.29]|+23.61 [+19.12, +28.30]|+30.16 [+27.20, +33.89]|+2.14 [−1.20, +5.28]|−0.44 [−2.97, +1.92]|
|LLaVA · MSCOCO|Neutral|+15.87 [+12.44, +19.40]|+3.77 [+2.65, +5.00]|+2.93 [+1.99, +3.95]|+4.38 [+2.01, +6.85]|+15.86 [+12.30, +19.44]|+3.46 [+0.06, +6.63]|−1.23 [−3.27, +0.63]|
|LLaVA · MSCOCO|FP2|+47.72 [+43.24, +52.41]|+20.88 [+17.46, +24.48]|+3.52 [+2.37, +4.83]|+14.78 [+11.20, +18.43]|+30.64 [+27.21, +34.02]|+2.62 [−0.36, +5.60]|+0.04 [−2.17, +2.13]|
|Qwen · MSCOCO|Mean|+21.42 [+18.56, +24.59]|+22.13 [+19.20, +25.34]|+47.01 [+42.16, +51.98]|+20.69 [+17.08, +24.52]|+5.73 [+3.17, +8.32]|−0.11 [−0.22, −0.01]|+0.36 [0.00, +0.72]|
|Qwen · MSCOCO|Worst|+36.02 [+31.00, +40.85]|+37.26 [+32.09, +42.14]|+43.39 [+37.65, +49.87]|+22.20 [+17.57, +29.05]|+31.47 [+25.16, +38.54]|−0.04 [−0.27, +0.20]|+0.12 [−0.51, +0.80]|
|Qwen · MSCOCO|Neutral|+13.41 [+9.40, +17.57]|+13.50 [+9.44, +17.73]|+56.81 [+51.45, +62.15]|+2.09 [−1.32, +5.52]|−1.92 [−4.91, +1.29]|−0.14 [−0.27, −0.02]|+0.34 [−0.07, +0.76]|
|Qwen · MSCOCO|FP2|+39.21 [+34.60, +43.94]|+40.44 [+35.75, +45.27]|+37.53 [+31.56, +44.02]|+22.36 [+16.78, +27.86]|+10.34 [+6.09, +14.70]|−0.14 [−0.28, 0.00]|+0.61 [+0.11, +1.16]|
|OneVision · MSCOCO|Mean|+5.30 [+3.52, +7.05]|+2.27 [+1.22, +3.36]|+3.98 [+2.64, +5.40]|+1.59 [+0.40, +2.86]|+10.44 [+8.47, +12.49]|+4.98 [+2.86, +7.28]|+2.31 [+0.45, +4.23]|
|OneVision · MSCOCO|Worst|+13.25 [+9.63, +16.61]|+6.98 [+4.58, +8.93]|+5.97 [+3.90, +7.78]|+3.59 [+1.31, +5.46]|+17.56 [+14.80, +20.48]|+3.89 [+1.35, +6.29]|+1.53 [−0.77, +3.53]|
|OneVision · MSCOCO|Neutral|+9.69 [+6.69, +12.69]|+0.02 [−0.69, +0.76]|+0.43 [−0.52, +1.43]|+0.40 [−0.58, +1.41]|+1.93 [−0.03, +4.03]|+8.52 [+6.04, +10.97]|+4.47 [+2.61, +6.45]|
|OneVision · MSCOCO|FP2|+13.38 [+9.93, +16.93]|+7.10 [+5.13, +9.07]|+6.09 [+4.44, +7.92]|+1.05 [−0.56, +2.86]|+17.68 [+14.86, +20.52]|+3.22 [+0.89, +5.66]|+1.35 [−0.84, +3.58]|

</details>

<details><summary>First 256 · common pairs by model and question</summary>

**Fixed · AUROC / AP**

|Model · source|View|InsLen|CLS|LSS|GLSIM|SVAR|GenericCAFe|V1|V2|
|---|---|---|---|---|---|---|---|---|---|
|Macro|C|83.41 / 86.66|86.39 / 89.41|69.24 / 77.80|75.24 / 81.26|71.19 / 74.52|87.00 / 90.53|88.89 / 92.20|89.28 / 92.28|
|Macro|Neutral|76.70 / 82.55|83.71 / 87.70|67.34 / 76.23|76.90 / 82.16|65.29 / 68.53|87.00 / 90.53|88.77 / 92.06|88.58 / 91.72|
|Macro|Where|83.36 / 87.58|84.23 / 88.65|67.94 / 76.86|74.19 / 81.83|71.24 / 74.22|87.00 / 90.53|88.66 / 91.99|88.97 / 92.06|
|Macro|Find|69.40 / 76.49|76.29 / 82.24|68.93 / 77.90|71.53 / 76.52|71.65 / 75.30|87.00 / 90.53|88.95 / 92.23|88.91 / 92.06|
|Macro|FP2|55.79 / 67.05|65.10 / 72.30|68.86 / 77.68|74.08 / 79.92|73.19 / 75.81|87.00 / 90.53|88.91 / 92.16|89.19 / 92.27|
|Macro|Activity/attribute|84.95 / 89.29|85.44 / 89.98|67.82 / 77.27|66.71 / 74.37|72.15 / 76.17|87.00 / 90.53|88.65 / 91.94|88.39 / 91.70|
|Macro|Mean|75.60 / 81.60|80.19 / 85.05|68.36 / 77.29|73.11 / 79.34|70.78 / 74.09|87.00 / 90.53|88.80 / 92.10|88.89 / 92.02|
|Macro|Worst|55.79 / 67.05|65.10 / 72.30|66.64 / 75.88|66.71 / 73.95|64.65 / 68.07|87.00 / 90.53|88.53 / 91.89|88.22 / 91.50|
|LLaVA · MSCOCO|C|74.83 / 77.18|82.64 / 84.20|83.40 / 84.04|75.40 / 77.87|59.84 / 60.45|85.82 / 88.10|88.84 / 90.19|87.36 / 89.08|
|LLaVA · MSCOCO|Neutral|68.83 / 74.77|80.72 / 83.15|81.97 / 82.91|70.84 / 74.86|51.62 / 51.57|85.82 / 88.10|88.90 / 90.11|86.40 / 88.30|
|LLaVA · MSCOCO|Where|82.18 / 84.21|82.79 / 85.16|81.84 / 82.56|66.98 / 71.56|64.84 / 64.74|85.82 / 88.10|88.26 / 89.65|86.48 / 88.40|
|LLaVA · MSCOCO|Find|56.71 / 61.81|78.67 / 80.00|83.97 / 85.08|67.48 / 67.96|67.92 / 68.11|85.82 / 88.10|89.28 / 90.47|87.67 / 89.56|
|LLaVA · MSCOCO|FP2|44.97 / 55.36|69.28 / 71.73|84.51 / 85.31|77.53 / 80.01|68.27 / 67.35|85.82 / 88.10|89.28 / 90.32|88.03 / 89.81|
|LLaVA · MSCOCO|Activity/attribute|82.98 / 85.21|84.73 / 87.41|81.21 / 82.59|62.75 / 66.99|66.58 / 65.41|85.82 / 88.10|88.50 / 89.62|85.66 / 87.90|
|LLaVA · MSCOCO|Mean|68.42 / 73.09|79.80 / 81.94|82.82 / 83.75|70.16 / 73.21|63.18 / 62.94|85.82 / 88.10|88.84 / 90.06|86.93 / 88.84|
|LLaVA · MSCOCO|Worst|44.97 / 55.36|69.28 / 71.73|81.21 / 82.56|62.75 / 66.99|51.62 / 51.57|85.82 / 88.10|88.26 / 89.62|85.66 / 87.90|
|Qwen · MSCOCO|C|85.83 / 93.75|85.67 / 93.62|36.25 / 62.86|62.13 / 79.15|75.74 / 87.53|88.71 / 95.41|88.16 / 95.20|88.52 / 95.33|
|Qwen · MSCOCO|Neutral|82.73 / 92.28|82.75 / 92.29|34.35 / 61.47|71.03 / 84.55|70.78 / 82.76|88.71 / 95.41|88.22 / 95.22|88.51 / 95.32|
|Qwen · MSCOCO|Where|79.83 / 90.81|79.36 / 90.43|33.46 / 60.80|63.90 / 83.58|70.76 / 82.56|88.71 / 95.41|88.28 / 95.25|88.48 / 95.31|
|Qwen · MSCOCO|Find|62.17 / 79.22|62.00 / 78.92|37.58 / 64.36|58.00 / 73.68|68.85 / 81.38|88.71 / 95.41|88.28 / 95.25|88.55 / 95.34|
|Qwen · MSCOCO|FP2|43.90 / 66.41|41.93 / 62.18|36.13 / 62.92|55.22 / 70.96|73.19 / 84.44|88.71 / 95.41|88.24 / 95.24|88.54 / 95.34|
|Qwen · MSCOCO|Activity/attribute|82.27 / 91.96|81.71 / 91.51|35.61 / 63.10|51.16 / 72.23|72.77 / 85.55|88.71 / 95.41|88.24 / 95.23|88.53 / 95.34|
|Qwen · MSCOCO|Mean|72.79 / 85.74|72.24 / 84.82|35.56 / 62.59|60.24 / 77.36|72.02 / 84.04|88.71 / 95.41|88.24 / 95.23|88.52 / 95.33|
|Qwen · MSCOCO|Worst|43.90 / 66.41|41.93 / 62.18|33.46 / 60.80|51.16 / 70.96|68.85 / 81.38|88.71 / 95.41|88.16 / 95.20|88.48 / 95.31|
|OneVision · MSCOCO|C|89.58 / 89.06|90.85 / 90.42|88.06 / 86.49|88.18 / 86.76|77.99 / 75.59|86.48 / 88.08|89.67 / 91.21|91.96 / 92.41|
|OneVision · MSCOCO|Neutral|78.53 / 80.60|87.66 / 87.66|85.70 / 84.31|88.82 / 87.08|73.49 / 71.26|86.48 / 88.08|89.18 / 90.85|90.83 / 91.55|
|OneVision · MSCOCO|Where|88.08 / 87.72|90.54 / 90.36|88.52 / 87.22|91.70 / 90.35|78.10 / 75.34|86.48 / 88.08|89.44 / 91.07|91.93 / 92.47|
|OneVision · MSCOCO|Find|89.31 / 88.44|88.20 / 87.79|85.24 / 84.27|89.11 / 87.92|78.17 / 76.39|86.48 / 88.08|89.29 / 90.95|90.51 / 91.27|
|OneVision · MSCOCO|FP2|78.51 / 79.37|84.11 / 83.00|85.95 / 84.80|89.51 / 88.79|78.10 / 75.62|86.48 / 88.08|89.22 / 90.91|91.00 / 91.67|
|OneVision · MSCOCO|Activity/attribute|89.62 / 90.69|89.87 / 91.03|86.63 / 86.12|86.23 / 83.90|77.09 / 77.56|86.48 / 88.08|89.20 / 90.96|90.98 / 91.87|
|OneVision · MSCOCO|Mean|85.60 / 85.98|88.54 / 88.38|86.68 / 85.54|88.93 / 87.47|77.16 / 75.29|86.48 / 88.08|89.33 / 90.99|91.20 / 91.87|
|OneVision · MSCOCO|Worst|78.51 / 79.37|84.11 / 83.00|85.24 / 84.27|86.23 / 83.90|73.49 / 71.26|86.48 / 88.08|89.18 / 90.85|90.51 / 91.27|

Paired changes and ΔG (pp, 95% intervals)

|Model · source|Change|InsLen|CLS|LSS|GLSIM|SVAR|GenericCAFe|V1|V2|ΔG|
|---|---|---|---|---|---|---|---|---|---|---|
|Macro|C→Where|−0.05 [−1.63, +1.64]|−2.16 [−3.55, −0.76]|−1.29 [−1.87, −0.77]|−1.04 [−2.61, +0.39]|+0.05 [−1.87, +2.04]|0.00 [0.00, 0.00]|−0.23 [−0.40, −0.08]|−0.32 [−0.57, −0.09]|+1.24 [−0.47, +3.01]|
|Macro|C→FP2|−27.62 [−30.52, −24.61]|−21.28 [−23.91, −18.75]|−0.37 [−0.91, +0.19]|−1.15 [−2.72, +0.36]|+1.99 [−0.31, +4.34]|0.00 [0.00, 0.00]|+0.02 [−0.17, +0.22]|−0.09 [−0.32, +0.15]|−27.25 [−30.22, −24.20]|
|LLaVA · MSCOCO|C→Where|+7.34 [+4.94, +10.02]|+0.14 [−1.14, +1.54]|−1.56 [−2.24, −0.92]|−8.42 [−10.64, −6.41]|+5.00 [+3.45, +6.58]|0.00 [0.00, 0.00]|−0.58 [−1.04, −0.12]|−0.88 [−1.34, −0.41]|+8.90 [+6.41, +11.56]|
|LLaVA · MSCOCO|C→FP2|−29.86 [−34.19, −25.24]|−13.36 [−16.75, −9.85]|+1.11 [+0.52, +1.70]|+2.12 [+0.07, +4.16]|+8.43 [+6.42, +10.43]|0.00 [0.00, 0.00]|+0.44 [−0.13, +1.05]|+0.67 [+0.22, +1.16]|−30.96 [−35.16, −26.57]|
|Qwen · MSCOCO|C→Where|−6.00 [−9.93, −2.42]|−6.32 [−10.37, −2.55]|−2.79 [−3.73, −1.88]|+1.77 [−2.23, +5.57]|−4.98 [−9.95, −0.08]|0.00 [0.00, 0.00]|+0.12 [0.00, +0.24]|−0.05 [−0.12, +0.02]|−3.21 [−7.18, +0.50]|
|Qwen · MSCOCO|C→FP2|−41.93 [−47.99, −36.12]|−43.75 [−50.12, −37.56]|−0.11 [−1.10, +0.97]|−6.91 [−11.19, −2.79]|−2.55 [−7.31, +2.31]|0.00 [0.00, 0.00]|+0.08 [−0.02, +0.19]|+0.01 [−0.04, +0.07]|−41.82 [−48.10, −35.85]|
|OneVision · MSCOCO|C→Where|−1.50 [−3.53, +0.54]|−0.31 [−1.48, +0.85]|+0.46 [−0.51, +1.36]|+3.52 [+2.10, +4.94]|+0.11 [−1.73, +2.17]|0.00 [0.00, 0.00]|−0.24 [−0.43, −0.05]|−0.02 [−0.54, +0.47]|−1.96 [−4.06, +0.21]|
|OneVision · MSCOCO|C→FP2|−11.07 [−14.26, −8.15]|−6.74 [−8.78, −4.76]|−2.11 [−3.15, −1.11]|+1.33 [+0.28, +2.39]|+0.11 [−2.46, +2.90]|0.00 [0.00, 0.00]|−0.45 [−0.65, −0.26]|−0.96 [−1.51, −0.43]|−8.97 [−12.14, −5.89]|

V2 differences for the mean, worst, Neutral and FP2 (pp, 95% intervals)

|Model · source|View|vs InsLen|vs CLS|vs LSS|vs GLSIM|vs SVAR|vs GenericCAFe|vs V1|
|---|---|---|---|---|---|---|---|---|
|Macro|Mean|+13.28 [+11.39, +15.21]|+8.69 [+7.21, +10.20]|+20.53 [+18.12, +23.09]|+15.78 [+13.48, +18.19]|+18.10 [+15.71, +20.78]|+1.88 [+0.30, +3.46]|+0.08 [−1.03, +1.16]|
|Macro|Worst|+32.42 [+29.62, +35.66]|+23.11 [+20.46, +25.65]|+21.58 [+19.21, +24.12]|+21.50 [+18.80, +24.38]|+23.56 [+20.78, +26.83]|+1.21 [−0.36, +2.75]|−0.32 [−1.42, +0.79]|
|Macro|Neutral|+11.88 [+9.41, +14.57]|+4.87 [+3.24, +6.59]|+21.24 [+18.80, +23.85]|+11.68 [+9.33, +14.18]|+23.29 [+20.47, +26.40]|+1.58 [−0.05, +3.15]|−0.19 [−1.36, +0.95]|
|Macro|FP2|+33.39 [+30.34, +36.44]|+24.08 [+21.47, +26.74]|+20.32 [+17.84, +22.96]|+15.10 [+12.46, +17.86]|+16.00 [+13.14, +19.06]|+2.18 [+0.59, +3.74]|+0.27 [−0.87, +1.35]|
|LLaVA · MSCOCO|Mean|+18.52 [+15.73, +21.41]|+7.13 [+5.74, +8.62]|+4.12 [+3.02, +5.29]|+16.77 [+13.49, +20.31]|+23.75 [+20.48, +26.85]|+1.11 [−2.26, +4.44]|−1.91 [−4.12, +0.10]|
|LLaVA · MSCOCO|Worst|+40.69 [+36.16, +45.23]|+16.38 [+13.27, +19.64]|+4.45 [+3.39, +5.67]|+22.91 [+18.97, +27.27]|+34.04 [+30.22, +37.71]|−0.16 [−3.54, +3.24]|−2.60 [−4.80, −0.35]|
|LLaVA · MSCOCO|Neutral|+17.57 [+13.82, +21.50]|+5.68 [+4.22, +7.25]|+4.43 [+3.31, +5.62]|+15.56 [+11.87, +19.59]|+34.78 [+30.82, +38.61]|+0.57 [−2.91, +4.01]|−2.50 [−4.90, −0.33]|
|LLaVA · MSCOCO|FP2|+43.06 [+38.51, +47.63]|+18.75 [+15.63, +22.13]|+3.52 [+2.47, +4.68]|+10.50 [+7.24, +13.76]|+19.76 [+16.28, +23.08]|+2.20 [−1.06, +5.43]|−1.25 [−3.45, +0.84]|
|Qwen · MSCOCO|Mean|+15.73 [+12.43, +19.06]|+16.29 [+12.87, +19.75]|+52.96 [+46.64, +59.54]|+28.28 [+22.58, +33.99]|+16.51 [+11.98, +21.35]|−0.19 [−0.36, −0.03]|+0.29 [−0.19, +0.73]|
|Qwen · MSCOCO|Worst|+44.57 [+38.78, +50.70]|+46.55 [+40.47, +52.93]|+55.02 [+48.69, +61.70]|+37.32 [+31.21, +43.55]|+19.62 [+14.81, +25.10]|−0.23 [−0.41, −0.07]|+0.32 [−0.16, +0.76]|
|Qwen · MSCOCO|Neutral|+5.78 [+2.23, +9.78]|+5.76 [+2.06, +9.86]|+54.16 [+47.64, +60.96]|+17.48 [+11.83, +23.21]|+17.73 [+12.49, +23.62]|−0.20 [−0.39, −0.03]|+0.29 [−0.20, +0.75]|
|Qwen · MSCOCO|FP2|+44.63 [+38.85, +50.75]|+46.61 [+40.53, +53.03]|+52.40 [+45.82, +59.11]|+33.32 [+26.14, +40.71]|+15.35 [+10.17, +20.77]|−0.17 [−0.34, −0.02]|+0.30 [−0.19, +0.75]|
|OneVision · MSCOCO|Mean|+5.60 [+3.61, +7.54]|+2.66 [+1.26, +4.18]|+4.52 [+2.69, +6.52]|+2.28 [+0.50, +4.14]|+14.05 [+10.89, +17.29]|+4.73 [+2.53, +6.97]|+1.87 [+0.01, +3.76]|
|OneVision · MSCOCO|Worst|+12.01 [+9.24, +16.05]|+6.41 [+3.98, +8.84]|+5.27 [+3.28, +7.41]|+4.28 [+1.74, +6.89]|+17.03 [+13.23, +21.22]|+4.04 [+1.72, +6.34]|+1.33 [−0.60, +3.33]|
|OneVision · MSCOCO|Neutral|+12.30 [+8.33, +16.21]|+3.17 [+1.47, +4.97]|+5.13 [+3.07, +7.31]|+2.01 [−0.06, +4.17]|+17.34 [+13.64, +21.54]|+4.35 [+2.13, +6.68]|+1.65 [−0.25, +3.53]|
|OneVision · MSCOCO|FP2|+12.49 [+9.10, +15.73]|+6.89 [+4.60, +9.32]|+5.05 [+3.13, +7.04]|+1.49 [−0.31, +3.35]|+12.90 [+9.27, +16.51]|+4.52 [+2.19, +6.87]|+1.78 [−0.15, +3.76]|

**Natural · AUROC / AP**

|Model · source|View|InsLen|CLS|LSS|GLSIM|SVAR|GenericCAFe|V1|V2|
|---|---|---|---|---|---|---|---|---|---|
|Macro|C|80.75 / 85.55|83.33 / 87.93|68.10 / 76.56|81.24 / 85.26|74.10 / 75.14|87.35 / 90.78|89.65 / 92.71|90.07 / 92.63|
|Macro|Neutral|78.71 / 84.68|85.96 / 90.26|71.15 / 80.13|88.89 / 91.16|85.05 / 83.42|87.25 / 90.65|90.09 / 93.03|91.22 / 93.78|
|Macro|Where|83.18 / 87.67|84.67 / 89.36|70.60 / 79.89|73.07 / 81.28|76.84 / 76.63|87.20 / 90.66|88.88 / 92.20|89.94 / 92.77|
|Macro|Find|62.26 / 69.29|69.89 / 75.88|73.60 / 79.80|71.75 / 76.87|64.62 / 68.16|82.64 / 88.34|84.68 / 89.95|85.03 / 89.88|
|Macro|FP2|53.96 / 65.38|64.62 / 71.78|70.60 / 78.96|74.31 / 82.11|67.19 / 69.27|84.48 / 89.51|85.97 / 90.81|86.43 / 90.90|
|Macro|Activity/attribute|84.84 / 89.23|85.28 / 89.87|68.89 / 77.93|71.27 / 79.20|74.16 / 72.51|87.34 / 90.77|89.17 / 92.28|89.20 / 92.11|
|Macro|Mean|73.95 / 80.30|78.96 / 84.18|70.49 / 78.88|76.75 / 82.65|73.66 / 74.19|86.04 / 90.12|88.07 / 91.83|88.65 / 92.01|
|Macro|Worst|52.77 / 63.31|63.62 / 70.76|66.62 / 75.61|67.09 / 74.84|57.58 / 61.53|82.57 / 88.34|84.18 / 89.63|84.42 / 89.39|
|LLaVA · MSCOCO|C|76.89 / 78.38|84.95 / 85.86|85.77 / 86.09|80.17 / 81.16|62.82 / 62.81|85.77 / 88.08|89.84 / 90.93|88.94 / 90.23|
|LLaVA · MSCOCO|Neutral|73.36 / 77.32|85.46 / 86.30|86.30 / 86.05|84.85 / 84.57|73.37 / 66.58|85.77 / 88.08|90.46 / 91.18|89.23 / 90.19|
|LLaVA · MSCOCO|Where|83.54 / 85.40|85.77 / 87.87|84.73 / 85.92|64.29 / 71.18|59.21 / 58.81|85.77 / 88.08|88.39 / 89.89|88.51 / 90.14|
|LLaVA · MSCOCO|Find|56.40 / 59.61|80.69 / 80.65|86.56 / 87.03|75.11 / 75.06|63.67 / 62.67|85.77 / 88.08|89.50 / 90.45|89.39 / 90.64|
|LLaVA · MSCOCO|FP2|40.67 / 51.51|67.50 / 69.92|84.86 / 86.10|73.61 / 78.52|57.75 / 56.25|85.77 / 88.08|88.35 / 89.67|88.39 / 90.15|
|LLaVA · MSCOCO|Activity/attribute|84.74 / 86.22|86.97 / 88.56|83.82 / 84.25|68.96 / 74.35|57.79 / 58.41|85.77 / 88.08|89.40 / 90.22|87.91 / 89.20|
|LLaVA · MSCOCO|Mean|69.27 / 73.07|81.89 / 83.19|85.34 / 85.91|74.50 / 77.47|62.43 / 60.92|85.77 / 88.08|89.32 / 90.39|88.73 / 90.09|
|LLaVA · MSCOCO|Worst|40.67 / 51.51|67.50 / 69.92|83.82 / 84.25|64.29 / 71.18|57.75 / 56.25|85.77 / 88.08|88.35 / 89.67|87.91 / 89.20|
|Qwen · MSCOCO|C|76.61 / 89.77|76.09 / 89.50|33.09 / 60.35|75.22 / 88.52|85.05 / 92.38|90.06 / 96.12|89.58 / 95.95|89.92 / 96.07|
|Qwen · MSCOCO|Neutral|77.41 / 89.81|77.34 / 89.74|32.46 / 60.63|87.04 / 94.73|88.24 / 93.71|89.52 / 95.78|89.03 / 95.61|89.34 / 95.71|
|Qwen · MSCOCO|Where|77.99 / 90.07|77.46 / 89.66|37.83 / 65.37|62.36 / 81.03|89.73 / 93.64|89.39 / 95.84|89.02 / 95.71|89.25 / 95.79|
|Qwen · MSCOCO|Find|41.42 / 60.66|40.84 / 60.40|48.58 / 70.14|50.96 / 69.02|41.94 / 60.76|75.70 / 88.88|75.48 / 88.71|75.62 / 88.85|
|Qwen · MSCOCO|FP2|44.98 / 66.87|43.84 / 63.45|43.35 / 67.62|60.41 / 79.12|70.79 / 84.01|81.24 / 92.39|80.85 / 92.25|81.15 / 92.35|
|Qwen · MSCOCO|Activity/attribute|80.45 / 91.17|79.70 / 90.65|36.97 / 64.66|58.83 / 78.92|86.69 / 90.34|89.58 / 95.94|89.07 / 95.74|89.39 / 95.86|
|Qwen · MSCOCO|Mean|66.48 / 81.39|65.88 / 80.57|38.71 / 64.79|65.81 / 81.89|77.07 / 85.81|85.92 / 94.16|85.50 / 94.00|85.78 / 94.11|
|Qwen · MSCOCO|Worst|41.42 / 60.66|40.84 / 60.40|32.46 / 60.35|50.96 / 69.02|41.94 / 60.76|75.70 / 88.88|75.48 / 88.71|75.62 / 88.85|
|OneVision · MSCOCO|C|88.75 / 88.50|88.94 / 88.42|85.44 / 83.24|88.32 / 86.11|74.43 / 70.22|86.22 / 88.13|89.54 / 91.25|91.35 / 91.60|
|OneVision · MSCOCO|Neutral|85.38 / 86.92|95.10 / 94.75|94.70 / 93.72|94.77 / 94.18|93.56 / 89.96|86.45 / 88.08|90.77 / 92.30|95.08 / 95.43|
|OneVision · MSCOCO|Where|88.00 / 87.56|90.76 / 90.54|89.24 / 88.37|92.56 / 91.62|81.58 / 77.46|86.44 / 88.07|89.24 / 90.99|92.06 / 92.37|
|OneVision · MSCOCO|Find|88.96 / 87.59|88.16 / 86.60|85.65 / 82.22|89.19 / 86.52|88.25 / 81.07|86.44 / 88.07|89.05 / 90.67|90.09 / 90.13|
|OneVision · MSCOCO|FP2|76.23 / 77.76|82.51 / 81.97|83.59 / 83.14|88.91 / 88.69|73.05 / 67.56|86.44 / 88.07|88.71 / 90.50|89.74 / 90.20|
|OneVision · MSCOCO|Activity/attribute|89.33 / 90.29|89.18 / 90.40|85.86 / 84.87|86.00 / 84.32|78.00 / 68.77|86.68 / 88.30|89.03 / 90.88|90.29 / 91.26|
|OneVision · MSCOCO|Mean|86.11 / 86.44|89.11 / 88.78|87.42 / 85.93|89.96 / 88.57|81.48 / 75.84|86.45 / 88.12|89.39 / 91.10|91.44 / 91.83|
|OneVision · MSCOCO|Worst|76.23 / 77.76|82.51 / 81.97|83.59 / 82.22|86.00 / 84.32|73.05 / 67.56|86.22 / 88.07|88.71 / 90.50|89.74 / 90.13|

Paired changes and ΔG (pp, 95% intervals)

|Model · source|Change|InsLen|CLS|LSS|GLSIM|SVAR|GenericCAFe|V1|V2|ΔG|
|---|---|---|---|---|---|---|---|---|---|---|
|Macro|C→Where|+2.43 [+0.68, +4.30]|+1.34 [−0.31, +3.03]|+2.50 [+1.43, +3.65]|−8.16 [−10.98, −5.55]|+2.74 [+0.49, +5.29]|−0.15 [−0.56, +0.24]|−0.77 [−1.26, −0.33]|−0.13 [−0.72, +0.43]|−0.07 [−2.03, +1.92]|
|Macro|C→FP2|−26.79 [−30.03, −23.29]|−18.71 [−21.50, −15.71]|+2.50 [+1.21, +3.92]|−6.93 [−9.28, −4.74]|−6.91 [−9.84, −3.80]|−2.87 [−3.97, −1.83]|−3.69 [−4.78, −2.59]|−3.65 [−4.88, −2.50]|−29.29 [−32.78, −25.68]|
|LLaVA · MSCOCO|C→Where|+6.65 [+4.24, +9.40]|+0.82 [−0.43, +2.16]|−1.03 [−1.92, −0.16]|−15.88 [−19.62, −12.48]|−3.61 [−6.30, −0.94]|0.00 [0.00, 0.00]|−1.45 [−2.17, −0.73]|−0.43 [−1.21, +0.34]|+7.68 [+5.21, +10.42]|
|LLaVA · MSCOCO|C→FP2|−36.23 [−40.82, −31.45]|−17.45 [−21.23, −13.59]|−0.90 [−2.00, +0.24]|−6.57 [−9.43, −3.72]|−5.07 [−8.44, −1.67]|0.00 [0.00, 0.00]|−1.50 [−2.40, −0.56]|−0.56 [−1.51, +0.39]|−35.32 [−39.78, −30.86]|
|Qwen · MSCOCO|C→Where|+1.38 [−2.90, +5.63]|+1.37 [−2.98, +5.80]|+4.74 [+2.32, +7.17]|−12.85 [−19.07, −6.91]|+4.68 [+0.38, +9.21]|−0.68 [−1.78, +0.14]|−0.56 [−1.66, +0.22]|−0.68 [−1.78, +0.16]|−3.36 [−8.43, +1.39]|
|Qwen · MSCOCO|C→FP2|−31.62 [−38.26, −25.20]|−32.25 [−38.82, −25.52]|+10.26 [+7.23, +13.80]|−14.80 [−20.44, −9.15]|−14.26 [−20.32, −7.92]|−8.82 [−12.04, −5.73]|−8.73 [−11.99, −5.61]|−8.77 [−12.00, −5.71]|−41.88 [−49.53, −34.80]|
|OneVision · MSCOCO|C→Where|−0.75 [−2.86, +1.42]|+1.82 [+0.17, +3.44]|+3.80 [+1.96, +5.68]|+4.24 [+2.34, +6.10]|+7.14 [+2.97, +11.78]|+0.22 [−0.43, +1.16]|−0.30 [−0.98, +0.60]|+0.71 [−0.35, +1.76]|−4.55 [−7.19, −1.80]|
|OneVision · MSCOCO|C→FP2|−12.53 [−15.96, −9.16]|−6.44 [−9.04, −3.96]|−1.85 [−4.12, +0.39]|+0.59 [−1.31, +2.46]|−1.38 [−5.05, +2.68]|+0.22 [−0.43, +1.16]|−0.83 [−1.59, +0.15]|−1.61 [−3.01, −0.26]|−10.68 [−14.26, −6.96]|

V2 differences for the mean, worst, Neutral and FP2 (pp, 95% intervals)

|Model · source|View|vs InsLen|vs CLS|vs LSS|vs GLSIM|vs SVAR|vs GenericCAFe|vs V1|
|---|---|---|---|---|---|---|---|---|
|Macro|Mean|+14.70 [+12.72, +16.66]|+9.69 [+8.21, +11.20]|+18.16 [+15.90, +20.49]|+11.89 [+10.04, +13.77]|+14.99 [+13.25, +16.81]|+2.60 [+1.11, +4.12]|+0.58 [−0.49, +1.62]|
|Macro|Worst|+31.65 [+28.34, +34.86]|+20.81 [+18.22, +23.53]|+17.80 [+15.04, +20.67]|+17.34 [+14.43, +20.30]|+26.84 [+24.26, +30.09]|+1.86 [+0.21, +3.43]|+0.24 [−1.08, +1.44]|
|Macro|Neutral|+12.50 [+9.99, +15.06]|+5.25 [+3.62, +7.07]|+20.06 [+17.85, +22.51]|+2.33 [+0.81, +3.83]|+6.16 [+4.02, +8.54]|+3.97 [+2.36, +5.58]|+1.13 [+0.06, +2.16]|
|Macro|FP2|+32.47 [+29.06, +35.77]|+21.81 [+19.11, +24.44]|+15.83 [+13.14, +18.64]|+12.11 [+9.78, +14.58]|+19.23 [+16.80, +21.77]|+1.94 [+0.48, +3.42]|+0.46 [−0.70, +1.58]|
|LLaVA · MSCOCO|Mean|+19.46 [+16.85, +22.20]|+6.84 [+5.51, +8.25]|+3.39 [+2.36, +4.54]|+14.23 [+11.21, +17.25]|+26.29 [+23.31, +28.95]|+2.96 [−0.16, +5.99]|−0.60 [−2.63, +1.28]|
|LLaVA · MSCOCO|Worst|+47.24 [+42.79, +51.72]|+20.41 [+16.92, +23.89]|+4.09 [+2.85, +5.29]|+23.61 [+19.12, +28.30]|+30.16 [+27.20, +33.89]|+2.14 [−1.20, +5.28]|−0.44 [−2.97, +1.92]|
|LLaVA · MSCOCO|Neutral|+15.87 [+12.44, +19.40]|+3.77 [+2.65, +5.00]|+2.93 [+1.99, +3.95]|+4.38 [+2.01, +6.85]|+15.86 [+12.30, +19.44]|+3.46 [+0.06, +6.63]|−1.23 [−3.27, +0.63]|
|LLaVA · MSCOCO|FP2|+47.72 [+43.24, +52.41]|+20.88 [+17.46, +24.48]|+3.52 [+2.37, +4.83]|+14.78 [+11.20, +18.43]|+30.64 [+27.21, +34.02]|+2.62 [−0.36, +5.60]|+0.04 [−2.17, +2.13]|
|Qwen · MSCOCO|Mean|+19.30 [+15.82, +23.04]|+19.90 [+16.37, +23.68]|+47.06 [+40.89, +53.40]|+19.97 [+15.52, +24.28]|+8.70 [+5.42, +11.95]|−0.14 [−0.27, −0.01]|+0.27 [−0.10, +0.61]|
|Qwen · MSCOCO|Worst|+34.20 [+28.16, +41.07]|+34.78 [+28.81, +41.62]|+43.16 [+36.23, +50.80]|+24.65 [+17.80, +31.72]|+33.67 [+26.68, +40.96]|−0.08 [−0.31, +0.15]|+0.14 [−0.52, +0.80]|
|Qwen · MSCOCO|Neutral|+11.94 [+7.58, +16.66]|+12.00 [+7.57, +16.84]|+56.88 [+50.54, +63.72]|+2.30 [−1.73, +6.12]|+1.10 [−3.06, +5.76]|−0.18 [−0.36, −0.03]|+0.31 [−0.14, +0.70]|
|Qwen · MSCOCO|FP2|+36.17 [+30.14, +42.27]|+37.31 [+30.93, +43.68]|+37.80 [+30.55, +45.40]|+20.74 [+14.42, +26.98]|+10.36 [+5.17, +15.60]|−0.09 [−0.25, +0.07]|+0.30 [−0.22, +0.84]|
|OneVision · MSCOCO|Mean|+5.33 [+3.45, +7.15]|+2.33 [+1.25, +3.47]|+4.02 [+2.63, +5.53]|+1.48 [+0.23, +2.78]|+9.96 [+7.82, +12.04]|+4.99 [+2.77, +7.35]|+2.05 [+0.17, +4.10]|
|OneVision · MSCOCO|Worst|+13.51 [+9.85, +17.05]|+7.23 [+4.92, +9.25]|+6.15 [+4.15, +8.00]|+3.74 [+1.47, +5.77]|+16.69 [+13.97, +20.02]|+3.52 [+0.91, +6.21]|+1.03 [−1.32, +3.09]|
|OneVision · MSCOCO|Neutral|+9.70 [+6.51, +12.74]|−0.02 [−0.74, +0.75]|+0.38 [−0.62, +1.41]|+0.31 [−0.70, +1.38]|+1.52 [−0.43, +3.68]|+8.63 [+6.05, +11.23]|+4.31 [+2.40, +6.39]|
|OneVision · MSCOCO|FP2|+13.51 [+9.90, +17.17]|+7.23 [+5.22, +9.28]|+6.15 [+4.43, +8.04]|+0.83 [−0.88, +2.72]|+16.69 [+13.74, +19.65]|+3.30 [+0.88, +5.87]|+1.03 [−1.26, +3.35]|

</details>

<details><summary>Remaining 744 · targets retained across all six prompts</summary>

|Model · source|Eligible|Kept|Images kept|Present|Absent|Present %|Absent %|
|---|---|---|---|---|---|---|---|
|LLaVA · MSCOCO|1488|1488|744|744|744|100.00|100.00|
|Qwen · MSCOCO|1488|1065|739|734|331|98.66|44.49|
|OneVision · MSCOCO|1488|1429|743|696|733|93.55|98.52|

|Model · source|Prompt|Images scored|Present|Absent|Present %|Absent %|
|---|---|---|---|---|---|---|
|LLaVA · MSCOCO|C|744|744|744|100.00|100.00|
|LLaVA · MSCOCO|Neutral|744|744|744|100.00|100.00|
|LLaVA · MSCOCO|Where|744|744|744|100.00|100.00|
|LLaVA · MSCOCO|Find|744|744|744|100.00|100.00|
|LLaVA · MSCOCO|FP2|744|744|744|100.00|100.00|
|LLaVA · MSCOCO|Activity/attribute|744|744|744|100.00|100.00|
|Qwen · MSCOCO|C|744|744|744|100.00|100.00|
|Qwen · MSCOCO|Neutral|744|741|627|99.60|84.27|
|Qwen · MSCOCO|Where|744|742|744|99.73|100.00|
|Qwen · MSCOCO|Find|742|740|389|99.46|52.28|
|Qwen · MSCOCO|FP2|744|743|652|99.87|87.63|
|Qwen · MSCOCO|Activity/attribute|744|743|743|99.87|99.87|
|OneVision · MSCOCO|C|744|743|742|99.87|99.73|
|OneVision · MSCOCO|Neutral|744|743|744|99.87|100.00|
|OneVision · MSCOCO|Where|744|744|744|100.00|100.00|
|OneVision · MSCOCO|Find|743|704|739|94.62|99.33|
|OneVision · MSCOCO|FP2|744|743|742|99.87|99.73|
|OneVision · MSCOCO|Activity/attribute|744|738|741|99.19|99.60|

</details>

<details><summary>Remaining 744 · available pairs by model and question</summary>

**Fixed · AUROC / AP**

|Model · source|View|InsLen|CLS|LSS|GLSIM|SVAR|GenericCAFe|V1|V2|
|---|---|---|---|---|---|---|---|---|---|
|Macro|C|83.78 / 85.26|86.43 / 87.62|69.86 / 72.57|77.05 / 78.60|70.07 / 70.55|87.62 / 90.17|89.48 / 91.64|89.72 / 91.51|
|Macro|Neutral|77.04 / 80.40|83.07 / 84.60|68.11 / 71.13|77.75 / 79.32|62.88 / 63.08|87.62 / 90.17|89.29 / 91.54|89.06 / 91.06|
|Macro|Where|80.24 / 82.62|81.35 / 83.45|68.26 / 71.11|74.86 / 78.30|71.76 / 70.89|87.62 / 90.17|89.19 / 91.43|89.41 / 91.29|
|Macro|Find|70.22 / 71.56|76.46 / 76.94|70.29 / 73.24|72.65 / 71.45|71.48 / 70.39|87.62 / 90.17|89.35 / 91.57|89.34 / 91.27|
|Macro|FP2|57.42 / 61.63|66.23 / 67.12|69.74 / 72.61|75.20 / 74.33|73.95 / 72.67|87.62 / 90.17|89.43 / 91.61|89.60 / 91.51|
|Macro|Activity/attribute|84.78 / 86.97|85.57 / 87.66|69.13 / 72.14|66.16 / 69.65|72.45 / 73.51|87.62 / 90.17|89.40 / 91.57|89.30 / 91.30|
|Macro|Mean|75.58 / 78.07|79.85 / 81.23|69.23 / 72.13|73.95 / 75.27|70.43 / 70.19|87.62 / 90.17|89.36 / 91.56|89.40 / 91.32|
|Macro|Worst|57.27 / 61.62|66.23 / 67.12|67.29 / 70.21|66.16 / 68.37|62.88 / 62.62|87.62 / 90.17|89.05 / 91.34|88.93 / 90.91|
|LLaVA · MSCOCO|C|74.49 / 76.90|83.14 / 84.03|84.42 / 84.02|74.21 / 75.30|59.59 / 58.79|86.36 / 89.39|89.83 / 90.95|88.37 / 89.50|
|LLaVA · MSCOCO|Neutral|70.34 / 76.60|82.25 / 83.31|83.03 / 82.93|69.28 / 72.01|50.77 / 50.09|86.36 / 89.39|89.58 / 90.82|87.50 / 88.83|
|LLaVA · MSCOCO|Where|80.50 / 83.23|83.39 / 85.20|82.99 / 82.62|66.19 / 68.49|64.53 / 63.78|86.36 / 89.39|88.97 / 90.28|87.49 / 88.82|
|LLaVA · MSCOCO|Find|60.38 / 64.63|80.96 / 81.45|85.14 / 84.84|65.58 / 63.25|67.58 / 66.06|86.36 / 89.39|89.69 / 90.88|88.65 / 89.85|
|LLaVA · MSCOCO|FP2|47.28 / 54.82|71.38 / 70.49|85.88 / 85.67|77.28 / 77.32|68.90 / 66.57|86.36 / 89.39|90.07 / 91.06|89.13 / 90.27|
|LLaVA · MSCOCO|Activity/attribute|84.07 / 85.68|87.10 / 88.29|83.66 / 83.48|63.79 / 66.98|65.18 / 64.39|86.36 / 89.39|89.93 / 90.85|88.06 / 89.37|
|LLaVA · MSCOCO|Mean|69.51 / 73.64|81.37 / 82.13|84.19 / 83.93|69.39 / 70.56|62.76 / 61.61|86.36 / 89.39|89.68 / 90.81|88.20 / 89.44|
|LLaVA · MSCOCO|Worst|47.28 / 54.82|71.38 / 70.49|82.99 / 82.62|63.79 / 63.25|50.77 / 50.09|86.36 / 89.39|88.97 / 90.28|87.49 / 88.82|
|Qwen · MSCOCO|C|85.98 / 87.80|85.66 / 87.39|36.85 / 44.61|68.75 / 71.78|75.68 / 77.90|89.14 / 92.13|88.64 / 91.93|88.99 / 92.08|
|Qwen · MSCOCO|Neutral|79.62 / 81.69|79.33 / 81.56|35.15 / 43.17|74.58 / 76.42|69.18 / 69.99|89.14 / 92.13|88.73 / 91.98|88.99 / 92.08|
|Qwen · MSCOCO|Where|70.93 / 74.58|70.12 / 73.41|32.99 / 41.13|65.63 / 73.79|73.46 / 71.78|89.14 / 92.13|88.72 / 91.98|88.96 / 92.06|
|Qwen · MSCOCO|Find|60.26 / 60.60|60.03 / 59.95|39.85 / 48.00|62.76 / 61.24|70.13 / 68.58|89.14 / 92.13|88.72 / 91.98|89.03 / 92.11|
|Qwen · MSCOCO|FP2|43.37 / 47.12|42.07 / 44.33|37.15 / 44.94|58.27 / 54.88|75.48 / 74.78|89.14 / 92.13|88.68 / 91.96|89.00 / 92.09|
|Qwen · MSCOCO|Activity/attribute|79.71 / 83.42|79.17 / 82.54|36.44 / 44.75|47.18 / 54.97|75.79 / 77.57|89.14 / 92.13|88.73 / 91.99|89.00 / 92.08|
|Qwen · MSCOCO|Mean|69.98 / 72.53|69.40 / 71.53|36.40 / 44.43|62.86 / 65.51|73.29 / 73.43|89.14 / 92.13|88.70 / 91.97|89.00 / 92.08|
|Qwen · MSCOCO|Worst|43.37 / 47.12|42.07 / 44.33|32.99 / 41.13|47.18 / 54.88|69.18 / 68.58|89.14 / 92.13|88.64 / 91.93|88.96 / 92.06|
|OneVision · MSCOCO|C|90.86 / 91.09|90.50 / 91.43|88.32 / 89.10|88.17 / 88.72|74.96 / 74.98|87.35 / 88.98|89.96 / 92.04|91.79 / 92.94|
|OneVision · MSCOCO|Neutral|81.16 / 82.91|87.62 / 88.91|86.16 / 87.30|89.40 / 89.54|68.68 / 69.18|87.35 / 88.98|89.56 / 91.83|90.69 / 92.26|
|OneVision · MSCOCO|Where|89.29 / 90.05|90.55 / 91.75|88.81 / 89.58|92.77 / 92.62|77.31 / 77.13|87.35 / 88.98|89.87 / 92.02|91.77 / 93.00|
|OneVision · MSCOCO|Find|90.02 / 89.44|88.39 / 89.41|85.89 / 86.88|89.61 / 89.87|76.75 / 76.53|87.35 / 88.98|89.63 / 91.84|90.35 / 91.84|
|OneVision · MSCOCO|FP2|81.61 / 82.95|85.25 / 86.53|86.19 / 87.22|90.05 / 90.79|77.48 / 76.65|87.35 / 88.98|89.53 / 91.81|90.67 / 92.18|
|OneVision · MSCOCO|Activity/attribute|90.55 / 91.81|90.43 / 92.16|87.28 / 88.18|87.50 / 86.99|76.38 / 78.58|87.35 / 88.98|89.54 / 91.87|90.84 / 92.44|
|OneVision · MSCOCO|Mean|87.25 / 88.04|88.79 / 90.03|87.11 / 88.04|89.58 / 89.75|75.26 / 75.51|87.35 / 88.98|89.68 / 91.90|91.02 / 92.44|
|OneVision · MSCOCO|Worst|81.16 / 82.91|85.25 / 86.53|85.89 / 86.88|87.50 / 86.99|68.68 / 69.18|87.35 / 88.98|89.53 / 91.81|90.35 / 91.84|

Paired changes and ΔG (pp, 95% intervals)

|Model · source|Change|InsLen|CLS|LSS|GLSIM|SVAR|GenericCAFe|V1|V2|ΔG|
|---|---|---|---|---|---|---|---|---|---|---|
|Macro|C→Where|−3.54 [−4.39, −2.74]|−5.08 [−5.85, −4.32]|−1.60 [−1.87, −1.34]|−2.18 [−3.09, −1.32]|+1.69 [+0.65, +2.77]|0.00 [0.00, 0.00]|−0.29 [−0.38, −0.20]|−0.31 [−0.44, −0.18]|−1.94 [−2.84, −1.11]|
|Macro|C→FP2|−26.35 [−27.90, −24.78]|−20.20 [−21.43, −18.90]|−0.12 [−0.37, +0.11]|−1.84 [−2.61, −1.07]|+3.88 [+2.51, +5.21]|0.00 [0.00, 0.00]|−0.05 [−0.17, +0.07]|−0.12 [−0.25, +0.02]|−26.23 [−27.79, −24.63]|
|LLaVA · MSCOCO|C→Where|+6.01 [+4.62, +7.52]|+0.25 [−0.52, +1.07]|−1.43 [−1.82, −1.05]|−8.02 [−9.03, −6.94]|+4.94 [+4.00, +5.97]|0.00 [0.00, 0.00]|−0.86 [−1.12, −0.59]|−0.87 [−1.15, −0.61]|+7.44 [+6.03, +8.96]|
|LLaVA · MSCOCO|C→FP2|−27.21 [−29.58, −24.79]|−11.76 [−13.69, −9.85]|+1.46 [+1.08, +1.83]|+3.07 [+1.96, +4.23]|+9.31 [+8.04, +10.62]|0.00 [0.00, 0.00]|+0.24 [−0.10, +0.59]|+0.76 [+0.49, +1.04]|−28.67 [−30.95, −26.22]|
|Qwen · MSCOCO|C→Where|−15.05 [−17.46, −12.91]|−15.54 [−18.09, −13.31]|−3.86 [−4.34, −3.43]|−3.12 [−5.46, −0.78]|−2.22 [−4.45, +0.03]|0.00 [0.00, 0.00]|+0.08 [+0.04, +0.12]|−0.03 [−0.04, −0.01]|−11.19 [−13.51, −9.03]|
|Qwen · MSCOCO|C→FP2|−42.60 [−45.26, −39.86]|−43.59 [−46.37, −40.73]|+0.30 [−0.14, +0.73]|−10.48 [−12.74, −8.06]|−0.19 [−2.09, +1.78]|0.00 [0.00, 0.00]|+0.04 [+0.01, +0.08]|+0.01 [−0.01, +0.03]|−42.90 [−45.63, −40.14]|
|OneVision · MSCOCO|C→Where|−1.56 [−2.68, −0.48]|+0.05 [−0.55, +0.65]|+0.49 [+0.01, +0.96]|+4.59 [+3.80, +5.36]|+2.35 [+1.21, +3.63]|0.00 [0.00, 0.00]|−0.10 [−0.19, −0.01]|−0.02 [−0.28, +0.24]|−2.05 [−3.26, −0.87]|
|OneVision · MSCOCO|C→FP2|−9.25 [−11.01, −7.53]|−5.25 [−6.30, −4.23]|−2.13 [−2.64, −1.62]|+1.88 [+1.25, +2.51]|+2.52 [+0.77, +4.27]|0.00 [0.00, 0.00]|−0.43 [−0.56, −0.32]|−1.12 [−1.44, −0.83]|−7.12 [−8.92, −5.34]|

V2 differences for the mean, worst, Neutral and FP2 (pp, 95% intervals)

|Model · source|View|vs InsLen|vs CLS|vs LSS|vs GLSIM|vs SVAR|vs GenericCAFe|vs V1|
|---|---|---|---|---|---|---|---|---|
|Macro|Mean|+13.83 [+12.76, +14.89]|+9.55 [+8.77, +10.34]|+20.17 [+18.98, +21.38]|+15.46 [+14.25, +16.65]|+18.97 [+17.53, +20.42]|+1.79 [+1.02, +2.59]|+0.05 [−0.46, +0.56]|
|Macro|Worst|+31.66 [+30.12, +33.28]|+22.70 [+21.34, +24.00]|+21.64 [+20.48, +22.84]|+22.78 [+21.33, +24.12]|+26.05 [+24.43, +27.71]|+1.32 [+0.51, +2.12]|−0.11 [−0.67, +0.42]|
|Macro|Neutral|+12.02 [+10.70, +13.34]|+5.99 [+5.08, +6.90]|+20.95 [+19.74, +22.16]|+11.31 [+10.00, +12.59]|+26.18 [+24.55, +27.76]|+1.44 [+0.66, +2.26]|−0.23 [−0.78, +0.33]|
|Macro|FP2|+32.18 [+30.46, +33.83]|+23.37 [+22.03, +24.69]|+19.86 [+18.69, +21.05]|+14.40 [+13.08, +15.69]|+15.65 [+14.05, +17.29]|+1.98 [+1.21, +2.78]|+0.17 [−0.33, +0.69]|
|LLaVA · MSCOCO|Mean|+18.69 [+16.91, +20.52]|+6.83 [+6.05, +7.63]|+4.01 [+3.41, +4.66]|+18.81 [+17.06, +20.64]|+25.44 [+23.69, +27.26]|+1.84 [+0.07, +3.61]|−1.48 [−2.41, −0.54]|
|LLaVA · MSCOCO|Worst|+40.21 [+37.56, +42.69]|+16.12 [+14.33, +17.69]|+4.50 [+3.87, +5.20]|+23.70 [+21.34, +26.03]|+36.72 [+34.53, +38.89]|+1.13 [−0.77, +2.87]|−1.48 [−2.55, −0.55]|
|LLaVA · MSCOCO|Neutral|+17.16 [+14.99, +19.54]|+5.25 [+4.44, +6.14]|+4.47 [+3.83, +5.18]|+18.22 [+16.23, +20.26]|+36.73 [+34.63, +38.96]|+1.14 [−0.67, +2.96]|−2.07 [−3.16, −1.02]|
|LLaVA · MSCOCO|FP2|+41.85 [+39.28, +44.32]|+17.75 [+16.06, +19.37]|+3.26 [+2.69, +3.86]|+11.85 [+10.13, +13.61]|+20.23 [+18.30, +22.23]|+2.77 [+1.02, +4.47]|−0.94 [−1.91, +0.04]|
|Qwen · MSCOCO|Mean|+19.02 [+17.41, +20.71]|+19.60 [+17.98, +21.31]|+52.59 [+49.55, +55.54]|+26.13 [+23.65, +28.57]|+15.71 [+13.52, +17.70]|−0.15 [−0.24, −0.07]|+0.29 [+0.10, +0.52]|
|Qwen · MSCOCO|Worst|+45.59 [+42.92, +48.30]|+46.89 [+44.18, +49.63]|+55.98 [+53.04, +58.94]|+41.78 [+38.87, +44.59]|+19.78 [+17.39, +22.43]|−0.18 [−0.27, −0.10]|+0.32 [+0.12, +0.55]|
|Qwen · MSCOCO|Neutral|+9.37 [+7.44, +11.39]|+9.66 [+7.70, +11.76]|+53.84 [+50.82, +56.81]|+14.41 [+11.78, +16.89]|+19.80 [+17.15, +22.42]|−0.15 [−0.24, −0.08]|+0.26 [+0.06, +0.48]|
|Qwen · MSCOCO|FP2|+45.63 [+42.97, +48.32]|+46.93 [+44.23, +49.66]|+51.86 [+48.80, +54.87]|+30.73 [+27.56, +34.00]|+13.52 [+11.31, +15.68]|−0.14 [−0.24, −0.06]|+0.32 [+0.12, +0.54]|
|OneVision · MSCOCO|Mean|+3.77 [+2.74, +4.80]|+2.22 [+1.48, +2.95]|+3.91 [+2.93, +4.91]|+1.43 [+0.45, +2.43]|+15.76 [+13.96, +17.60]|+3.66 [+2.51, +4.90]|+1.33 [+0.40, +2.31]|
|OneVision · MSCOCO|Worst|+9.19 [+7.70, +11.18]|+5.09 [+3.87, +6.36]|+4.45 [+3.44, +5.57]|+2.85 [+1.65, +4.11]|+21.66 [+19.40, +23.96]|+2.99 [+1.78, +4.30]|+0.82 [−0.18, +1.91]|
|OneVision · MSCOCO|Neutral|+9.53 [+7.79, +11.31]|+3.06 [+2.03, +4.05]|+4.53 [+3.41, +5.70]|+1.29 [+0.08, +2.54]|+22.00 [+19.78, +24.27]|+3.33 [+2.22, +4.56]|+1.12 [+0.22, +2.09]|
|OneVision · MSCOCO|FP2|+9.06 [+7.24, +10.90]|+5.42 [+4.19, +6.68]|+4.48 [+3.41, +5.60]|+0.61 [−0.33, +1.54]|+13.19 [+11.07, +15.32]|+3.32 [+2.13, +4.58]|+1.14 [+0.16, +2.14]|

**Natural · AUROC / AP**

|Model · source|View|InsLen|CLS|LSS|GLSIM|SVAR|GenericCAFe|V1|V2|
|---|---|---|---|---|---|---|---|---|---|
|Macro|C|80.99 / 83.30|83.38 / 85.38|68.72 / 71.70|82.53 / 83.33|75.06 / 73.92|88.08 / 90.52|90.24 / 92.18|90.47 / 91.99|
|Macro|Neutral|78.57 / 82.53|85.49 / 87.52|72.53 / 76.72|90.24 / 90.74|87.60 / 84.41|88.04 / 90.78|90.91 / 93.08|92.41 / 93.96|
|Macro|Where|80.11 / 82.52|81.98 / 84.03|71.47 / 74.38|72.42 / 75.66|78.95 / 76.63|87.87 / 90.36|89.61 / 91.80|90.42 / 92.13|
|Macro|Find|67.21 / 71.46|74.78 / 78.22|74.39 / 80.02|75.59 / 78.37|68.56 / 70.02|82.97 / 88.38|85.16 / 90.10|85.80 / 90.25|
|Macro|FP2|53.74 / 59.97|64.24 / 66.86|70.77 / 74.25|75.59 / 79.75|67.94 / 69.06|85.24 / 89.05|86.65 / 90.25|86.97 / 90.26|
|Macro|Activity/attribute|84.93 / 86.99|85.81 / 87.80|70.46 / 72.72|70.88 / 74.06|75.44 / 71.31|88.02 / 90.46|89.73 / 91.88|89.90 / 91.70|
|Macro|Mean|74.26 / 77.80|79.28 / 81.64|71.39 / 74.96|77.87 / 80.32|75.59 / 74.22|86.70 / 89.93|88.72 / 91.55|89.33 / 91.71|
|Macro|Worst|53.74 / 59.97|64.24 / 66.86|68.01 / 71.18|69.23 / 72.43|58.28 / 61.45|82.95 / 88.37|84.78 / 89.85|84.84 / 89.73|
|LLaVA · MSCOCO|C|76.52 / 78.33|85.90 / 86.28|87.27 / 86.94|79.13 / 78.54|63.00 / 61.26|86.64 / 89.54|91.07 / 91.92|90.22 / 91.00|
|LLaVA · MSCOCO|Neutral|75.36 / 79.57|88.47 / 88.01|89.38 / 88.18|85.24 / 83.06|76.93 / 68.91|86.64 / 89.54|91.93 / 92.54|91.79 / 91.99|
|LLaVA · MSCOCO|Where|82.11 / 84.39|86.61 / 88.08|86.49 / 86.59|64.11 / 68.43|59.87 / 58.26|86.64 / 89.53|89.68 / 90.98|89.70 / 90.66|
|LLaVA · MSCOCO|Find|61.12 / 63.60|84.38 / 83.47|89.09 / 87.90|77.21 / 72.79|66.75 / 63.05|86.64 / 89.54|90.83 / 91.71|91.37 / 91.74|
|LLaVA · MSCOCO|FP2|43.59 / 51.79|70.61 / 69.91|86.87 / 87.09|73.84 / 75.51|57.63 / 55.57|86.64 / 89.54|89.77 / 91.06|89.81 / 90.94|
|LLaVA · MSCOCO|Activity/attribute|85.22 / 86.36|88.91 / 89.65|86.22 / 85.73|69.07 / 73.34|56.97 / 57.31|86.56 / 89.50|90.20 / 91.27|89.59 / 90.43|
|LLaVA · MSCOCO|Mean|70.65 / 74.01|84.15 / 84.23|87.55 / 87.07|74.77 / 75.28|63.52 / 60.73|86.62 / 89.53|90.58 / 91.58|90.41 / 91.13|
|LLaVA · MSCOCO|Worst|43.59 / 51.79|70.61 / 69.91|86.22 / 85.73|64.11 / 68.43|56.97 / 55.57|86.56 / 89.50|89.68 / 90.98|89.59 / 90.43|
|Qwen · MSCOCO|C|76.08 / 80.87|75.59 / 80.08|33.46 / 41.64|79.56 / 82.08|91.52 / 89.33|90.20 / 92.92|89.66 / 92.63|90.02 / 92.85|
|Qwen · MSCOCO|Neutral|72.37 / 78.72|72.52 / 78.76|32.85 / 46.27|89.60 / 92.93|92.38 / 92.65|89.90 / 93.63|89.35 / 93.35|89.73 / 93.57|
|Qwen · MSCOCO|Where|68.86 / 72.99|67.94 / 71.56|37.93 / 45.92|59.22 / 64.88|93.56 / 91.43|89.42 / 92.41|89.11 / 92.29|89.29 / 92.37|
|Qwen · MSCOCO|Find|50.26 / 61.64|50.21 / 61.56|46.39 / 65.41|57.83 / 71.84|47.24 / 59.85|75.24 / 87.27|75.21 / 87.20|75.15 / 87.27|
|Qwen · MSCOCO|FP2|38.72 / 47.02|37.76 / 44.77|40.45 / 49.48|62.98 / 73.11|71.72 / 81.34|81.46 / 88.44|80.73 / 88.01|81.31 / 88.36|
|Qwen · MSCOCO|Activity/attribute|79.15 / 82.81|78.54 / 81.92|38.26 / 45.17|57.44 / 63.12|91.29 / 87.69|89.83 / 92.65|89.36 / 92.43|89.69 / 92.59|
|Qwen · MSCOCO|Mean|64.24 / 70.67|63.76 / 69.78|38.22 / 48.98|67.77 / 74.66|81.29 / 83.71|86.01 / 91.22|85.57 / 90.99|85.86 / 91.17|
|Qwen · MSCOCO|Worst|38.72 / 47.02|37.76 / 44.77|32.85 / 41.64|57.44 / 63.12|47.24 / 59.85|75.24 / 87.27|75.21 / 87.20|75.15 / 87.27|
|OneVision · MSCOCO|C|90.38 / 90.72|88.64 / 89.77|85.42 / 86.51|88.89 / 89.36|70.65 / 71.18|87.39 / 89.09|89.98 / 91.98|91.16 / 92.12|
|OneVision · MSCOCO|Neutral|87.98 / 89.31|95.47 / 95.79|95.36 / 95.72|95.87 / 96.21|93.50 / 91.66|87.58 / 89.16|91.46 / 93.34|95.69 / 96.31|
|OneVision · MSCOCO|Where|89.37 / 90.20|91.38 / 92.46|89.98 / 90.64|93.93 / 93.68|83.42 / 80.20|87.55 / 89.14|90.04 / 92.13|92.27 / 93.35|
|OneVision · MSCOCO|Find|90.23 / 89.15|89.75 / 89.63|87.69 / 86.73|91.74 / 90.50|91.71 / 87.15|87.04 / 88.33|89.45 / 91.39|90.89 / 91.73|
|OneVision · MSCOCO|FP2|78.89 / 81.10|84.36 / 85.91|84.98 / 86.18|89.96 / 90.62|74.46 / 70.28|87.62 / 89.18|89.44 / 91.68|89.78 / 91.49|
|OneVision · MSCOCO|Activity/attribute|90.44 / 91.80|89.98 / 91.83|86.89 / 87.27|86.13 / 85.73|78.07 / 68.94|87.68 / 89.23|89.62 / 91.93|90.42 / 92.06|
|OneVision · MSCOCO|Mean|87.88 / 88.71|89.93 / 90.90|88.39 / 88.84|91.09 / 91.02|81.97 / 78.23|87.48 / 89.02|90.00 / 92.07|91.70 / 92.84|
|OneVision · MSCOCO|Worst|78.89 / 81.10|84.36 / 85.91|84.98 / 86.18|86.13 / 85.73|70.65 / 68.94|87.04 / 88.33|89.44 / 91.39|89.78 / 91.49|

Paired changes and ΔG (pp, 95% intervals)

|Model · source|Change|InsLen|CLS|LSS|GLSIM|SVAR|GenericCAFe|V1|V2|ΔG|
|---|---|---|---|---|---|---|---|---|---|---|
|Macro|C→Where|−0.93 [−1.80, −0.06]|−1.45 [−2.35, −0.65]|+2.75 [+2.15, +3.34]|−10.12 [−11.63, −8.69]|+3.90 [+2.60, +5.24]|−0.19 [−0.41, +0.03]|−0.60 [−0.88, −0.33]|−0.04 [−0.34, +0.27]|−3.68 [−4.69, −2.71]|
|Macro|C→FP2|−27.24 [−29.02, −25.44]|−19.14 [−20.69, −17.53]|+1.94 [+1.12, +2.78]|−6.69 [−7.90, −5.60]|−6.87 [−8.68, −5.05]|−2.79 [−3.39, −2.21]|−3.52 [−4.17, −2.90]|−3.45 [−4.16, −2.77]|−29.19 [−31.16, −27.28]|
|LLaVA · MSCOCO|C→Where|+5.59 [+4.26, +7.04]|+0.70 [−0.05, +1.46]|−0.78 [−1.32, −0.27]|−15.02 [−16.99, −13.18]|−3.12 [−4.81, −1.40]|0.00 [−0.01, 0.00]|−1.39 [−1.78, −1.01]|−0.51 [−0.93, −0.10]|+6.37 [+5.05, +7.83]|
|LLaVA · MSCOCO|C→FP2|−32.93 [−35.36, −30.31]|−15.29 [−17.31, −13.16]|−0.40 [−1.05, +0.27]|−5.30 [−6.72, −3.82]|−5.37 [−7.37, −3.20]|0.00 [0.00, 0.00]|−1.30 [−1.78, −0.82]|−0.40 [−0.91, +0.14]|−32.53 [−34.85, −30.05]|
|Qwen · MSCOCO|C→Where|−7.39 [−9.80, −5.06]|−7.81 [−10.31, −5.45]|+4.49 [+3.17, +5.76]|−20.36 [−23.49, −17.57]|+2.04 [+0.47, +3.65]|−0.75 [−1.35, −0.18]|−0.52 [−1.12, +0.08]|−0.71 [−1.31, −0.13]|−11.87 [−14.63, −9.28]|
|Qwen · MSCOCO|C→FP2|−37.32 [−40.56, −34.07]|−37.78 [−41.08, −34.53]|+6.73 [+4.83, +8.73]|−15.74 [−18.57, −13.14]|−19.02 [−21.99, −16.23]|−8.55 [−10.33, −6.85]|−8.68 [−10.42, −7.02]|−8.51 [−10.30, −6.82]|−44.05 [−47.79, −40.26]|
|OneVision · MSCOCO|C→Where|−0.98 [−2.16, +0.16]|+2.74 [+1.86, +3.62]|+4.56 [+3.56, +5.56]|+5.02 [+3.98, +6.02]|+12.77 [+10.18, +15.65]|+0.18 [−0.05, +0.49]|+0.10 [−0.24, +0.52]|+1.11 [+0.59, +1.65]|−5.54 [−7.10, −4.04]|
|OneVision · MSCOCO|C→FP2|−11.49 [−13.49, −9.55]|−4.35 [−5.81, −3.01]|−0.50 [−1.71, +0.68]|+0.97 [−0.04, +1.95]|+3.78 [+1.29, +6.32]|+0.18 [−0.05, +0.48]|−0.59 [−0.98, −0.15]|−1.44 [−2.22, −0.72]|−10.98 [−12.96, −8.94]|

V2 differences for the mean, worst, Neutral and FP2 (pp, 95% intervals)

|Model · source|View|vs InsLen|vs CLS|vs LSS|vs GLSIM|vs SVAR|vs GenericCAFe|vs V1|
|---|---|---|---|---|---|---|---|---|
|Macro|Mean|+15.07 [+14.03, +16.14]|+10.05 [+9.30, +10.83]|+17.94 [+16.88, +18.99]|+11.45 [+10.50, +12.44]|+13.74 [+12.82, +14.67]|+2.62 [+1.88, +3.42]|+0.61 [+0.12, +1.12]|
|Macro|Worst|+31.11 [+29.34, +32.76]|+20.60 [+19.22, +21.82]|+16.83 [+15.55, +18.16]|+15.62 [+14.35, +17.31]|+26.56 [+25.01, +28.06]|+1.90 [+1.07, +2.70]|+0.06 [−0.51, +0.67]|
|Macro|Neutral|+13.83 [+12.42, +15.34]|+6.92 [+5.98, +7.93]|+19.88 [+18.76, +21.03]|+2.17 [+1.22, +3.06]|+4.80 [+3.55, +6.02]|+4.36 [+3.54, +5.24]|+1.49 [+0.99, +2.02]|
|Macro|FP2|+33.23 [+31.49, +35.01]|+22.72 [+21.36, +24.02]|+16.20 [+14.93, +17.49]|+11.38 [+10.17, +12.67]|+19.03 [+17.71, +20.31]|+1.73 [+0.99, +2.52]|+0.32 [−0.21, +0.88]|
|LLaVA · MSCOCO|Mean|+19.76 [+18.01, +21.54]|+6.27 [+5.56, +7.00]|+2.86 [+2.35, +3.41]|+15.65 [+14.18, +17.31]|+26.89 [+25.51, +28.32]|+3.79 [+2.18, +5.42]|−0.17 [−1.07, +0.72]|
|LLaVA · MSCOCO|Worst|+46.00 [+43.30, +48.49]|+18.98 [+17.07, +20.62]|+3.37 [+2.75, +3.99]|+25.48 [+23.11, +27.97]|+32.63 [+30.82, +34.38]|+3.04 [+1.32, +4.66]|−0.09 [−1.21, +0.89]|
|LLaVA · MSCOCO|Neutral|+16.43 [+14.35, +18.65]|+3.31 [+2.65, +4.00]|+2.41 [+1.92, +2.93]|+6.55 [+5.24, +7.88]|+14.86 [+12.89, +16.92]|+5.15 [+3.43, +6.94]|−0.14 [−1.03, +0.71]|
|LLaVA · MSCOCO|FP2|+46.23 [+43.59, +48.84]|+19.20 [+17.43, +20.85]|+2.94 [+2.38, +3.55]|+15.98 [+14.13, +17.85]|+32.19 [+30.41, +33.97]|+3.18 [+1.59, +4.79]|+0.04 [−0.98, +1.05]|
|Qwen · MSCOCO|Mean|+21.62 [+19.80, +23.56]|+22.10 [+20.24, +24.05]|+47.64 [+44.83, +50.50]|+18.09 [+15.91, +20.25]|+4.58 [+3.01, +6.13]|−0.15 [−0.21, −0.09]|+0.29 [+0.13, +0.48]|
|Qwen · MSCOCO|Worst|+36.43 [+33.36, +39.65]|+37.39 [+34.31, +40.62]|+42.31 [+38.79, +45.85]|+17.71 [+15.30, +21.50]|+27.91 [+24.44, +31.13]|−0.09 [−0.20, +0.02]|−0.06 [−0.39, +0.30]|
|Qwen · MSCOCO|Neutral|+17.36 [+14.81, +20.11]|+17.21 [+14.72, +19.92]|+56.89 [+53.69, +60.07]|+0.14 [−2.08, +2.29]|−2.65 [−4.79, −0.63]|−0.17 [−0.25, −0.10]|+0.39 [+0.18, +0.60]|
|Qwen · MSCOCO|FP2|+42.58 [+39.61, +45.59]|+43.55 [+40.64, +46.63]|+40.86 [+37.36, +44.44]|+18.33 [+15.25, +21.63]|+9.58 [+7.08, +12.19]|−0.15 [−0.23, −0.09]|+0.57 [+0.33, +0.84]|
|OneVision · MSCOCO|Mean|+3.82 [+2.81, +4.82]|+1.77 [+1.22, +2.35]|+3.32 [+2.54, +4.12]|+0.62 [−0.13, +1.37]|+9.74 [+8.52, +10.85]|+4.23 [+3.01, +5.52]|+1.70 [+0.76, +2.72]|
|OneVision · MSCOCO|Worst|+10.89 [+8.72, +12.92]|+5.42 [+4.33, +6.52]|+4.80 [+3.91, +5.93]|+3.65 [+2.23, +4.97]|+19.13 [+16.54, +21.70]|+2.74 [+1.29, +4.12]|+0.34 [−0.72, +1.54]|
|OneVision · MSCOCO|Neutral|+7.71 [+6.33, +9.15]|+0.23 [−0.22, +0.70]|+0.33 [−0.19, +0.89]|−0.18 [−0.77, +0.44]|+2.20 [+1.06, +3.38]|+8.11 [+6.76, +9.60]|+4.24 [+3.21, +5.30]|
|OneVision · MSCOCO|FP2|+10.89 [+8.72, +12.92]|+5.42 [+4.35, +6.52]|+4.80 [+3.87, +5.76]|−0.17 [−1.08, +0.75]|+15.32 [+13.48, +17.09]|+2.16 [+0.86, +3.50]|+0.34 [−0.75, +1.49]|

</details>

<details><summary>Remaining 744 · common pairs by model and question</summary>

**Fixed · AUROC / AP**

|Model · source|View|InsLen|CLS|LSS|GLSIM|SVAR|GenericCAFe|V1|V2|
|---|---|---|---|---|---|---|---|---|---|
|Macro|C|84.03 / 87.04|86.70 / 89.46|70.15 / 78.91|77.19 / 82.34|70.23 / 73.66|86.90 / 90.91|88.81 / 92.47|89.00 / 92.31|
|Macro|Neutral|77.54 / 83.11|83.51 / 87.32|68.18 / 77.35|78.30 / 83.01|62.81 / 66.89|86.90 / 90.91|88.62 / 92.36|88.32 / 91.83|
|Macro|Where|82.42 / 87.07|83.60 / 88.16|68.78 / 77.66|75.97 / 82.25|70.19 / 74.02|86.90 / 90.91|88.52 / 92.25|88.69 / 92.09|
|Macro|Find|72.45 / 78.12|78.75 / 83.60|70.10 / 79.07|74.37 / 78.14|70.10 / 73.86|86.90 / 90.91|88.68 / 92.38|88.59 / 92.02|
|Macro|FP2|57.37 / 67.38|66.10 / 72.87|69.63 / 78.66|76.44 / 81.19|72.34 / 75.24|86.90 / 90.91|88.76 / 92.43|88.86 / 92.28|
|Macro|Activity/attribute|86.17 / 89.95|86.98 / 90.74|69.15 / 78.26|68.84 / 75.80|70.58 / 75.48|86.90 / 90.91|88.73 / 92.39|88.56 / 92.07|
|Macro|Mean|76.66 / 82.11|80.94 / 85.36|69.33 / 78.32|75.19 / 80.46|69.37 / 73.19|86.90 / 90.91|88.69 / 92.38|88.67 / 92.10|
|Macro|Worst|57.30 / 67.38|66.10 / 72.87|67.76 / 76.70|68.84 / 74.56|62.07 / 66.17|86.90 / 90.91|88.38 / 92.17|88.20 / 91.67|
|LLaVA · MSCOCO|C|74.49 / 76.90|83.14 / 84.03|84.42 / 84.02|74.21 / 75.30|59.59 / 58.79|86.36 / 89.39|89.83 / 90.95|88.37 / 89.50|
|LLaVA · MSCOCO|Neutral|70.34 / 76.60|82.25 / 83.31|83.03 / 82.93|69.28 / 72.01|50.77 / 50.09|86.36 / 89.39|89.58 / 90.82|87.50 / 88.83|
|LLaVA · MSCOCO|Where|80.50 / 83.23|83.39 / 85.20|82.99 / 82.62|66.19 / 68.49|64.53 / 63.78|86.36 / 89.39|88.97 / 90.28|87.49 / 88.82|
|LLaVA · MSCOCO|Find|60.38 / 64.63|80.96 / 81.45|85.14 / 84.84|65.58 / 63.25|67.58 / 66.06|86.36 / 89.39|89.69 / 90.88|88.65 / 89.85|
|LLaVA · MSCOCO|FP2|47.28 / 54.82|71.38 / 70.49|85.88 / 85.67|77.28 / 77.32|68.90 / 66.57|86.36 / 89.39|90.07 / 91.06|89.13 / 90.27|
|LLaVA · MSCOCO|Activity/attribute|84.07 / 85.68|87.10 / 88.29|83.66 / 83.48|63.79 / 66.98|65.18 / 64.39|86.36 / 89.39|89.93 / 90.85|88.06 / 89.37|
|LLaVA · MSCOCO|Mean|69.51 / 73.64|81.37 / 82.13|84.19 / 83.93|69.39 / 70.56|62.76 / 61.61|86.36 / 89.39|89.68 / 90.81|88.20 / 89.44|
|LLaVA · MSCOCO|Worst|47.28 / 54.82|71.38 / 70.49|82.99 / 82.62|63.79 / 63.25|50.77 / 50.09|86.36 / 89.39|88.97 / 90.28|87.49 / 88.82|
|Qwen · MSCOCO|C|86.99 / 93.78|86.75 / 93.59|38.00 / 64.40|69.38 / 83.74|75.05 / 86.84|87.30 / 95.10|86.87 / 94.96|87.13 / 95.04|
|Qwen · MSCOCO|Neutral|81.16 / 90.54|81.01 / 90.58|35.85 / 62.89|76.52 / 88.36|67.41 / 81.07|87.30 / 95.10|86.97 / 94.99|87.13 / 95.03|
|Qwen · MSCOCO|Where|77.75 / 88.68|77.22 / 88.22|34.93 / 61.67|69.11 / 86.21|67.77 / 80.93|87.30 / 95.10|86.97 / 95.00|87.11 / 95.03|
|Qwen · MSCOCO|Find|66.91 / 80.72|67.11 / 80.56|39.80 / 66.57|68.28 / 82.16|65.20 / 78.91|87.30 / 95.10|86.97 / 95.00|87.16 / 95.05|
|Qwen · MSCOCO|FP2|43.48 / 65.33|42.12 / 62.60|37.31 / 64.12|62.30 / 76.19|69.99 / 82.57|87.30 / 95.10|86.93 / 94.98|87.13 / 95.04|
|Qwen · MSCOCO|Activity/attribute|83.97 / 92.70|83.72 / 92.33|37.02 / 64.26|55.48 / 74.42|70.43 / 84.87|87.30 / 95.10|86.99 / 95.00|87.14 / 95.04|
|Qwen · MSCOCO|Mean|73.38 / 85.29|72.99 / 84.65|37.15 / 63.99|66.85 / 81.85|69.31 / 82.53|87.30 / 95.10|86.95 / 94.99|87.13 / 95.04|
|Qwen · MSCOCO|Worst|43.48 / 65.33|42.12 / 62.60|34.93 / 61.67|55.48 / 74.42|65.20 / 78.91|87.30 / 95.10|86.87 / 94.96|87.11 / 95.03|
|OneVision · MSCOCO|C|90.62 / 90.45|90.21 / 90.75|88.02 / 88.31|87.98 / 87.97|76.04 / 75.34|87.03 / 88.25|89.73 / 91.51|91.51 / 92.38|
|OneVision · MSCOCO|Neutral|81.13 / 82.19|87.26 / 88.06|85.66 / 86.22|89.09 / 88.66|70.25 / 69.51|87.03 / 88.25|89.30 / 91.28|90.33 / 91.62|
|OneVision · MSCOCO|Where|88.99 / 89.31|90.21 / 91.05|88.42 / 88.69|92.61 / 92.06|78.28 / 77.36|87.03 / 88.25|89.63 / 91.48|91.48 / 92.42|
|OneVision · MSCOCO|Find|90.07 / 89.01|88.17 / 88.80|85.37 / 85.81|89.26 / 89.03|77.53 / 76.61|87.03 / 88.25|89.38 / 91.28|89.98 / 91.17|
|OneVision · MSCOCO|FP2|81.34 / 82.00|84.81 / 85.53|85.70 / 86.18|89.75 / 90.05|78.12 / 76.58|87.03 / 88.25|89.28 / 91.26|90.33 / 91.54|
|OneVision · MSCOCO|Activity/attribute|90.47 / 91.47|90.12 / 91.59|86.76 / 87.05|87.24 / 86.01|76.12 / 77.18|87.03 / 88.25|89.28 / 91.30|90.50 / 91.81|
|OneVision · MSCOCO|Mean|87.10 / 87.40|88.46 / 89.30|86.66 / 87.04|89.32 / 88.96|76.06 / 75.43|87.03 / 88.25|89.43 / 91.35|90.69 / 91.82|
|OneVision · MSCOCO|Worst|81.13 / 82.00|84.81 / 85.53|85.37 / 85.81|87.24 / 86.01|70.25 / 69.51|87.03 / 88.25|89.28 / 91.26|89.98 / 91.17|

Paired changes and ΔG (pp, 95% intervals)

|Model · source|Change|InsLen|CLS|LSS|GLSIM|SVAR|GenericCAFe|V1|V2|ΔG|
|---|---|---|---|---|---|---|---|---|---|---|
|Macro|C→Where|−1.62 [−2.54, −0.77]|−3.09 [−3.89, −2.29]|−1.37 [−1.64, −1.10]|−1.22 [−2.11, −0.38]|−0.04 [−1.32, +1.27]|0.00 [0.00, 0.00]|−0.29 [−0.38, −0.19]|−0.31 [−0.45, −0.18]|−0.25 [−1.17, +0.61]|
|Macro|C→FP2|−26.67 [−28.36, −24.87]|−20.60 [−22.19, −19.03]|−0.52 [−0.81, −0.23]|−0.75 [−1.69, +0.22]|+2.11 [+0.70, +3.58]|0.00 [0.00, 0.00]|−0.05 [−0.17, +0.07]|−0.14 [−0.28, 0.00]|−26.15 [−27.91, −24.29]|
|LLaVA · MSCOCO|C→Where|+6.01 [+4.62, +7.52]|+0.25 [−0.52, +1.07]|−1.43 [−1.82, −1.05]|−8.02 [−9.03, −6.94]|+4.94 [+4.00, +5.97]|0.00 [0.00, 0.00]|−0.86 [−1.12, −0.59]|−0.87 [−1.15, −0.61]|+7.44 [+6.03, +8.96]|
|LLaVA · MSCOCO|C→FP2|−27.21 [−29.58, −24.79]|−11.76 [−13.69, −9.85]|+1.46 [+1.08, +1.83]|+3.07 [+1.96, +4.23]|+9.31 [+8.04, +10.62]|0.00 [0.00, 0.00]|+0.24 [−0.10, +0.59]|+0.76 [+0.49, +1.04]|−28.67 [−30.95, −26.22]|
|Qwen · MSCOCO|C→Where|−9.24 [−11.55, −7.12]|−9.53 [−11.96, −7.35]|−3.07 [−3.60, −2.57]|−0.27 [−2.62, +2.08]|−7.29 [−10.27, −4.36]|0.00 [0.00, 0.00]|+0.10 [+0.05, +0.15]|−0.02 [−0.04, 0.00]|−6.17 [−8.38, −4.07]|
|Qwen · MSCOCO|C→FP2|−43.51 [−47.04, −40.04]|−44.63 [−48.38, −41.01]|−0.69 [−1.32, −0.08]|−7.08 [−9.72, −4.41]|−5.06 [−7.76, −2.40]|0.00 [0.00, 0.00]|+0.06 [+0.01, +0.11]|0.00 [−0.02, +0.02]|−42.82 [−46.41, −39.26]|
|OneVision · MSCOCO|C→Where|−1.62 [−2.80, −0.51]|0.00 [−0.63, +0.62]|+0.40 [−0.12, +0.91]|+4.63 [+3.80, +5.42]|+2.24 [+1.04, +3.54]|0.00 [0.00, 0.00]|−0.10 [−0.21, −0.01]|−0.03 [−0.31, +0.25]|−2.02 [−3.32, −0.78]|
|OneVision · MSCOCO|C→FP2|−9.28 [−11.08, −7.49]|−5.40 [−6.50, −4.33]|−2.32 [−2.88, −1.79]|+1.77 [+1.12, +2.43]|+2.08 [+0.29, +3.87]|0.00 [0.00, 0.00]|−0.45 [−0.59, −0.33]|−1.18 [−1.51, −0.87]|−6.96 [−8.85, −5.14]|

V2 differences for the mean, worst, Neutral and FP2 (pp, 95% intervals)

|Model · source|View|vs InsLen|vs CLS|vs LSS|vs GLSIM|vs SVAR|vs GenericCAFe|vs V1|
|---|---|---|---|---|---|---|---|---|
|Macro|Mean|+12.01 [+10.86, +13.17]|+7.73 [+6.83, +8.64]|+19.34 [+17.90, +20.73]|+13.49 [+12.11, +14.81]|+19.30 [+17.65, +20.91]|+1.78 [+0.99, +2.60]|−0.01 [−0.53, +0.52]|
|Macro|Worst|+30.90 [+29.15, +32.77]|+22.09 [+20.45, +23.64]|+20.43 [+18.98, +21.87]|+19.36 [+17.66, +20.94]|+26.12 [+24.22, +28.07]|+1.30 [+0.48, +2.12]|−0.18 [−0.74, +0.36]|
|Macro|Neutral|+10.77 [+9.31, +12.26]|+4.81 [+3.71, +5.88]|+20.14 [+18.72, +21.55]|+10.02 [+8.55, +11.37]|+25.51 [+23.68, +27.41]|+1.42 [+0.63, +2.26]|−0.30 [−0.85, +0.25]|
|Macro|FP2|+31.50 [+29.60, +33.36]|+22.76 [+21.12, +24.35]|+19.24 [+17.79, +20.63]|+12.42 [+10.82, +13.93]|+16.52 [+14.70, +18.30]|+1.97 [+1.19, +2.78]|+0.10 [−0.41, +0.63]|
|LLaVA · MSCOCO|Mean|+18.69 [+16.91, +20.52]|+6.83 [+6.05, +7.63]|+4.01 [+3.41, +4.66]|+18.81 [+17.06, +20.64]|+25.44 [+23.69, +27.26]|+1.84 [+0.07, +3.61]|−1.48 [−2.41, −0.54]|
|LLaVA · MSCOCO|Worst|+40.21 [+37.56, +42.69]|+16.12 [+14.33, +17.69]|+4.50 [+3.87, +5.20]|+23.70 [+21.34, +26.03]|+36.72 [+34.53, +38.89]|+1.13 [−0.77, +2.87]|−1.48 [−2.55, −0.55]|
|LLaVA · MSCOCO|Neutral|+17.16 [+14.99, +19.54]|+5.25 [+4.44, +6.14]|+4.47 [+3.83, +5.18]|+18.22 [+16.23, +20.26]|+36.73 [+34.63, +38.96]|+1.14 [−0.67, +2.96]|−2.07 [−3.16, −1.02]|
|LLaVA · MSCOCO|FP2|+41.85 [+39.28, +44.32]|+17.75 [+16.06, +19.37]|+3.26 [+2.69, +3.86]|+11.85 [+10.13, +13.61]|+20.23 [+18.30, +22.23]|+2.77 [+1.02, +4.47]|−0.94 [−1.91, +0.04]|
|Qwen · MSCOCO|Mean|+13.75 [+11.59, +15.92]|+14.14 [+11.94, +16.33]|+49.98 [+46.20, +53.71]|+20.29 [+17.14, +23.28]|+17.82 [+14.82, +20.78]|−0.17 [−0.28, −0.07]|+0.18 [−0.07, +0.43]|
|Qwen · MSCOCO|Worst|+43.63 [+39.99, +47.26]|+45.00 [+41.19, +48.73]|+52.18 [+48.27, +55.99]|+31.63 [+27.83, +35.26]|+21.91 [+18.54, +25.26]|−0.19 [−0.31, −0.09]|+0.24 [−0.01, +0.49]|
|Qwen · MSCOCO|Neutral|+5.96 [+3.40, +8.65]|+6.12 [+3.54, +8.74]|+51.27 [+47.44, +55.06]|+10.60 [+7.20, +13.83]|+19.72 [+16.17, +23.32]|−0.18 [−0.28, −0.08]|+0.15 [−0.09, +0.40]|
|Qwen · MSCOCO|FP2|+43.65 [+40.01, +47.28]|+45.02 [+41.21, +48.75]|+49.83 [+46.00, +53.61]|+24.83 [+20.77, +28.65]|+17.14 [+13.92, +20.30]|−0.17 [−0.29, −0.07]|+0.20 [−0.06, +0.44]|
|OneVision · MSCOCO|Mean|+3.58 [+2.52, +4.65]|+2.22 [+1.46, +2.98]|+4.03 [+3.03, +5.12]|+1.37 [+0.34, +2.41]|+14.63 [+12.71, +16.54]|+3.66 [+2.45, +4.95]|+1.25 [+0.25, +2.29]|
|OneVision · MSCOCO|Worst|+8.85 [+7.39, +10.96]|+5.17 [+3.91, +6.46]|+4.61 [+3.54, +5.75]|+2.74 [+1.49, +4.07]|+19.73 [+17.37, +22.09]|+2.95 [+1.65, +4.30]|+0.70 [−0.33, +1.89]|
|OneVision · MSCOCO|Neutral|+9.20 [+7.36, +11.12]|+3.07 [+1.99, +4.11]|+4.67 [+3.52, +5.87]|+1.24 [−0.03, +2.56]|+20.08 [+17.64, +22.43]|+3.30 [+2.11, +4.59]|+1.02 [+0.08, +2.03]|
|OneVision · MSCOCO|FP2|+8.99 [+7.07, +10.92]|+5.52 [+4.24, +6.83]|+4.63 [+3.52, +5.79]|+0.58 [−0.41, +1.57]|+12.21 [+9.94, +14.44]|+3.30 [+2.02, +4.64]|+1.05 [+0.04, +2.09]|

**Natural · AUROC / AP**

|Model · source|View|InsLen|CLS|LSS|GLSIM|SVAR|GenericCAFe|V1|V2|
|---|---|---|---|---|---|---|---|---|---|
|Macro|C|81.25 / 85.97|83.65 / 88.12|69.47 / 78.48|82.11 / 85.47|72.68 / 74.05|87.44 / 91.16|89.60 / 92.90|89.83 / 92.67|
|Macro|Neutral|79.22 / 85.22|86.16 / 90.33|73.39 / 82.32|89.98 / 91.44|86.56 / 84.67|87.52 / 91.20|90.44 / 93.63|91.97 / 94.55|
|Macro|Where|82.35 / 87.27|84.28 / 89.03|72.12 / 81.00|74.49 / 81.57|78.43 / 77.65|87.21 / 91.07|88.99 / 92.59|89.76 / 92.89|
|Macro|Find|67.28 / 72.70|74.83 / 79.44|74.24 / 81.11|75.14 / 79.10|68.24 / 71.01|82.84 / 88.89|85.01 / 90.62|85.61 / 90.73|
|Macro|FP2|55.45 / 65.41|65.90 / 72.30|71.53 / 79.83|77.57 / 83.70|69.27 / 71.50|85.15 / 90.25|86.65 / 91.57|86.86 / 91.46|
|Macro|Activity/attribute|86.43 / 90.12|87.35 / 91.04|71.13 / 79.44|72.89 / 79.68|73.59 / 71.44|87.30 / 91.13|89.05 / 92.62|89.20 / 92.40|
|Macro|Mean|75.33 / 81.12|80.36 / 85.04|71.98 / 80.37|78.70 / 83.49|74.79 / 75.05|86.24 / 90.62|88.29 / 92.32|88.87 / 92.45|
|Macro|Worst|55.45 / 65.41|65.90 / 72.30|68.67 / 77.89|68.81 / 75.79|58.02 / 62.06|82.74 / 88.85|84.42 / 90.21|84.47 / 89.93|
|LLaVA · MSCOCO|C|76.52 / 78.33|85.90 / 86.28|87.27 / 86.94|79.13 / 78.54|63.00 / 61.26|86.64 / 89.54|91.07 / 91.92|90.22 / 91.00|
|LLaVA · MSCOCO|Neutral|75.36 / 79.57|88.47 / 88.01|89.38 / 88.18|85.24 / 83.06|76.93 / 68.91|86.64 / 89.54|91.93 / 92.54|91.79 / 91.99|
|LLaVA · MSCOCO|Where|82.11 / 84.39|86.61 / 88.08|86.49 / 86.59|64.11 / 68.43|59.87 / 58.26|86.64 / 89.53|89.68 / 90.98|89.70 / 90.66|
|LLaVA · MSCOCO|Find|61.12 / 63.60|84.38 / 83.47|89.09 / 87.90|77.21 / 72.79|66.75 / 63.05|86.64 / 89.54|90.83 / 91.71|91.37 / 91.74|
|LLaVA · MSCOCO|FP2|43.59 / 51.79|70.61 / 69.91|86.87 / 87.09|73.84 / 75.51|57.63 / 55.57|86.64 / 89.54|89.77 / 91.06|89.81 / 90.94|
|LLaVA · MSCOCO|Activity/attribute|85.22 / 86.36|88.91 / 89.65|86.22 / 85.73|69.07 / 73.34|56.97 / 57.31|86.56 / 89.50|90.20 / 91.27|89.59 / 90.43|
|LLaVA · MSCOCO|Mean|70.65 / 74.01|84.15 / 84.23|87.55 / 87.07|74.77 / 75.28|63.52 / 60.73|86.62 / 89.53|90.58 / 91.58|90.41 / 91.13|
|LLaVA · MSCOCO|Worst|43.59 / 51.79|70.61 / 69.91|86.22 / 85.73|64.11 / 68.43|56.97 / 55.57|86.56 / 89.50|89.68 / 90.98|89.59 / 90.43|
|Qwen · MSCOCO|C|77.19 / 89.61|76.85 / 89.21|36.18 / 63.02|78.51 / 89.21|84.28 / 90.60|88.66 / 95.65|88.10 / 95.44|88.46 / 95.57|
|Qwen · MSCOCO|Neutral|74.32 / 87.21|74.56 / 87.39|35.48 / 63.32|88.84 / 95.22|88.97 / 93.48|88.67 / 95.66|88.17 / 95.47|88.51 / 95.59|
|Qwen · MSCOCO|Where|75.85 / 87.94|75.17 / 87.22|40.26 / 66.62|65.59 / 83.11|91.22 / 93.63|87.79 / 95.31|87.54 / 95.23|87.64 / 95.26|
|Qwen · MSCOCO|Find|50.42 / 65.34|50.37 / 65.25|45.98 / 68.78|56.52 / 74.06|46.34 / 62.94|74.64 / 88.74|74.57 / 88.65|74.56 / 88.71|
|Qwen · MSCOCO|FP2|44.37 / 64.51|43.39 / 62.36|43.38 / 67.50|69.31 / 85.78|75.32 / 88.99|81.62 / 92.84|81.17 / 92.64|81.51 / 92.79|
|Qwen · MSCOCO|Activity/attribute|83.77 / 92.59|83.46 / 92.20|40.70 / 66.36|63.80 / 80.83|86.09 / 89.33|88.10 / 95.42|87.68 / 95.27|87.94 / 95.36|
|Qwen · MSCOCO|Mean|67.65 / 81.20|67.30 / 80.60|40.33 / 65.93|70.43 / 84.70|78.70 / 86.50|84.91 / 93.94|84.54 / 93.78|84.77 / 93.88|
|Qwen · MSCOCO|Worst|44.37 / 64.51|43.39 / 62.36|35.48 / 63.02|56.52 / 74.06|46.34 / 62.94|74.64 / 88.74|74.57 / 88.65|74.56 / 88.71|
|OneVision · MSCOCO|C|90.05 / 89.97|88.21 / 88.88|84.95 / 85.49|88.69 / 88.66|70.76 / 70.29|87.02 / 88.30|89.64 / 91.35|90.82 / 91.43|
|OneVision · MSCOCO|Neutral|87.97 / 88.90|95.45 / 95.57|95.30 / 95.46|95.87 / 96.04|93.78 / 91.61|87.24 / 88.39|91.22 / 92.88|95.61 / 96.08|
|OneVision · MSCOCO|Where|89.08 / 89.48|91.05 / 91.80|89.60 / 89.81|93.76 / 93.17|84.19 / 81.07|87.21 / 88.37|89.74 / 91.55|91.95 / 92.75|
|OneVision · MSCOCO|Find|90.29 / 89.15|89.74 / 89.59|87.64 / 86.65|91.71 / 90.43|91.63 / 87.02|87.24 / 88.40|89.64 / 91.50|90.90 / 91.73|
|OneVision · MSCOCO|FP2|78.39 / 79.94|83.68 / 84.64|84.33 / 84.92|89.57 / 89.81|74.88 / 69.95|87.21 / 88.37|89.02 / 91.01|89.26 / 90.64|
|OneVision · MSCOCO|Activity/attribute|90.29 / 91.43|89.67 / 91.28|86.46 / 86.24|85.79 / 84.87|77.70 / 67.67|87.23 / 88.45|89.26 / 91.33|90.07 / 91.41|
|OneVision · MSCOCO|Mean|87.68 / 88.14|89.63 / 90.29|88.05 / 88.09|90.90 / 90.50|82.16 / 77.94|87.19 / 88.38|89.75 / 91.60|91.44 / 92.34|
|OneVision · MSCOCO|Worst|78.39 / 79.94|83.68 / 84.64|84.33 / 84.92|85.79 / 84.87|70.76 / 67.67|87.02 / 88.30|89.02 / 91.01|89.26 / 90.64|

Paired changes and ΔG (pp, 95% intervals)

|Model · source|Change|InsLen|CLS|LSS|GLSIM|SVAR|GenericCAFe|V1|V2|ΔG|
|---|---|---|---|---|---|---|---|---|---|---|
|Macro|C→Where|+1.09 [+0.10, +2.07]|+0.62 [−0.39, +1.58]|+2.65 [+2.01, +3.27]|−7.62 [−9.14, −6.26]|+5.75 [+4.17, +7.40]|−0.23 [−0.47, +0.03]|−0.61 [−0.91, −0.31]|−0.07 [−0.40, +0.26]|−1.56 [−2.72, −0.40]|
|Macro|C→FP2|−25.80 [−27.87, −23.77]|−17.76 [−19.69, −15.88]|+2.06 [+1.08, +3.03]|−4.54 [−5.77, −3.33]|−3.41 [−5.46, −1.37]|−2.28 [−2.93, −1.66]|−2.95 [−3.63, −2.28]|−2.97 [−3.72, −2.26]|−27.86 [−30.11, −25.58]|
|LLaVA · MSCOCO|C→Where|+5.59 [+4.26, +7.04]|+0.70 [−0.05, +1.46]|−0.78 [−1.32, −0.27]|−15.02 [−16.99, −13.18]|−3.12 [−4.81, −1.40]|0.00 [−0.01, 0.00]|−1.39 [−1.78, −1.01]|−0.51 [−0.93, −0.10]|+6.37 [+5.05, +7.83]|
|LLaVA · MSCOCO|C→FP2|−32.93 [−35.36, −30.31]|−15.29 [−17.31, −13.16]|−0.40 [−1.05, +0.27]|−5.30 [−6.72, −3.82]|−5.37 [−7.37, −3.20]|0.00 [0.00, 0.00]|−1.30 [−1.78, −0.82]|−0.40 [−0.91, +0.14]|−32.53 [−34.85, −30.05]|
|Qwen · MSCOCO|C→Where|−1.34 [−3.87, +1.24]|−1.67 [−4.32, +0.96]|+4.08 [+2.60, +5.50]|−12.92 [−16.10, −9.91]|+6.94 [+4.25, +9.78]|−0.87 [−1.53, −0.22]|−0.56 [−1.22, +0.10]|−0.82 [−1.50, −0.16]|−5.42 [−8.38, −2.48]|
|Qwen · MSCOCO|C→FP2|−32.83 [−36.92, −28.78]|−33.45 [−37.57, −29.30]|+7.20 [+4.78, +9.61]|−9.21 [−12.32, −6.24]|−8.96 [−12.68, −5.27]|−7.04 [−8.93, −5.18]|−6.93 [−8.78, −5.13]|−6.95 [−8.82, −5.12]|−40.03 [−44.91, −35.15]|
|OneVision · MSCOCO|C→Where|−0.97 [−2.19, +0.19]|+2.84 [+1.93, +3.75]|+4.65 [+3.60, +5.71]|+5.07 [+4.00, +6.12]|+13.43 [+10.72, +16.35]|+0.19 [−0.05, +0.52]|+0.11 [−0.26, +0.55]|+1.13 [+0.58, +1.68]|−5.62 [−7.29, −4.08]|
|OneVision · MSCOCO|C→FP2|−11.66 [−13.82, −9.65]|−4.52 [−6.05, −3.10]|−0.62 [−1.91, +0.63]|+0.88 [−0.15, +1.92]|+4.12 [+1.54, +6.83]|+0.19 [−0.05, +0.52]|−0.62 [−1.02, −0.15]|−1.56 [−2.36, −0.78]|−11.03 [−13.14, −8.94]|

V2 differences for the mean, worst, Neutral and FP2 (pp, 95% intervals)

|Model · source|View|vs InsLen|vs CLS|vs LSS|vs GLSIM|vs SVAR|vs GenericCAFe|vs V1|
|---|---|---|---|---|---|---|---|---|
|Macro|Mean|+13.54 [+12.44, +14.65]|+8.51 [+7.64, +9.39]|+16.90 [+15.63, +18.18]|+10.18 [+9.15, +11.22]|+14.08 [+13.05, +15.10]|+2.63 [+1.88, +3.44]|+0.58 [+0.08, +1.10]|
|Macro|Worst|+29.02 [+27.18, +30.83]|+18.57 [+17.02, +20.05]|+15.80 [+14.30, +17.32]|+15.66 [+14.17, +17.16]|+26.45 [+24.83, +28.05]|+1.73 [+0.90, +2.55]|+0.05 [−0.54, +0.63]|
|Macro|Neutral|+12.75 [+11.29, +14.32]|+5.81 [+4.73, +6.94]|+18.58 [+17.29, +19.89]|+1.99 [+1.00, +2.94]|+5.41 [+4.06, +6.81]|+4.45 [+3.59, +5.37]|+1.53 [+1.01, +2.06]|
|Macro|FP2|+31.41 [+29.52, +33.28]|+20.97 [+19.36, +22.52]|+15.34 [+13.86, +16.84]|+9.29 [+8.09, +10.56]|+17.59 [+16.21, +18.94]|+1.71 [+0.96, +2.52]|+0.21 [−0.34, +0.79]|
|LLaVA · MSCOCO|Mean|+19.76 [+18.01, +21.54]|+6.27 [+5.56, +7.00]|+2.86 [+2.35, +3.41]|+15.65 [+14.18, +17.31]|+26.89 [+25.51, +28.32]|+3.79 [+2.18, +5.42]|−0.17 [−1.07, +0.72]|
|LLaVA · MSCOCO|Worst|+46.00 [+43.30, +48.49]|+18.98 [+17.07, +20.62]|+3.37 [+2.75, +3.99]|+25.48 [+23.11, +27.97]|+32.63 [+30.82, +34.38]|+3.04 [+1.32, +4.66]|−0.09 [−1.21, +0.89]|
|LLaVA · MSCOCO|Neutral|+16.43 [+14.35, +18.65]|+3.31 [+2.65, +4.00]|+2.41 [+1.92, +2.93]|+6.55 [+5.24, +7.88]|+14.86 [+12.89, +16.92]|+5.15 [+3.43, +6.94]|−0.14 [−1.03, +0.71]|
|LLaVA · MSCOCO|FP2|+46.23 [+43.59, +48.84]|+19.20 [+17.43, +20.85]|+2.94 [+2.38, +3.55]|+15.98 [+14.13, +17.85]|+32.19 [+30.41, +33.97]|+3.18 [+1.59, +4.79]|+0.04 [−0.98, +1.05]|
|Qwen · MSCOCO|Mean|+17.12 [+14.91, +19.39]|+17.47 [+15.23, +19.76]|+44.44 [+40.88, +47.88]|+14.34 [+11.92, +16.82]|+6.07 [+4.08, +8.09]|−0.14 [−0.22, −0.07]|+0.23 [+0.03, +0.44]|
|Qwen · MSCOCO|Worst|+30.19 [+26.67, +33.78]|+31.17 [+27.63, +34.81]|+39.08 [+34.92, +43.24]|+18.04 [+14.44, +21.64]|+28.22 [+24.71, +31.59]|−0.08 [−0.18, +0.02]|−0.01 [−0.35, +0.35]|
|Qwen · MSCOCO|Neutral|+14.18 [+11.18, +17.35]|+13.94 [+11.01, +17.09]|+53.03 [+49.14, +56.66]|−0.34 [−2.76, +2.01]|−0.46 [−3.14, +2.30]|−0.17 [−0.26, −0.09]|+0.34 [+0.10, +0.58]|
|Qwen · MSCOCO|FP2|+37.15 [+33.49, +40.82]|+38.12 [+34.43, +41.86]|+38.13 [+34.15, +42.30]|+12.21 [+9.03, +15.26]|+6.20 [+3.49, +8.97]|−0.10 [−0.18, −0.03]|+0.34 [+0.09, +0.62]|
|OneVision · MSCOCO|Mean|+3.76 [+2.70, +4.80]|+1.80 [+1.23, +2.41]|+3.39 [+2.59, +4.22]|+0.54 [−0.24, +1.32]|+9.28 [+8.04, +10.47]|+4.25 [+3.00, +5.56]|+1.68 [+0.68, +2.74]|
|OneVision · MSCOCO|Worst|+10.87 [+8.63, +13.08]|+5.58 [+4.48, +6.74]|+4.94 [+4.01, +6.06]|+3.47 [+1.98, +4.81]|+18.50 [+15.80, +21.13]|+2.24 [+0.84, +3.69]|+0.24 [−0.92, +1.45]|
|OneVision · MSCOCO|Neutral|+7.64 [+6.22, +9.17]|+0.17 [−0.29, +0.64]|+0.32 [−0.23, +0.87]|−0.25 [−0.87, +0.38]|+1.84 [+0.72, +3.03]|+8.38 [+6.96, +9.93]|+4.39 [+3.34, +5.52]|
|OneVision · MSCOCO|FP2|+10.87 [+8.63, +13.08]|+5.58 [+4.48, +6.74]|+4.94 [+3.98, +5.96]|−0.31 [−1.25, +0.65]|+14.38 [+12.53, +16.15]|+2.05 [+0.67, +3.43]|+0.24 [−0.92, +1.45]|

</details>

<details><summary>Reused images · targets retained across all six prompts</summary>

|Model · source|Eligible|Kept|Images kept|Present|Absent|Present %|Absent %|
|---|---|---|---|---|---|---|---|
|LLaVA · MSCOCO|2496|2496|1248|1248|1248|100.00|100.00|
|LLaVA · Objects365|2484|2480|1242|1241|1239|99.92|99.76|
|LLaVA · POPE-derived|696|696|348|348|348|100.00|100.00|
|Qwen · MSCOCO|2496|1773|1233|1227|546|98.32|43.75|
|Qwen · Objects365|2484|1846|1209|1171|675|94.28|54.35|
|Qwen · POPE-derived|696|473|338|329|144|94.54|41.38|
|OneVision · MSCOCO|2496|2370|1246|1146|1224|91.83|98.08|
|OneVision · Objects365|2484|2367|1236|1174|1193|94.52|96.05|
|OneVision · POPE-derived|696|679|347|337|342|96.84|98.28|

</details>

<details><summary>Reused images · common pairs by model and question</summary>

**Fixed · AUROC / AP**

|Model · source|View|InsLen|CLS|LSS|GLSIM|SVAR|GenericCAFe|V1|V2|
|---|---|---|---|---|---|---|---|---|---|
|Macro|C|75.72 / 80.47|79.50 / 83.50|68.83 / 76.40|71.82 / 76.80|69.16 / 72.52|80.00 / 85.24|82.23 / 87.01|83.54 / 87.52|
|Macro|Neutral|70.19 / 76.06|76.52 / 81.37|67.57 / 75.36|74.69 / 79.18|64.26 / 67.72|80.00 / 85.24|82.00 / 86.87|82.99 / 87.18|
|Macro|Where|72.86 / 78.86|75.81 / 81.46|67.75 / 75.52|71.50 / 77.68|70.83 / 73.78|80.00 / 85.24|82.00 / 86.82|83.39 / 87.50|
|Macro|Find|64.70 / 70.58|71.68 / 76.87|69.18 / 76.66|70.51 / 74.46|69.95 / 73.43|80.00 / 85.24|82.23 / 87.00|83.31 / 87.41|
|Macro|FP2|57.66 / 65.71|65.82 / 72.00|68.41 / 76.21|71.68 / 76.52|71.65 / 74.91|80.00 / 85.24|82.02 / 86.84|83.36 / 87.54|
|Macro|Activity/attribute|76.93 / 82.04|79.11 / 84.01|67.96 / 75.71|67.71 / 73.23|69.95 / 74.36|80.00 / 85.24|82.25 / 86.96|83.19 / 87.36|
|Macro|Mean|69.68 / 75.62|74.74 / 79.87|68.28 / 75.98|71.32 / 76.31|69.30 / 72.79|80.00 / 85.24|82.12 / 86.92|83.30 / 87.42|
|Macro|Worst|55.18 / 62.81|65.12 / 70.52|66.68 / 74.38|66.53 / 71.40|63.84 / 67.54|80.00 / 85.24|81.73 / 86.62|82.85 / 87.03|
|LLaVA · MSCOCO|C|73.95 / 76.83|83.32 / 84.97|84.98 / 85.96|75.11 / 77.29|60.21 / 58.91|86.47 / 88.74|89.65 / 90.80|88.52 / 89.85|
|LLaVA · MSCOCO|Neutral|69.42 / 75.29|81.96 / 83.96|83.63 / 84.78|70.80 / 73.84|50.25 / 48.85|86.47 / 88.74|89.37 / 90.52|87.62 / 89.11|
|LLaVA · MSCOCO|Where|80.48 / 83.02|83.13 / 85.36|83.38 / 84.63|66.91 / 70.11|64.54 / 62.99|86.47 / 88.74|88.88 / 90.11|87.50 / 89.04|
|LLaVA · MSCOCO|Find|58.96 / 62.81|81.07 / 82.33|85.82 / 86.82|65.77 / 64.56|67.93 / 66.83|86.47 / 88.74|89.79 / 90.84|88.88 / 90.30|
|LLaVA · MSCOCO|FP2|45.20 / 53.33|70.70 / 70.72|86.48 / 87.46|77.87 / 78.81|68.36 / 66.50|86.47 / 88.74|89.99 / 90.96|89.31 / 90.66|
|LLaVA · MSCOCO|Activity/attribute|82.67 / 84.39|86.14 / 87.79|83.39 / 84.51|63.95 / 67.40|65.65 / 65.01|86.47 / 88.74|89.43 / 90.36|87.47 / 89.02|
|LLaVA · MSCOCO|Mean|68.45 / 72.61|81.05 / 82.52|84.61 / 85.69|70.07 / 72.00|62.82 / 61.51|86.47 / 88.74|89.52 / 90.60|88.22 / 89.66|
|LLaVA · MSCOCO|Worst|45.20 / 53.33|70.70 / 70.72|83.38 / 84.51|63.95 / 64.56|50.25 / 48.85|86.47 / 88.74|88.88 / 90.11|87.47 / 89.02|
|LLaVA · Objects365|C|70.11 / 71.54|71.74 / 74.00|70.86 / 73.74|61.92 / 62.10|58.01 / 57.60|66.71 / 71.96|72.54 / 75.92|72.48 / 76.02|
|LLaVA · Objects365|Neutral|65.98 / 68.54|69.92 / 72.77|69.95 / 73.07|60.59 / 61.33|51.66 / 50.74|66.71 / 71.96|72.36 / 75.82|71.63 / 75.45|
|LLaVA · Objects365|Where|68.27 / 70.80|69.69 / 72.92|70.07 / 72.80|58.26 / 58.20|61.39 / 60.93|66.71 / 71.96|71.94 / 75.25|71.71 / 75.24|
|LLaVA · Objects365|Find|59.83 / 59.73|67.65 / 69.90|71.17 / 74.41|58.80 / 58.66|60.03 / 60.48|66.71 / 71.96|73.40 / 76.64|72.62 / 76.36|
|LLaVA · Objects365|FP2|49.67 / 51.69|61.31 / 62.35|71.46 / 74.92|62.86 / 63.23|61.77 / 61.34|66.71 / 71.96|73.23 / 76.26|72.77 / 76.53|
|LLaVA · Objects365|Activity/attribute|72.70 / 73.88|72.07 / 75.07|70.10 / 73.31|61.89 / 63.56|60.34 / 60.46|66.71 / 71.96|73.95 / 76.68|72.09 / 75.88|
|LLaVA · Objects365|Mean|64.43 / 66.03|68.73 / 71.17|70.60 / 73.71|60.72 / 61.18|58.86 / 58.59|66.71 / 71.96|72.90 / 76.10|72.22 / 75.91|
|LLaVA · Objects365|Worst|49.67 / 51.69|61.31 / 62.35|69.95 / 72.80|58.26 / 58.20|51.66 / 50.74|66.71 / 71.96|71.94 / 75.25|71.63 / 75.24|
|LLaVA · POPE-derived|C|62.43 / 64.95|81.99 / 80.31|86.96 / 86.25|76.66 / 76.66|67.30 / 65.90|81.93 / 84.59|87.18 / 88.37|89.35 / 89.56|
|LLaVA · POPE-derived|Neutral|65.72 / 67.52|83.42 / 82.57|85.92 / 85.42|72.64 / 73.70|66.10 / 64.32|81.93 / 84.59|86.61 / 88.00|88.54 / 88.92|
|LLaVA · POPE-derived|Where|69.14 / 70.86|84.56 / 83.41|86.08 / 85.61|70.54 / 72.26|67.08 / 66.20|81.93 / 84.59|86.18 / 87.49|88.70 / 89.10|
|LLaVA · POPE-derived|Find|47.07 / 48.38|80.18 / 76.00|87.36 / 86.80|72.52 / 72.71|69.96 / 70.82|81.93 / 84.59|86.43 / 87.79|89.37 / 89.75|
|LLaVA · POPE-derived|FP2|56.04 / 56.61|81.55 / 79.98|87.62 / 86.97|79.91 / 80.24|72.71 / 74.14|81.93 / 84.59|85.51 / 87.01|89.52 / 89.89|
|LLaVA · POPE-derived|Activity/attribute|69.34 / 70.04|84.96 / 84.06|85.98 / 84.52|70.52 / 68.55|69.59 / 68.42|81.93 / 84.59|86.38 / 87.67|88.61 / 88.87|
|LLaVA · POPE-derived|Mean|61.62 / 63.06|82.78 / 81.05|86.65 / 85.93|73.80 / 74.02|68.79 / 68.30|81.93 / 84.59|86.38 / 87.72|89.01 / 89.35|
|LLaVA · POPE-derived|Worst|47.07 / 48.38|80.18 / 76.00|85.92 / 84.52|70.52 / 68.55|66.10 / 64.32|81.93 / 84.59|85.51 / 87.01|88.54 / 88.87|
|Qwen · MSCOCO|C|83.87 / 92.83|83.78 / 92.73|39.51 / 65.72|64.46 / 81.29|73.55 / 86.25|85.74 / 94.44|85.18 / 94.25|85.64 / 94.41|
|Qwen · MSCOCO|Neutral|77.85 / 89.90|77.75 / 89.88|37.37 / 64.16|70.31 / 85.05|66.88 / 80.68|85.74 / 94.44|85.26 / 94.28|85.63 / 94.40|
|Qwen · MSCOCO|Where|75.63 / 87.87|74.96 / 86.99|36.43 / 62.84|64.34 / 83.74|69.22 / 82.04|85.74 / 94.44|85.27 / 94.29|85.62 / 94.40|
|Qwen · MSCOCO|Find|64.18 / 80.94|64.08 / 80.57|41.56 / 67.90|61.40 / 78.65|65.64 / 79.42|85.74 / 94.44|85.26 / 94.28|85.69 / 94.42|
|Qwen · MSCOCO|FP2|42.61 / 66.02|41.43 / 62.88|39.49 / 65.80|56.30 / 73.22|69.51 / 82.78|85.74 / 94.44|85.22 / 94.27|85.65 / 94.41|
|Qwen · MSCOCO|Activity/attribute|81.25 / 91.28|80.93 / 90.68|39.07 / 65.75|51.27 / 72.92|71.65 / 85.74|85.74 / 94.44|85.28 / 94.29|85.66 / 94.41|
|Qwen · MSCOCO|Mean|70.90 / 84.81|70.49 / 83.95|38.91 / 65.36|61.35 / 79.15|69.41 / 82.82|85.74 / 94.44|85.24 / 94.28|85.65 / 94.41|
|Qwen · MSCOCO|Worst|42.61 / 66.02|41.43 / 62.88|36.43 / 62.84|51.27 / 72.92|65.64 / 79.42|85.74 / 94.44|85.18 / 94.25|85.62 / 94.40|
|Qwen · Objects365|C|69.38 / 80.94|69.16 / 80.85|38.63 / 56.83|62.17 / 74.79|67.00 / 77.11|71.35 / 82.66|70.21 / 82.08|71.03 / 82.47|
|Qwen · Objects365|Neutral|62.71 / 75.62|63.09 / 76.01|37.88 / 56.66|72.30 / 82.53|64.12 / 73.81|71.35 / 82.66|70.17 / 82.05|71.02 / 82.46|
|Qwen · Objects365|Where|61.78 / 74.44|61.29 / 73.92|37.14 / 55.52|63.56 / 76.87|70.36 / 79.72|71.35 / 82.66|70.24 / 82.10|71.00 / 82.45|
|Qwen · Objects365|Find|56.37 / 67.91|55.99 / 67.42|42.04 / 58.90|63.39 / 73.08|68.11 / 78.33|71.35 / 82.66|70.32 / 82.11|71.13 / 82.50|
|Qwen · Objects365|FP2|48.65 / 61.41|47.87 / 59.78|38.22 / 56.28|63.19 / 73.16|68.59 / 78.65|71.35 / 82.66|70.24 / 82.06|71.03 / 82.47|
|Qwen · Objects365|Activity/attribute|66.68 / 78.71|66.16 / 78.18|37.65 / 55.82|56.30 / 67.17|68.70 / 79.48|71.35 / 82.66|70.26 / 82.08|71.02 / 82.45|
|Qwen · Objects365|Mean|60.93 / 73.17|60.59 / 72.69|38.59 / 56.67|63.49 / 74.60|67.81 / 77.85|71.35 / 82.66|70.24 / 82.08|71.04 / 82.47|
|Qwen · Objects365|Worst|48.65 / 61.41|47.87 / 59.78|37.14 / 55.52|56.30 / 67.17|64.12 / 73.81|71.35 / 82.66|70.17 / 82.05|71.00 / 82.45|
|Qwen · POPE-derived|C|68.47 / 83.06|68.28 / 82.32|45.32 / 69.37|53.23 / 69.71|67.22 / 82.65|83.61 / 92.87|83.21 / 92.74|83.51 / 92.84|
|Qwen · POPE-derived|Neutral|64.72 / 80.90|64.03 / 80.24|44.29 / 68.30|67.14 / 83.30|62.64 / 78.63|83.61 / 92.87|83.24 / 92.76|83.53 / 92.85|
|Qwen · POPE-derived|Where|51.69 / 74.00|50.80 / 72.46|40.59 / 65.21|54.18 / 76.09|74.60 / 86.49|83.61 / 92.87|83.20 / 92.75|83.47 / 92.83|
|Qwen · POPE-derived|Find|40.68 / 61.42|40.66 / 61.30|46.21 / 70.20|53.98 / 69.89|72.88 / 85.79|83.61 / 92.87|83.22 / 92.74|83.55 / 92.86|
|Qwen · POPE-derived|FP2|40.88 / 65.45|41.10 / 66.05|44.89 / 69.03|46.83 / 64.63|75.13 / 87.04|83.61 / 92.87|83.15 / 92.72|83.52 / 92.84|
|Qwen · POPE-derived|Activity/attribute|65.31 / 82.02|64.18 / 80.55|43.81 / 68.27|53.82 / 72.90|72.97 / 85.01|83.61 / 92.87|83.26 / 92.76|83.54 / 92.85|
|Qwen · POPE-derived|Mean|55.29 / 74.48|54.84 / 73.82|44.18 / 68.40|54.86 / 72.75|70.91 / 84.27|83.61 / 92.87|83.21 / 92.74|83.52 / 92.84|
|Qwen · POPE-derived|Worst|40.68 / 61.42|40.66 / 61.30|40.59 / 65.21|46.83 / 64.63|62.64 / 78.63|83.61 / 92.87|83.15 / 92.72|83.47 / 92.83|
|OneVision · MSCOCO|C|90.71 / 90.62|91.01 / 91.17|89.04 / 88.76|88.61 / 88.34|76.08 / 74.29|87.16 / 89.18|90.15 / 91.65|92.22 / 92.87|
|OneVision · MSCOCO|Neutral|78.25 / 80.49|87.47 / 87.61|86.48 / 85.83|89.51 / 88.36|70.55 / 69.01|87.16 / 89.18|89.65 / 91.33|90.91 / 91.89|
|OneVision · MSCOCO|Where|89.18 / 88.97|91.00 / 91.52|89.67 / 89.42|93.24 / 92.77|77.90 / 75.49|87.16 / 89.18|89.99 / 91.60|92.16 / 93.02|
|OneVision · MSCOCO|Find|89.73 / 88.61|89.20 / 89.15|86.77 / 86.11|90.65 / 89.81|76.46 / 73.98|87.16 / 89.18|89.75 / 91.40|90.80 / 91.72|
|OneVision · MSCOCO|FP2|80.05 / 80.64|85.67 / 85.25|87.06 / 86.68|90.44 / 90.29|76.87 / 74.26|87.16 / 89.18|89.62 / 91.32|91.04 / 92.01|
|OneVision · MSCOCO|Activity/attribute|89.64 / 90.62|90.45 / 91.72|87.82 / 87.81|87.92 / 86.83|74.99 / 75.75|87.16 / 89.18|89.70 / 91.46|91.21 / 92.38|
|OneVision · MSCOCO|Mean|86.26 / 86.66|89.13 / 89.40|87.81 / 87.43|90.06 / 89.40|75.48 / 73.80|87.16 / 89.18|89.81 / 91.46|91.39 / 92.31|
|OneVision · MSCOCO|Worst|78.25 / 80.49|85.67 / 85.25|86.48 / 85.83|87.92 / 86.83|70.55 / 69.01|87.16 / 89.18|89.62 / 91.32|90.80 / 91.72|
|OneVision · Objects365|C|72.26 / 74.22|74.91 / 75.00|74.09 / 72.79|73.28 / 71.52|70.39 / 69.91|65.91 / 70.83|69.28 / 74.12|75.61 / 76.68|
|OneVision · Objects365|Neutral|59.61 / 59.27|70.34 / 69.91|73.47 / 72.66|76.53 / 74.37|65.10 / 64.46|65.91 / 70.83|68.84 / 74.00|74.67 / 76.65|
|OneVision · Objects365|Where|73.67 / 73.89|76.80 / 76.69|76.76 / 75.41|78.26 / 76.50|70.19 / 70.57|65.91 / 70.83|69.76 / 74.64|77.05 / 78.33|
|OneVision · Objects365|Find|76.05 / 76.44|76.66 / 76.42|74.10 / 72.68|76.65 / 73.41|65.26 / 64.53|65.91 / 70.83|69.40 / 74.25|75.23 / 76.54|
|OneVision · Objects365|FP2|70.93 / 73.02|74.84 / 74.51|73.65 / 73.15|75.43 / 74.43|66.57 / 65.47|65.91 / 70.83|68.90 / 74.08|75.02 / 76.81|
|OneVision · Objects365|Activity/attribute|71.43 / 73.74|75.01 / 75.90|74.79 / 73.83|73.29 / 71.31|67.10 / 70.75|65.91 / 70.83|69.44 / 74.32|76.09 / 77.50|
|OneVision · Objects365|Mean|70.66 / 71.76|74.76 / 74.74|74.48 / 73.42|75.57 / 73.59|67.44 / 67.62|65.91 / 70.83|69.27 / 74.23|75.61 / 77.09|
|OneVision · Objects365|Worst|59.61 / 59.27|70.34 / 69.91|73.47 / 72.66|73.28 / 71.31|65.10 / 64.46|65.91 / 70.83|68.84 / 74.00|74.67 / 76.54|
|OneVision · POPE-derived|C|90.31 / 89.26|91.32 / 90.15|90.11 / 88.14|90.92 / 89.49|82.67 / 80.04|91.14 / 91.90|92.70 / 93.13|93.49 / 93.02|
|OneVision · POPE-derived|Neutral|87.49 / 86.96|90.68 / 89.37|89.11 / 87.37|92.39 / 90.18|81.03 / 78.98|91.14 / 91.90|92.51 / 93.04|93.30 / 92.92|
|OneVision · POPE-derived|Where|85.87 / 85.88|90.01 / 89.91|89.64 / 88.25|94.19 / 92.57|82.17 / 79.56|91.14 / 91.90|92.59 / 93.13|93.31 / 93.12|
|OneVision · POPE-derived|Find|89.44 / 88.99|89.63 / 88.77|87.60 / 86.16|91.39 / 89.41|83.29 / 80.67|91.14 / 91.90|92.45 / 92.94|92.51 / 92.21|
|OneVision · POPE-derived|FP2|84.87 / 83.25|87.88 / 86.47|86.78 / 85.57|92.28 / 90.65|85.36 / 83.98|91.14 / 91.90|92.30 / 92.88|92.42 / 92.20|
|OneVision · POPE-derived|Activity/attribute|93.36 / 93.65|92.08 / 92.13|89.00 / 87.59|90.42 / 88.38|78.55 / 78.61|91.14 / 91.90|92.50 / 93.05|92.98 / 92.84|
|OneVision · POPE-derived|Mean|88.56 / 88.00|90.27 / 89.47|88.71 / 87.18|91.93 / 90.11|82.18 / 80.31|91.14 / 91.90|92.51 / 93.03|93.00 / 92.72|
|OneVision · POPE-derived|Worst|84.87 / 83.25|87.88 / 86.47|86.78 / 85.57|90.42 / 88.38|78.55 / 78.61|91.14 / 91.90|92.30 / 92.88|92.42 / 92.20|

Paired changes and ΔG (pp, 95% intervals)

|Model · source|Change|InsLen|CLS|LSS|GLSIM|SVAR|GenericCAFe|V1|V2|ΔG|
|---|---|---|---|---|---|---|---|---|---|---|
|Macro|C→Where|−2.86 [−3.57, −2.13]|−3.69 [−4.34, −3.06]|−1.08 [−1.26, −0.91]|−0.32 [−0.92, +0.26]|+1.67 [+1.03, +2.29]|0.00 [0.00, 0.00]|−0.23 [−0.30, −0.16]|−0.15 [−0.23, −0.07]|−1.78 [−2.52, −1.05]|
|Macro|C→FP2|−18.06 [−19.11, −16.98]|−13.68 [−14.58, −12.77]|−0.43 [−0.63, −0.24]|−0.14 [−0.73, +0.45]|+2.49 [+1.75, +3.21]|0.00 [0.00, 0.00]|−0.22 [−0.31, −0.13]|−0.17 [−0.27, −0.08]|−17.64 [−18.67, −16.55]|
|LLaVA · MSCOCO|C→Where|+6.53 [+5.40, +7.66]|−0.19 [−0.79, +0.44]|−1.60 [−1.88, −1.33]|−8.20 [−9.05, −7.37]|+4.33 [+3.59, +5.10]|0.00 [0.00, 0.00]|−0.77 [−0.99, −0.58]|−1.01 [−1.22, −0.82]|+8.13 [+6.91, +9.29]|
|LLaVA · MSCOCO|C→FP2|−28.74 [−30.59, −26.83]|−12.61 [−14.10, −11.07]|+1.51 [+1.21, +1.79]|+2.76 [+1.87, +3.62]|+8.15 [+7.27, +9.13]|0.00 [0.00, 0.00]|+0.33 [+0.08, +0.58]|+0.79 [+0.57, +1.01]|−30.25 [−32.05, −28.38]|
|LLaVA · Objects365|C→Where|−1.84 [−2.74, −0.89]|−2.04 [−2.67, −1.41]|−0.80 [−1.10, −0.47]|−3.66 [−4.34, −2.95]|+3.38 [+2.69, +4.05]|0.00 [0.00, 0.00]|−0.60 [−0.89, −0.30]|−0.77 [−1.04, −0.50]|−1.05 [−1.95, −0.10]|
|LLaVA · Objects365|C→FP2|−20.44 [−22.50, −18.36]|−10.42 [−11.99, −8.86]|+0.60 [+0.26, +0.93]|+0.94 [+0.17, +1.65]|+3.76 [+2.94, +4.55]|0.00 [0.00, 0.00]|+0.69 [+0.29, +1.08]|+0.30 [+0.01, +0.58]|−21.04 [−23.14, −18.97]|
|LLaVA · POPE-derived|C→Where|+6.71 [+4.76, +8.74]|+2.58 [+1.59, +3.61]|−0.88 [−1.32, −0.48]|−6.12 [−7.73, −4.57]|−0.22 [−1.82, +1.24]|0.00 [0.00, 0.00]|−1.00 [−1.49, −0.56]|−0.65 [−1.02, −0.33]|+7.59 [+5.58, +9.70]|
|LLaVA · POPE-derived|C→FP2|−6.39 [−9.82, −2.80]|−0.44 [−2.39, +1.56]|+0.66 [+0.13, +1.18]|+3.25 [+1.40, +5.06]|+5.41 [+3.36, +7.32]|0.00 [0.00, 0.00]|−1.66 [−2.26, −1.09]|+0.17 [−0.25, +0.58]|−7.05 [−10.47, −3.36]|
|Qwen · MSCOCO|C→Where|−8.24 [−10.14, −6.32]|−8.82 [−10.74, −6.80]|−3.08 [−3.52, −2.64]|−0.12 [−1.92, +1.67]|−4.33 [−6.54, −2.12]|0.00 [0.00, 0.00]|+0.09 [+0.06, +0.13]|−0.02 [−0.04, −0.01]|−5.16 [−7.12, −3.22]|
|Qwen · MSCOCO|C→FP2|−41.26 [−44.14, −38.45]|−42.35 [−45.26, −39.49]|−0.02 [−0.48, +0.44]|−8.16 [−10.31, −5.97]|−4.03 [−6.02, −2.00]|0.00 [0.00, 0.00]|+0.04 [0.00, +0.07]|+0.01 [0.00, +0.02]|−41.24 [−44.09, −38.37]|
|Qwen · Objects365|C→Where|−7.59 [−9.69, −5.47]|−7.87 [−10.04, −5.68]|−1.49 [−1.85, −1.14]|+1.39 [0.00, +2.84]|+3.36 [+2.09, +4.58]|0.00 [0.00, 0.00]|+0.03 [−0.01, +0.07]|−0.04 [−0.05, −0.02]|−6.11 [−8.19, −4.05]|
|Qwen · Objects365|C→FP2|−20.73 [−23.37, −18.15]|−21.29 [−23.96, −18.60]|−0.40 [−0.84, +0.02]|+1.02 [−0.67, +2.61]|+1.59 [+0.37, +2.84]|0.00 [0.00, 0.00]|+0.03 [−0.02, +0.07]|0.00 [−0.02, +0.01]|−20.33 [−22.92, −17.78]|
|Qwen · POPE-derived|C→Where|−16.78 [−21.19, −12.54]|−17.48 [−22.07, −13.23]|−4.72 [−5.66, −3.84]|+0.95 [−2.97, +4.65]|+7.38 [+3.81, +10.77]|0.00 [0.00, 0.00]|−0.01 [−0.12, +0.10]|−0.04 [−0.09, 0.00]|−12.05 [−16.60, −7.80]|
|Qwen · POPE-derived|C→FP2|−27.59 [−33.13, −21.94]|−27.17 [−32.94, −21.19]|−0.42 [−1.46, +0.62]|−6.40 [−10.42, −2.51]|+7.91 [+4.44, +11.20]|0.00 [0.00, 0.00]|−0.05 [−0.16, +0.04]|0.00 [−0.04, +0.05]|−27.16 [−32.44, −21.50]|
|OneVision · MSCOCO|C→Where|−1.53 [−2.42, −0.63]|−0.01 [−0.53, +0.49]|+0.63 [+0.21, +1.06]|+4.63 [+3.95, +5.31]|+1.82 [+0.87, +2.81]|0.00 [0.00, 0.00]|−0.17 [−0.25, −0.09]|−0.05 [−0.28, +0.18]|−2.16 [−3.09, −1.15]|
|OneVision · MSCOCO|C→FP2|−10.66 [−12.05, −9.24]|−5.34 [−6.09, −4.56]|−1.98 [−2.45, −1.55]|+1.83 [+1.33, +2.36]|+0.79 [−0.60, +2.17]|0.00 [0.00, 0.00]|−0.54 [−0.64, −0.44]|−1.17 [−1.44, −0.93]|−8.68 [−10.14, −7.23]|
|OneVision · Objects365|C→Where|+1.42 [+0.03, +2.91]|+1.89 [+0.87, +2.93]|+2.67 [+2.13, +3.22]|+4.98 [+4.26, +5.71]|−0.20 [−1.01, +0.61]|0.00 [0.00, 0.00]|+0.47 [+0.33, +0.62]|+1.45 [+1.08, +1.82]|−1.25 [−2.76, +0.28]|
|OneVision · Objects365|C→FP2|−1.32 [−2.86, +0.28]|−0.07 [−1.30, +1.09]|−0.44 [−1.05, +0.11]|+2.15 [+1.42, +2.87]|−3.82 [−4.94, −2.73]|0.00 [0.00, 0.00]|−0.38 [−0.55, −0.23]|−0.59 [−1.01, −0.18]|−0.88 [−2.44, +0.77]|
|OneVision · POPE-derived|C→Where|−4.44 [−6.53, −2.43]|−1.32 [−2.39, −0.29]|−0.47 [−1.14, +0.13]|+3.27 [+2.35, +4.24]|−0.51 [−2.17, +1.11]|0.00 [0.00, 0.00]|−0.11 [−0.24, 0.00]|−0.17 [−0.49, +0.13]|−3.97 [−6.15, −1.74]|
|OneVision · POPE-derived|C→FP2|−5.43 [−7.99, −3.11]|−3.44 [−5.08, −1.90]|−3.33 [−4.28, −2.45]|+1.36 [+0.55, +2.18]|+2.69 [+0.76, +4.54]|0.00 [0.00, 0.00]|−0.41 [−0.59, −0.24]|−1.06 [−1.51, −0.66]|−2.10 [−4.57, +0.31]|

V2 differences for the mean, worst, Neutral and FP2 (pp, 95% intervals)

|Model · source|View|vs InsLen|vs CLS|vs LSS|vs GLSIM|vs SVAR|vs GenericCAFe|vs V1|
|---|---|---|---|---|---|---|---|---|
|Macro|Mean|+13.62 [+12.75, +14.44]|+8.56 [+7.90, +9.23]|+15.01 [+14.18, +15.85]|+11.98 [+11.03, +12.92]|+14.00 [+12.97, +15.04]|+3.29 [+2.79, +3.83]|+1.17 [+0.80, +1.56]|
|Macro|Worst|+27.67 [+26.65, +28.92]|+17.73 [+16.88, +18.76]|+16.17 [+15.31, +17.02]|+16.32 [+15.26, +17.47]|+19.00 [+17.90, +20.13]|+2.85 [+2.32, +3.35]|+1.12 [+0.70, +1.50]|
|Macro|Neutral|+12.79 [+11.72, +13.84]|+6.47 [+5.65, +7.24]|+15.42 [+14.57, +16.28]|+8.29 [+7.32, +9.23]|+18.73 [+17.59, +19.85]|+2.98 [+2.48, +3.53]|+0.98 [+0.60, +1.40]|
|Macro|FP2|+25.71 [+24.56, +26.83]|+17.55 [+16.62, +18.45]|+14.96 [+14.12, +15.81]|+11.68 [+10.63, +12.71]|+11.71 [+10.63, +12.84]|+3.36 [+2.88, +3.87]|+1.35 [+0.98, +1.75]|
|LLaVA · MSCOCO|Mean|+19.77 [+18.34, +21.25]|+7.16 [+6.51, +7.87]|+3.60 [+3.08, +4.10]|+18.15 [+16.82, +19.49]|+25.40 [+24.01, +26.74]|+1.75 [+0.42, +3.17]|−1.30 [−2.11, −0.43]|
|LLaVA · MSCOCO|Worst|+42.27 [+40.18, +44.26]|+16.77 [+15.35, +18.08]|+4.09 [+3.59, +4.68]|+23.52 [+21.71, +25.21]|+37.23 [+35.49, +38.78]|+1.01 [−0.41, +2.37]|−1.41 [−2.28, −0.61]|
|LLaVA · MSCOCO|Neutral|+18.21 [+16.46, +20.09]|+5.66 [+4.95, +6.43]|+4.00 [+3.42, +4.54]|+16.82 [+15.29, +18.34]|+37.38 [+35.68, +38.99]|+1.16 [−0.22, +2.63]|−1.75 [−2.63, −0.79]|
|LLaVA · MSCOCO|FP2|+44.10 [+42.06, +46.18]|+18.60 [+17.23, +19.97]|+2.82 [+2.33, +3.31]|+11.43 [+10.14, +12.71]|+20.95 [+19.41, +22.40]|+2.84 [+1.52, +4.24]|−0.68 [−1.48, +0.21]|
|LLaVA · Objects365|Mean|+7.79 [+6.14, +9.54]|+3.49 [+2.77, +4.23]|+1.62 [+1.18, +2.05]|+11.50 [+9.65, +13.31]|+13.35 [+11.42, +15.22]|+5.51 [+3.41, +7.50]|−0.69 [−1.97, +0.54]|
|LLaVA · Objects365|Worst|+21.96 [+19.63, +24.28]|+10.32 [+8.92, +11.67]|+1.69 [+1.25, +2.21]|+13.37 [+11.31, +15.47]|+19.98 [+17.73, +22.13]|+4.92 [+2.77, +6.91]|−0.30 [−1.66, +0.93]|
|LLaVA · Objects365|Neutral|+5.65 [+3.82, +7.58]|+1.72 [+0.92, +2.54]|+1.69 [+1.24, +2.13]|+11.04 [+8.93, +13.03]|+19.98 [+17.75, +22.14]|+4.92 [+2.81, +6.94]|−0.72 [−2.13, +0.68]|
|LLaVA · Objects365|FP2|+23.10 [+20.82, +25.53]|+11.46 [+10.07, +12.87]|+1.32 [+0.88, +1.73]|+9.91 [+8.08, +11.75]|+11.01 [+8.99, +12.91]|+6.06 [+3.97, +8.03]|−0.46 [−1.84, +0.83]|
|LLaVA · POPE-derived|Mean|+27.39 [+24.34, +30.38]|+6.24 [+5.02, +7.50]|+2.36 [+1.69, +3.05]|+15.21 [+12.98, +17.79]|+20.23 [+17.78, +22.57]|+7.08 [+4.50, +9.93]|+2.63 [+0.88, +4.54]|
|LLaVA · POPE-derived|Worst|+41.47 [+37.33, +45.06]|+8.36 [+6.59, +10.04]|+2.62 [+1.96, +3.40]|+18.02 [+15.85, +21.29]|+22.44 [+19.57, +25.13]|+6.61 [+3.85, +9.38]|+3.03 [+0.94, +5.00]|
|LLaVA · POPE-derived|Neutral|+22.82 [+19.60, +25.82]|+5.12 [+3.93, +6.32]|+2.62 [+1.89, +3.35]|+15.90 [+13.21, +18.80]|+22.44 [+19.51, +25.18]|+6.61 [+3.92, +9.51]|+1.93 [+0.07, +3.94]|
|LLaVA · POPE-derived|FP2|+33.48 [+29.47, +37.42]|+7.97 [+6.05, +9.96]|+1.90 [+1.27, +2.56]|+9.61 [+7.21, +12.12]|+16.81 [+14.12, +19.40]|+7.59 [+5.09, +10.42]|+4.00 [+2.17, +5.97]|
|Qwen · MSCOCO|Mean|+14.75 [+13.16, +16.36]|+15.16 [+13.54, +16.77]|+46.74 [+43.74, +49.51]|+24.30 [+21.97, +26.73]|+16.24 [+14.02, +18.41]|−0.09 [−0.15, −0.04]|+0.40 [+0.21, +0.61]|
|Qwen · MSCOCO|Worst|+43.01 [+40.24, +45.83]|+44.19 [+41.33, +47.14]|+49.18 [+46.19, +51.92]|+34.35 [+31.39, +37.15]|+19.98 [+17.66, +22.44]|−0.12 [−0.18, −0.07]|+0.44 [+0.25, +0.64]|
|Qwen · MSCOCO|Neutral|+7.78 [+5.87, +9.64]|+7.88 [+5.94, +9.79]|+48.27 [+45.16, +51.01]|+15.32 [+12.88, +17.82]|+18.75 [+16.08, +21.34]|−0.11 [−0.16, −0.05]|+0.37 [+0.18, +0.58]|
|Qwen · MSCOCO|FP2|+43.04 [+40.27, +45.87]|+44.22 [+41.36, +47.16]|+46.16 [+43.12, +48.97]|+29.35 [+26.30, +32.37]|+16.14 [+13.77, +18.45]|−0.09 [−0.15, −0.03]|+0.44 [+0.24, +0.64]|
|Qwen · Objects365|Mean|+10.11 [+8.09, +12.19]|+10.45 [+8.35, +12.55]|+32.45 [+29.14, +35.61]|+7.55 [+4.66, +10.64]|+3.23 [+0.42, +5.88]|−0.31 [−0.40, −0.22]|+0.80 [+0.54, +1.06]|
|Qwen · Objects365|Worst|+22.35 [+19.52, +25.25]|+23.13 [+20.23, +26.12]|+33.86 [+30.53, +37.06]|+14.70 [+11.56, +17.93]|+6.88 [+4.01, +9.69]|−0.35 [−0.44, −0.26]|+0.83 [+0.56, +1.09]|
|Qwen · Objects365|Neutral|+8.31 [+5.67, +10.94]|+7.93 [+5.28, +10.60]|+33.14 [+29.83, +36.30]|−1.28 [−4.18, +1.71]|+6.91 [+4.04, +9.71]|−0.32 [−0.42, −0.23]|+0.85 [+0.58, +1.12]|
|Qwen · Objects365|FP2|+22.39 [+19.56, +25.29]|+23.16 [+20.27, +26.16]|+32.81 [+29.41, +36.00]|+7.84 [+4.60, +11.31]|+2.44 [−0.33, +5.17]|−0.31 [−0.41, −0.23]|+0.80 [+0.53, +1.05]|
|Qwen · POPE-derived|Mean|+28.23 [+23.85, +32.70]|+28.68 [+24.30, +33.24]|+39.34 [+33.68, +44.86]|+28.66 [+22.55, +34.55]|+12.62 [+8.12, +17.16]|−0.09 [−0.22, +0.03]|+0.31 [−0.10, +0.69]|
|Qwen · POPE-derived|Worst|+42.79 [+38.35, +49.79]|+42.81 [+38.18, +49.83]|+42.88 [+37.12, +48.51]|+36.64 [+29.72, +43.33]|+20.83 [+15.43, +26.10]|−0.14 [−0.27, −0.02]|+0.32 [−0.10, +0.73]|
|Qwen · POPE-derived|Neutral|+18.81 [+14.18, +23.58]|+19.50 [+14.81, +24.32]|+39.24 [+33.65, +44.81]|+16.39 [+10.59, +22.17]|+20.89 [+15.50, +26.16]|−0.08 [−0.22, +0.05]|+0.29 [−0.12, +0.67]|
|Qwen · POPE-derived|FP2|+42.64 [+37.30, +48.09]|+42.42 [+36.97, +47.78]|+38.63 [+32.97, +44.08]|+36.69 [+29.81, +43.39]|+8.39 [+3.78, +13.22]|−0.09 [−0.23, +0.03]|+0.36 [−0.06, +0.75]|
|OneVision · MSCOCO|Mean|+5.13 [+4.31, +6.02]|+2.26 [+1.70, +2.81]|+3.58 [+2.82, +4.30]|+1.33 [+0.61, +2.04]|+15.91 [+14.42, +17.38]|+4.23 [+3.29, +5.31]|+1.58 [+0.82, +2.41]|
|OneVision · MSCOCO|Worst|+12.55 [+10.84, +14.23]|+5.13 [+4.17, +6.02]|+4.32 [+3.47, +5.10]|+2.88 [+1.94, +3.87]|+20.25 [+18.48, +22.02]|+3.64 [+2.64, +4.70]|+1.19 [+0.37, +2.04]|
|OneVision · MSCOCO|Neutral|+12.66 [+10.94, +14.30]|+3.44 [+2.65, +4.27]|+4.43 [+3.57, +5.24]|+1.41 [+0.51, +2.24]|+20.36 [+18.58, +22.13]|+3.75 [+2.81, +4.82]|+1.27 [+0.49, +2.09]|
|OneVision · MSCOCO|FP2|+10.99 [+9.48, +12.50]|+5.37 [+4.44, +6.24]|+3.99 [+3.17, +4.77]|+0.60 [−0.08, +1.27]|+14.17 [+12.39, +15.89]|+3.88 [+2.90, +4.96]|+1.43 [+0.63, +2.27]|
|OneVision · Objects365|Mean|+4.95 [+3.70, +6.27]|+0.85 [−0.14, +1.82]|+1.13 [−0.01, +2.26]|+0.04 [−1.09, +1.10]|+8.17 [+6.27, +10.11]|+9.70 [+8.29, +11.12]|+6.34 [+5.16, +7.53]|
|OneVision · Objects365|Worst|+15.06 [+12.70, +17.18]|+4.34 [+2.66, +5.96]|+1.20 [0.00, +2.47]|+1.39 [+0.28, +2.96]|+9.57 [+7.74, +11.74]|+8.76 [+7.38, +10.14]|+5.83 [+4.65, +7.03]|
|OneVision · Objects365|Neutral|+15.06 [+12.70, +17.18]|+4.34 [+2.68, +5.96]|+1.20 [−0.06, +2.45]|−1.85 [−3.18, −0.57]|+9.57 [+7.56, +11.59]|+8.76 [+7.38, +10.14]|+5.83 [+4.65, +7.03]|
|OneVision · Objects365|FP2|+4.08 [+2.25, +6.02]|+0.18 [−1.18, +1.54]|+1.36 [+0.17, +2.50]|−0.42 [−1.50, +0.59]|+8.45 [+6.34, +10.55]|+9.10 [+7.64, +10.54]|+6.11 [+4.91, +7.31]|
|OneVision · POPE-derived|Mean|+4.45 [+2.88, +6.02]|+2.74 [+1.71, +3.74]|+4.30 [+3.05, +5.54]|+1.07 [+0.03, +2.12]|+10.83 [+8.64, +12.99]|+1.86 [+0.48, +3.25]|+0.49 [−0.63, +1.53]|
|OneVision · POPE-derived|Worst|+7.55 [+5.38, +10.31]|+4.54 [+2.76, +6.31]|+5.64 [+4.10, +7.08]|+2.00 [+0.70, +3.49]|+13.88 [+10.98, +16.92]|+1.28 [−0.14, +2.66]|+0.13 [−1.07, +1.20]|
|OneVision · POPE-derived|Neutral|+5.81 [+3.46, +8.22]|+2.62 [+1.41, +3.90]|+4.19 [+2.87, +5.54]|+0.91 [−0.35, +2.14]|+12.28 [+9.69, +14.89]|+2.16 [+0.85, +3.50]|+0.79 [−0.34, +1.85]|
|OneVision · POPE-derived|FP2|+7.55 [+4.75, +10.28]|+4.54 [+2.73, +6.35]|+5.64 [+4.14, +7.11]|+0.14 [−0.96, +1.22]|+7.06 [+4.66, +9.41]|+1.28 [−0.13, +2.67]|+0.13 [−1.07, +1.23]|

**Natural · AUROC / AP**

|Model · source|View|InsLen|CLS|LSS|GLSIM|SVAR|GenericCAFe|V1|V2|
|---|---|---|---|---|---|---|---|---|---|
|Macro|C|72.92 / 79.12|76.68 / 82.19|67.76 / 75.72|76.77 / 81.32|71.91 / 73.70|80.49 / 85.59|83.13 / 87.65|84.48 / 88.23|
|Macro|Neutral|70.97 / 77.30|78.61 / 83.93|70.72 / 78.57|84.77 / 87.26|82.13 / 81.03|80.45 / 85.58|83.73 / 88.19|86.10 / 89.74|
|Macro|Where|72.71 / 78.82|76.49 / 82.34|69.95 / 77.94|70.77 / 77.35|74.84 / 74.76|80.33 / 85.53|82.44 / 87.21|84.57 / 88.50|
|Macro|Find|60.90 / 66.92|68.96 / 74.20|71.65 / 78.30|70.90 / 74.97|64.03 / 67.60|76.39 / 83.21|78.83 / 85.01|80.50 / 85.84|
|Macro|FP2|55.24 / 63.48|64.54 / 71.07|68.84 / 76.66|73.47 / 79.15|67.10 / 70.09|78.63 / 84.82|80.32 / 86.15|81.97 / 87.12|
|Macro|Activity/attribute|76.72 / 81.79|78.91 / 83.79|68.36 / 75.92|70.20 / 75.62|69.99 / 68.76|80.38 / 85.52|82.22 / 86.94|83.44 / 87.50|
|Macro|Mean|68.24 / 74.57|74.03 / 79.59|69.55 / 77.18|74.48 / 79.28|71.67 / 72.66|79.44 / 85.04|81.78 / 86.86|83.51 / 87.82|
|Macro|Worst|53.29 / 61.17|63.86 / 70.03|66.22 / 74.23|66.85 / 72.72|56.86 / 60.78|76.33 / 83.18|78.11 / 84.53|79.24 / 84.90|
|LLaVA · MSCOCO|C|76.19 / 78.35|86.37 / 87.25|88.08 / 88.80|80.84 / 81.63|63.91 / 62.14|86.73 / 88.89|91.08 / 91.75|90.56 / 91.38|
|LLaVA · MSCOCO|Neutral|74.23 / 78.25|88.24 / 88.48|89.68 / 89.51|86.49 / 85.41|75.09 / 66.26|86.73 / 88.89|91.76 / 92.09|91.77 / 92.06|
|LLaVA · MSCOCO|Where|82.21 / 84.23|86.32 / 88.09|86.76 / 87.84|65.62 / 70.10|59.62 / 58.09|86.73 / 88.88|89.71 / 90.73|89.75 / 90.74|
|LLaVA · MSCOCO|Find|59.30 / 61.21|84.17 / 83.83|89.45 / 89.29|77.50 / 73.80|64.60 / 61.35|86.73 / 88.89|90.85 / 91.43|91.41 / 91.86|
|LLaVA · MSCOCO|FP2|41.15 / 50.02|69.52 / 69.81|87.05 / 88.01|75.02 / 76.66|56.81 / 55.12|86.73 / 88.88|89.67 / 90.75|89.75 / 90.89|
|LLaVA · MSCOCO|Activity/attribute|83.79 / 84.76|87.93 / 88.72|85.72 / 86.07|70.19 / 73.63|57.34 / 57.45|86.70 / 88.87|89.89 / 90.79|89.00 / 90.09|
|LLaVA · MSCOCO|Mean|69.48 / 72.80|83.76 / 84.36|87.79 / 88.25|75.94 / 76.87|62.90 / 60.07|86.72 / 88.88|90.50 / 91.26|90.37 / 91.17|
|LLaVA · MSCOCO|Worst|41.15 / 50.02|69.52 / 69.81|85.72 / 86.07|65.62 / 70.10|56.81 / 55.12|86.70 / 88.87|89.67 / 90.73|89.00 / 90.09|
|LLaVA · Objects365|C|71.37 / 72.46|73.66 / 75.81|73.38 / 76.33|66.46 / 66.74|60.64 / 60.37|66.98 / 72.17|74.42 / 77.26|74.56 / 77.77|
|LLaVA · Objects365|Neutral|68.61 / 70.19|74.28 / 75.99|74.71 / 76.58|71.28 / 70.26|65.15 / 60.42|66.93 / 72.13|75.38 / 77.67|75.92 / 78.18|
|LLaVA · Objects365|Where|70.16 / 71.74|73.55 / 76.44|74.46 / 77.27|64.68 / 67.53|58.11 / 57.05|66.92 / 72.10|73.26 / 76.60|75.66 / 78.68|
|LLaVA · Objects365|Find|60.34 / 59.09|70.47 / 70.76|74.98 / 76.01|67.83 / 66.15|58.08 / 55.78|66.90 / 72.08|74.59 / 77.22|76.32 / 78.44|
|LLaVA · Objects365|FP2|48.25 / 50.01|62.09 / 63.24|73.67 / 77.26|65.49 / 67.55|55.16 / 54.35|66.87 / 72.08|72.90 / 76.36|74.95 / 78.66|
|LLaVA · Objects365|Activity/attribute|74.13 / 74.35|74.37 / 75.72|72.41 / 73.27|66.62 / 68.98|53.57 / 52.95|66.92 / 72.09|73.63 / 76.19|74.24 / 76.49|
|LLaVA · Objects365|Mean|65.48 / 66.31|71.40 / 72.99|73.94 / 76.12|67.06 / 67.87|58.45 / 56.82|66.92 / 72.11|74.03 / 76.88|75.27 / 78.04|
|LLaVA · Objects365|Worst|48.25 / 50.01|62.09 / 63.24|72.41 / 73.27|64.68 / 66.15|53.57 / 52.95|66.87 / 72.08|72.90 / 76.19|74.24 / 76.49|
|LLaVA · POPE-derived|C|63.52 / 66.30|84.65 / 82.83|88.81 / 88.00|84.22 / 82.95|73.02 / 70.48|81.93 / 84.67|87.71 / 88.91|90.68 / 90.70|
|LLaVA · POPE-derived|Neutral|67.65 / 69.38|86.53 / 85.21|88.45 / 87.25|85.66 / 84.66|79.53 / 73.73|81.93 / 84.67|87.52 / 88.83|90.30 / 90.35|
|LLaVA · POPE-derived|Where|68.48 / 70.40|85.29 / 84.26|86.99 / 86.34|64.37 / 68.11|57.68 / 56.79|81.98 / 84.71|85.48 / 86.95|89.20 / 89.50|
|LLaVA · POPE-derived|Find|44.81 / 46.34|79.99 / 75.60|87.24 / 86.79|69.92 / 70.74|59.09 / 58.80|81.93 / 84.67|85.47 / 87.16|89.11 / 89.81|
|LLaVA · POPE-derived|FP2|53.26 / 53.48|81.28 / 79.80|88.20 / 87.29|75.08 / 76.23|59.76 / 59.34|81.98 / 84.71|84.63 / 86.21|89.96 / 90.31|
|LLaVA · POPE-derived|Activity/attribute|67.81 / 68.97|83.42 / 83.52|84.20 / 83.31|67.62 / 68.43|55.17 / 55.15|81.96 / 84.66|84.14 / 86.07|87.12 / 87.86|
|LLaVA · POPE-derived|Mean|60.92 / 62.48|83.53 / 81.87|87.31 / 86.50|74.48 / 75.19|64.04 / 62.38|81.95 / 84.68|85.83 / 87.36|89.39 / 89.76|
|LLaVA · POPE-derived|Worst|44.81 / 46.34|79.99 / 75.60|84.20 / 83.31|64.37 / 68.11|55.17 / 55.15|81.93 / 84.66|84.14 / 86.07|87.12 / 87.86|
|Qwen · MSCOCO|C|73.66 / 88.31|73.30 / 88.05|37.06 / 63.41|72.41 / 86.41|84.17 / 91.05|86.46 / 94.76|85.97 / 94.60|86.35 / 94.72|
|Qwen · MSCOCO|Neutral|70.63 / 86.42|70.71 / 86.41|36.64 / 63.82|84.62 / 93.15|87.19 / 92.25|86.59 / 94.83|86.10 / 94.66|86.48 / 94.79|
|Qwen · MSCOCO|Where|74.06 / 87.07|73.30 / 86.14|41.43 / 67.50|61.79 / 80.65|89.99 / 93.17|86.17 / 94.63|85.81 / 94.52|86.09 / 94.60|
|Qwen · MSCOCO|Find|46.19 / 63.99|46.19 / 63.92|45.87 / 69.59|52.11 / 70.72|44.18 / 62.90|73.36 / 87.90|73.07 / 87.69|73.23 / 87.85|
|Qwen · MSCOCO|FP2|41.16 / 63.81|40.19 / 61.08|43.97 / 68.57|62.52 / 81.98|70.77 / 85.46|78.68 / 91.45|78.27 / 91.29|78.60 / 91.43|
|Qwen · MSCOCO|Activity/attribute|80.30 / 90.69|80.03 / 90.13|41.01 / 67.37|58.84 / 77.90|85.09 / 88.34|86.29 / 94.69|85.85 / 94.54|86.19 / 94.66|
|Qwen · MSCOCO|Mean|64.33 / 80.05|63.95 / 79.29|41.00 / 66.71|65.38 / 81.80|76.90 / 85.53|82.92 / 93.04|82.51 / 92.88|82.82 / 93.01|
|Qwen · MSCOCO|Worst|41.16 / 63.81|40.19 / 61.08|36.64 / 63.41|52.11 / 70.72|44.18 / 62.90|73.36 / 87.90|73.07 / 87.69|73.23 / 87.85|
|Qwen · Objects365|C|60.14 / 74.64|59.54 / 74.43|33.19 / 53.02|68.05 / 79.95|68.88 / 77.47|72.71 / 84.02|71.55 / 83.45|72.34 / 83.81|
|Qwen · Objects365|Neutral|58.16 / 72.18|58.59 / 72.58|32.75 / 52.85|79.83 / 87.38|77.15 / 83.70|72.57 / 83.97|71.30 / 83.33|72.20 / 83.73|
|Qwen · Objects365|Where|58.74 / 72.56|58.17 / 72.00|36.72 / 55.84|64.65 / 77.18|85.11 / 88.28|72.25 / 83.90|71.19 / 83.40|71.94 / 83.73|
|Qwen · Objects365|Find|48.93 / 59.90|48.55 / 59.64|43.73 / 61.00|61.09 / 69.24|49.63 / 62.16|60.91 / 75.21|60.48 / 74.91|60.70 / 75.12|
|Qwen · Objects365|FP2|46.56 / 59.54|45.99 / 58.63|37.87 / 56.56|71.62 / 82.12|77.56 / 84.86|70.62 / 83.02|69.86 / 82.62|70.36 / 82.87|
|Qwen · Objects365|Activity/attribute|65.76 / 78.07|65.30 / 77.66|37.12 / 55.70|65.03 / 75.33|76.88 / 81.69|71.88 / 83.33|70.86 / 82.85|71.59 / 83.15|
|Qwen · Objects365|Mean|56.38 / 69.48|56.03 / 69.16|36.90 / 55.83|68.38 / 78.53|72.53 / 79.69|70.16 / 82.24|69.21 / 81.76|69.85 / 82.07|
|Qwen · Objects365|Worst|46.56 / 59.54|45.99 / 58.63|32.75 / 52.85|61.09 / 69.24|49.63 / 62.16|60.91 / 75.21|60.48 / 74.91|60.70 / 75.12|
|Qwen · POPE-derived|C|57.30 / 77.84|57.02 / 77.03|40.92 / 65.99|63.50 / 81.00|82.49 / 90.02|84.82 / 93.49|84.39 / 93.33|84.64 / 93.43|
|Qwen · POPE-derived|Neutral|58.56 / 77.75|58.45 / 77.22|41.69 / 66.84|80.54 / 92.08|86.27 / 91.60|84.64 / 93.43|84.22 / 93.28|84.52 / 93.39|
|Qwen · POPE-derived|Where|51.76 / 74.31|50.84 / 72.81|44.08 / 68.77|46.68 / 66.62|86.83 / 93.26|83.86 / 93.07|83.50 / 92.97|83.74 / 93.04|
|Qwen · POPE-derived|Find|32.50 / 56.94|32.09 / 56.78|50.11 / 71.87|47.75 / 66.85|46.12 / 65.71|72.67 / 87.65|72.75 / 87.79|72.59 / 87.61|
|Qwen · POPE-derived|FP2|37.21 / 62.92|36.91 / 61.97|45.43 / 68.84|53.91 / 71.86|70.45 / 86.36|77.97 / 90.91|77.52 / 90.71|77.82 / 90.85|
|Qwen · POPE-derived|Activity/attribute|65.24 / 81.80|64.17 / 80.46|45.40 / 69.90|56.48 / 72.78|80.99 / 87.13|84.65 / 93.40|84.34 / 93.30|84.56 / 93.38|
|Qwen · POPE-derived|Mean|50.43 / 71.93|49.91 / 71.04|44.60 / 68.70|58.14 / 75.20|75.53 / 85.68|81.43 / 91.99|81.12 / 91.90|81.31 / 91.95|
|Qwen · POPE-derived|Worst|32.50 / 56.94|32.09 / 56.78|40.92 / 65.99|46.68 / 66.62|46.12 / 65.71|72.67 / 87.65|72.75 / 87.79|72.59 / 87.61|
|OneVision · MSCOCO|C|90.23 / 89.99|89.46 / 89.35|86.46 / 85.73|89.22 / 88.57|71.65 / 69.78|87.21 / 89.18|90.41 / 91.67|91.86 / 92.13|
|OneVision · MSCOCO|Neutral|85.82 / 87.54|95.68 / 95.74|95.71 / 95.63|96.06 / 95.93|94.07 / 91.22|87.28 / 89.19|91.70 / 93.02|95.77 / 96.39|
|OneVision · MSCOCO|Where|89.28 / 89.00|91.80 / 92.19|90.97 / 91.14|94.76 / 94.38|84.02 / 80.07|87.38 / 89.28|90.20 / 91.63|92.76 / 93.41|
|OneVision · MSCOCO|Find|89.94 / 88.73|90.95 / 90.49|89.44 / 88.82|92.86 / 92.27|92.03 / 88.87|87.38 / 89.28|90.10 / 91.54|91.96 / 92.51|
|OneVision · MSCOCO|FP2|77.57 / 78.56|84.47 / 84.70|85.63 / 85.67|90.39 / 90.68|75.34 / 71.56|87.30 / 89.24|89.33 / 91.00|90.08 / 91.20|
|OneVision · MSCOCO|Activity/attribute|89.31 / 90.30|89.61 / 90.72|87.23 / 86.35|86.33 / 85.05|78.10 / 68.51|87.29 / 89.24|89.51 / 91.26|90.61 / 91.80|
|OneVision · MSCOCO|Mean|87.02 / 87.35|90.33 / 90.53|89.24 / 88.89|91.60 / 91.15|82.53 / 78.34|87.30 / 89.24|90.21 / 91.69|92.17 / 92.90|
|OneVision · MSCOCO|Worst|77.57 / 78.56|84.47 / 84.70|85.63 / 85.67|86.33 / 85.05|71.65 / 68.51|87.21 / 89.18|89.33 / 91.00|90.08 / 91.20|
|OneVision · Objects365|C|74.01 / 75.24|76.24 / 75.80|74.23 / 73.68|75.20 / 74.63|68.88 / 66.71|66.15 / 71.01|69.77 / 74.61|76.45 / 77.51|
|OneVision · Objects365|Neutral|65.14 / 64.24|81.75 / 80.71|84.14 / 82.88|84.63 / 83.64|84.05 / 80.69|65.96 / 70.94|71.97 / 76.69|83.30 / 84.09|
|OneVision · Objects365|Where|73.78 / 74.07|77.84 / 77.73|77.39 / 76.72|79.57 / 78.05|64.67 / 63.15|66.20 / 71.00|69.86 / 74.64|78.19 / 79.00|
|OneVision · Objects365|Find|76.15 / 76.33|77.29 / 76.31|74.79 / 72.91|75.52 / 73.29|70.98 / 64.81|66.14 / 70.96|69.31 / 74.02|76.24 / 76.41|
|OneVision · Objects365|FP2|69.48 / 71.87|74.36 / 74.54|73.15 / 73.17|74.78 / 74.16|61.06 / 60.87|66.08 / 70.93|68.36 / 73.52|74.96 / 76.40|
|OneVision · Objects365|Activity/attribute|71.02 / 73.69|74.51 / 75.91|74.75 / 73.99|73.30 / 72.20|68.00 / 64.01|66.30 / 71.21|69.18 / 74.22|75.53 / 77.32|
|OneVision · Objects365|Mean|71.60 / 72.58|77.00 / 76.83|76.41 / 75.56|77.16 / 75.99|69.61 / 66.71|66.14 / 71.01|69.74 / 74.62|77.45 / 78.45|
|OneVision · Objects365|Worst|65.14 / 64.24|74.36 / 74.54|73.15 / 72.91|73.30 / 72.20|61.06 / 60.87|65.96 / 70.93|68.36 / 73.52|74.96 / 76.40|
|OneVision · POPE-derived|C|89.90 / 88.96|89.91 / 89.17|87.67 / 86.49|91.02 / 89.97|73.57 / 75.26|91.39 / 92.10|92.87 / 93.28|92.90 / 92.61|
|OneVision · POPE-derived|Neutral|89.91 / 89.74|93.27 / 93.00|92.68 / 91.75|93.82 / 92.81|90.63 / 89.36|91.45 / 92.16|93.65 / 94.16|94.61 / 94.72|
|OneVision · POPE-derived|Where|85.97 / 85.99|91.31 / 91.40|90.80 / 90.05|94.81 / 93.51|87.53 / 83.03|91.48 / 92.21|92.93 / 93.47|93.80 / 93.81|
|OneVision · POPE-derived|Find|89.94 / 89.74|90.91 / 90.49|89.27 / 88.46|93.54 / 91.72|91.56 / 88.05|91.48 / 92.21|92.83 / 93.36|92.92 / 92.95|
|OneVision · POPE-derived|FP2|82.50 / 81.08|86.05 / 85.87|84.58 / 84.55|92.41 / 91.08|76.94 / 72.85|91.43 / 92.15|92.29 / 92.89|91.20 / 91.53|
|OneVision · POPE-derived|Activity/attribute|93.13 / 93.44|90.81 / 91.31|87.38 / 87.32|87.43 / 86.30|74.80 / 63.64|91.48 / 92.21|92.54 / 93.23|92.10 / 92.74|
|OneVision · POPE-derived|Mean|88.56 / 88.16|90.38 / 90.21|88.73 / 88.10|92.17 / 90.90|82.50 / 78.70|91.45 / 92.17|92.85 / 93.40|92.92 / 93.06|
|OneVision · POPE-derived|Worst|82.50 / 81.08|86.05 / 85.87|84.58 / 84.55|87.43 / 86.30|73.57 / 63.64|91.39 / 92.10|92.29 / 92.89|91.20 / 91.53|

Paired changes and ΔG (pp, 95% intervals)

|Model · source|Change|InsLen|CLS|LSS|GLSIM|SVAR|GenericCAFe|V1|V2|ΔG|
|---|---|---|---|---|---|---|---|---|---|---|
|Macro|C→Where|−0.21 [−0.98, +0.52]|−0.19 [−0.90, +0.50]|+2.20 [+1.82, +2.56]|−6.00 [−6.85, −5.19]|+2.93 [+1.92, +3.98]|−0.16 [−0.30, −0.02]|−0.69 [−0.88, −0.53]|+0.09 [−0.12, +0.29]|−2.41 [−3.21, −1.62]|
|Macro|C→FP2|−17.69 [−18.87, −16.46]|−12.14 [−13.23, −11.08]|+1.08 [+0.53, +1.63]|−3.30 [−4.03, −2.55]|−4.82 [−6.05, −3.56]|−1.86 [−2.30, −1.43]|−2.81 [−3.27, −2.35]|−2.52 [−3.01, −2.03]|−18.77 [−20.11, −17.37]|
|LLaVA · MSCOCO|C→Where|+6.01 [+4.88, +7.10]|−0.05 [−0.65, +0.59]|−1.33 [−1.76, −0.90]|−15.22 [−16.73, −13.74]|−4.28 [−5.56, −3.00]|0.00 [−0.01, 0.00]|−1.37 [−1.67, −1.08]|−0.81 [−1.14, −0.51]|+7.34 [+6.18, +8.50]|
|LLaVA · MSCOCO|C→FP2|−35.05 [−37.06, −33.01]|−16.84 [−18.50, −15.12]|−1.04 [−1.57, −0.51]|−5.83 [−7.05, −4.62]|−7.10 [−8.67, −5.50]|0.00 [0.00, 0.00]|−1.41 [−1.80, −1.06]|−0.81 [−1.23, −0.39]|−34.01 [−35.82, −32.00]|
|LLaVA · Objects365|C→Where|−1.20 [−2.19, −0.23]|−0.11 [−0.83, +0.58]|+1.08 [+0.53, +1.59]|−1.78 [−2.93, −0.68]|−2.53 [−3.84, −1.13]|−0.06 [−0.18, 0.00]|−1.16 [−1.64, −0.68]|+1.10 [+0.61, +1.58]|−2.28 [−3.30, −1.22]|
|LLaVA · Objects365|C→FP2|−23.12 [−25.31, −20.89]|−11.57 [−13.33, −9.80]|+0.29 [−0.33, +0.92]|−0.97 [−2.14, +0.17]|−5.48 [−6.86, −3.99]|−0.11 [−0.27, 0.00]|−1.51 [−2.13, −0.88]|+0.39 [−0.17, +0.97]|−23.40 [−25.50, −21.23]|
|LLaVA · POPE-derived|C→Where|+4.96 [+2.89, +7.02]|+0.64 [−0.46, +1.79]|−1.82 [−2.73, −0.98]|−19.85 [−22.95, −16.99]|−15.34 [−17.96, −12.68]|+0.05 [0.00, +0.17]|−2.23 [−2.87, −1.61]|−1.48 [−2.24, −0.76]|+6.78 [+4.68, +9.03]|
|LLaVA · POPE-derived|C→FP2|−10.26 [−14.00, −6.22]|−3.37 [−5.81, −0.93]|−0.60 [−1.60, +0.34]|−9.15 [−11.76, −6.57]|−13.25 [−16.38, −10.24]|+0.05 [0.00, +0.17]|−3.07 [−3.96, −2.26]|−0.72 [−1.56, +0.10]|−9.66 [−13.25, −5.78]|
|Qwen · MSCOCO|C→Where|+0.40 [−1.81, +2.63]|0.00 [−2.27, +2.30]|+4.37 [+3.32, +5.40]|−10.62 [−13.25, −8.11]|+5.82 [+3.57, +8.03]|−0.29 [−0.72, +0.18]|−0.16 [−0.59, +0.29]|−0.26 [−0.69, +0.22]|−3.97 [−6.52, −1.46]|
|Qwen · MSCOCO|C→FP2|−32.50 [−35.83, −29.17]|−33.11 [−36.43, −29.75]|+6.91 [+5.20, +8.55]|−9.89 [−12.35, −7.54]|−13.40 [−16.25, −10.28]|−7.79 [−9.36, −6.25]|−7.70 [−9.29, −6.18]|−7.74 [−9.33, −6.23]|−39.41 [−43.38, −35.67]|
|Qwen · Objects365|C→Where|−1.40 [−3.87, +1.12]|−1.38 [−3.91, +1.19]|+3.53 [+2.44, +4.59]|−3.41 [−5.22, −1.62]|+16.23 [+13.79, +18.84]|−0.46 [−1.16, +0.19]|−0.36 [−1.07, +0.29]|−0.40 [−1.11, +0.25]|−4.93 [−7.54, −2.11]|
|Qwen · Objects365|C→FP2|−13.58 [−16.55, −10.56]|−13.55 [−16.55, −10.50]|+4.68 [+3.30, +6.04]|+3.57 [+1.90, +5.20]|+8.68 [+5.99, +11.46]|−2.09 [−3.64, −0.58]|−1.68 [−3.23, −0.13]|−1.98 [−3.54, −0.46]|−18.26 [−21.52, −14.99]|
|Qwen · POPE-derived|C→Where|−5.55 [−10.17, −0.96]|−6.18 [−11.01, −1.57]|+3.16 [+1.24, +5.14]|−16.82 [−21.52, −12.29]|+4.34 [−0.46, +8.99]|−0.96 [−1.90, −0.15]|−0.88 [−1.85, −0.05]|−0.90 [−1.86, −0.08]|−8.71 [−13.63, −3.56]|
|Qwen · POPE-derived|C→FP2|−20.09 [−26.38, −13.64]|−20.11 [−26.40, −13.69]|+4.52 [+0.84, +7.94]|−9.59 [−14.19, −4.82]|−12.04 [−18.09, −6.18]|−6.85 [−10.28, −3.59]|−6.86 [−10.27, −3.64]|−6.82 [−10.16, −3.54]|−24.61 [−32.15, −16.99]|
|OneVision · MSCOCO|C→Where|−0.96 [−1.85, −0.07]|+2.34 [+1.66, +3.03]|+4.51 [+3.68, +5.39]|+5.54 [+4.68, +6.38]|+12.37 [+10.21, +14.44]|+0.17 [+0.01, +0.38]|−0.22 [−0.45, +0.05]|+0.90 [+0.45, +1.34]|−5.47 [−6.59, −4.33]|
|OneVision · MSCOCO|C→FP2|−12.67 [−14.29, −11.10]|−4.99 [−6.04, −3.90]|−0.83 [−1.82, +0.15]|+1.17 [+0.37, +1.99]|+3.70 [+1.68, +5.69]|+0.09 [−0.11, +0.33]|−1.08 [−1.41, −0.76]|−1.78 [−2.37, −1.20]|−11.84 [−13.56, −10.15]|
|OneVision · Objects365|C→Where|−0.22 [−1.60, +1.20]|+1.60 [+0.52, +2.63]|+3.16 [+2.26, +4.02]|+4.37 [+3.45, +5.32]|−4.21 [−6.11, −2.28]|+0.05 [−0.36, +0.48]|+0.09 [−0.34, +0.52]|+1.75 [+1.08, +2.42]|−3.38 [−4.90, −1.78]|
|OneVision · Objects365|C→FP2|−4.53 [−6.12, −2.88]|−1.87 [−3.23, −0.56]|−1.07 [−2.19, 0.00]|−0.42 [−1.51, +0.64]|−7.82 [−9.60, −6.14]|−0.07 [−0.49, +0.35]|−1.41 [−1.88, −0.94]|−1.49 [−2.27, −0.69]|−3.45 [−5.21, −1.62]|
|OneVision · POPE-derived|C→Where|−3.93 [−6.07, −1.91]|+1.40 [+0.09, +2.71]|+3.13 [+1.76, +4.53]|+3.79 [+2.49, +5.24]|+13.96 [+10.31, +17.43]|+0.08 [−0.05, +0.24]|+0.06 [−0.19, +0.33]|+0.90 [+0.16, +1.66]|−7.06 [−9.66, −4.43]|
|OneVision · POPE-derived|C→FP2|−7.40 [−10.24, −4.74]|−3.86 [−5.97, −1.84]|−3.09 [−5.08, −1.30]|+1.39 [+0.06, +2.79]|+3.37 [−0.33, +6.95]|+0.04 [−0.08, +0.18]|−0.58 [−0.88, −0.29]|−1.70 [−2.70, −0.78]|−4.31 [−7.39, −1.36]|

V2 differences for the mean, worst, Neutral and FP2 (pp, 95% intervals)

|Model · source|View|vs InsLen|vs CLS|vs LSS|vs GLSIM|vs SVAR|vs GenericCAFe|vs V1|
|---|---|---|---|---|---|---|---|---|
|Macro|Mean|+15.26 [+14.39, +16.12]|+9.48 [+8.83, +10.12]|+13.96 [+13.20, +14.76]|+9.03 [+8.21, +9.80]|+11.84 [+11.12, +12.52]|+4.06 [+3.54, +4.59]|+1.73 [+1.36, +2.14]|
|Macro|Worst|+25.94 [+24.68, +27.22]|+15.37 [+14.45, +16.38]|+13.01 [+12.11, +13.97]|+12.39 [+11.37, +13.55]|+22.37 [+21.36, +23.45]|+2.90 [+2.37, +3.47]|+1.12 [+0.69, +1.60]|
|Macro|Neutral|+15.13 [+14.06, +16.15]|+7.49 [+6.69, +8.23]|+15.38 [+14.57, +16.21]|+1.33 [+0.58, +2.02]|+3.97 [+3.09, +4.90]|+5.64 [+5.09, +6.23]|+2.36 [+1.99, +2.78]|
|Macro|FP2|+26.73 [+25.52, +27.95]|+17.42 [+16.49, +18.39]|+13.13 [+12.23, +13.98]|+8.50 [+7.54, +9.39]|+14.87 [+13.95, +15.72]|+3.34 [+2.83, +3.88]|+1.65 [+1.22, +2.09]|
|LLaVA · MSCOCO|Mean|+20.89 [+19.53, +22.30]|+6.61 [+6.02, +7.24]|+2.59 [+2.14, +3.03]|+14.43 [+13.20, +15.68]|+27.48 [+26.31, +28.59]|+3.65 [+2.43, +4.96]|−0.12 [−0.85, +0.68]|
|LLaVA · MSCOCO|Worst|+47.85 [+45.79, +49.96]|+19.48 [+17.96, +20.97]|+3.29 [+2.79, +3.78]|+23.38 [+21.55, +25.22]|+32.19 [+30.79, +33.70]|+2.30 [+1.01, +3.69]|−0.67 [−1.57, +0.35]|
|LLaVA · MSCOCO|Neutral|+17.55 [+15.86, +19.24]|+3.54 [+2.98, +4.12]|+2.09 [+1.68, +2.50]|+5.28 [+4.27, +6.31]|+16.68 [+14.93, +18.39]|+5.05 [+3.79, +6.42]|+0.02 [−0.70, +0.75]|
|LLaVA · MSCOCO|FP2|+48.61 [+46.49, +50.69]|+20.23 [+18.74, +21.63]|+2.71 [+2.20, +3.22]|+14.74 [+13.25, +16.19]|+32.94 [+31.50, +34.31]|+3.03 [+1.79, +4.34]|+0.08 [−0.80, +1.02]|
|LLaVA · Objects365|Mean|+9.80 [+8.16, +11.59]|+3.87 [+3.16, +4.60]|+1.34 [+0.89, +1.75]|+8.21 [+6.74, +9.71]|+16.82 [+15.15, +18.37]|+8.35 [+6.41, +10.28]|+1.24 [−0.09, +2.55]|
|LLaVA · Objects365|Worst|+25.99 [+23.47, +28.39]|+12.15 [+10.49, +13.72]|+1.83 [+1.24, +2.24]|+9.56 [+7.64, +11.36]|+20.67 [+18.62, +22.48]|+7.37 [+5.29, +9.40]|+1.33 [−0.35, +2.92]|
|LLaVA · Objects365|Neutral|+7.30 [+5.59, +9.13]|+1.64 [+0.94, +2.36]|+1.21 [+0.80, +1.60]|+4.63 [+3.09, +6.14]|+10.77 [+8.89, +12.82]|+8.99 [+6.96, +10.92]|+0.54 [−0.73, +1.79]|
|LLaVA · Objects365|FP2|+26.70 [+24.28, +29.15]|+12.86 [+11.38, +14.35]|+1.28 [+0.79, +1.74]|+9.46 [+7.71, +11.19]|+19.79 [+17.84, +21.60]|+8.08 [+6.14, +10.02]|+2.05 [+0.51, +3.52]|
|LLaVA · POPE-derived|Mean|+28.47 [+25.46, +31.48]|+5.87 [+4.71, +7.07]|+2.08 [+1.47, +2.73]|+14.92 [+12.83, +17.04]|+25.35 [+23.23, +27.23]|+7.44 [+4.87, +10.22]|+3.57 [+1.75, +5.53]|
|LLaVA · POPE-derived|Worst|+42.30 [+38.25, +46.15]|+7.13 [+5.33, +9.05]|+2.91 [+2.13, +3.74]|+22.74 [+19.25, +26.33]|+31.95 [+29.24, +34.57]|+5.19 [+2.45, +8.20]|+2.97 [+0.89, +5.14]|
|LLaVA · POPE-derived|Neutral|+22.65 [+19.49, +25.62]|+3.76 [+2.82, +4.71]|+1.85 [+1.29, +2.44]|+4.64 [+3.10, +6.29]|+10.77 [+8.21, +13.24]|+8.37 [+5.67, +11.23]|+2.78 [+1.15, +4.58]|
|LLaVA · POPE-derived|FP2|+36.70 [+32.55, +40.71]|+8.68 [+6.69, +10.80]|+1.76 [+1.09, +2.40]|+14.88 [+12.28, +17.64]|+30.19 [+27.53, +32.49]|+7.98 [+5.45, +10.74]|+5.32 [+3.28, +7.46]|
|Qwen · MSCOCO|Mean|+18.49 [+16.83, +20.23]|+18.87 [+17.15, +20.67]|+41.83 [+39.01, +44.47]|+17.44 [+15.52, +19.43]|+5.92 [+4.15, +7.53]|−0.10 [−0.15, −0.05]|+0.31 [+0.16, +0.47]|
|Qwen · MSCOCO|Worst|+32.07 [+29.14, +34.74]|+33.04 [+30.06, +35.77]|+36.59 [+33.35, +39.62]|+21.12 [+18.35, +23.90]|+29.05 [+26.19, +31.93]|−0.13 [−0.21, −0.05]|+0.16 [−0.08, +0.42]|
|Qwen · MSCOCO|Neutral|+15.85 [+13.42, +18.08]|+15.77 [+13.35, +18.03]|+49.85 [+46.91, +52.63]|+1.87 [−0.08, +3.80]|−0.71 [−2.96, +1.43]|−0.11 [−0.17, −0.06]|+0.38 [+0.20, +0.57]|
|Qwen · MSCOCO|FP2|+37.44 [+34.57, +40.16]|+38.41 [+35.45, +41.22]|+34.63 [+31.32, +37.83]|+16.08 [+13.54, +18.64]|+7.83 [+5.41, +10.14]|−0.07 [−0.13, −0.02]|+0.33 [+0.15, +0.51]|
|Qwen · Objects365|Mean|+13.47 [+11.45, +15.60]|+13.83 [+11.75, +15.97]|+32.96 [+29.90, +35.77]|+1.48 [−1.00, +4.01]|−2.68 [−4.82, −0.48]|−0.30 [−0.39, −0.23]|+0.65 [+0.43, +0.86]|
|Qwen · Objects365|Worst|+14.14 [+10.89, +17.78]|+14.70 [+11.39, +18.34]|+27.95 [+24.65, +31.36]|−0.39 [−3.61, +2.83]|+11.06 [+8.31, +13.76]|−0.21 [−0.32, −0.10]|+0.22 [−0.10, +0.53]|
|Qwen · Objects365|Neutral|+14.04 [+11.18, +16.91]|+13.61 [+10.73, +16.54]|+39.45 [+36.17, +42.50]|−7.63 [−10.21, −5.07]|−4.95 [−7.68, −2.06]|−0.37 [−0.47, −0.29]|+0.90 [+0.63, +1.16]|
|Qwen · Objects365|FP2|+23.80 [+20.65, +26.96]|+24.37 [+21.18, +27.56]|+32.49 [+29.16, +35.87]|−1.26 [−4.04, +1.42]|−7.20 [−9.66, −4.65]|−0.27 [−0.36, −0.18]|+0.49 [+0.24, +0.74]|
|Qwen · POPE-derived|Mean|+30.88 [+26.62, +35.17]|+31.40 [+26.99, +35.69]|+36.71 [+31.74, +41.95]|+23.17 [+17.91, +28.41]|+5.78 [+2.25, +9.36]|−0.12 [−0.24, −0.01]|+0.19 [−0.14, +0.53]|
|Qwen · POPE-derived|Worst|+40.09 [+33.82, +46.23]|+40.50 [+34.15, +46.67]|+31.67 [+25.51, +38.00]|+25.91 [+19.53, +33.25]|+26.47 [+20.48, +32.36]|−0.08 [−0.30, +0.14]|−0.17 [−0.79, +0.44]|
|Qwen · POPE-derived|Neutral|+25.96 [+21.04, +30.90]|+26.07 [+21.13, +31.07]|+42.83 [+37.06, +48.69]|+3.98 [−0.63, +8.36]|−1.76 [−6.26, +2.91]|−0.12 [−0.26, +0.01]|+0.29 [−0.09, +0.67]|
|Qwen · POPE-derived|FP2|+40.61 [+35.04, +46.21]|+40.91 [+35.32, +46.56]|+32.39 [+26.63, +38.45]|+23.91 [+17.24, +30.22]|+7.37 [+3.01, +12.18]|−0.15 [−0.34, +0.05]|+0.30 [−0.15, +0.76]|
|OneVision · MSCOCO|Mean|+5.15 [+4.37, +6.00]|+1.85 [+1.43, +2.27]|+2.93 [+2.35, +3.49]|+0.57 [+0.05, +1.08]|+9.64 [+8.72, +10.56]|+4.87 [+3.87, +5.95]|+1.96 [+1.19, +2.81]|
|OneVision · MSCOCO|Worst|+12.52 [+10.85, +14.28]|+5.61 [+4.77, +6.42]|+4.45 [+3.71, +5.21]|+3.76 [+2.67, +4.84]|+18.43 [+16.27, +20.55]|+2.87 [+1.82, +4.10]|+0.75 [−0.12, +1.73]|
|OneVision · MSCOCO|Neutral|+9.96 [+8.62, +11.30]|+0.09 [−0.27, +0.45]|+0.07 [−0.34, +0.45]|−0.28 [−0.72, +0.11]|+1.70 [+0.78, +2.59]|+8.49 [+7.38, +9.78]|+4.07 [+3.26, +4.95]|
|OneVision · MSCOCO|FP2|+12.52 [+10.85, +14.28]|+5.61 [+4.77, +6.42]|+4.45 [+3.71, +5.21]|−0.30 [−1.01, +0.40]|+14.74 [+13.35, +16.17]|+2.78 [+1.74, +3.95]|+0.75 [−0.14, +1.73]|
|OneVision · Objects365|Mean|+5.85 [+4.66, +7.09]|+0.45 [−0.32, +1.17]|+1.04 [+0.12, +1.93]|+0.28 [−0.62, +1.13]|+7.84 [+6.44, +9.23]|+11.31 [+9.86, +12.81]|+7.71 [+6.47, +8.97]|
|OneVision · Objects365|Worst|+9.82 [+7.56, +11.93]|+0.60 [−0.21, +1.79]|+1.81 [+0.80, +2.80]|+1.66 [+0.31, +2.96]|+13.90 [+12.21, +15.67]|+9.00 [+7.51, +10.60]|+6.61 [+5.25, +7.99]|
|OneVision · Objects365|Neutral|+18.16 [+16.12, +20.01]|+1.55 [+0.67, +2.45]|−0.84 [−1.53, −0.16]|−1.32 [−2.03, −0.63]|−0.75 [−2.17, +0.59]|+17.34 [+15.74, +19.10]|+11.34 [+10.02, +12.76]|
|OneVision · Objects365|FP2|+5.48 [+3.54, +7.48]|+0.60 [−0.52, +1.71]|+1.81 [+0.80, +2.80]|+0.19 [−0.82, +1.15]|+13.90 [+12.21, +15.67]|+8.88 [+7.35, +10.45]|+6.61 [+5.25, +8.00]|
|OneVision · POPE-derived|Mean|+4.36 [+2.81, +5.94]|+2.54 [+1.74, +3.37]|+4.19 [+3.22, +5.19]|+0.75 [−0.19, +1.61]|+10.42 [+8.69, +12.06]|+1.47 [0.00, +2.90]|+0.07 [−1.11, +1.19]|
|OneVision · POPE-derived|Worst|+8.71 [+5.78, +11.80]|+5.15 [+3.49, +6.80]|+6.62 [+5.18, +8.11]|+3.77 [+1.75, +5.83]|+17.64 [+14.70, +21.52]|−0.19 [−1.81, +1.40]|−1.09 [−2.55, +0.29]|
|OneVision · POPE-derived|Neutral|+4.70 [+2.64, +6.74]|+1.34 [+0.65, +2.07]|+1.93 [+1.20, +2.75]|+0.79 [−0.04, +1.61]|+3.98 [+2.13, +5.87]|+3.16 [+1.42, +4.86]|+0.95 [−0.33, +2.20]|
|OneVision · POPE-derived|FP2|+8.71 [+5.74, +11.80]|+5.15 [+3.52, +6.80]|+6.62 [+5.20, +8.11]|−1.21 [−2.43, −0.12]|+14.27 [+11.48, +16.81]|−0.22 [−1.84, +1.35]|−1.09 [−2.55, +0.32]|

</details>

<a id="controls"></a>

## G. Image and wording controls

We ran two checks on the 1,000 new images, keeping the target token and its original local similarity fixed. First we changed the generic question. Then we kept the original generic question and took the confidence value from a different image.

| Condition | Generic prompt |
| --- | --- |
| Own | Describe the visible objects in the image. |
| List | List the objects visible in this image. |
| Question | What objects can you see in this image? |

“Own” repeats the original computation on the same image. For “Other image” we reassigned the images 32 times, always pairing each target with a different image. We averaged the 32 AUROCs per prompt before computing the mean and minimum across prompts.

Each entry shows mean / worst AUROC with equal weight for each model. The last column gives the loss in points when we substitute another image’s confidence.

| Answer | Method | Recorded | Own | List | Question | Other image | Own − other |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Fixed | GenericCAFe | 87.53 / 87.53 | 87.53 / 87.53 | 87.94 / 87.94 | 84.05 / 84.05 | 42.50 / 42.50 | +45.04 / +45.04 |
| Fixed | V2 | 89.35 / 88.89 | 89.35 / 88.89 | 88.99 / 88.50 | 88.20 / 87.67 | 67.00 / 65.67 | +22.35 / +23.21 |
| Natural | GenericCAFe | 86.56 / 82.88 | 86.56 / 82.88 | 87.84 / 86.55 | 83.34 / 80.03 | 41.87 / 40.79 | +44.69 / +42.09 |
| Natural | V2 | 89.18 / 84.80 | 89.18 / 84.80 | 89.69 / 87.75 | 88.48 / 84.45 | 69.41 / 66.45 | +19.77 / +18.35 |

<details><summary>Fixed · each generic prompt and model, AUROC</summary>

|Model|View|Method|Recorded|Own|List|Question|Other image|Own − other|
|---|---|---|---|---|---|---|---|---|
|Macro|C|GenericCAFe|87.53|87.53|87.94|84.05|42.50|+45.04|
|Macro|Neutral|GenericCAFe|87.53|87.53|87.94|84.05|42.50|+45.04|
|Macro|Where|GenericCAFe|87.53|87.53|87.94|84.05|42.50|+45.04|
|Macro|Find|GenericCAFe|87.53|87.53|87.94|84.05|42.50|+45.04|
|Macro|FP2|GenericCAFe|87.53|87.53|87.94|84.05|42.50|+45.04|
|Macro|Activity/attribute|GenericCAFe|87.53|87.53|87.94|84.05|42.50|+45.04|
|Macro|Mean|GenericCAFe|87.53|87.53|87.94|84.05|42.50|+45.04|
|Macro|Worst|GenericCAFe|87.53|87.53|87.94|84.05|42.50|+45.04|
|Macro|C|V2|89.68|89.68|89.26|88.56|67.95|+21.73|
|Macro|Neutral|V2|89.01|89.01|88.62|87.73|65.77|+23.24|
|Macro|Where|V2|89.38|89.38|88.96|88.23|67.26|+22.13|
|Macro|Find|V2|89.30|89.30|88.95|88.16|67.09|+22.21|
|Macro|FP2|V2|89.57|89.57|89.17|88.47|67.57|+21.99|
|Macro|Activity/attribute|V2|89.14|89.14|88.96|88.03|66.35|+22.80|
|Macro|Mean|V2|89.35|89.35|88.99|88.20|67.00|+22.35|
|Macro|Worst|V2|88.89|88.89|88.50|87.67|65.67|+23.21|
|LLaVA|C|GenericCAFe|86.22|86.22|87.95|81.96|47.02|+39.19|
|LLaVA|Neutral|GenericCAFe|86.22|86.22|87.95|81.96|47.02|+39.19|
|LLaVA|Where|GenericCAFe|86.22|86.22|87.95|81.96|47.02|+39.19|
|LLaVA|Find|GenericCAFe|86.22|86.22|87.95|81.96|47.02|+39.19|
|LLaVA|FP2|GenericCAFe|86.22|86.22|87.95|81.96|47.02|+39.19|
|LLaVA|Activity/attribute|GenericCAFe|86.22|86.22|87.95|81.96|47.02|+39.19|
|LLaVA|Mean|GenericCAFe|86.22|86.22|87.95|81.96|47.02|+39.19|
|LLaVA|Worst|GenericCAFe|86.22|86.22|87.95|81.96|47.02|+39.19|
|LLaVA|C|V2|88.10|88.10|87.94|87.22|82.81|+5.29|
|LLaVA|Neutral|V2|87.22|87.22|86.98|86.21|81.36|+5.86|
|LLaVA|Where|V2|87.25|87.25|86.97|86.16|81.09|+6.16|
|LLaVA|Find|V2|88.40|88.40|88.24|87.58|83.34|+5.05|
|LLaVA|FP2|V2|88.85|88.85|88.73|88.09|84.00|+4.85|
|LLaVA|Activity/attribute|V2|87.45|87.45|87.29|86.64|81.18|+6.27|
|LLaVA|Mean|V2|87.88|87.88|87.69|86.98|82.30|+5.58|
|LLaVA|Worst|V2|87.22|87.22|86.97|86.16|81.09|+6.13|
|Qwen|C|GenericCAFe|89.19|89.19|88.16|88.23|44.73|+44.46|
|Qwen|Neutral|GenericCAFe|89.19|89.19|88.16|88.23|44.73|+44.46|
|Qwen|Where|GenericCAFe|89.19|89.19|88.16|88.23|44.73|+44.46|
|Qwen|Find|GenericCAFe|89.19|89.19|88.16|88.23|44.73|+44.46|
|Qwen|FP2|GenericCAFe|89.19|89.19|88.16|88.23|44.73|+44.46|
|Qwen|Activity/attribute|GenericCAFe|89.19|89.19|88.16|88.23|44.73|+44.46|
|Qwen|Mean|GenericCAFe|89.19|89.19|88.16|88.23|44.73|+44.46|
|Qwen|Worst|GenericCAFe|89.19|89.19|88.16|88.23|44.73|+44.46|
|Qwen|C|V2|89.04|89.04|88.08|88.10|44.25|+44.79|
|Qwen|Neutral|V2|89.04|89.04|88.07|88.09|44.18|+44.85|
|Qwen|Where|V2|89.02|89.02|88.05|88.06|44.16|+44.85|
|Qwen|Find|V2|89.08|89.08|88.12|88.14|44.29|+44.79|
|Qwen|FP2|V2|89.06|89.06|88.09|88.11|44.25|+44.80|
|Qwen|Activity/attribute|V2|89.05|89.05|88.09|88.11|44.18|+44.87|
|Qwen|Mean|V2|89.05|89.05|88.08|88.10|44.22|+44.83|
|Qwen|Worst|V2|89.02|89.02|88.05|88.06|44.16|+44.85|
|OneVision|C|GenericCAFe|87.20|87.20|87.70|81.97|35.74|+51.46|
|OneVision|Neutral|GenericCAFe|87.20|87.20|87.70|81.97|35.74|+51.46|
|OneVision|Where|GenericCAFe|87.20|87.20|87.70|81.97|35.74|+51.46|
|OneVision|Find|GenericCAFe|87.20|87.20|87.70|81.97|35.74|+51.46|
|OneVision|FP2|GenericCAFe|87.20|87.20|87.70|81.97|35.74|+51.46|
|OneVision|Activity/attribute|GenericCAFe|87.20|87.20|87.70|81.97|35.74|+51.46|
|OneVision|Mean|GenericCAFe|87.20|87.20|87.70|81.97|35.74|+51.46|
|OneVision|Worst|GenericCAFe|87.20|87.20|87.70|81.97|35.74|+51.46|
|OneVision|C|V2|91.91|91.91|91.77|90.36|76.80|+15.11|
|OneVision|Neutral|V2|90.78|90.78|90.81|88.89|71.77|+19.01|
|OneVision|Where|V2|91.89|91.89|91.85|90.45|76.52|+15.37|
|OneVision|Find|V2|90.43|90.43|90.50|88.77|73.64|+16.78|
|OneVision|FP2|V2|90.80|90.80|90.70|89.22|74.47|+16.33|
|OneVision|Activity/attribute|V2|90.92|90.92|91.50|89.36|73.68|+17.25|
|OneVision|Mean|V2|91.12|91.12|91.19|89.51|74.48|+16.64|
|OneVision|Worst|V2|90.43|90.43|90.50|88.77|71.77|+18.66|

</details>

<details><summary>Natural · each generic prompt and model, AUROC</summary>

|Model|View|Method|Recorded|Own|List|Question|Other image|Own − other|
|---|---|---|---|---|---|---|---|---|
|Macro|C|GenericCAFe|87.97|87.97|88.45|84.53|42.34|+45.63|
|Macro|Neutral|GenericCAFe|87.90|87.90|88.52|84.61|41.62|+46.28|
|Macro|Where|GenericCAFe|87.75|87.75|88.24|84.27|42.26|+45.48|
|Macro|Find|GenericCAFe|82.90|82.90|86.80|80.05|41.09|+41.81|
|Macro|FP2|GenericCAFe|84.94|84.94|86.75|82.14|41.81|+43.12|
|Macro|Activity/attribute|GenericCAFe|87.90|87.90|88.28|84.42|42.12|+45.79|
|Macro|Mean|GenericCAFe|86.56|86.56|87.84|83.34|41.87|+44.69|
|Macro|Worst|GenericCAFe|82.88|82.88|86.55|80.03|40.79|+42.09|
|Macro|C|V2|90.43|90.43|90.06|89.41|68.79|+21.64|
|Macro|Neutral|V2|92.16|92.16|91.92|91.66|73.28|+18.89|
|Macro|Where|V2|90.35|90.35|90.07|89.31|69.62|+20.73|
|Macro|Find|V2|85.64|85.64|88.78|85.34|69.00|+16.65|
|Macro|FP2|V2|86.70|86.70|87.91|86.39|67.32|+19.39|
|Macro|Activity/attribute|V2|89.77|89.77|89.40|88.74|68.47|+21.31|
|Macro|Mean|V2|89.18|89.18|89.69|88.48|69.41|+19.77|
|Macro|Worst|V2|84.80|84.80|87.75|84.45|66.45|+18.35|
|LLaVA|C|GenericCAFe|86.41|86.41|88.30|82.22|47.32|+39.09|
|LLaVA|Neutral|GenericCAFe|86.41|86.41|88.30|82.22|47.32|+39.09|
|LLaVA|Where|GenericCAFe|86.40|86.40|88.29|82.22|47.23|+39.18|
|LLaVA|Find|GenericCAFe|86.41|86.41|88.30|82.22|47.32|+39.09|
|LLaVA|FP2|GenericCAFe|86.41|86.41|88.30|82.22|47.32|+39.09|
|LLaVA|Activity/attribute|GenericCAFe|86.34|86.34|88.23|82.16|47.18|+39.17|
|LLaVA|Mean|GenericCAFe|86.40|86.40|88.29|82.21|47.28|+39.12|
|LLaVA|Worst|GenericCAFe|86.34|86.34|88.23|82.16|47.18|+39.17|
|LLaVA|C|V2|89.91|89.91|89.78|89.21|86.28|+3.63|
|LLaVA|Neutral|V2|91.16|91.16|91.04|90.63|88.40|+2.76|
|LLaVA|Where|V2|89.39|89.39|89.30|88.55|84.92|+4.48|
|LLaVA|Find|V2|90.87|90.87|90.83|90.35|87.74|+3.12|
|LLaVA|FP2|V2|89.46|89.46|89.39|88.79|84.59|+4.87|
|LLaVA|Activity/attribute|V2|89.16|89.16|88.90|88.44|85.03|+4.13|
|LLaVA|Mean|V2|89.99|89.99|89.87|89.33|86.16|+3.83|
|LLaVA|Worst|V2|89.16|89.16|88.90|88.44|84.59|+4.57|
|Qwen|C|GenericCAFe|90.24|90.24|89.34|89.25|43.96|+46.28|
|Qwen|Neutral|GenericCAFe|89.90|89.90|89.41|89.49|41.75|+48.15|
|Qwen|Where|GenericCAFe|89.47|89.47|88.61|88.46|43.76|+45.71|
|Qwen|Find|GenericCAFe|75.49|75.49|84.73|76.48|39.54|+35.95|
|Qwen|FP2|GenericCAFe|80.96|80.96|84.05|82.03|42.39|+38.57|
|Qwen|Activity/attribute|GenericCAFe|89.83|89.83|88.69|88.81|43.51|+46.32|
|Qwen|Mean|GenericCAFe|85.98|85.98|87.47|85.75|42.48|+43.50|
|Qwen|Worst|GenericCAFe|75.49|75.49|84.05|76.48|39.54|+35.95|
|Qwen|C|V2|90.08|90.08|89.23|89.10|43.39|+46.69|
|Qwen|Neutral|V2|89.73|89.73|89.30|89.34|41.17|+48.56|
|Qwen|Where|V2|89.34|89.34|88.53|88.33|43.30|+46.04|
|Qwen|Find|V2|75.43|75.43|84.68|76.46|39.46|+35.96|
|Qwen|FP2|V2|80.82|80.82|83.97|81.94|42.05|+38.76|
|Qwen|Activity/attribute|V2|89.68|89.68|88.60|88.69|43.02|+46.66|
|Qwen|Mean|V2|85.85|85.85|87.39|85.64|42.07|+43.78|
|Qwen|Worst|V2|75.43|75.43|83.97|76.46|39.46|+35.96|
|OneVision|C|GenericCAFe|87.26|87.26|87.72|82.11|35.76|+51.50|
|OneVision|Neutral|GenericCAFe|87.40|87.40|87.85|82.12|35.78|+51.62|
|OneVision|Where|GenericCAFe|87.37|87.37|87.82|82.12|35.81|+51.56|
|OneVision|Find|GenericCAFe|86.81|86.81|87.37|81.45|36.42|+50.39|
|OneVision|FP2|GenericCAFe|87.44|87.44|87.89|82.16|35.73|+51.71|
|OneVision|Activity/attribute|GenericCAFe|87.54|87.54|87.94|82.30|35.66|+51.88|
|OneVision|Mean|GenericCAFe|87.30|87.30|87.76|82.04|35.86|+51.44|
|OneVision|Worst|GenericCAFe|86.81|86.81|87.37|81.45|35.66|+51.15|
|OneVision|C|V2|91.32|91.32|91.16|89.93|76.70|+14.61|
|OneVision|Neutral|V2|95.60|95.60|95.43|94.99|90.27|+5.33|
|OneVision|Where|V2|92.31|92.31|92.38|91.05|80.64|+11.66|
|OneVision|Find|V2|90.64|90.64|90.84|89.21|79.79|+10.85|
|OneVision|FP2|V2|89.83|89.83|90.37|88.46|75.30|+14.53|
|OneVision|Activity/attribute|V2|90.48|90.48|90.71|89.09|77.35|+13.13|
|OneVision|Mean|V2|91.69|91.69|91.81|90.45|80.01|+11.69|
|OneVision|Worst|V2|89.83|89.83|90.37|88.46|75.30|+14.53|

</details>

### Cost of an extra pass

Median / 90th percentile in milliseconds per image. The baseline replays one fixed Conditional response and scores the first target token. The two extra columns time only the generic step for one token, with or without image-prefix reuse. Timing excludes model loading and answer generation.

| Model | Images timed | InsLen | Extra · reuse prefix | Extra · recompute prefix |
| --- | --- | --- | --- | --- |
| LLaVA | 100 | 125.50 / 127.35 | 40.52 / 41.61 | 122.79 / 124.89 |
| Qwen | 100 | 132.71 / 147.57 | 51.39 / 53.16 | 126.43 / 137.03 |
| OneVision | 100 | 137.13 / 161.46 | 47.43 / 48.99 | 130.25 / 152.97 |

<a id="records"></a>

## Internal records

These tables are for checking individual runs. The presentation and report use the summaries above.

### Early natural sample

All 946 images from this early run appear in the full evaluation. Section E gives the fixed-answer results for all 3,838 images.

<details><summary>Earlier subset · New MSCOCO · natural answers · 256 images · AUROC / AP and lowest prompts</summary>

**Each score is AUROC / AP.** Macro gives equal weight to each model–dataset combination.

|Model · source|View|InsLen|CLS|LSS|GLSIM|SVAR|GenericCAFe|V1|V2|
|---|---|---|---|---|---|---|---|---|---|
|Macro|C|80.84 / 83.24|83.37 / 85.53|68.33 / 70.56|81.78 / 82.76|76.13 / 74.77|87.67 / 90.10|89.88 / 91.91|90.34 / 91.90|
|Macro|Neutral|78.45 / 82.78|85.67 / 88.23|71.38 / 75.47|89.15 / 90.17|86.15 / 82.90|87.49 / 90.15|90.25 / 92.40|91.44 / 93.14|
|Macro|Where|81.13 / 83.55|82.52 / 84.95|70.84 / 74.25|72.40 / 76.34|77.74 / 76.33|87.40 / 89.84|88.97 / 91.27|90.17 / 91.92|
|Macro|Find|63.38 / 68.81|71.07 / 75.45|73.99 / 79.07|72.82 / 76.54|65.55 / 67.68|82.75 / 87.99|84.72 / 89.57|85.24 / 89.59|
|Macro|FP2|52.57 / 59.85|63.19 / 65.99|70.29 / 73.75|73.27 / 77.91|66.45 / 66.78|84.10 / 87.79|85.34 / 88.92|86.00 / 89.15|
|Macro|Activity/attribute|83.90 / 86.16|84.34 / 86.63|69.05 / 72.24|70.18 / 74.08|75.68 / 72.45|87.57 / 90.00|89.34 / 91.41|89.45 / 91.31|
|Macro|Mean|73.38 / 77.40|78.36 / 81.13|70.64 / 74.22|76.60 / 79.63|74.62 / 73.49|86.16 / 89.31|88.08 / 90.91|88.77 / 91.17|
|Macro|Worst|52.57 / 59.85|63.19 / 65.99|66.93 / 69.22|68.27 / 73.03|58.35 / 61.40|82.75 / 87.36|84.34 / 88.63|84.74 / 88.47|
|LLaVA · MSCOCO|C|76.89 / 78.38|84.95 / 85.86|85.77 / 86.09|80.17 / 81.16|62.82 / 62.81|85.77 / 88.08|89.84 / 90.93|88.94 / 90.23|
|LLaVA · MSCOCO|Neutral|73.36 / 77.32|85.46 / 86.30|86.30 / 86.05|84.85 / 84.57|73.37 / 66.58|85.77 / 88.08|90.46 / 91.18|89.23 / 90.19|
|LLaVA · MSCOCO|Where|83.54 / 85.40|85.77 / 87.87|84.73 / 85.92|64.29 / 71.18|59.21 / 58.81|85.77 / 88.08|88.39 / 89.89|88.51 / 90.14|
|LLaVA · MSCOCO|Find|56.40 / 59.61|80.69 / 80.65|86.56 / 87.03|75.11 / 75.06|63.67 / 62.67|85.77 / 88.08|89.50 / 90.45|89.39 / 90.64|
|LLaVA · MSCOCO|FP2|40.67 / 51.51|67.50 / 69.92|84.86 / 86.10|73.61 / 78.52|57.75 / 56.25|85.77 / 88.08|88.35 / 89.67|88.39 / 90.15|
|LLaVA · MSCOCO|Activity/attribute|84.74 / 86.22|86.97 / 88.56|83.82 / 84.25|68.96 / 74.35|57.79 / 58.41|85.77 / 88.08|89.40 / 90.22|87.91 / 89.20|
|LLaVA · MSCOCO|Mean|69.27 / 73.07|81.89 / 83.19|85.34 / 85.91|74.50 / 77.47|62.43 / 60.92|85.77 / 88.08|89.32 / 90.39|88.73 / 90.09|
|LLaVA · MSCOCO|Worst|40.67 / 51.51|67.50 / 69.92|83.82 / 84.25|64.29 / 71.18|57.75 / 56.25|85.77 / 88.08|88.35 / 89.67|87.91 / 89.20|
|Qwen · MSCOCO|C|76.31 / 81.72|75.69 / 81.24|33.41 / 41.26|76.70 / 80.22|91.39 / 90.55|90.42 / 93.14|89.90 / 92.85|90.30 / 93.06|
|Qwen · MSCOCO|Neutral|76.37 / 83.26|76.28 / 83.16|32.98 / 46.17|87.70 / 91.36|91.70 / 91.93|89.92 / 93.47|89.44 / 93.25|89.78 / 93.39|
|Qwen · MSCOCO|Where|71.45 / 76.57|70.61 / 75.51|38.09 / 47.27|60.16 / 65.58|92.96 / 92.22|89.66 / 92.55|89.25 / 92.37|89.55 / 92.50|
|Qwen · MSCOCO|Find|44.94 / 59.39|44.41 / 59.14|49.84 / 68.03|54.17 / 68.05|44.89 / 59.45|76.41 / 88.16|76.25 / 88.01|76.37 / 88.14|
|Qwen · MSCOCO|FP2|40.34 / 48.62|39.11 / 44.64|42.02 / 50.67|57.19 / 65.78|69.21 / 75.58|79.69 / 86.29|78.94 / 85.98|79.55 / 86.21|
|Qwen · MSCOCO|Activity/attribute|77.37 / 81.26|76.44 / 80.09|36.88 / 46.14|55.22 / 62.40|90.75 / 88.36|89.86 / 92.73|89.35 / 92.44|89.74 / 92.65|
|Qwen · MSCOCO|Mean|64.46 / 71.81|63.76 / 70.63|38.87 / 49.92|65.19 / 72.23|80.15 / 83.02|85.99 / 91.06|85.52 / 90.82|85.88 / 90.99|
|Qwen · MSCOCO|Worst|40.34 / 48.62|39.11 / 44.64|32.98 / 41.26|54.17 / 62.40|44.89 / 59.45|76.41 / 86.29|76.25 / 85.98|76.37 / 86.21|
|OneVision · MSCOCO|C|89.31 / 89.60|89.46 / 89.49|85.80 / 84.33|88.47 / 86.89|74.20 / 70.95|86.82 / 89.09|89.89 / 91.96|91.76 / 92.41|
|OneVision · MSCOCO|Neutral|85.61 / 87.77|95.28 / 95.22|94.87 / 94.21|94.90 / 94.58|93.37 / 90.20|86.78 / 88.89|90.83 / 92.76|95.30 / 95.85|
|OneVision · MSCOCO|Where|88.39 / 88.69|91.16 / 91.48|89.69 / 89.55|92.75 / 92.27|81.04 / 77.98|86.78 / 88.88|89.27 / 91.54|92.43 / 93.13|
|OneVision · MSCOCO|Find|88.81 / 87.43|88.12 / 86.55|85.56 / 82.14|89.17 / 86.49|88.10 / 80.93|86.06 / 87.72|88.42 / 90.25|89.95 / 89.98|
|OneVision · MSCOCO|FP2|76.70 / 79.40|82.97 / 83.41|83.98 / 84.48|89.03 / 89.44|72.40 / 68.51|86.86 / 88.99|88.72 / 91.11|90.07 / 91.08|
|OneVision · MSCOCO|Activity/attribute|89.60 / 90.99|89.60 / 91.24|86.44 / 86.32|86.36 / 85.50|78.50 / 70.58|87.07 / 89.17|89.25 / 91.56|90.70 / 92.07|
|OneVision · MSCOCO|Mean|86.40 / 87.31|89.43 / 89.56|87.72 / 86.84|90.11 / 89.20|81.27 / 76.52|86.73 / 88.79|89.40 / 91.53|91.71 / 92.42|
|OneVision · MSCOCO|Worst|76.70 / 79.40|82.97 / 83.41|83.98 / 82.14|86.36 / 85.50|72.40 / 68.51|86.06 / 87.72|88.42 / 90.25|89.95 / 89.98|

Lowest AUROC prompt for each method. “All” means that all six tie exactly.

|Model · source|InsLen|CLS|LSS|GLSIM|SVAR|GenericCAFe|V1|V2|
|---|---|---|---|---|---|---|---|---|
|LLaVA · MSCOCO|FP2|FP2|Activity/attribute|Where|FP2|All|FP2|Activity/attribute|
|Qwen · MSCOCO|FP2|FP2|Neutral|Find|Find|Find|Find|Find|
|OneVision · MSCOCO|FP2|FP2|FP2|Activity/attribute|FP2|Find|Find|Find|

</details>

<details><summary>Earlier subset · New MSCOCO · natural answers · 256 images · coverage and paired prompt changes</summary>

The denominator for each class is the image count. A question with no scorable target still counts toward the denominator.

|Model · source|Question|Images eligible|Images scored|Pairs scored|Present|Absent|Present %|Absent %|
|---|---|---|---|---|---|---|---|---|
|LLaVA · MSCOCO|C|256|256|512|256|256|100.00|100.00|
|LLaVA · MSCOCO|Neutral|256|256|512|256|256|100.00|100.00|
|LLaVA · MSCOCO|Where|256|256|512|256|256|100.00|100.00|
|LLaVA · MSCOCO|Find|256|256|512|256|256|100.00|100.00|
|LLaVA · MSCOCO|FP2|256|256|512|256|256|100.00|100.00|
|LLaVA · MSCOCO|Activity/attribute|256|256|512|256|256|100.00|100.00|
|LLaVA · MSCOCO|C→FP2|256|256|512|256|256|100.00|100.00|
|LLaVA · MSCOCO|C→Where|256|256|512|256|256|100.00|100.00|
|Qwen · MSCOCO|C|256|256|512|256|256|100.00|100.00|
|Qwen · MSCOCO|Neutral|256|256|466|254|212|99.22|82.81|
|Qwen · MSCOCO|Where|256|256|510|255|255|99.61|99.61|
|Qwen · MSCOCO|Find|256|254|384|254|130|99.22|50.78|
|Qwen · MSCOCO|FP2|256|256|494|256|238|100.00|92.97|
|Qwen · MSCOCO|Activity/attribute|256|256|509|254|255|99.22|99.61|
|Qwen · MSCOCO|C→FP2|256|256|494|256|238|100.00|92.97|
|Qwen · MSCOCO|C→Where|256|256|510|255|255|99.61|99.61|
|OneVision · MSCOCO|C|256|256|510|254|256|99.22|100.00|
|OneVision · MSCOCO|Neutral|256|256|512|256|256|100.00|100.00|
|OneVision · MSCOCO|Where|256|256|512|256|256|100.00|100.00|
|OneVision · MSCOCO|Find|256|256|494|238|256|92.97|100.00|
|OneVision · MSCOCO|FP2|256|256|510|256|254|100.00|99.22|
|OneVision · MSCOCO|Activity/attribute|256|256|510|255|255|99.61|99.61|
|OneVision · MSCOCO|C→FP2|256|256|508|254|254|99.22|99.22|
|OneVision · MSCOCO|C→Where|256|256|510|254|256|99.22|100.00|

Matched AUROCs on the intersection for each contrast. Each entry is **C → second prompt**.

|Model · source|Prompts|InsLen|CLS|LSS|GLSIM|SVAR|GenericCAFe|V1|V2|
|---|---|---|---|---|---|---|---|---|---|
|LLaVA · MSCOCO|C→Where|76.89 → 83.54|84.95 → 85.77|85.77 → 84.73|80.17 → 64.29|62.82 → 59.21|85.77 → 85.77|89.84 → 88.39|88.94 → 88.51|
|LLaVA · MSCOCO|C→FP2|76.89 → 40.67|84.95 → 67.50|85.77 → 84.86|80.17 → 73.61|62.82 → 57.75|85.77 → 85.77|89.84 → 88.35|88.94 → 88.39|
|Qwen · MSCOCO|C→Where|76.56 → 71.45|75.95 → 70.61|33.40 → 38.09|76.62 → 60.16|91.67 → 92.96|90.44 → 89.66|89.90 → 89.25|90.32 → 89.55|
|Qwen · MSCOCO|C→FP2|76.19 → 40.34|75.58 → 39.11|33.28 → 42.02|75.92 → 57.19|90.94 → 69.21|90.23 → 79.69|89.67 → 78.94|90.11 → 79.55|
|OneVision · MSCOCO|C→Where|89.31 → 88.46|89.46 → 91.20|85.80 → 89.69|88.47 → 92.78|74.20 → 81.09|86.82 → 87.00|89.89 → 89.59|91.76 → 92.46|
|OneVision · MSCOCO|C→FP2|89.27 → 76.55|89.41 → 82.94|85.73 → 84.03|88.39 → 89.05|74.07 → 72.43|86.89 → 87.08|89.91 → 89.07|91.74 → 90.15|

Changes from C in pp with 95% intervals. Negative means the score separates the two classes less well. ΔG subtracts the LSS change from the InsLen change.

|Model · source|Change|InsLen|CLS|LSS|GLSIM|SVAR|GenericCAFe|V1|V2|ΔG|
|---|---|---|---|---|---|---|---|---|---|---|
|Macro|C→Where|+0.23 [−1.34, +1.83]|−0.93 [−2.49, +0.53]|+2.51 [+1.49, +3.49]|−9.34 [−11.99, −6.81]|+1.52 [−0.45, +3.48]|−0.20 [−0.58, +0.17]|−0.80 [−1.26, −0.39]|−0.17 [−0.74, +0.37]|−2.28 [−4.03, −0.50]|
|Macro|C→FP2|−28.27 [−31.45, −25.16]|−20.13 [−22.73, −17.54]|+2.04 [+0.71, +3.36]|−8.21 [−10.23, −6.25]|−9.48 [−12.17, −6.81]|−3.45 [−4.49, −2.45]|−4.36 [−5.46, −3.30]|−4.24 [−5.37, −3.11]|−30.31 [−33.55, −27.04]|
|LLaVA · MSCOCO|C→Where|+6.65 [+4.13, +9.24]|+0.82 [−0.49, +2.12]|−1.03 [−1.96, −0.16]|−15.88 [−19.54, −12.47]|−3.61 [−6.44, −0.92]|0.00 [0.00, 0.00]|−1.45 [−2.17, −0.78]|−0.43 [−1.28, +0.30]|+7.68 [+5.23, +10.42]|
|LLaVA · MSCOCO|C→FP2|−36.23 [−40.75, −31.60]|−17.45 [−21.21, −13.58]|−0.90 [−2.02, +0.20]|−6.57 [−9.32, −3.76]|−5.07 [−8.52, −1.59]|0.00 [0.00, 0.00]|−1.50 [−2.45, −0.62]|−0.56 [−1.51, +0.35]|−35.32 [−39.64, −30.94]|
|Qwen · MSCOCO|C→Where|−5.11 [−9.11, −1.34]|−5.34 [−9.56, −1.45]|+4.69 [+2.59, +6.97]|−16.45 [−21.79, −11.17]|+1.29 [−1.09, +3.65]|−0.78 [−1.75, −0.06]|−0.65 [−1.57, +0.01]|−0.77 [−1.74, −0.04]|−9.79 [−14.22, −5.59]|
|Qwen · MSCOCO|C→FP2|−35.85 [−41.14, −30.70]|−36.48 [−41.76, −31.29]|+8.73 [+5.82, +11.81]|−18.73 [−23.61, −14.10]|−21.73 [−26.55, −17.19]|−10.54 [−13.71, −7.48]|−10.73 [−13.90, −7.71]|−10.56 [−13.73, −7.50]|−44.58 [−50.71, −38.50]|
|OneVision · MSCOCO|C→Where|−0.85 [−2.77, +1.23]|+1.74 [+0.19, +3.29]|+3.89 [+2.06, +5.65]|+4.31 [+2.61, +6.13]|+6.89 [+2.75, +11.35]|+0.19 [−0.45, +1.06]|−0.30 [−0.94, +0.49]|+0.70 [−0.33, +1.65]|−4.74 [−7.23, −2.07]|
|OneVision · MSCOCO|C→FP2|−12.72 [−16.15, −9.46]|−6.47 [−9.03, −4.08]|−1.70 [−4.09, +0.49]|+0.66 [−1.16, +2.56]|−1.64 [−5.20, +2.16]|+0.19 [−0.45, +1.06]|−0.84 [−1.56, −0.02]|−1.59 [−3.02, −0.33]|−11.02 [−14.63, −7.39]|

</details>

<details><summary>Earlier subset · New MSCOCO · natural answers · 256 images · V2 minus each alternative in AUROC points, 95% intervals</summary>

|Model · source|View|vs InsLen|vs CLS|vs LSS|vs GLSIM|vs SVAR|vs GenericCAFe|vs V1|
|---|---|---|---|---|---|---|---|---|
|Macro|C|+9.50 [+7.35, +11.83]|+6.97 [+5.27, +8.70]|+22.01 [+20.15, +23.90]|+8.56 [+6.81, +10.30]|+14.20 [+11.80, +16.52]|+2.67 [+1.25, +4.23]|+0.46 [−0.57, +1.51]|
|Macro|Neutral|+12.99 [+10.82, +15.35]|+5.77 [+4.26, +7.26]|+20.06 [+18.15, +21.92]|+2.29 [+0.80, +3.74]|+5.29 [+3.31, +7.23]|+3.95 [+2.49, +5.49]|+1.19 [+0.19, +2.21]|
|Macro|Where|+9.04 [+7.05, +11.13]|+7.65 [+5.90, +9.39]|+19.33 [+17.46, +21.17]|+17.76 [+14.69, +20.96]|+12.43 [+10.43, +14.34]|+2.76 [+1.47, +4.20]|+1.20 [+0.17, +2.27]|
|Macro|Find|+21.85 [+18.74, +25.05]|+14.16 [+11.68, +16.67]|+11.25 [+8.70, +13.76]|+12.42 [+9.73, +15.23]|+19.68 [+16.99, +22.38]|+2.49 [+1.17, +3.94]|+0.51 [−0.54, +1.59]|
|Macro|FP2|+33.43 [+30.43, +36.55]|+22.81 [+20.45, +25.04]|+15.72 [+13.40, +17.94]|+12.73 [+10.43, +15.21]|+19.55 [+17.25, +21.85]|+1.90 [+0.60, +3.31]|+0.67 [−0.42, +1.76]|
|Macro|Activity/attribute|+5.55 [+3.55, +7.67]|+5.11 [+3.57, +6.74]|+20.40 [+18.31, +22.42]|+19.27 [+16.79, +21.84]|+13.77 [+11.46, +16.13]|+1.88 [+0.40, +3.45]|+0.12 [−0.96, +1.19]|
|Macro|Mean|+15.39 [+13.62, +17.25]|+10.41 [+9.05, +11.73]|+18.13 [+16.27, +19.96]|+12.17 [+10.30, +14.12]|+14.16 [+12.34, +15.76]|+2.61 [+1.30, +4.08]|+0.69 [−0.31, +1.71]|
|Macro|Worst|+32.17 [+29.13, +35.19]|+21.55 [+19.18, +23.75]|+17.82 [+15.44, +20.22]|+16.47 [+13.97, +19.64]|+26.40 [+23.66, +29.42]|+2.00 [+0.51, +3.42]|+0.41 [−0.87, +1.52]|
|LLaVA · MSCOCO|C|+12.05 [+8.95, +15.51]|+3.99 [+2.59, +5.42]|+3.18 [+2.15, +4.14]|+8.77 [+5.57, +11.90]|+26.12 [+22.58, +29.50]|+3.17 [+0.16, +6.29]|−0.90 [−2.76, +0.90]|
|LLaVA · MSCOCO|Neutral|+15.87 [+12.56, +19.30]|+3.77 [+2.61, +4.96]|+2.93 [+1.96, +3.89]|+4.38 [+1.82, +6.97]|+15.86 [+12.49, +19.44]|+3.46 [+0.37, +6.53]|−1.23 [−3.14, +0.59]|
|LLaVA · MSCOCO|Where|+4.97 [+2.45, +7.62]|+2.74 [+1.38, +4.08]|+3.78 [+2.56, +4.95]|+24.22 [+19.77, +28.82]|+29.30 [+25.85, +32.37]|+2.74 [−0.13, +5.69]|+0.12 [−1.96, +2.14]|
|LLaVA · MSCOCO|Find|+32.99 [+28.39, +37.82]|+8.70 [+6.48, +11.16]|+2.82 [+1.73, +3.88]|+14.28 [+10.40, +18.09]|+25.72 [+22.39, +28.91]|+3.62 [+0.91, +6.42]|−0.11 [−1.99, +1.76]|
|LLaVA · MSCOCO|FP2|+47.72 [+43.13, +52.19]|+20.88 [+17.47, +24.36]|+3.52 [+2.29, +4.73]|+14.78 [+11.17, +18.42]|+30.64 [+27.31, +34.15]|+2.62 [−0.12, +5.47]|+0.04 [−2.06, +2.16]|
|LLaVA · MSCOCO|Activity/attribute|+3.17 [+0.43, +6.09]|+0.94 [−0.23, +2.10]|+4.09 [+2.95, +5.22]|+18.95 [+14.79, +23.13]|+30.12 [+26.65, +33.59]|+2.14 [−0.97, +5.34]|−1.49 [−3.54, +0.61]|
|LLaVA · MSCOCO|Mean|+19.46 [+16.75, +22.33]|+6.84 [+5.50, +8.17]|+3.39 [+2.29, +4.41]|+14.23 [+11.10, +17.39]|+26.29 [+23.60, +28.88]|+2.96 [+0.08, +5.94]|−0.60 [−2.51, +1.32]|
|LLaVA · MSCOCO|Worst|+47.24 [+42.70, +51.71]|+20.41 [+16.86, +23.69]|+4.09 [+2.82, +5.22]|+23.61 [+18.94, +28.29]|+30.16 [+27.38, +33.92]|+2.14 [−0.97, +5.24]|−0.44 [−2.83, +1.90]|
|Qwen · MSCOCO|C|+14.00 [+10.09, +18.18]|+14.61 [+10.70, +18.81]|+56.89 [+52.35, +61.61]|+13.61 [+9.68, +17.52]|−1.08 [−4.01, +1.93]|−0.11 [−0.23, −0.01]|+0.41 [−0.02, +0.90]|
|Qwen · MSCOCO|Neutral|+13.41 [+9.72, +17.32]|+13.50 [+9.74, +17.53]|+56.81 [+51.69, +62.06]|+2.09 [−1.41, +5.54]|−1.92 [−5.10, +1.17]|−0.14 [−0.28, −0.01]|+0.34 [−0.07, +0.79]|
|Qwen · MSCOCO|Where|+18.10 [+13.84, +22.65]|+18.94 [+14.60, +23.65]|+51.47 [+46.77, +56.26]|+29.39 [+23.40, +35.57]|−3.41 [−6.48, −0.45]|−0.11 [−0.23, 0.00]|+0.30 [−0.14, +0.79]|
|Qwen · MSCOCO|Find|+31.43 [+25.28, +38.06]|+31.96 [+25.56, +38.66]|+26.52 [+19.53, +33.57]|+22.20 [+15.60, +29.04]|+31.47 [+24.95, +38.07]|−0.04 [−0.27, +0.19]|+0.12 [−0.52, +0.78]|
|Qwen · MSCOCO|FP2|+39.21 [+34.43, +43.98]|+40.44 [+35.48, +45.39]|+37.53 [+31.53, +43.48]|+22.36 [+16.89, +28.09]|+10.34 [+6.05, +14.78]|−0.14 [−0.29, 0.00]|+0.61 [+0.11, +1.15]|
|Qwen · MSCOCO|Activity/attribute|+12.37 [+8.71, +16.41]|+13.30 [+9.52, +17.37]|+52.87 [+47.87, +57.78]|+34.52 [+29.53, +39.68]|−1.01 [−4.57, +2.58]|−0.12 [−0.24, −0.01]|+0.39 [−0.05, +0.88]|
|Qwen · MSCOCO|Mean|+21.42 [+18.38, +24.49]|+22.13 [+19.13, +25.22]|+47.01 [+42.46, +51.70]|+20.69 [+17.00, +24.68]|+5.73 [+3.02, +8.34]|−0.11 [−0.22, 0.00]|+0.36 [+0.01, +0.76]|
|Qwen · MSCOCO|Worst|+36.02 [+31.18, +41.00]|+37.26 [+32.25, +42.25]|+43.39 [+37.66, +49.61]|+22.20 [+17.65, +29.22]|+31.47 [+24.76, +38.07]|−0.04 [−0.27, +0.19]|+0.12 [−0.51, +0.83]|
|OneVision · MSCOCO|C|+2.45 [+0.35, +4.79]|+2.30 [+0.99, +3.63]|+5.96 [+4.12, +7.82]|+3.29 [+1.55, +5.25]|+17.57 [+13.72, +21.48]|+4.95 [+2.82, +7.35]|+1.87 [+0.11, +3.82]|
|OneVision · MSCOCO|Neutral|+9.69 [+6.99, +12.63]|+0.02 [−0.71, +0.80]|+0.43 [−0.60, +1.47]|+0.40 [−0.61, +1.46]|+1.93 [−0.17, +3.99]|+8.52 [+6.27, +10.91]|+4.47 [+2.72, +6.40]|
|OneVision · MSCOCO|Where|+4.05 [+1.93, +6.16]|+1.27 [+0.03, +2.56]|+2.74 [+1.32, +4.19]|−0.32 [−1.78, +1.21]|+11.40 [+8.62, +14.09]|+5.65 [+3.67, +7.89]|+3.16 [+1.34, +5.03]|
|OneVision · MSCOCO|Find|+1.14 [−1.38, +3.69]|+1.83 [+0.02, +3.58]|+4.39 [+2.82, +6.09]|+0.78 [−0.86, +2.50]|+1.85 [−0.64, +4.25]|+3.89 [+1.66, +6.36]|+1.53 [−0.50, +3.61]|
|OneVision · MSCOCO|FP2|+13.38 [+10.06, +16.84]|+7.10 [+5.13, +9.14]|+6.09 [+4.34, +7.89]|+1.05 [−0.71, +2.81]|+17.68 [+14.71, +20.40]|+3.22 [+1.07, +5.56]|+1.35 [−0.66, +3.37]|
|OneVision · MSCOCO|Activity/attribute|+1.11 [−0.86, +3.10]|+1.10 [−0.14, +2.32]|+4.26 [+2.59, +5.99]|+4.34 [+2.44, +6.29]|+12.21 [+8.55, +16.12]|+3.63 [+1.55, +5.87]|+1.45 [−0.32, +3.27]|
|OneVision · MSCOCO|Mean|+5.30 [+3.57, +7.16]|+2.27 [+1.17, +3.39]|+3.98 [+2.58, +5.38]|+1.59 [+0.33, +3.00]|+10.44 [+8.40, +12.34]|+4.98 [+2.98, +7.20]|+2.31 [+0.55, +4.15]|
|OneVision · MSCOCO|Worst|+13.25 [+9.65, +16.64]|+6.98 [+4.59, +9.05]|+5.97 [+3.92, +7.69]|+3.59 [+1.22, +5.66]|+17.56 [+14.73, +20.39]|+3.89 [+1.55, +6.08]|+1.53 [−0.67, +3.41]|

</details>

<details><summary>Earlier subset · Reused images · natural answers · 690 images · AUROC / AP and lowest prompts</summary>

**Each score is AUROC / AP.** Macro gives equal weight to each model–dataset combination.

|Model · source|View|InsLen|CLS|LSS|GLSIM|SVAR|GenericCAFe|V1|V2|
|---|---|---|---|---|---|---|---|---|---|
|Macro|C|70.94 / 73.64|75.19 / 76.94|67.85 / 69.57|76.77 / 77.47|73.35 / 71.73|80.39 / 83.20|82.96 / 85.47|84.19 / 85.95|
|Macro|Neutral|68.21 / 72.20|76.48 / 78.69|70.52 / 73.31|84.38 / 85.38|82.62 / 79.56|80.06 / 83.37|83.20 / 86.10|85.39 / 87.42|
|Macro|Where|70.15 / 72.18|74.09 / 75.97|69.80 / 71.92|68.26 / 70.43|74.90 / 73.11|80.37 / 83.06|82.43 / 84.97|84.32 / 86.07|
|Macro|Find|59.73 / 65.24|67.79 / 72.23|72.33 / 77.34|71.31 / 74.07|63.86 / 66.31|75.59 / 81.50|78.04 / 83.59|79.66 / 84.35|
|Macro|FP2|52.93 / 57.87|62.03 / 65.38|68.74 / 71.95|71.14 / 73.94|66.11 / 67.73|77.96 / 82.26|79.56 / 83.76|81.19 / 84.72|
|Macro|Activity/attribute|75.47 / 76.83|77.61 / 78.93|68.35 / 70.02|67.88 / 69.07|71.39 / 67.63|80.37 / 83.17|82.13 / 84.73|83.15 / 85.16|
|Macro|Mean|66.24 / 69.66|72.20 / 74.69|69.60 / 72.35|73.29 / 75.06|72.04 / 71.01|79.12 / 82.76|81.38 / 84.77|82.98 / 85.61|
|Macro|Worst|51.08 / 56.39|61.71 / 65.07|65.96 / 67.74|65.28 / 67.55|56.20 / 59.09|75.53 / 81.46|77.38 / 83.13|78.28 / 83.38|
|LLaVA · POPE-derived|C|60.69 / 65.15|84.45 / 84.19|88.72 / 88.57|83.12 / 82.08|73.00 / 69.33|81.79 / 84.55|87.80 / 89.46|90.73 / 91.33|
|LLaVA · POPE-derived|Neutral|64.77 / 67.46|86.25 / 85.44|88.35 / 88.11|85.82 / 84.71|80.27 / 75.04|81.79 / 84.55|87.50 / 89.20|90.29 / 90.83|
|LLaVA · POPE-derived|Where|66.63 / 69.54|84.82 / 85.32|86.24 / 86.66|61.18 / 66.19|57.24 / 56.73|81.79 / 84.55|85.11 / 86.98|88.52 / 89.57|
|LLaVA · POPE-derived|Find|43.07 / 45.56|78.81 / 75.15|86.99 / 87.43|71.26 / 72.70|59.13 / 59.76|81.79 / 84.55|85.71 / 87.54|88.99 / 90.17|
|LLaVA · POPE-derived|FP2|51.06 / 51.55|79.58 / 77.94|87.70 / 88.05|74.12 / 75.94|59.74 / 60.03|81.79 / 84.55|84.07 / 86.08|89.49 / 90.59|
|LLaVA · POPE-derived|Activity/attribute|66.60 / 69.17|82.87 / 84.28|82.78 / 82.68|64.88 / 66.82|54.34 / 54.90|81.76 / 84.49|83.69 / 85.86|86.18 / 87.62|
|LLaVA · POPE-derived|Mean|58.80 / 61.41|82.80 / 82.05|86.80 / 86.92|73.40 / 74.74|63.95 / 62.63|81.78 / 84.54|85.65 / 87.52|89.03 / 90.02|
|LLaVA · POPE-derived|Worst|43.07 / 45.56|78.81 / 75.15|82.78 / 82.68|61.18 / 66.19|54.34 / 54.90|81.76 / 84.49|83.69 / 85.86|86.18 / 87.62|
|LLaVA · Objects365|C|68.33 / 70.44|70.66 / 72.90|70.28 / 72.18|65.84 / 66.31|60.53 / 60.13|67.04 / 70.94|72.39 / 74.91|71.54 / 74.38|
|LLaVA · Objects365|Neutral|65.23 / 69.93|70.66 / 72.72|71.36 / 71.76|68.57 / 67.33|63.16 / 58.75|67.04 / 70.94|73.21 / 75.10|72.64 / 74.29|
|LLaVA · Objects365|Where|67.10 / 69.72|70.64 / 73.91|71.75 / 74.07|62.20 / 64.90|58.09 / 56.09|67.04 / 70.94|72.02 / 74.84|72.98 / 75.32|
|LLaVA · Objects365|Find|57.61 / 59.09|67.66 / 69.05|72.42 / 72.42|64.90 / 63.97|57.69 / 53.45|67.18 / 71.11|72.75 / 75.14|73.72 / 74.71|
|LLaVA · Objects365|FP2|46.25 / 49.54|58.19 / 61.08|71.04 / 73.76|62.41 / 64.93|55.28 / 54.13|66.80 / 70.83|71.35 / 74.50|72.25 / 75.21|
|LLaVA · Objects365|Activity/attribute|71.98 / 70.58|71.29 / 71.26|69.05 / 69.35|62.78 / 67.15|52.87 / 51.81|67.04 / 70.94|71.56 / 73.81|70.67 / 72.76|
|LLaVA · Objects365|Mean|62.75 / 64.88|68.18 / 70.16|70.98 / 72.26|64.45 / 65.77|57.94 / 55.73|67.03 / 70.95|72.21 / 74.72|72.30 / 74.44|
|LLaVA · Objects365|Worst|46.25 / 49.54|58.19 / 61.08|69.05 / 69.35|62.20 / 63.97|52.87 / 51.81|66.80 / 70.83|71.35 / 73.81|70.67 / 72.76|
|LLaVA · MSCOCO|C|74.26 / 76.29|84.90 / 85.96|86.59 / 88.02|81.88 / 84.01|61.66 / 60.02|85.83 / 88.00|90.97 / 91.58|89.75 / 90.82|
|LLaVA · MSCOCO|Neutral|70.36 / 75.25|86.71 / 87.14|88.53 / 88.84|86.57 / 86.55|73.46 / 64.85|85.83 / 88.00|91.85 / 92.20|90.99 / 91.41|
|LLaVA · MSCOCO|Where|79.94 / 81.24|84.28 / 86.19|85.18 / 86.74|64.20 / 70.06|58.83 / 56.65|85.81 / 87.97|89.42 / 90.49|88.89 / 90.03|
|LLaVA · MSCOCO|Find|56.13 / 58.94|82.26 / 82.61|88.25 / 88.53|78.05 / 75.07|65.93 / 62.76|85.83 / 88.00|90.51 / 91.08|90.75 / 91.13|
|LLaVA · MSCOCO|FP2|37.38 / 48.06|65.32 / 68.16|85.26 / 86.68|76.21 / 78.94|56.73 / 55.13|85.82 / 87.99|89.45 / 90.44|88.80 / 89.96|
|LLaVA · MSCOCO|Activity/attribute|81.77 / 81.80|86.30 / 86.36|84.40 / 84.63|70.11 / 74.11|58.01 / 56.52|85.88 / 88.02|89.89 / 90.60|88.31 / 89.11|
|LLaVA · MSCOCO|Mean|66.64 / 70.26|81.63 / 82.74|86.37 / 87.24|76.17 / 78.12|62.44 / 59.32|85.83 / 87.99|90.35 / 91.07|89.58 / 90.41|
|LLaVA · MSCOCO|Worst|37.38 / 48.06|65.32 / 68.16|84.40 / 84.63|64.20 / 70.06|56.73 / 55.13|85.81 / 87.97|89.42 / 90.44|88.31 / 89.11|
|Qwen · POPE-derived|C|53.56 / 58.44|53.15 / 57.63|42.92 / 47.62|64.54 / 67.63|89.96 / 89.39|85.40 / 88.36|84.99 / 88.02|85.25 / 88.26|
|Qwen · POPE-derived|Neutral|53.55 / 60.88|53.34 / 60.08|42.32 / 52.50|79.12 / 85.87|90.13 / 90.98|84.42 / 89.13|83.95 / 88.80|84.30 / 89.06|
|Qwen · POPE-derived|Where|45.15 / 53.41|44.16 / 51.75|46.17 / 51.10|43.41 / 45.41|88.13 / 90.74|84.95 / 87.77|84.70 / 87.57|84.82 / 87.70|
|Qwen · POPE-derived|Find|32.29 / 49.91|31.82 / 49.73|53.92 / 69.14|51.60 / 61.88|45.74 / 58.18|71.71 / 83.67|71.91 / 83.93|71.71 / 83.67|
|Qwen · POPE-derived|FP2|33.21 / 46.74|33.12 / 46.67|48.78 / 58.15|51.94 / 57.53|65.67 / 77.22|76.75 / 85.13|76.01 / 84.62|76.65 / 85.06|
|Qwen · POPE-derived|Activity/attribute|61.47 / 64.56|60.40 / 62.92|46.99 / 51.21|52.43 / 51.22|85.66 / 86.31|85.62 / 88.52|85.38 / 88.29|85.54 / 88.47|
|Qwen · POPE-derived|Mean|46.54 / 55.66|46.00 / 54.80|46.85 / 54.95|57.17 / 61.59|77.55 / 82.14|81.48 / 87.10|81.16 / 86.87|81.38 / 87.04|
|Qwen · POPE-derived|Worst|32.29 / 46.74|31.82 / 46.67|42.32 / 47.62|43.41 / 45.41|45.74 / 58.18|71.71 / 83.67|71.91 / 83.93|71.71 / 83.67|
|Qwen · Objects365|C|59.13 / 63.62|58.19 / 62.69|35.24 / 40.79|65.85 / 67.27|75.47 / 71.43|72.99 / 76.46|71.27 / 75.63|72.62 / 76.14|
|Qwen · Objects365|Neutral|55.72 / 59.29|55.99 / 59.52|34.09 / 40.69|80.73 / 83.26|79.97 / 78.67|72.69 / 76.30|70.91 / 75.39|72.30 / 75.95|
|Qwen · Objects365|Where|54.91 / 54.55|54.50 / 54.06|40.05 / 44.86|56.58 / 59.65|86.39 / 82.97|72.91 / 76.09|71.55 / 75.45|72.63 / 75.87|
|Qwen · Objects365|Find|46.28 / 58.13|45.85 / 57.88|48.71 / 63.25|59.96 / 67.63|49.05 / 62.09|59.01 / 71.92|58.24 / 71.46|58.92 / 71.93|
|Qwen · Objects365|FP2|41.46 / 45.03|41.09 / 44.56|38.82 / 45.85|61.73 / 66.51|78.02 / 80.86|68.76 / 75.90|67.63 / 75.24|68.47 / 75.65|
|Qwen · Objects365|Activity/attribute|66.98 / 67.50|66.68 / 67.51|40.59 / 44.62|60.81 / 57.29|82.15 / 78.84|73.18 / 76.15|71.70 / 75.25|72.96 / 75.96|
|Qwen · Objects365|Mean|54.08 / 58.02|53.72 / 57.70|39.58 / 46.68|64.28 / 66.94|75.17 / 75.81|69.92 / 75.47|68.55 / 74.74|69.65 / 75.25|
|Qwen · Objects365|Worst|41.46 / 45.03|41.09 / 44.56|34.09 / 40.69|56.58 / 57.29|49.05 / 62.09|59.01 / 71.92|58.24 / 71.46|58.92 / 71.93|
|Qwen · MSCOCO|C|70.44 / 76.49|69.90 / 76.01|37.24 / 43.39|73.86 / 77.82|90.00 / 88.65|87.29 / 90.70|86.66 / 90.43|87.17 / 90.63|
|Qwen · MSCOCO|Neutral|65.34 / 75.32|65.84 / 75.56|37.77 / 49.25|85.85 / 90.57|89.53 / 89.99|85.97 / 91.33|85.39 / 91.11|85.87 / 91.28|
|Qwen · MSCOCO|Where|67.11 / 72.09|66.16 / 70.60|39.51 / 46.31|58.22 / 63.31|91.54 / 88.09|87.56 / 90.76|86.92 / 90.51|87.47 / 90.70|
|Qwen · MSCOCO|Find|43.01 / 58.74|43.29 / 58.68|46.49 / 66.39|54.27 / 69.03|43.51 / 58.99|72.30 / 86.25|72.32 / 86.18|72.26 / 86.23|
|Qwen · MSCOCO|FP2|34.14 / 46.11|33.21 / 42.69|42.21 / 51.13|54.92 / 65.49|67.10 / 77.07|78.42 / 86.32|77.79 / 85.95|78.34 / 86.27|
|Qwen · MSCOCO|Activity/attribute|73.81 / 78.62|73.39 / 77.61|41.13 / 48.37|51.55 / 59.52|86.71 / 82.31|87.11 / 90.68|86.58 / 90.44|87.03 / 90.64|
|Qwen · MSCOCO|Mean|58.98 / 67.90|58.63 / 66.86|40.73 / 50.80|63.11 / 70.96|78.07 / 80.85|83.11 / 89.34|82.61 / 89.10|83.02 / 89.29|
|Qwen · MSCOCO|Worst|34.14 / 46.11|33.21 / 42.69|37.24 / 43.39|51.55 / 59.52|43.51 / 58.99|72.30 / 86.25|72.32 / 85.95|72.26 / 86.23|
|OneVision · POPE-derived|C|89.83 / 88.96|90.36 / 89.42|88.71 / 86.74|91.52 / 89.72|75.69 / 76.38|91.07 / 92.10|92.58 / 93.17|93.12 / 92.59|
|OneVision · POPE-derived|Neutral|89.50 / 89.38|93.31 / 92.62|93.22 / 91.56|94.00 / 92.43|90.98 / 88.26|90.94 / 91.93|93.12 / 93.84|94.73 / 94.74|
|OneVision · POPE-derived|Where|85.54 / 85.15|91.23 / 90.87|90.65 / 89.28|94.47 / 92.10|87.36 / 83.14|91.07 / 92.04|92.25 / 92.94|93.39 / 93.38|
|OneVision · POPE-derived|Find|90.44 / 89.85|91.01 / 89.58|89.58 / 87.47|93.87 / 91.11|92.34 / 88.24|90.90 / 91.85|92.12 / 92.70|92.80 / 92.43|
|OneVision · POPE-derived|FP2|81.91 / 80.62|85.87 / 85.50|84.11 / 83.11|91.95 / 89.92|77.75 / 74.12|90.94 / 91.93|91.70 / 92.44|90.82 / 90.97|
|OneVision · POPE-derived|Activity/attribute|93.32 / 93.54|90.92 / 91.07|87.75 / 87.11|87.68 / 86.02|74.75 / 63.86|90.94 / 91.93|91.91 / 92.78|91.92 / 92.44|
|OneVision · POPE-derived|Mean|88.42 / 87.91|90.45 / 89.84|89.00 / 87.54|92.25 / 90.22|83.14 / 79.00|90.98 / 91.96|92.28 / 92.98|92.80 / 92.76|
|OneVision · POPE-derived|Worst|81.91 / 80.62|85.87 / 85.50|84.11 / 83.11|87.68 / 86.02|74.75 / 63.86|90.90 / 91.85|91.70 / 92.44|90.82 / 90.97|
|OneVision · Objects365|C|72.44 / 73.68|75.75 / 74.36|74.48 / 72.84|75.35 / 74.16|65.30 / 63.26|64.57 / 67.67|68.72 / 73.18|74.74 / 76.19|
|OneVision · Objects365|Neutral|64.18 / 64.63|80.05 / 78.61|82.65 / 80.85|82.70 / 81.38|81.70 / 78.38|64.12 / 68.28|70.02 / 75.12|80.74 / 81.77|
|OneVision · Objects365|Where|73.43 / 72.76|77.65 / 77.02|76.73 / 75.69|78.70 / 76.59|63.71 / 63.08|64.36 / 67.41|68.59 / 73.03|76.23 / 77.20|
|OneVision · Objects365|Find|77.16 / 76.52|77.02 / 75.36|74.11 / 72.18|74.39 / 72.29|69.47 / 65.05|64.14 / 66.79|67.78 / 71.91|74.20 / 74.88|
|OneVision · Objects365|FP2|71.91 / 71.96|75.39 / 74.35|73.18 / 72.85|74.64 / 73.31|60.26 / 59.87|64.52 / 67.65|67.34 / 72.05|73.67 / 75.25|
|OneVision · Objects365|Activity/attribute|71.50 / 73.01|74.61 / 75.81|73.64 / 73.40|72.13 / 71.89|68.76 / 63.79|64.42 / 68.04|67.94 / 73.05|73.44 / 76.00|
|OneVision · Objects365|Mean|71.77 / 72.09|76.75 / 75.92|75.80 / 74.63|76.32 / 74.94|68.20 / 65.57|64.36 / 67.64|68.40 / 73.06|75.50 / 76.88|
|OneVision · Objects365|Worst|64.18 / 64.63|74.61 / 74.35|73.18 / 72.18|72.13 / 71.89|60.26 / 59.87|64.12 / 66.79|67.34 / 71.91|73.44 / 74.88|
|OneVision · MSCOCO|C|89.78 / 89.72|89.36 / 89.29|86.47 / 86.02|89.00 / 88.23|68.52 / 66.99|87.55 / 90.05|91.24 / 92.85|92.81 / 93.25|
|OneVision · MSCOCO|Neutral|85.26 / 87.64|96.15 / 96.49|96.35 / 96.24|96.10 / 96.29|94.42 / 91.10|87.72 / 89.93|92.83 / 94.15|96.61 / 97.40|
|OneVision · MSCOCO|Where|91.51 / 91.19|93.34 / 94.00|91.94 / 92.58|95.38 / 95.62|82.82 / 80.51|87.79 / 90.04|91.27 / 92.90|93.97 / 94.82|
|OneVision · MSCOCO|Find|91.59 / 90.45|92.34 / 92.07|90.46 / 89.30|93.52 / 92.92|91.86 / 88.28|87.42 / 89.33|90.99 / 92.38|93.62 / 94.01|
|OneVision · MSCOCO|FP2|79.05 / 81.23|86.48 / 87.50|87.55 / 87.99|92.38 / 92.87|74.44 / 71.18|87.78 / 90.02|90.67 / 92.56|92.25 / 93.55|
|OneVision · MSCOCO|Activity/attribute|91.85 / 92.71|92.01 / 93.49|88.78 / 88.78|88.58 / 87.63|79.22 / 70.29|87.34 / 89.80|90.47 / 92.49|92.29 / 93.42|
|OneVision · MSCOCO|Mean|88.17 / 88.82|91.61 / 92.14|90.26 / 90.15|92.49 / 92.26|81.88 / 78.06|87.60 / 89.86|91.24 / 92.89|93.59 / 94.41|
|OneVision · MSCOCO|Worst|79.05 / 81.23|86.48 / 87.50|86.47 / 86.02|88.58 / 87.63|68.52 / 66.99|87.34 / 89.33|90.47 / 92.38|92.25 / 93.25|

Lowest AUROC prompt for each method. “All” means that all six tie exactly.

|Model · source|InsLen|CLS|LSS|GLSIM|SVAR|GenericCAFe|V1|V2|
|---|---|---|---|---|---|---|---|---|
|LLaVA · POPE-derived|Find|Find|Activity/attribute|Where|Activity/attribute|Activity/attribute|Activity/attribute|Activity/attribute|
|LLaVA · Objects365|FP2|FP2|Activity/attribute|Where|Activity/attribute|FP2|FP2|Activity/attribute|
|LLaVA · MSCOCO|FP2|FP2|Activity/attribute|Where|FP2|Where|Where|Activity/attribute|
|Qwen · POPE-derived|Find|Find|Neutral|Where|Find|Find|Find|Find|
|Qwen · Objects365|FP2|FP2|Neutral|Where|Find|Find|Find|Find|
|Qwen · MSCOCO|FP2|FP2|C|Activity/attribute|Find|Find|Find|Find|
|OneVision · POPE-derived|FP2|FP2|FP2|Activity/attribute|Activity/attribute|Find|FP2|FP2|
|OneVision · Objects365|Neutral|Activity/attribute|FP2|Activity/attribute|FP2|Neutral|FP2|Activity/attribute|
|OneVision · MSCOCO|FP2|FP2|C|Activity/attribute|C|Activity/attribute|Activity/attribute|FP2|

</details>

<details><summary>Earlier subset · Reused images · natural answers · 690 images · coverage and paired prompt changes</summary>

The denominator for each class is the image count. A question with no scorable target still counts toward the denominator.

|Model · source|Question|Images eligible|Images scored|Pairs scored|Present|Absent|Present %|Absent %|
|---|---|---|---|---|---|---|---|---|
|LLaVA · POPE-derived|C|200|200|400|200|200|100.00|100.00|
|LLaVA · POPE-derived|Neutral|200|200|400|200|200|100.00|100.00|
|LLaVA · POPE-derived|Where|200|200|400|200|200|100.00|100.00|
|LLaVA · POPE-derived|Find|200|200|400|200|200|100.00|100.00|
|LLaVA · POPE-derived|FP2|200|200|400|200|200|100.00|100.00|
|LLaVA · POPE-derived|Activity/attribute|200|200|400|200|200|100.00|100.00|
|LLaVA · POPE-derived|C→FP2|200|200|400|200|200|100.00|100.00|
|LLaVA · POPE-derived|C→Where|200|200|400|200|200|100.00|100.00|
|LLaVA · Objects365|C|242|242|484|242|242|100.00|100.00|
|LLaVA · Objects365|Neutral|242|242|484|242|242|100.00|100.00|
|LLaVA · Objects365|Where|242|242|484|242|242|100.00|100.00|
|LLaVA · Objects365|Find|242|242|483|242|241|100.00|99.59|
|LLaVA · Objects365|FP2|242|242|484|242|242|100.00|100.00|
|LLaVA · Objects365|Activity/attribute|242|242|484|242|242|100.00|100.00|
|LLaVA · Objects365|C→FP2|242|242|484|242|242|100.00|100.00|
|LLaVA · Objects365|C→Where|242|242|484|242|242|100.00|100.00|
|LLaVA · MSCOCO|C|248|248|496|248|248|100.00|100.00|
|LLaVA · MSCOCO|Neutral|248|248|496|248|248|100.00|100.00|
|LLaVA · MSCOCO|Where|248|248|496|248|248|100.00|100.00|
|LLaVA · MSCOCO|Find|248|248|496|248|248|100.00|100.00|
|LLaVA · MSCOCO|FP2|248|248|496|248|248|100.00|100.00|
|LLaVA · MSCOCO|Activity/attribute|248|248|496|248|248|100.00|100.00|
|LLaVA · MSCOCO|C→FP2|248|248|496|248|248|100.00|100.00|
|LLaVA · MSCOCO|C→Where|248|248|496|248|248|100.00|100.00|
|Qwen · POPE-derived|C|200|200|400|200|200|100.00|100.00|
|Qwen · POPE-derived|Neutral|200|200|359|197|162|98.50|81.00|
|Qwen · POPE-derived|Where|200|200|400|200|200|100.00|100.00|
|Qwen · POPE-derived|Find|200|198|313|196|117|98.00|58.50|
|Qwen · POPE-derived|FP2|200|200|355|199|156|99.50|78.00|
|Qwen · POPE-derived|Activity/attribute|200|200|400|200|200|100.00|100.00|
|Qwen · POPE-derived|C→FP2|200|200|355|199|156|99.50|78.00|
|Qwen · POPE-derived|C→Where|200|200|400|200|200|100.00|100.00|
|Qwen · Objects365|C|242|242|484|242|242|100.00|100.00|
|Qwen · Objects365|Neutral|242|242|478|241|237|99.59|97.93|
|Qwen · Objects365|Where|242|242|484|242|242|100.00|100.00|
|Qwen · Objects365|Find|242|235|376|233|143|96.28|59.09|
|Qwen · Objects365|FP2|242|242|463|240|223|99.17|92.15|
|Qwen · Objects365|Activity/attribute|242|242|481|241|240|99.59|99.17|
|Qwen · Objects365|C→FP2|242|242|463|240|223|99.17|92.15|
|Qwen · Objects365|C→Where|242|242|484|242|242|100.00|100.00|
|Qwen · MSCOCO|C|248|248|496|248|248|100.00|100.00|
|Qwen · MSCOCO|Neutral|248|247|447|247|200|99.60|80.65|
|Qwen · MSCOCO|Where|248|248|495|247|248|99.60|100.00|
|Qwen · MSCOCO|Find|248|247|376|246|130|99.19|52.42|
|Qwen · MSCOCO|FP2|248|248|466|247|219|99.60|88.31|
|Qwen · MSCOCO|Activity/attribute|248|248|493|248|245|100.00|98.79|
|Qwen · MSCOCO|C→FP2|248|248|466|247|219|99.60|88.31|
|Qwen · MSCOCO|C→Where|248|248|495|247|248|99.60|100.00|
|OneVision · POPE-derived|C|200|200|396|199|197|99.50|98.50|
|OneVision · POPE-derived|Neutral|200|200|400|200|200|100.00|100.00|
|OneVision · POPE-derived|Where|200|200|399|199|200|99.50|100.00|
|OneVision · POPE-derived|Find|200|200|398|198|200|99.00|100.00|
|OneVision · POPE-derived|FP2|200|200|400|200|200|100.00|100.00|
|OneVision · POPE-derived|Activity/attribute|200|200|399|199|200|99.50|100.00|
|OneVision · POPE-derived|C→FP2|200|200|396|199|197|99.50|98.50|
|OneVision · POPE-derived|C→Where|200|200|395|198|197|99.00|98.50|
|OneVision · Objects365|C|242|242|481|240|241|99.17|99.59|
|OneVision · Objects365|Neutral|242|242|482|241|241|99.59|99.59|
|OneVision · Objects365|Where|242|242|484|242|242|100.00|100.00|
|OneVision · Objects365|Find|242|241|474|235|239|97.11|98.76|
|OneVision · Objects365|FP2|242|242|483|242|241|100.00|99.59|
|OneVision · Objects365|Activity/attribute|242|242|478|238|240|98.35|99.17|
|OneVision · Objects365|C→FP2|242|242|480|240|240|99.17|99.17|
|OneVision · Objects365|C→Where|242|242|481|240|241|99.17|99.59|
|OneVision · MSCOCO|C|248|248|495|247|248|99.60|100.00|
|OneVision · MSCOCO|Neutral|248|248|496|248|248|100.00|100.00|
|OneVision · MSCOCO|Where|248|248|496|248|248|100.00|100.00|
|OneVision · MSCOCO|Find|248|248|484|236|248|95.16|100.00|
|OneVision · MSCOCO|FP2|248|248|496|248|248|100.00|100.00|
|OneVision · MSCOCO|Activity/attribute|248|248|494|247|247|99.60|99.60|
|OneVision · MSCOCO|C→FP2|248|248|495|247|248|99.60|100.00|
|OneVision · MSCOCO|C→Where|248|248|495|247|248|99.60|100.00|

Matched AUROCs on the intersection for each contrast. Each entry is **C → second prompt**.

|Model · source|Prompts|InsLen|CLS|LSS|GLSIM|SVAR|GenericCAFe|V1|V2|
|---|---|---|---|---|---|---|---|---|---|
|LLaVA · POPE-derived|C→Where|60.69 → 66.63|84.45 → 84.82|88.72 → 86.24|83.12 → 61.18|73.00 → 57.24|81.79 → 81.79|87.80 → 85.11|90.73 → 88.52|
|LLaVA · POPE-derived|C→FP2|60.69 → 51.06|84.45 → 79.58|88.72 → 87.70|83.12 → 74.12|73.00 → 59.74|81.79 → 81.79|87.80 → 84.07|90.73 → 89.49|
|LLaVA · Objects365|C→Where|68.33 → 67.10|70.66 → 70.64|70.28 → 71.75|65.84 → 62.20|60.53 → 58.09|67.04 → 67.04|72.39 → 72.02|71.54 → 72.98|
|LLaVA · Objects365|C→FP2|68.33 → 46.25|70.66 → 58.19|70.28 → 71.04|65.84 → 62.41|60.53 → 55.28|67.04 → 66.80|72.39 → 71.35|71.54 → 72.25|
|LLaVA · MSCOCO|C→Where|74.26 → 79.94|84.90 → 84.28|86.59 → 85.18|81.88 → 64.20|61.66 → 58.83|85.83 → 85.81|90.97 → 89.42|89.75 → 88.89|
|LLaVA · MSCOCO|C→FP2|74.26 → 37.38|84.90 → 65.32|86.59 → 85.26|81.88 → 76.21|61.66 → 56.73|85.83 → 85.82|90.97 → 89.45|89.75 → 88.80|
|Qwen · POPE-derived|C→Where|53.56 → 45.15|53.15 → 44.16|42.92 → 46.17|64.54 → 43.41|89.96 → 88.13|85.40 → 84.95|84.99 → 84.70|85.25 → 84.82|
|Qwen · POPE-derived|C→FP2|53.59 → 33.21|53.32 → 33.12|42.93 → 48.78|64.32 → 51.94|88.29 → 65.67|85.41 → 76.75|84.96 → 76.01|85.27 → 76.65|
|Qwen · Objects365|C→Where|59.13 → 54.91|58.19 → 54.50|35.24 → 40.05|65.85 → 56.58|75.47 → 86.39|72.99 → 72.91|71.27 → 71.55|72.62 → 72.63|
|Qwen · Objects365|C→FP2|59.27 → 41.46|58.34 → 41.09|35.84 → 38.82|65.27 → 61.73|74.96 → 78.02|72.89 → 68.76|71.22 → 67.63|72.54 → 68.47|
|Qwen · MSCOCO|C→Where|70.69 → 67.11|70.14 → 66.16|37.09 → 39.51|73.94 → 58.22|89.96 → 91.54|87.26 → 87.56|86.62 → 86.92|87.13 → 87.47|
|Qwen · MSCOCO|C→FP2|70.98 → 34.14|70.46 → 33.21|37.49 → 42.21|73.11 → 54.92|89.21 → 67.10|86.85 → 78.42|86.18 → 77.79|86.72 → 78.34|
|OneVision · POPE-derived|C→Where|89.79 → 85.84|90.38 → 91.54|88.84 → 91.03|91.60 → 94.97|75.68 → 87.60|91.18 → 91.20|92.60 → 92.40|93.25 → 93.60|
|OneVision · POPE-derived|C→FP2|89.83 → 82.29|90.36 → 86.32|88.71 → 84.50|91.52 → 92.44|75.69 → 77.81|91.07 → 91.08|92.58 → 91.86|93.12 → 91.07|
|OneVision · Objects365|C→Where|72.44 → 73.74|75.75 → 77.83|74.48 → 76.87|75.35 → 78.79|65.30 → 63.57|64.57 → 64.38|68.72 → 68.63|74.74 → 76.32|
|OneVision · Objects365|C→FP2|72.43 → 72.35|75.71 → 75.58|74.43 → 73.32|75.29 → 74.74|65.28 → 60.14|64.72 → 64.54|68.82 → 67.41|74.79 → 73.80|
|OneVision · MSCOCO|C→Where|89.78 → 91.51|89.36 → 93.39|86.47 → 91.99|89.00 → 95.38|68.52 → 82.85|87.55 → 87.94|91.24 → 91.32|92.81 → 94.05|
|OneVision · MSCOCO|C→FP2|89.78 → 79.10|89.36 → 86.55|86.47 → 87.64|89.00 → 92.43|68.52 → 74.44|87.55 → 87.93|91.24 → 90.72|92.81 → 92.36|

Changes from C in pp with 95% intervals. Negative means the score separates the two classes less well. ΔG subtracts the LSS change from the InsLen change.

|Model · source|Change|InsLen|CLS|LSS|GLSIM|SVAR|GenericCAFe|V1|V2|ΔG|
|---|---|---|---|---|---|---|---|---|---|---|
|Macro|C→Where|−0.75 [−1.97, +0.53]|−1.07 [−2.10, +0.04]|+2.02 [+1.36, +2.67]|−8.46 [−9.85, −7.19]|+1.57 [+0.12, +3.08]|0.00 [−0.19, +0.20]|−0.50 [−0.76, −0.23]|+0.16 [−0.19, +0.53]|−2.77 [−4.18, −1.42]|
|Macro|C→FP2|−17.99 [−19.79, −16.06]|−13.18 [−14.78, −11.47]|+0.87 [+0.02, +1.67]|−5.38 [−6.48, −4.29]|−6.91 [−8.77, −4.96]|−2.36 [−2.98, −1.71]|−3.32 [−4.03, −2.60]|−2.89 [−3.65, −2.17]|−18.86 [−20.86, −16.86]|
|LLaVA · POPE-derived|C→Where|+5.94 [+3.14, +9.10]|+0.36 [−1.25, +2.18]|−2.48 [−3.85, −1.12]|−21.94 [−26.30, −17.97]|−15.76 [−19.23, −12.09]|0.00 [0.00, 0.00]|−2.69 [−3.63, −1.80]|−2.20 [−3.35, −1.12]|+8.42 [+5.59, +11.69]|
|LLaVA · POPE-derived|C→FP2|−9.63 [−14.96, −4.35]|−4.88 [−7.95, −1.84]|−1.02 [−2.39, +0.32]|−9.00 [−12.59, −5.65]|−13.25 [−17.07, −9.14]|0.00 [0.00, 0.00]|−3.73 [−4.96, −2.57]|−1.23 [−2.37, −0.19]|−8.61 [−13.92, −3.31]|
|LLaVA · Objects365|C→Where|−1.23 [−3.50, +0.90]|−0.02 [−1.59, +1.62]|+1.47 [+0.23, +2.74]|−3.63 [−5.95, −1.37]|−2.44 [−5.63, +1.02]|0.00 [0.00, 0.00]|−0.36 [−1.50, +0.76]|+1.44 [+0.30, +2.62]|−2.70 [−5.02, −0.39]|
|LLaVA · Objects365|C→FP2|−22.09 [−27.30, −16.94]|−12.48 [−16.68, −8.30]|+0.76 [−0.72, +2.19]|−3.43 [−5.83, −1.11]|−5.24 [−8.58, −1.83]|−0.24 [−0.77, 0.00]|−1.03 [−2.48, +0.37]|+0.71 [−0.62, +2.06]|−22.85 [−27.73, −17.78]|
|LLaVA · MSCOCO|C→Where|+5.68 [+3.28, +8.19]|−0.62 [−1.96, +0.74]|−1.41 [−2.42, −0.43]|−17.68 [−21.28, −14.39]|−2.83 [−5.70, +0.11]|−0.01 [−0.04, 0.00]|−1.55 [−2.26, −0.90]|−0.86 [−1.64, −0.13]|+7.09 [+4.52, +9.80]|
|LLaVA · MSCOCO|C→FP2|−36.88 [−41.11, −32.51]|−19.57 [−23.43, −15.73]|−1.33 [−2.61, −0.05]|−5.67 [−8.58, −2.71]|−4.93 [−8.68, −1.19]|0.00 [−0.01, 0.00]|−1.53 [−2.44, −0.67]|−0.95 [−1.95, +0.04]|−35.55 [−39.74, −31.28]|
|Qwen · POPE-derived|C→Where|−8.41 [−13.18, −3.49]|−8.99 [−13.86, −4.03]|+3.25 [+0.74, +5.72]|−21.12 [−25.63, −16.79]|−1.83 [−5.59, +1.92]|−0.45 [−1.10, +0.14]|−0.30 [−0.91, +0.29]|−0.43 [−1.06, +0.17]|−11.66 [−16.93, −6.27]|
|Qwen · POPE-derived|C→FP2|−20.37 [−26.69, −13.70]|−20.20 [−26.61, −13.47]|+5.85 [+1.99, +9.82]|−12.38 [−16.81, −7.63]|−22.62 [−28.64, −16.44]|−8.66 [−12.58, −4.84]|−8.95 [−12.84, −4.99]|−8.62 [−12.52, −4.80]|−26.22 [−34.53, −17.92]|
|Qwen · Objects365|C→Where|−4.22 [−9.37, +0.51]|−3.70 [−8.88, +1.20]|+4.81 [+2.33, +7.38]|−9.27 [−13.14, −5.43]|+10.92 [+6.64, +15.27]|−0.09 [−1.20, +1.12]|+0.28 [−0.75, +1.45]|+0.01 [−1.09, +1.22]|−9.03 [−14.63, −3.87]|
|Qwen · Objects365|C→FP2|−17.81 [−23.63, −12.21]|−17.25 [−23.15, −11.54]|+2.98 [+0.23, +5.84]|−3.54 [−6.87, −0.15]|+3.06 [−1.44, +7.87]|−4.13 [−7.01, −1.47]|−3.59 [−6.31, −0.98]|−4.06 [−6.93, −1.38]|−20.79 [−27.06, −14.55]|
|Qwen · MSCOCO|C→Where|−3.58 [−8.05, +0.79]|−3.98 [−8.65, +0.51]|+2.42 [+0.06, +4.83]|−15.71 [−20.83, −10.48]|+1.58 [−1.47, +4.52]|+0.31 [−0.65, +1.39]|+0.30 [−0.66, +1.26]|+0.34 [−0.60, +1.40]|−6.00 [−11.22, −0.88]|
|Qwen · MSCOCO|C→FP2|−36.84 [−42.23, −31.44]|−37.25 [−42.64, −31.75]|+4.72 [+1.50, +7.77]|−18.19 [−22.93, −13.83]|−22.11 [−27.07, −17.48]|−8.42 [−11.66, −5.23]|−8.39 [−11.63, −5.27]|−8.38 [−11.66, −5.21]|−41.56 [−47.95, −35.10]|
|OneVision · POPE-derived|C→Where|−3.95 [−6.96, −1.04]|+1.16 [−0.68, +3.08]|+2.19 [+0.26, +4.12]|+3.37 [+1.75, +5.24]|+11.92 [+7.41, +16.52]|+0.02 [−0.02, +0.10]|−0.20 [−0.47, +0.06]|+0.35 [−0.54, +1.30]|−6.14 [−9.91, −2.54]|
|OneVision · POPE-derived|C→FP2|−7.54 [−11.12, −4.07]|−4.04 [−6.73, −1.16]|−4.20 [−6.70, −1.72]|+0.92 [−0.71, +2.62]|+2.12 [−2.68, +6.85]|+0.01 [−0.06, +0.09]|−0.72 [−1.15, −0.37]|−2.05 [−3.39, −0.84]|−3.34 [−7.18, +0.55]|
|OneVision · Objects365|C→Where|+1.30 [−1.57, +4.48]|+2.09 [−0.27, +4.42]|+2.40 [+0.56, +4.50]|+3.45 [+1.29, +5.78]|−1.73 [−5.97, +3.09]|−0.19 [−1.23, +0.88]|−0.09 [−1.14, +1.08]|+1.58 [+0.05, +3.20]|−1.10 [−4.38, +2.29]|
|OneVision · Objects365|C→FP2|−0.09 [−3.77, +3.45]|−0.13 [−3.25, +2.81]|−1.11 [−3.58, +1.31]|−0.55 [−2.92, +1.83]|−5.14 [−9.33, −0.53]|−0.18 [−1.23, +0.88]|−1.42 [−2.52, −0.20]|−0.99 [−2.84, +0.79]|+1.02 [−2.93, +5.20]|
|OneVision · MSCOCO|C→Where|+1.73 [−0.31, +3.93]|+4.04 [+2.20, +5.83]|+5.52 [+3.43, +7.64]|+6.38 [+4.44, +8.46]|+14.33 [+9.83, +18.98]|+0.40 [−0.20, +1.18]|+0.08 [−0.74, +1.18]|+1.25 [+0.02, +2.42]|−3.79 [−6.63, −0.87]|
|OneVision · MSCOCO|C→FP2|−10.69 [−14.13, −7.40]|−2.81 [−5.39, −0.31]|+1.16 [−1.26, +3.52]|+3.43 [+1.49, +5.58]|+5.92 [+1.75, +10.32]|+0.39 [−0.21, +1.16]|−0.51 [−1.44, +0.59]|−0.45 [−1.93, +0.90]|−11.85 [−15.76, −8.14]|

</details>

<details><summary>Earlier subset · Reused images · natural answers · 690 images · V2 minus each alternative in AUROC points, 95% intervals</summary>

|Model · source|View|vs InsLen|vs CLS|vs LSS|vs GLSIM|vs SVAR|vs GenericCAFe|vs V1|
|---|---|---|---|---|---|---|---|---|
|Macro|C|+13.25 [+11.46, +14.94]|+9.00 [+7.56, +10.30]|+16.34 [+14.97, +17.73]|+7.42 [+6.10, +8.59]|+10.84 [+8.99, +12.61]|+3.80 [+2.84, +4.89]|+1.23 [+0.56, +1.98]|
|Macro|Neutral|+17.17 [+15.42, +18.87]|+8.91 [+7.61, +10.17]|+14.87 [+13.54, +16.19]|+1.00 [−0.14, +2.08]|+2.76 [+1.31, +4.30]|+5.33 [+4.35, +6.44]|+2.19 [+1.51, +2.94]|
|Macro|Where|+14.18 [+12.47, +15.73]|+10.24 [+8.97, +11.44]|+14.52 [+13.20, +15.86]|+16.06 [+14.32, +17.79]|+9.42 [+8.00, +10.78]|+3.96 [+3.05, +4.94]|+1.90 [+1.21, +2.66]|
|Macro|Find|+19.93 [+18.06, +21.67]|+11.88 [+10.53, +13.22]|+7.34 [+5.83, +8.90]|+8.35 [+6.72, +9.92]|+15.80 [+14.24, +17.35]|+4.08 [+3.17, +5.10]|+1.63 [+0.92, +2.42]|
|Macro|FP2|+28.27 [+26.30, +30.09]|+19.17 [+17.61, +20.67]|+12.46 [+11.02, +13.89]|+10.05 [+8.52, +11.47]|+15.08 [+13.49, +16.58]|+3.24 [+2.38, +4.22]|+1.64 [+0.90, +2.43]|
|Macro|Activity/attribute|+7.68 [+5.94, +9.32]|+5.54 [+4.34, +6.75]|+14.80 [+13.47, +16.14]|+15.27 [+13.66, +16.76]|+11.76 [+10.26, +13.33]|+2.78 [+1.84, +3.83]|+1.02 [+0.30, +1.80]|
|Macro|Mean|+16.75 [+15.35, +18.03]|+10.79 [+9.77, +11.74]|+13.39 [+12.17, +14.62]|+9.69 [+8.44, +10.86]|+10.95 [+9.76, +12.15]|+3.86 [+2.96, +4.86]|+1.60 [+0.93, +2.35]|
|Macro|Worst|+27.20 [+25.19, +29.16]|+16.57 [+15.16, +18.11]|+12.32 [+10.87, +13.90]|+13.00 [+11.25, +14.83]|+22.09 [+20.48, +23.80]|+2.76 [+1.80, +3.77]|+0.90 [+0.11, +1.73]|
|LLaVA · POPE-derived|C|+30.04 [+25.32, +34.94]|+6.27 [+4.45, +8.20]|+2.01 [+1.09, +2.98]|+7.61 [+4.89, +10.32]|+17.73 [+14.08, +21.20]|+8.94 [+5.54, +12.59]|+2.92 [+0.68, +5.20]|
|LLaVA · POPE-derived|Neutral|+25.51 [+21.45, +29.91]|+4.03 [+2.73, +5.38]|+1.93 [+1.15, +2.81]|+4.47 [+2.21, +6.81]|+10.01 [+6.83, +13.16]|+8.50 [+5.09, +12.29]|+2.78 [+0.49, +5.15]|
|LLaVA · POPE-derived|Where|+21.89 [+17.41, +26.42]|+3.71 [+2.06, +5.37]|+2.28 [+1.26, +3.32]|+27.35 [+22.94, +31.80]|+31.29 [+27.89, +34.10]|+6.74 [+3.34, +10.29]|+3.41 [+0.82, +6.07]|
|LLaVA · POPE-derived|Find|+45.92 [+40.54, +51.08]|+10.18 [+7.52, +12.82]|+2.00 [+1.11, +2.95]|+17.73 [+14.06, +21.68]|+29.86 [+26.10, +33.23]|+7.20 [+3.90, +10.71]|+3.28 [+0.83, +5.88]|
|LLaVA · POPE-derived|FP2|+38.43 [+33.20, +43.79]|+9.92 [+7.22, +12.79]|+1.79 [+0.85, +2.75]|+15.37 [+11.78, +19.17]|+29.75 [+26.44, +32.67]|+7.70 [+4.50, +11.10]|+5.42 [+2.76, +8.27]|
|LLaVA · POPE-derived|Activity/attribute|+19.58 [+14.45, +24.98]|+3.31 [+1.67, +5.00]|+3.40 [+2.24, +4.69]|+21.31 [+16.82, +25.91]|+31.84 [+28.33, +35.11]|+4.42 [+0.55, +8.29]|+2.49 [−0.56, +5.60]|
|LLaVA · POPE-derived|Mean|+30.23 [+26.25, +34.27]|+6.24 [+4.59, +7.94]|+2.24 [+1.32, +3.18]|+15.64 [+13.01, +18.56]|+25.08 [+22.37, +27.50]|+7.25 [+3.94, +10.81]|+3.38 [+0.93, +5.91]|
|LLaVA · POPE-derived|Worst|+43.11 [+37.84, +48.23]|+7.37 [+4.90, +10.21]|+3.40 [+2.24, +4.69]|+25.00 [+20.16, +29.79]|+31.84 [+28.37, +35.11]|+4.42 [+0.55, +8.29]|+2.49 [−0.56, +5.73]|
|LLaVA · Objects365|C|+3.21 [−1.00, +7.42]|+0.88 [−1.10, +2.96]|+1.26 [+0.31, +2.21]|+5.71 [+2.13, +9.43]|+11.01 [+6.36, +15.79]|+4.50 [−0.03, +9.11]|−0.84 [−3.59, +1.88]|
|LLaVA · Objects365|Neutral|+7.41 [+3.27, +11.43]|+1.98 [+0.27, +3.78]|+1.28 [+0.36, +2.26]|+4.07 [+0.90, +7.27]|+9.48 [+5.05, +14.05]|+5.60 [+1.14, +10.11]|−0.57 [−3.38, +2.17]|
|LLaVA · Objects365|Where|+5.88 [+1.65, +10.12]|+2.34 [+0.32, +4.41]|+1.24 [+0.17, +2.30]|+10.78 [+7.03, +14.75]|+14.89 [+10.57, +19.25]|+5.94 [+1.59, +10.44]|+0.96 [−2.29, +4.15]|
|LLaVA · Objects365|Find|+16.11 [+11.28, +21.18]|+6.06 [+3.64, +8.45]|+1.30 [+0.32, +2.36]|+8.82 [+5.64, +11.93]|+16.02 [+11.56, +20.19]|+6.54 [+1.94, +11.00]|+0.97 [−2.38, +4.16]|
|LLaVA · Objects365|FP2|+26.01 [+20.50, +31.58]|+14.06 [+10.63, +17.70]|+1.21 [+0.17, +2.32]|+9.85 [+6.13, +13.65]|+16.97 [+12.35, +21.57]|+5.45 [+1.02, +9.80]|+0.90 [−2.63, +4.40]|
|LLaVA · Objects365|Activity/attribute|−1.31 [−5.60, +2.95]|−0.63 [−2.50, +1.23]|+1.61 [+0.66, +2.60]|+7.89 [+4.57, +11.18]|+17.79 [+13.37, +22.23]|+3.62 [−0.84, +8.24]|−0.89 [−4.17, +2.40]|
|LLaVA · Objects365|Mean|+9.55 [+5.68, +13.50]|+4.12 [+2.38, +5.92]|+1.32 [+0.37, +2.24]|+7.85 [+4.74, +10.99]|+14.36 [+10.43, +18.16]|+5.27 [+0.88, +9.69]|+0.09 [−3.07, +3.14]|
|LLaVA · Objects365|Worst|+24.42 [+18.76, +30.17]|+12.48 [+8.61, +16.49]|+1.61 [+0.64, +2.60]|+8.46 [+5.58, +12.58]|+17.79 [+13.26, +22.23]|+3.87 [−0.79, +8.46]|−0.69 [−4.00, +3.14]|
|LLaVA · MSCOCO|C|+15.49 [+11.76, +19.29]|+4.85 [+3.22, +6.47]|+3.16 [+2.15, +4.19]|+7.87 [+4.90, +10.66]|+28.09 [+24.33, +31.74]|+3.93 [+0.92, +7.11]|−1.22 [−3.03, +0.48]|
|LLaVA · MSCOCO|Neutral|+20.63 [+16.69, +24.90]|+4.29 [+2.98, +5.60]|+2.47 [+1.65, +3.36]|+4.43 [+2.07, +6.77]|+17.54 [+13.71, +21.51]|+5.17 [+2.08, +8.46]|−0.85 [−2.68, +0.88]|
|LLaVA · MSCOCO|Where|+8.94 [+5.73, +11.98]|+4.61 [+3.04, +6.05]|+3.71 [+2.53, +4.89]|+24.68 [+20.15, +29.09]|+30.05 [+26.72, +33.01]|+3.07 [−0.04, +6.23]|−0.54 [−2.64, +1.47]|
|LLaVA · MSCOCO|Find|+34.62 [+29.37, +39.97]|+8.49 [+6.22, +10.83]|+2.51 [+1.53, +3.55]|+12.70 [+9.47, +16.03]|+24.82 [+21.48, +28.08]|+4.93 [+2.12, +7.79]|+0.24 [−1.53, +2.01]|
|LLaVA · MSCOCO|FP2|+51.42 [+46.69, +56.15]|+23.48 [+20.12, +26.76]|+3.54 [+2.36, +4.71]|+12.59 [+9.33, +16.02]|+32.07 [+28.33, +35.67]|+2.98 [−0.02, +6.01]|−0.65 [−2.84, +1.47]|
|LLaVA · MSCOCO|Activity/attribute|+6.54 [+3.48, +9.65]|+2.01 [+0.82, +3.19]|+3.91 [+2.83, +5.03]|+18.20 [+14.27, +21.97]|+30.30 [+26.81, +33.64]|+2.43 [−0.81, +5.69]|−1.58 [−3.61, +0.32]|
|LLaVA · MSCOCO|Mean|+22.94 [+19.60, +26.10]|+7.95 [+6.56, +9.37]|+3.22 [+2.22, +4.24]|+13.41 [+10.60, +16.16]|+27.15 [+24.25, +29.82]|+3.75 [+0.71, +6.80]|−0.77 [−2.61, +1.02]|
|LLaVA · MSCOCO|Worst|+50.93 [+46.07, +55.28]|+22.99 [+19.42, +26.43]|+3.91 [+2.77, +5.04]|+24.11 [+19.38, +28.61]|+31.58 [+27.98, +35.31]|+2.50 [−0.76, +5.64]|−1.11 [−3.37, +1.16]|
|Qwen · POPE-derived|C|+31.69 [+25.37, +37.82]|+32.10 [+25.62, +38.20]|+42.33 [+36.10, +48.53]|+20.71 [+14.99, +26.15]|−4.71 [−8.91, −0.33]|−0.15 [−0.28, −0.04]|+0.26 [−0.20, +0.73]|
|Qwen · POPE-derived|Neutral|+30.75 [+24.42, +36.79]|+30.96 [+24.57, +37.18]|+41.98 [+35.37, +48.66]|+5.18 [−0.26, +10.57]|−5.83 [−10.09, −1.28]|−0.12 [−0.27, +0.01]|+0.35 [−0.12, +0.87]|
|Qwen · POPE-derived|Where|+39.67 [+34.18, +45.06]|+40.66 [+35.17, +46.17]|+38.65 [+32.32, +44.79]|+41.41 [+34.54, +47.81]|−3.31 [−7.61, +1.21]|−0.13 [−0.27, −0.01]|+0.12 [−0.33, +0.63]|
|Qwen · POPE-derived|Find|+39.42 [+31.83, +46.85]|+39.89 [+32.15, +47.25]|+17.79 [+9.96, +25.26]|+20.11 [+10.87, +28.67]|+25.97 [+19.14, +33.23]|0.00 [−0.26, +0.27]|−0.20 [−1.02, +0.58]|
|Qwen · POPE-derived|FP2|+43.44 [+37.17, +49.25]|+43.53 [+37.40, +49.31]|+27.88 [+20.92, +35.10]|+24.71 [+17.37, +31.92]|+10.98 [+5.48, +16.39]|−0.10 [−0.30, +0.12]|+0.64 [+0.05, +1.25]|
|Qwen · POPE-derived|Activity/attribute|+24.07 [+18.91, +29.19]|+25.14 [+19.93, +30.29]|+38.56 [+32.19, +44.95]|+33.12 [+26.23, +39.41]|−0.11 [−4.84, +4.38]|−0.08 [−0.23, +0.05]|+0.16 [−0.29, +0.63]|
|Qwen · POPE-derived|Mean|+34.84 [+30.29, +38.99]|+35.38 [+30.85, +39.55]|+34.53 [+29.12, +40.22]|+24.21 [+18.42, +29.39]|+3.83 [+0.20, +7.56]|−0.10 [−0.22, +0.01]|+0.22 [−0.20, +0.67]|
|Qwen · POPE-derived|Worst|+39.42 [+33.95, +47.21]|+39.89 [+34.15, +47.58]|+29.40 [+22.32, +36.94]|+28.30 [+20.26, +35.91]|+25.97 [+19.14, +33.23]|0.00 [−0.26, +0.27]|−0.20 [−1.02, +0.61]|
|Qwen · Objects365|C|+13.49 [+7.95, +19.11]|+14.42 [+8.62, +20.17]|+37.38 [+31.17, +43.39]|+6.77 [+1.66, +11.60]|−2.85 [−8.43, +2.78]|−0.38 [−0.60, −0.19]|+1.35 [+0.74, +2.05]|
|Qwen · Objects365|Neutral|+16.58 [+10.88, +22.53]|+16.32 [+10.50, +22.25]|+38.21 [+31.91, +44.35]|−8.42 [−13.15, −3.68]|−7.67 [−12.89, −2.54]|−0.39 [−0.61, −0.19]|+1.39 [+0.74, +2.11]|
|Qwen · Objects365|Where|+17.72 [+12.25, +23.32]|+18.13 [+12.65, +23.78]|+32.58 [+26.50, +38.87]|+16.05 [+9.81, +22.23]|−13.76 [−18.35, −9.11]|−0.28 [−0.50, −0.09]|+1.08 [+0.44, +1.82]|
|Qwen · Objects365|Find|+12.64 [+7.15, +17.88]|+13.06 [+7.41, +18.63]|+10.20 [+2.06, +17.70]|−1.05 [−8.28, +5.89]|+9.87 [+3.92, +15.57]|−0.10 [−0.37, +0.18]|+0.68 [−0.06, +1.42]|
|Qwen · Objects365|FP2|+27.01 [+20.44, +33.46]|+27.38 [+20.72, +33.88]|+29.65 [+22.91, +36.31]|+6.75 [+0.80, +12.66]|−9.55 [−14.47, −4.72]|−0.29 [−0.51, −0.11]|+0.84 [+0.24, +1.50]|
|Qwen · Objects365|Activity/attribute|+5.98 [+1.26, +10.71]|+6.28 [+1.48, +11.14]|+32.37 [+25.96, +38.42]|+12.15 [+6.43, +18.08]|−9.19 [−14.20, −4.37]|−0.22 [−0.44, −0.03]|+1.26 [+0.63, +2.00]|
|Qwen · Objects365|Mean|+15.57 [+11.57, +19.68]|+15.93 [+11.85, +20.15]|+30.06 [+24.52, +35.71]|+5.37 [+0.45, +10.22]|−5.52 [−9.55, −1.63]|−0.28 [−0.46, −0.11]|+1.10 [+0.57, +1.69]|
|Qwen · Objects365|Worst|+17.45 [+11.08, +24.02]|+17.82 [+11.38, +24.45]|+24.83 [+18.01, +31.88]|+2.33 [−4.98, +9.78]|+9.87 [+3.92, +15.57]|−0.10 [−0.37, +0.18]|+0.68 [−0.06, +1.42]|
|Qwen · MSCOCO|C|+16.72 [+11.25, +21.42]|+17.26 [+11.83, +22.01]|+49.92 [+44.58, +55.00]|+13.30 [+9.14, +16.86]|−2.84 [−6.80, +0.67]|−0.13 [−0.25, −0.02]|+0.50 [+0.08, +0.96]|
|Qwen · MSCOCO|Neutral|+20.53 [+15.36, +25.12]|+20.03 [+14.84, +24.66]|+48.11 [+42.04, +53.53]|+0.02 [−3.72, +3.72]|−3.66 [−7.75, +0.23]|−0.09 [−0.22, +0.03]|+0.49 [+0.07, +0.97]|
|Qwen · MSCOCO|Where|+20.36 [+15.53, +25.10]|+21.31 [+16.40, +26.22]|+47.96 [+42.36, +53.17]|+29.24 [+22.82, +34.92]|−4.07 [−7.74, −0.77]|−0.10 [−0.22, +0.01]|+0.54 [+0.11, +1.04]|
|Qwen · MSCOCO|Find|+29.25 [+23.57, +34.84]|+28.97 [+23.06, +34.66]|+25.77 [+18.82, +33.78]|+17.99 [+11.56, +24.67]|+28.75 [+23.04, +34.62]|−0.04 [−0.23, +0.15]|−0.05 [−0.68, +0.59]|
|Qwen · MSCOCO|FP2|+44.21 [+39.05, +49.26]|+45.14 [+40.09, +50.18]|+36.13 [+29.77, +42.56]|+23.42 [+18.09, +28.75]|+11.25 [+6.82, +15.82]|−0.08 [−0.21, +0.05]|+0.55 [+0.12, +1.02]|
|Qwen · MSCOCO|Activity/attribute|+13.22 [+9.04, +17.40]|+13.65 [+9.39, +17.94]|+45.90 [+39.94, +51.34]|+35.49 [+30.24, +40.28]|+0.32 [−3.68, +4.22]|−0.08 [−0.21, +0.04]|+0.45 [+0.03, +0.92]|
|Qwen · MSCOCO|Mean|+24.05 [+20.48, +27.34]|+24.39 [+20.75, +27.74]|+42.30 [+37.20, +47.37]|+19.91 [+15.97, +23.69]|+4.96 [+1.80, +7.86]|−0.09 [−0.18, +0.01]|+0.41 [+0.06, +0.81]|
|Qwen · MSCOCO|Worst|+38.13 [+32.79, +43.72]|+39.06 [+33.70, +44.73]|+35.02 [+28.85, +41.91]|+20.72 [+15.37, +26.95]|+28.75 [+23.04, +34.62]|−0.04 [−0.23, +0.15]|−0.05 [−0.68, +0.59]|
|OneVision · POPE-derived|C|+3.29 [+0.70, +6.07]|+2.76 [+1.19, +4.38]|+4.42 [+2.75, +6.20]|+1.60 [−0.18, +3.38]|+17.43 [+12.89, +22.12]|+2.05 [+0.21, +4.01]|+0.54 [−1.08, +2.15]|
|OneVision · POPE-derived|Neutral|+5.23 [+2.63, +7.96]|+1.42 [+0.39, +2.53]|+1.51 [+0.56, +2.55]|+0.73 [−0.38, +1.79]|+3.75 [+1.40, +6.24]|+3.79 [+1.53, +6.25]|+1.61 [−0.19, +3.40]|
|OneVision · POPE-derived|Where|+7.85 [+4.63, +11.31]|+2.15 [+0.47, +3.78]|+2.74 [+1.30, +4.31]|−1.09 [−2.79, +0.43]|+6.03 [+3.31, +8.72]|+2.32 [+0.49, +4.36]|+1.13 [−0.50, +2.88]|
|OneVision · POPE-derived|Find|+2.35 [−0.48, +5.22]|+1.79 [+0.35, +3.33]|+3.21 [+1.99, +4.60]|−1.07 [−2.54, +0.33]|+0.46 [−1.95, +2.77]|+1.90 [+0.06, +3.85]|+0.68 [−0.89, +2.31]|
|OneVision · POPE-derived|FP2|+8.91 [+5.07, +12.81]|+4.95 [+2.73, +7.32]|+6.71 [+4.88, +8.68]|−1.12 [−2.81, +0.49]|+13.07 [+9.50, +16.35]|−0.12 [−2.06, +1.87]|−0.88 [−2.77, +0.93]|
|OneVision · POPE-derived|Activity/attribute|−1.40 [−3.59, +0.61]|+1.01 [−0.44, +2.52]|+4.17 [+2.57, +6.00]|+4.25 [+2.05, +6.62]|+17.17 [+12.44, +21.98]|+0.98 [−0.79, +2.75]|+0.01 [−1.62, +1.60]|
|OneVision · POPE-derived|Mean|+4.37 [+2.26, +6.53]|+2.35 [+1.14, +3.52]|+3.79 [+2.55, +5.09]|+0.55 [−0.82, +1.83]|+9.65 [+7.25, +11.88]|+1.82 [+0.04, +3.71]|+0.51 [−1.00, +2.11]|
|OneVision · POPE-derived|Worst|+8.91 [+5.13, +12.81]|+4.95 [+2.67, +7.32]|+6.71 [+4.82, +8.68]|+3.14 [+0.41, +5.88]|+16.07 [+12.88, +21.43]|−0.08 [−1.96, +1.90]|−0.88 [−2.77, +0.91]|
|OneVision · Objects365|C|+2.30 [−1.12, +5.88]|−1.01 [−3.38, +1.41]|+0.26 [−2.36, +3.07]|−0.61 [−3.43, +2.15]|+9.44 [+4.16, +14.61]|+10.17 [+6.88, +13.51]|+6.02 [+3.28, +8.83]|
|OneVision · Objects365|Neutral|+16.56 [+12.64, +20.42]|+0.69 [−1.35, +2.73]|−1.91 [−3.54, −0.27]|−1.96 [−3.65, −0.36]|−0.96 [−4.46, +2.62]|+16.62 [+13.03, +20.56]|+10.72 [+7.87, +13.63]|
|OneVision · Objects365|Where|+2.80 [−0.49, +6.36]|−1.42 [−3.48, +0.58]|−0.51 [−2.75, +1.84]|−2.47 [−4.86, −0.11]|+12.52 [+9.16, +15.71]|+11.86 [+8.53, +15.29]|+7.64 [+4.84, +10.55]|
|OneVision · Objects365|Find|−2.96 [−6.65, +0.79]|−2.82 [−5.01, −0.63]|+0.09 [−1.97, +2.27]|−0.19 [−2.98, +2.40]|+4.73 [+0.99, +8.38]|+10.05 [+6.34, +13.75]|+6.42 [+3.30, +9.52]|
|OneVision · Objects365|FP2|+1.76 [−2.44, +5.95]|−1.72 [−4.36, +0.89]|+0.49 [−1.67, +2.76]|−0.97 [−3.24, +1.30]|+13.41 [+9.61, +16.89]|+9.14 [+5.73, +12.82]|+6.32 [+3.23, +9.42]|
|OneVision · Objects365|Activity/attribute|+1.95 [−1.89, +5.75]|−1.17 [−3.14, +0.78]|−0.20 [−2.38, +2.09]|+1.31 [−1.09, +4.00]|+4.68 [+0.69, +8.66]|+9.03 [+5.53, +12.68]|+5.50 [+2.63, +8.45]|
|OneVision · Objects365|Mean|+3.73 [+0.97, +6.42]|−1.24 [−2.95, +0.47]|−0.30 [−2.35, +1.82]|−0.82 [−2.77, +1.04]|+7.30 [+4.38, +10.23]|+11.15 [+7.92, +14.46]|+7.10 [+4.34, +9.90]|
|OneVision · Objects365|Worst|+9.26 [+4.11, +13.32]|−1.17 [−3.06, +1.12]|+0.26 [−1.91, +2.76]|+1.31 [−1.50, +3.83]|+13.18 [+9.23, +16.39]|+9.32 [+5.89, +12.91]|+6.10 [+2.94, +8.95]|
|OneVision · MSCOCO|C|+3.03 [+1.13, +5.22]|+3.45 [+1.90, +5.10]|+6.34 [+4.22, +8.41]|+3.81 [+1.86, +5.92]|+24.29 [+19.97, +28.34]|+5.26 [+2.67, +8.12]|+1.57 [−0.22, +3.61]|
|OneVision · MSCOCO|Neutral|+11.35 [+8.55, +14.51]|+0.45 [−0.41, +1.34]|+0.25 [−0.61, +1.18]|+0.51 [−0.17, +1.29]|+2.19 [+0.35, +4.05]|+8.88 [+6.34, +11.67]|+3.77 [+2.16, +5.61]|
|OneVision · MSCOCO|Where|+2.46 [+0.23, +4.87]|+0.64 [−0.45, +1.78]|+2.03 [+0.64, +3.36]|−1.40 [−2.73, −0.16]|+11.16 [+8.53, +13.83]|+6.18 [+3.98, +8.73]|+2.71 [+1.09, +4.62]|
|OneVision · MSCOCO|Find|+2.03 [−0.24, +4.51]|+1.27 [+0.03, +2.62]|+3.16 [+1.55, +4.72]|+0.09 [−1.29, +1.40]|+1.76 [−0.46, +4.07]|+6.20 [+3.71, +8.93]|+2.63 [+0.83, +4.63]|
|OneVision · MSCOCO|FP2|+13.21 [+9.42, +17.05]|+5.77 [+3.85, +7.67]|+4.70 [+3.04, +6.39]|−0.13 [−1.54, +1.26]|+17.81 [+15.00, +20.68]|+4.47 [+2.07, +7.10]|+1.58 [−0.35, +3.72]|
|OneVision · MSCOCO|Activity/attribute|+0.44 [−1.72, +2.63]|+0.28 [−1.07, +1.63]|+3.52 [+1.89, +5.12]|+3.71 [+1.62, +5.85]|+13.07 [+9.36, +16.95]|+4.96 [+2.55, +7.60]|+1.82 [−0.02, +3.75]|
|OneVision · MSCOCO|Mean|+5.42 [+3.81, +7.31]|+1.98 [+1.01, +3.01]|+3.33 [+1.98, +4.66]|+1.10 [−0.11, +2.29]|+11.71 [+9.87, +13.48]|+5.99 [+3.65, +8.58]|+2.35 [+0.77, +4.18]|
|OneVision · MSCOCO|Worst|+13.21 [+9.18, +16.62]|+5.77 [+3.44, +7.57]|+5.78 [+3.51, +8.01]|+3.67 [+1.64, +5.85]|+23.73 [+18.61, +27.89]|+4.91 [+2.39, +7.61]|+1.78 [−0.24, +3.66]|

</details>

<details><summary>Early 946-image check · all-six retention and AUROC on those same pairs</summary>

The early check restricted fixed answers to the natural subset. Its common-pair means and minima are descriptive.

|Cohort|Model · source|Eligible pairs|Common pairs|Present|Absent|
|---|---|---|---|---|---|
|New 256|OneVision · MSCOCO|512|488|235|253|
|New 256|LLaVA · MSCOCO|512|512|256|256|
|New 256|Qwen · MSCOCO|512|363|250|113|
|Reused 690|OneVision · MSCOCO|496|481|234|247|
|Reused 690|OneVision · Objects365|484|462|228|234|
|Reused 690|OneVision · POPE-derived|400|392|195|197|
|Reused 690|LLaVA · MSCOCO|496|496|248|248|
|Reused 690|LLaVA · Objects365|484|483|242|241|
|Reused 690|LLaVA · POPE-derived|400|400|200|200|
|Reused 690|Qwen · MSCOCO|496|350|244|106|
|Reused 690|Qwen · Objects365|484|367|231|136|
|Reused 690|Qwen · POPE-derived|400|282|193|89|

|Cohort|Model · source|Mode|View|InsLen|CLS|LSS|GLSIM|SVAR|GenericCAFe|V1|V2|
|---|---|---|---|---|---|---|---|---|---|---|---|
|New 256|Macro|Fixed|Mean|75.60|80.19|68.36|73.11|70.78|87.00|88.80|88.89|
|New 256|Macro|Fixed|Worst|55.79|65.10|66.64|66.71|64.65|87.00|88.53|88.22|
|New 256|Macro|Natural|Mean|73.95|78.96|70.49|76.75|73.66|86.04|88.07|88.65|
|New 256|Macro|Natural|Worst|52.77|63.62|66.62|67.09|57.58|82.57|84.18|84.42|
|New 256|OneVision · MSCOCO|Fixed|Mean|85.60|88.54|86.68|88.93|77.16|86.48|89.33|91.20|
|New 256|OneVision · MSCOCO|Fixed|Worst|78.51|84.11|85.24|86.23|73.49|86.48|89.18|90.51|
|New 256|OneVision · MSCOCO|Natural|Mean|86.11|89.11|87.42|89.96|81.48|86.45|89.39|91.44|
|New 256|OneVision · MSCOCO|Natural|Worst|76.23|82.51|83.59|86.00|73.05|86.22|88.71|89.74|
|New 256|LLaVA · MSCOCO|Fixed|Mean|68.42|79.80|82.82|70.16|63.18|85.82|88.84|86.93|
|New 256|LLaVA · MSCOCO|Fixed|Worst|44.97|69.28|81.21|62.75|51.62|85.82|88.26|85.66|
|New 256|LLaVA · MSCOCO|Natural|Mean|69.27|81.89|85.34|74.50|62.43|85.77|89.32|88.73|
|New 256|LLaVA · MSCOCO|Natural|Worst|40.67|67.50|83.82|64.29|57.75|85.77|88.35|87.91|
|New 256|Qwen · MSCOCO|Fixed|Mean|72.79|72.24|35.56|60.24|72.02|88.71|88.24|88.52|
|New 256|Qwen · MSCOCO|Fixed|Worst|43.90|41.93|33.46|51.16|68.85|88.71|88.16|88.48|
|New 256|Qwen · MSCOCO|Natural|Mean|66.48|65.88|38.71|65.81|77.07|85.92|85.50|85.78|
|New 256|Qwen · MSCOCO|Natural|Worst|41.42|40.84|32.46|50.96|41.94|75.70|75.48|75.62|
|Reused 690|Macro|Fixed|Mean|68.80|73.98|68.13|70.80|68.64|79.54|81.55|82.38|
|Reused 690|Macro|Fixed|Worst|54.06|64.31|66.27|65.56|63.00|79.54|81.11|81.88|
|Reused 690|Macro|Natural|Mean|67.16|73.14|69.65|73.70|71.16|78.86|81.14|82.74|
|Reused 690|Macro|Natural|Worst|52.04|62.69|66.21|65.59|56.25|75.39|77.20|78.14|
|Reused 690|OneVision · MSCOCO|Fixed|Mean|86.86|90.20|88.65|90.58|73.88|87.30|90.81|92.86|
|Reused 690|OneVision · MSCOCO|Fixed|Worst|75.82|86.53|86.93|88.47|69.24|87.30|90.59|92.25|
|Reused 690|OneVision · MSCOCO|Natural|Mean|87.89|91.41|90.02|92.34|81.98|87.42|91.03|93.46|
|Reused 690|OneVision · MSCOCO|Natural|Worst|78.53|85.95|86.12|88.22|68.37|87.10|90.14|92.01|
|Reused 690|OneVision · Objects365|Fixed|Mean|71.31|74.43|73.18|74.42|66.58|64.60|68.29|73.12|
|Reused 690|OneVision · Objects365|Fixed|Worst|60.20|70.19|72.46|70.62|63.88|64.60|67.88|72.23|
|Reused 690|OneVision · Objects365|Natural|Mean|72.09|77.04|76.07|76.62|68.48|64.58|68.56|75.73|
|Reused 690|OneVision · Objects365|Natural|Worst|64.12|74.84|73.46|71.96|60.97|64.18|67.44|73.43|
|Reused 690|OneVision · POPE-derived|Fixed|Mean|88.47|90.40|89.13|92.31|83.12|91.09|92.30|92.93|
|Reused 690|OneVision · POPE-derived|Fixed|Worst|84.31|88.17|87.24|91.11|78.60|91.09|92.02|92.32|
|Reused 690|OneVision · POPE-derived|Natural|Mean|88.71|90.64|89.18|92.55|83.30|91.11|92.35|92.94|
|Reused 690|OneVision · POPE-derived|Natural|Worst|82.32|86.18|84.47|87.85|74.56|91.10|91.79|91.05|
|Reused 690|LLaVA · MSCOCO|Fixed|Mean|65.26|78.52|82.60|70.51|61.03|85.60|89.34|87.17|
|Reused 690|LLaVA · MSCOCO|Fixed|Worst|41.30|67.02|81.04|63.04|47.87|85.60|88.57|86.18|
|Reused 690|LLaVA · MSCOCO|Natural|Mean|66.64|81.63|86.37|76.17|62.44|85.83|90.35|89.58|
|Reused 690|LLaVA · MSCOCO|Natural|Worst|37.38|65.32|84.40|64.20|56.73|85.81|89.42|88.31|
|Reused 690|LLaVA · Objects365|Fixed|Mean|61.58|65.28|67.34|58.91|58.20|67.08|70.81|68.92|
|Reused 690|LLaVA · Objects365|Fixed|Worst|47.20|56.88|66.33|55.77|51.30|67.08|69.73|68.24|
|Reused 690|LLaVA · Objects365|Natural|Mean|62.88|68.36|71.15|64.64|57.93|67.14|72.37|72.46|
|Reused 690|LLaVA · Objects365|Natural|Worst|46.30|58.34|69.30|62.41|53.04|66.93|71.54|70.87|
|Reused 690|LLaVA · POPE-derived|Fixed|Mean|59.63|81.91|86.04|72.04|68.36|82.04|86.41|88.64|
|Reused 690|LLaVA · POPE-derived|Fixed|Worst|45.12|78.79|85.19|67.15|65.52|82.04|85.41|88.11|
|Reused 690|LLaVA · POPE-derived|Natural|Mean|58.80|82.80|86.80|73.40|63.95|81.78|85.65|89.03|
|Reused 690|LLaVA · POPE-derived|Natural|Worst|43.07|78.81|82.78|61.18|54.34|81.76|83.69|86.18|
|Reused 690|Qwen · MSCOCO|Fixed|Mean|68.80|68.43|37.61|60.17|67.56|84.48|83.97|84.41|
|Reused 690|Qwen · MSCOCO|Fixed|Worst|41.23|39.94|34.64|48.50|64.07|84.48|83.90|84.36|
|Reused 690|Qwen · MSCOCO|Natural|Mean|61.78|61.49|40.72|63.50|74.17|81.49|81.18|81.42|
|Reused 690|Qwen · MSCOCO|Natural|Worst|37.73|36.57|37.64|49.52|42.73|70.78|70.80|70.73|
|Reused 690|Qwen · Objects365|Fixed|Mean|61.99|61.68|42.13|63.52|67.63|70.52|69.25|70.27|
|Reused 690|Qwen · Objects365|Fixed|Worst|50.80|50.46|40.50|58.56|64.42|70.52|69.18|70.24|
|Reused 690|Qwen · Objects365|Natural|Mean|56.20|55.90|40.69|66.81|71.59|69.12|67.93|68.89|
|Reused 690|Qwen · Objects365|Natural|Worst|45.56|45.23|35.54|59.53|48.11|58.34|57.39|58.18|
|Reused 690|Qwen · POPE-derived|Fixed|Mean|55.25|54.98|46.52|54.72|71.37|83.12|82.73|83.06|
|Reused 690|Qwen · POPE-derived|Fixed|Worst|40.55|40.78|42.08|46.84|62.09|83.12|82.66|82.99|
|Reused 690|Qwen · POPE-derived|Natural|Mean|49.48|49.01|45.82|57.25|76.55|81.22|80.86|81.11|
|Reused 690|Qwen · POPE-derived|Natural|Worst|33.38|32.95|42.20|45.43|47.43|72.52|72.56|72.48|

</details>

### Numerical checks

<details><summary>Qwen response length in the generic pass</summary>

We checked 20 Qwen targets, the first 12 and 8 with large discrepancies among the first 200. Changing the trailing tokens while holding length fixed preserved both probabilities in 20/20 cases. Changing the length changed them in 20/20. The earlier analysis appended a full affirmation. Run 9175 uses one token throughout.

</details>

<details><summary>Numerical replay check</summary>

We compare stored and replayed probabilities once per image–token combination. The last columns give maximum absolute AUROC drift over the six prompts and both response modes, in pp.

|Model|Image–tokens|Max absolute error|Median relative error|GenericCAFe drift|V2 drift|
|---|---|---|---|---|---|
|LLaVA|2012|0|0|0.00000|0.00000|
|Qwen|3677|0|0|0.00000|0.00000|
|OneVision|2042|0|0|0.00000|0.00000|

</details>

<details><summary>Other-image AUROCs for all 32 assignments in fixed order</summary>

|Answer|Model|Question|Score|AUROCs for assignments 1–32|
|---|---|---|---|---|
|Fixed|LLaVA|C|GenericCAFe|45.80, 47.31, 48.26, 48.70, 47.21, 46.18, 47.15, 47.30, 46.32, 45.99, 47.37, 46.68, 47.41, 45.43, 48.33, 46.18, 47.12, 48.34, 48.25, 47.63, 47.10, 47.21, 47.37, 47.73, 45.13, 48.44, 46.96, 45.73, 45.98, 46.64, 46.35, 47.08|
|Fixed|LLaVA|Neutral|GenericCAFe|45.80, 47.31, 48.26, 48.70, 47.21, 46.18, 47.15, 47.30, 46.32, 45.99, 47.37, 46.68, 47.41, 45.43, 48.33, 46.18, 47.12, 48.34, 48.25, 47.63, 47.10, 47.21, 47.37, 47.73, 45.13, 48.44, 46.96, 45.73, 45.98, 46.64, 46.35, 47.08|
|Fixed|LLaVA|Where|GenericCAFe|45.80, 47.31, 48.26, 48.70, 47.21, 46.18, 47.15, 47.30, 46.32, 45.99, 47.37, 46.68, 47.41, 45.43, 48.33, 46.18, 47.12, 48.34, 48.25, 47.63, 47.10, 47.21, 47.37, 47.73, 45.13, 48.44, 46.96, 45.73, 45.98, 46.64, 46.35, 47.08|
|Fixed|LLaVA|Find|GenericCAFe|45.80, 47.31, 48.26, 48.70, 47.21, 46.18, 47.15, 47.30, 46.32, 45.99, 47.37, 46.68, 47.41, 45.43, 48.33, 46.18, 47.12, 48.34, 48.25, 47.63, 47.10, 47.21, 47.37, 47.73, 45.13, 48.44, 46.96, 45.73, 45.98, 46.64, 46.35, 47.08|
|Fixed|LLaVA|FP2|GenericCAFe|45.80, 47.31, 48.26, 48.70, 47.21, 46.18, 47.15, 47.30, 46.32, 45.99, 47.37, 46.68, 47.41, 45.43, 48.33, 46.18, 47.12, 48.34, 48.25, 47.63, 47.10, 47.21, 47.37, 47.73, 45.13, 48.44, 46.96, 45.73, 45.98, 46.64, 46.35, 47.08|
|Fixed|LLaVA|Activity/attribute|GenericCAFe|45.80, 47.31, 48.26, 48.70, 47.21, 46.18, 47.15, 47.30, 46.32, 45.99, 47.37, 46.68, 47.41, 45.43, 48.33, 46.18, 47.12, 48.34, 48.25, 47.63, 47.10, 47.21, 47.37, 47.73, 45.13, 48.44, 46.96, 45.73, 45.98, 46.64, 46.35, 47.08|
|Fixed|LLaVA|C|V2|82.61, 82.93, 83.08, 83.38, 83.04, 82.86, 82.77, 82.97, 82.98, 82.87, 82.76, 82.70, 82.76, 82.04, 82.93, 82.39, 82.72, 82.82, 83.08, 82.98, 82.87, 82.95, 82.62, 82.65, 82.47, 83.17, 83.06, 82.58, 82.37, 82.81, 82.59, 82.99|
|Fixed|LLaVA|Neutral|V2|81.10, 81.50, 81.65, 81.96, 81.58, 81.45, 81.36, 81.53, 81.49, 81.46, 81.28, 81.22, 81.35, 80.54, 81.53, 80.96, 81.28, 81.42, 81.62, 81.53, 81.35, 81.50, 81.17, 81.17, 81.03, 81.73, 81.60, 81.11, 80.90, 81.39, 81.18, 81.58|
|Fixed|LLaVA|Where|V2|80.76, 81.25, 81.45, 81.63, 81.28, 81.11, 81.14, 81.27, 81.23, 81.16, 81.02, 80.91, 81.06, 80.26, 81.22, 80.71, 81.03, 81.11, 81.36, 81.30, 81.14, 81.20, 80.92, 80.85, 80.73, 81.49, 81.46, 80.81, 80.61, 81.09, 80.96, 81.36|
|Fixed|LLaVA|Find|V2|83.11, 83.53, 83.58, 83.86, 83.53, 83.39, 83.26, 83.48, 83.48, 83.39, 83.23, 83.23, 83.37, 82.61, 83.46, 82.98, 83.23, 83.40, 83.57, 83.53, 83.39, 83.52, 83.20, 83.14, 83.03, 83.73, 83.60, 83.14, 82.96, 83.34, 83.12, 83.59|
|Fixed|LLaVA|FP2|V2|83.79, 84.18, 84.21, 84.50, 84.17, 84.03, 83.91, 84.17, 84.15, 84.05, 83.92, 83.88, 84.01, 83.28, 84.13, 83.62, 83.86, 84.04, 84.25, 84.17, 84.02, 84.16, 83.88, 83.81, 83.69, 84.35, 84.24, 83.84, 83.62, 84.01, 83.77, 84.22|
|Fixed|LLaVA|Activity/attribute|V2|80.89, 81.23, 81.46, 81.74, 81.36, 81.11, 81.18, 81.46, 81.26, 81.23, 81.16, 81.00, 81.25, 80.27, 81.32, 80.87, 81.03, 81.25, 81.48, 81.42, 81.23, 81.31, 81.09, 80.97, 80.80, 81.68, 81.42, 80.94, 80.74, 81.19, 81.07, 81.37|
|Fixed|Qwen|C|GenericCAFe|44.65, 45.73, 45.34, 45.72, 45.26, 45.24, 45.10, 44.34, 45.35, 45.23, 44.47, 44.85, 44.48, 43.41, 45.42, 44.03, 44.96, 45.01, 45.89, 44.76, 44.11, 44.56, 44.21, 44.62, 44.61, 46.10, 44.41, 43.81, 44.40, 43.60, 43.88, 43.77|
|Fixed|Qwen|Neutral|GenericCAFe|44.65, 45.73, 45.34, 45.72, 45.26, 45.24, 45.10, 44.34, 45.35, 45.23, 44.47, 44.85, 44.48, 43.41, 45.42, 44.03, 44.96, 45.01, 45.89, 44.76, 44.11, 44.56, 44.21, 44.62, 44.61, 46.10, 44.41, 43.81, 44.40, 43.60, 43.88, 43.77|
|Fixed|Qwen|Where|GenericCAFe|44.65, 45.73, 45.34, 45.72, 45.26, 45.24, 45.10, 44.34, 45.35, 45.23, 44.47, 44.85, 44.48, 43.41, 45.42, 44.03, 44.96, 45.01, 45.89, 44.76, 44.11, 44.56, 44.21, 44.62, 44.61, 46.10, 44.41, 43.81, 44.40, 43.60, 43.88, 43.77|
|Fixed|Qwen|Find|GenericCAFe|44.65, 45.73, 45.34, 45.72, 45.26, 45.24, 45.10, 44.34, 45.35, 45.23, 44.47, 44.85, 44.48, 43.41, 45.42, 44.03, 44.96, 45.01, 45.89, 44.76, 44.11, 44.56, 44.21, 44.62, 44.61, 46.10, 44.41, 43.81, 44.40, 43.60, 43.88, 43.77|
|Fixed|Qwen|FP2|GenericCAFe|44.65, 45.73, 45.34, 45.72, 45.26, 45.24, 45.10, 44.34, 45.35, 45.23, 44.47, 44.85, 44.48, 43.41, 45.42, 44.03, 44.96, 45.01, 45.89, 44.76, 44.11, 44.56, 44.21, 44.62, 44.61, 46.10, 44.41, 43.81, 44.40, 43.60, 43.88, 43.77|
|Fixed|Qwen|Activity/attribute|GenericCAFe|44.65, 45.73, 45.34, 45.72, 45.26, 45.24, 45.10, 44.34, 45.35, 45.23, 44.47, 44.85, 44.48, 43.41, 45.42, 44.03, 44.96, 45.01, 45.89, 44.76, 44.11, 44.56, 44.21, 44.62, 44.61, 46.10, 44.41, 43.81, 44.40, 43.60, 43.88, 43.77|
|Fixed|Qwen|C|V2|44.14, 45.27, 44.89, 45.21, 44.77, 44.75, 44.63, 43.86, 44.82, 44.75, 44.00, 44.35, 43.98, 42.98, 44.94, 43.53, 44.51, 44.53, 45.41, 44.27, 43.64, 44.06, 43.74, 44.16, 44.14, 45.61, 43.96, 43.37, 43.96, 43.14, 43.41, 43.30|
|Fixed|Qwen|Neutral|V2|44.07, 45.20, 44.82, 45.14, 44.69, 44.69, 44.56, 43.79, 44.75, 44.68, 43.93, 44.29, 43.91, 42.91, 44.88, 43.47, 44.45, 44.46, 45.34, 44.20, 43.57, 43.99, 43.67, 44.09, 44.08, 45.55, 43.89, 43.30, 43.90, 43.07, 43.34, 43.24|
|Fixed|Qwen|Where|V2|44.06, 45.17, 44.81, 45.12, 44.67, 44.67, 44.53, 43.76, 44.72, 44.66, 43.91, 44.27, 43.88, 42.89, 44.85, 43.44, 44.42, 44.44, 45.32, 44.18, 43.56, 43.96, 43.64, 44.07, 44.05, 45.52, 43.87, 43.28, 43.87, 43.04, 43.32, 43.22|
|Fixed|Qwen|Find|V2|44.17, 45.31, 44.93, 45.24, 44.80, 44.79, 44.67, 43.90, 44.86, 44.79, 44.04, 44.39, 44.01, 43.01, 44.99, 43.57, 44.55, 44.56, 45.45, 44.30, 43.68, 44.10, 43.78, 44.20, 44.18, 45.65, 44.00, 43.41, 43.99, 43.18, 43.44, 43.34|
|Fixed|Qwen|FP2|V2|44.14, 45.27, 44.90, 45.21, 44.76, 44.76, 44.63, 43.86, 44.83, 44.75, 44.00, 44.35, 43.98, 42.98, 44.95, 43.54, 44.51, 44.53, 45.41, 44.26, 43.64, 44.06, 43.74, 44.16, 44.14, 45.62, 43.96, 43.38, 43.96, 43.14, 43.41, 43.31|
|Fixed|Qwen|Activity/attribute|V2|44.07, 45.20, 44.82, 45.13, 44.70, 44.69, 44.56, 43.79, 44.75, 44.68, 43.94, 44.28, 43.90, 42.91, 44.87, 43.46, 44.44, 44.46, 45.34, 44.20, 43.57, 43.99, 43.67, 44.10, 44.07, 45.55, 43.89, 43.31, 43.89, 43.06, 43.34, 43.23|
|Fixed|OneVision|C|GenericCAFe|36.27, 36.34, 36.26, 35.81, 36.23, 35.42, 36.15, 36.19, 36.43, 35.15, 35.88, 35.73, 35.69, 34.16, 35.96, 34.85, 35.83, 35.10, 36.79, 35.64, 35.74, 34.95, 35.53, 35.55, 35.34, 36.89, 35.60, 35.29, 36.19, 35.91, 34.98, 35.86|
|Fixed|OneVision|Neutral|GenericCAFe|36.27, 36.34, 36.26, 35.81, 36.23, 35.42, 36.15, 36.19, 36.43, 35.15, 35.88, 35.73, 35.69, 34.16, 35.96, 34.85, 35.83, 35.10, 36.79, 35.64, 35.74, 34.95, 35.53, 35.55, 35.34, 36.89, 35.60, 35.29, 36.19, 35.91, 34.98, 35.86|
|Fixed|OneVision|Where|GenericCAFe|36.27, 36.34, 36.26, 35.81, 36.23, 35.42, 36.15, 36.19, 36.43, 35.15, 35.88, 35.73, 35.69, 34.16, 35.96, 34.85, 35.83, 35.10, 36.79, 35.64, 35.74, 34.95, 35.53, 35.55, 35.34, 36.89, 35.60, 35.29, 36.19, 35.91, 34.98, 35.86|
|Fixed|OneVision|Find|GenericCAFe|36.27, 36.34, 36.26, 35.81, 36.23, 35.42, 36.15, 36.19, 36.43, 35.15, 35.88, 35.73, 35.69, 34.16, 35.96, 34.85, 35.83, 35.10, 36.79, 35.64, 35.74, 34.95, 35.53, 35.55, 35.34, 36.89, 35.60, 35.29, 36.19, 35.91, 34.98, 35.86|
|Fixed|OneVision|FP2|GenericCAFe|36.27, 36.34, 36.26, 35.81, 36.23, 35.42, 36.15, 36.19, 36.43, 35.15, 35.88, 35.73, 35.69, 34.16, 35.96, 34.85, 35.83, 35.10, 36.79, 35.64, 35.74, 34.95, 35.53, 35.55, 35.34, 36.89, 35.60, 35.29, 36.19, 35.91, 34.98, 35.86|
|Fixed|OneVision|Activity/attribute|GenericCAFe|36.27, 36.34, 36.26, 35.81, 36.23, 35.42, 36.15, 36.19, 36.43, 35.15, 35.88, 35.73, 35.69, 34.16, 35.96, 34.85, 35.83, 35.10, 36.79, 35.64, 35.74, 34.95, 35.53, 35.55, 35.34, 36.89, 35.60, 35.29, 36.19, 35.91, 34.98, 35.86|
|Fixed|OneVision|C|V2|76.15, 76.70, 76.99, 76.70, 76.99, 77.25, 77.68, 77.67, 77.30, 76.71, 76.38, 76.79, 77.18, 75.14, 77.22, 75.42, 77.06, 76.95, 77.08, 77.07, 76.72, 76.57, 75.87, 76.63, 76.79, 77.65, 76.71, 77.03, 76.87, 77.30, 76.37, 76.58|
|Fixed|OneVision|Neutral|V2|71.23, 71.60, 72.07, 71.83, 71.86, 72.14, 72.68, 72.80, 72.32, 71.78, 71.54, 71.70, 72.22, 70.02, 72.23, 70.48, 72.09, 71.85, 72.10, 71.84, 71.65, 71.22, 70.92, 71.48, 71.80, 72.58, 71.71, 71.79, 71.84, 72.20, 71.46, 71.61|
|Fixed|OneVision|Where|V2|75.98, 76.41, 76.74, 76.40, 76.66, 76.82, 77.39, 77.42, 77.05, 76.47, 76.30, 76.53, 76.89, 74.89, 76.92, 75.22, 76.71, 76.61, 76.71, 76.72, 76.43, 76.34, 75.72, 76.18, 76.68, 77.47, 76.47, 76.73, 76.57, 77.03, 76.06, 76.27|
|Fixed|OneVision|Find|V2|72.97, 73.60, 73.99, 73.57, 73.91, 73.82, 74.48, 74.61, 74.03, 73.61, 73.38, 73.66, 73.95, 71.98, 74.03, 72.10, 73.90, 73.78, 73.99, 73.82, 73.48, 73.41, 72.86, 73.42, 73.70, 74.59, 73.67, 73.85, 73.75, 74.12, 73.19, 73.42|
|Fixed|OneVision|FP2|V2|73.84, 74.45, 74.78, 74.50, 74.64, 74.76, 75.42, 75.32, 74.89, 74.44, 74.12, 74.55, 74.81, 72.70, 74.80, 72.95, 74.71, 74.55, 74.81, 74.67, 74.20, 74.20, 73.63, 74.18, 74.50, 75.49, 74.50, 74.82, 74.59, 75.06, 73.90, 74.29|
|Fixed|OneVision|Activity/attribute|V2|73.29, 73.73, 73.95, 73.53, 73.77, 73.90, 74.33, 74.68, 74.11, 73.59, 73.60, 73.72, 74.12, 72.35, 73.90, 72.58, 74.08, 73.60, 73.81, 73.79, 73.62, 73.29, 72.89, 73.39, 73.96, 74.62, 73.58, 73.77, 73.51, 73.92, 73.17, 73.42|
|Natural|LLaVA|C|GenericCAFe|46.09, 47.61, 48.59, 49.05, 47.53, 46.52, 47.35, 47.56, 46.64, 46.27, 47.67, 46.96, 47.76, 45.68, 48.66, 46.48, 47.50, 48.49, 48.57, 47.91, 47.49, 47.46, 47.69, 47.99, 45.35, 48.81, 47.28, 46.01, 46.27, 46.89, 46.65, 47.41|
|Natural|LLaVA|Neutral|GenericCAFe|46.09, 47.61, 48.59, 49.05, 47.53, 46.52, 47.35, 47.56, 46.64, 46.27, 47.67, 46.96, 47.76, 45.68, 48.66, 46.48, 47.50, 48.49, 48.57, 47.91, 47.49, 47.46, 47.69, 47.99, 45.35, 48.81, 47.28, 46.01, 46.27, 46.89, 46.65, 47.41|
|Natural|LLaVA|Where|GenericCAFe|46.03, 47.55, 48.48, 48.94, 47.43, 46.40, 47.27, 47.44, 46.52, 46.22, 47.58, 46.84, 47.69, 45.62, 48.56, 46.36, 47.41, 48.39, 48.47, 47.83, 47.38, 47.40, 47.60, 47.89, 45.24, 48.71, 47.20, 45.93, 46.21, 46.81, 46.54, 47.31|
|Natural|LLaVA|Find|GenericCAFe|46.09, 47.61, 48.59, 49.05, 47.53, 46.52, 47.35, 47.56, 46.64, 46.27, 47.67, 46.96, 47.76, 45.68, 48.66, 46.48, 47.50, 48.49, 48.57, 47.91, 47.49, 47.46, 47.69, 47.99, 45.35, 48.81, 47.28, 46.01, 46.27, 46.89, 46.65, 47.41|
|Natural|LLaVA|FP2|GenericCAFe|46.09, 47.61, 48.59, 49.05, 47.53, 46.52, 47.35, 47.56, 46.64, 46.27, 47.67, 46.96, 47.76, 45.68, 48.66, 46.48, 47.50, 48.49, 48.57, 47.91, 47.49, 47.46, 47.69, 47.99, 45.35, 48.81, 47.28, 46.01, 46.27, 46.89, 46.65, 47.41|
|Natural|LLaVA|Activity/attribute|GenericCAFe|45.98, 47.51, 48.43, 48.88, 47.37, 46.37, 47.22, 47.41, 46.47, 46.16, 47.53, 46.79, 47.63, 45.57, 48.51, 46.32, 47.36, 48.37, 48.44, 47.77, 47.32, 47.35, 47.54, 47.85, 45.19, 48.66, 47.14, 45.89, 46.15, 46.75, 46.50, 47.27|
|Natural|LLaVA|C|V2|86.07, 86.34, 86.47, 86.78, 86.51, 86.34, 86.20, 86.34, 86.45, 86.33, 86.26, 86.22, 86.22, 85.71, 86.53, 85.99, 86.19, 86.18, 86.48, 86.45, 86.36, 86.47, 86.08, 86.21, 86.08, 86.59, 86.45, 86.07, 86.03, 86.28, 86.02, 86.36|
|Natural|LLaVA|Neutral|V2|88.19, 88.53, 88.54, 88.84, 88.53, 88.39, 88.28, 88.45, 88.50, 88.30, 88.40, 88.27, 88.31, 88.00, 88.71, 88.25, 88.28, 88.39, 88.52, 88.66, 88.41, 88.51, 88.29, 88.33, 88.24, 88.63, 88.46, 88.16, 88.30, 88.35, 88.24, 88.48|
|Natural|LLaVA|Where|V2|84.58, 85.06, 85.18, 85.55, 85.12, 84.99, 84.87, 85.16, 85.09, 84.91, 84.80, 84.71, 84.88, 84.13, 85.14, 84.59, 84.81, 84.92, 85.08, 85.14, 84.99, 84.97, 84.78, 84.89, 84.61, 85.27, 85.15, 84.66, 84.57, 84.91, 84.64, 85.15|
|Natural|LLaVA|Find|V2|87.47, 87.70, 87.80, 88.18, 87.82, 87.80, 87.51, 87.89, 87.88, 87.64, 87.72, 87.68, 87.75, 87.23, 88.11, 87.60, 87.55, 87.66, 87.80, 87.98, 87.81, 87.97, 87.80, 87.72, 87.57, 88.06, 87.89, 87.68, 87.61, 87.56, 87.46, 87.87|
|Natural|LLaVA|FP2|V2|84.30, 84.80, 84.86, 85.16, 84.78, 84.66, 84.58, 84.92, 84.78, 84.61, 84.48, 84.32, 84.65, 83.74, 84.77, 84.20, 84.50, 84.58, 84.75, 84.83, 84.63, 84.61, 84.50, 84.51, 84.27, 84.93, 84.83, 84.41, 84.22, 84.58, 84.34, 84.81|
|Natural|LLaVA|Activity/attribute|V2|84.90, 85.12, 85.26, 85.63, 85.22, 84.97, 85.01, 85.20, 85.11, 85.06, 84.99, 84.79, 85.03, 84.31, 85.30, 84.70, 84.85, 85.05, 85.25, 85.27, 85.13, 85.14, 84.93, 85.03, 84.68, 85.37, 85.18, 84.77, 84.74, 84.98, 84.76, 85.17|
|Natural|Qwen|C|GenericCAFe|43.80, 44.88, 44.96, 44.56, 44.39, 44.32, 44.59, 43.51, 44.72, 44.26, 43.80, 44.22, 43.87, 42.40, 44.75, 43.38, 44.33, 44.16, 44.98, 44.04, 43.10, 43.55, 43.56, 43.85, 44.07, 45.30, 43.42, 43.09, 43.92, 42.80, 43.20, 42.91|
|Natural|Qwen|Neutral|GenericCAFe|41.14, 42.39, 42.41, 42.97, 42.06, 42.19, 41.99, 40.99, 42.21, 42.20, 41.26, 42.21, 41.81, 40.17, 42.50, 40.73, 42.35, 42.38, 42.56, 42.15, 41.01, 41.69, 41.75, 41.69, 41.94, 42.93, 41.26, 40.71, 41.82, 40.73, 40.84, 40.91|
|Natural|Qwen|Where|GenericCAFe|43.53, 44.81, 44.81, 44.99, 44.09, 44.12, 44.17, 43.22, 44.23, 44.17, 43.65, 44.03, 43.72, 42.50, 44.49, 43.06, 44.13, 43.96, 44.79, 43.86, 43.02, 43.36, 43.24, 43.53, 43.73, 44.99, 43.30, 42.97, 43.74, 42.45, 43.19, 42.56|
|Natural|Qwen|Find|GenericCAFe|38.44, 40.87, 39.83, 40.61, 39.22, 39.17, 40.28, 38.92, 41.40, 39.18, 39.61, 39.77, 39.44, 37.74, 39.55, 38.72, 40.42, 40.41, 41.06, 38.71, 38.53, 39.45, 40.05, 39.22, 39.28, 39.77, 40.32, 38.12, 38.84, 40.07, 38.81, 39.51|
|Natural|Qwen|FP2|GenericCAFe|41.62, 43.08, 43.29, 43.14, 42.21, 42.45, 43.15, 42.50, 43.32, 42.47, 42.14, 43.13, 42.45, 41.28, 42.85, 41.97, 42.41, 42.68, 43.14, 41.90, 41.78, 42.50, 42.02, 42.27, 42.16, 43.38, 42.66, 41.00, 41.99, 42.09, 41.97, 41.38|
|Natural|Qwen|Activity/attribute|GenericCAFe|43.30, 44.35, 44.22, 44.52, 43.92, 43.88, 44.01, 43.24, 44.15, 43.72, 43.20, 43.61, 43.36, 42.39, 44.26, 42.92, 44.06, 43.83, 44.52, 43.66, 42.82, 43.17, 43.02, 43.33, 43.42, 44.79, 43.08, 42.52, 43.40, 42.46, 42.72, 42.39|
|Natural|Qwen|C|V2|43.22, 44.31, 44.42, 43.97, 43.81, 43.75, 44.03, 42.93, 44.09, 43.69, 43.23, 43.63, 43.29, 41.88, 44.17, 42.79, 43.79, 43.59, 44.41, 43.50, 42.55, 42.96, 42.96, 43.29, 43.49, 44.71, 42.88, 42.54, 43.38, 42.24, 42.66, 42.34|
|Natural|Qwen|Neutral|V2|40.54, 41.80, 41.86, 42.34, 41.47, 41.60, 41.42, 40.43, 41.57, 41.63, 40.68, 41.61, 41.22, 39.65, 41.90, 40.13, 41.79, 41.80, 41.98, 41.57, 40.45, 41.10, 41.13, 41.12, 41.36, 42.34, 40.72, 40.16, 41.26, 40.17, 40.28, 40.35|
|Natural|Qwen|Where|V2|43.06, 44.36, 44.35, 44.49, 43.63, 43.65, 43.72, 42.76, 43.71, 43.71, 43.19, 43.54, 43.23, 42.10, 44.02, 42.57, 43.70, 43.52, 44.33, 43.42, 42.58, 42.88, 42.77, 43.10, 43.26, 44.50, 42.85, 42.55, 43.31, 42.01, 42.75, 42.11|
|Natural|Qwen|Find|V2|38.32, 40.81, 39.74, 40.48, 39.16, 39.16, 40.13, 38.87, 41.32, 39.13, 39.56, 39.68, 39.39, 37.64, 39.44, 38.65, 40.33, 40.34, 40.97, 38.65, 38.44, 39.35, 39.97, 39.08, 39.26, 39.67, 40.26, 38.04, 38.76, 40.01, 38.74, 39.45|
|Natural|Qwen|FP2|V2|41.24, 42.75, 42.98, 42.77, 41.87, 42.14, 42.80, 42.19, 42.97, 42.12, 41.83, 42.79, 42.11, 40.97, 42.51, 41.67, 42.07, 42.38, 42.77, 41.58, 41.44, 42.14, 41.67, 41.92, 41.87, 43.02, 42.32, 40.67, 41.65, 41.76, 41.66, 41.03|
|Natural|Qwen|Activity/attribute|V2|42.80, 43.87, 43.73, 44.01, 43.41, 43.38, 43.52, 42.76, 43.62, 43.25, 42.71, 43.09, 42.85, 41.95, 43.77, 42.42, 43.60, 43.35, 44.02, 43.20, 42.35, 42.67, 42.52, 42.86, 42.94, 44.29, 42.62, 42.08, 42.93, 42.00, 42.26, 41.91|
|Natural|OneVision|C|GenericCAFe|36.26, 36.47, 36.28, 35.83, 36.15, 35.35, 36.15, 36.18, 36.54, 35.18, 35.87, 35.69, 35.76, 34.04, 35.94, 34.87, 35.89, 35.09, 36.87, 35.64, 35.82, 35.02, 35.56, 35.52, 35.36, 36.80, 35.62, 35.46, 36.11, 35.88, 35.05, 35.91|
|Natural|OneVision|Neutral|GenericCAFe|36.33, 36.40, 36.33, 35.82, 36.20, 35.37, 36.20, 36.20, 36.48, 35.19, 35.87, 35.72, 35.72, 34.17, 35.92, 34.87, 35.94, 35.11, 36.86, 35.68, 35.79, 35.01, 35.60, 35.59, 35.44, 36.92, 35.66, 35.38, 36.23, 35.95, 35.05, 35.96|
|Natural|OneVision|Where|GenericCAFe|36.32, 36.34, 36.32, 35.84, 36.23, 35.44, 36.22, 36.29, 36.51, 35.22, 35.94, 35.77, 35.74, 34.24, 35.99, 34.88, 35.92, 35.12, 36.88, 35.75, 35.80, 34.97, 35.64, 35.60, 35.46, 36.98, 35.70, 35.38, 36.28, 36.00, 35.08, 35.94|
|Natural|OneVision|Find|GenericCAFe|36.96, 37.23, 36.98, 36.54, 36.69, 36.05, 36.78, 36.82, 36.86, 35.82, 36.63, 36.44, 36.39, 35.02, 36.31, 35.57, 36.51, 35.80, 37.51, 36.25, 36.33, 35.44, 36.45, 36.21, 36.12, 37.57, 36.53, 36.16, 36.70, 36.70, 35.55, 36.51|
|Natural|OneVision|FP2|GenericCAFe|36.29, 36.35, 36.18, 35.73, 36.15, 35.40, 36.16, 36.21, 36.48, 35.12, 35.87, 35.73, 35.65, 34.08, 35.91, 34.81, 35.88, 35.04, 36.81, 35.68, 35.79, 34.86, 35.56, 35.46, 35.32, 36.97, 35.66, 35.23, 36.16, 35.92, 35.01, 35.90|
|Natural|OneVision|Activity/attribute|GenericCAFe|36.22, 36.23, 36.09, 35.78, 36.15, 35.33, 36.00, 36.07, 36.20, 35.07, 35.77, 35.57, 35.64, 34.18, 35.86, 34.62, 35.74, 35.05, 36.84, 35.75, 35.75, 34.78, 35.45, 35.48, 35.22, 36.93, 35.49, 35.33, 36.20, 35.87, 34.81, 35.75|
|Natural|OneVision|C|V2|76.17, 76.89, 76.83, 76.62, 76.83, 76.92, 77.64, 77.22, 77.37, 76.86, 76.24, 76.47, 76.90, 74.96, 76.89, 75.52, 77.03, 76.82, 76.95, 76.86, 76.78, 76.71, 76.04, 76.56, 76.89, 77.58, 76.58, 76.92, 76.74, 77.04, 76.14, 76.53|
|Natural|OneVision|Neutral|V2|89.88, 90.45, 90.31, 90.15, 90.49, 90.57, 90.74, 90.79, 90.71, 90.33, 89.81, 89.92, 90.43, 89.50, 90.26, 89.43, 90.55, 90.33, 90.60, 90.47, 90.09, 90.31, 89.52, 90.22, 90.24, 90.88, 90.53, 90.43, 90.19, 90.41, 89.86, 90.11|
|Natural|OneVision|Where|V2|80.08, 80.70, 80.75, 80.66, 80.91, 80.99, 81.51, 81.28, 81.02, 80.68, 80.34, 80.39, 80.82, 79.13, 80.91, 79.41, 81.10, 80.99, 80.99, 80.76, 80.54, 80.64, 79.83, 80.37, 80.75, 81.40, 80.68, 80.67, 80.66, 80.96, 80.26, 80.40|
|Natural|OneVision|Find|V2|79.52, 79.88, 80.00, 79.83, 80.13, 79.89, 80.59, 80.39, 80.11, 79.89, 79.49, 79.70, 79.94, 78.36, 79.91, 78.71, 80.13, 79.80, 80.13, 79.91, 79.51, 79.70, 79.05, 79.46, 80.09, 80.54, 79.81, 80.19, 79.68, 80.09, 79.29, 79.58|
|Natural|OneVision|FP2|V2|74.95, 75.45, 75.75, 75.39, 75.55, 75.59, 76.24, 76.07, 75.52, 75.34, 74.95, 75.08, 75.50, 73.50, 75.51, 74.01, 75.70, 75.36, 75.67, 75.63, 75.08, 75.27, 74.78, 74.87, 75.27, 76.23, 75.34, 75.22, 75.35, 75.49, 74.84, 75.14|
|Natural|OneVision|Activity/attribute|V2|76.97, 77.40, 77.63, 77.25, 77.59, 77.44, 78.07, 77.99, 77.44, 77.25, 77.14, 77.17, 77.62, 76.05, 77.54, 76.31, 77.75, 77.34, 77.78, 77.63, 77.36, 77.35, 76.59, 77.16, 77.38, 78.15, 77.35, 77.52, 77.31, 77.58, 76.90, 77.20|

</details>

## Sources

- Team Sitamo, *When Instructions Mislead*, CSED603 proposal, pp. 1–2. Original prompt comparison and fixed-answer design.
- Team Sitamo, midterm presentation, slides 8–17 and 21–27, and interim report, pp. 4–6. Reproduction results, first prompt study and follow-up plan.
- Lai et al., *Instruction Lens Score*, arXiv 2605.12258v1, Tables 1, 2 and 9. Published benchmark and component scores.
- Team runs 9173, 9174 and 9175. Reproduction and first three-model study, larger study and confidence swaps, then the final evaluation and controls.

[Return to the main finding](#opening)
