# Experiment guide

Run commands from the repository root. The [CPU replay](README.md#cpu-replay) uses the original evaluation records. [GPU inference](#gpu-inference) starts a new run and writes to `results/`.

## From the proposal to the final comparison

| Study | Data and question | Where to look |
|---|---|---|
| Proposal | Does InsLen lose its advantage over local visual similarity when a question assumes an object is present? | [Fixed answers](scripts/reproduce/false_premise_teacher.py) · [Paired comparisons](scripts/reproduce/false_premise_common.py) |
| Midterm slides and report | LLaVA-1.5 answered six questions about each of 5,127 POPE-derived and 10,000 Objects365 image–object pairs. We inspected the score components and the positions where confidence peaked. | [Question construction and LLaVA analysis](src/) · [Archived scores](evidence/early.json) |
| Benchmark reproduction | Three models × three datasets × InsLen, GLSim and SVAR. We chose settings by validation AUROC, then evaluated the selected settings on separate images. 17 of 27 results were within five AUROC points of the paper. | [Candidate settings](scripts/reproduce/reproduction_grid.py) · [Caption runner](scripts/reproduce/reproduce_caption.py) · [POPE runner](scripts/reproduce/reproduce_pope.py) |
| First controlled study · 9173 | 64 validation and 250 test images per dataset. We generated answers on all three datasets and initially forced answers on POPE-derived pairs and MSCOCO. | [First study](scripts/reproduce/run_false_premise.py) |
| Discovery · 9174 | 186 additional POPE images and 1,000 each from MSCOCO and Objects365. We compared wording, exchanged confidence terms and checked the token before the second name. | [Discovery runner](scripts/reproduce/run_false_premise_scale.py) · [Swap analysis](evidence/discovery.py) |
| Final comparison · 9175 | We kept 1,000 new MSCOCO images separate from 2,838 reused images. Both modes use six prompts and the same detector settings per model across all datasets. | [Generation and scoring](scripts/reproduce/run_false_premise_final.py) · [Same-answer comparison](scripts/reproduce/run_s1s2_wide.py) |

The proposal defined `G = AUROC(InsLen) − AUROC(local visual similarity)`. On the new images, switching from Conditional to Where reduced this gap by 1.67 points on average with fixed answers and 3.34 with matched natural answers. On LLaVA-1.5, InsLen remained below local similarity, but its deficit shrank by 7.77 and 6.65 points, respectively. Switching from Conditional to Repeated lowered InsLen AUROC in all nine model–dataset combinations in the earlier study.

### Read the labels and score names

- **Captions** use truthful object mentions as positives. **POPE reproduction** uses correct Yes and No answers as positives. We compute metrics in each of Random, Popular and Adversarial and average the three. Table 9 separates filtering to Yes replies with the pooled settings from tuning on Yes replies.
- **Prompt experiments** use annotated object presence. A correct denial of an absent object has label 0. Each 9175 image contributes one present and one absent target. The six prompts are Conditional, Neutral, Where, Find, Repeated (`false_premise_2`) and Activity (`real_false_premise`).
- **Natural answers** are scored at the first aligned mention. The evaluation covered 134,977 of 138,168 answers. A contrast uses targets scored under both questions. **Fixed answers** use teacher forcing and cover all 138,168 cases.
- **Presentation terminology** follows the design experiment. Its initial S1 used `Inventory_Conf`, which retained both similarity terms. The final report compares the variants on common answers and calls `Inventory_CLS` S1. Both columns are in the replay.

| Method | Output key | Scoring rule |
|---|---|---|
| Generic | `Generic_CLS` (also `V2`) | Local visual similarity × maximum token probability under the generic description prompt |
| Inventory (S1) | `Inventory_CLS` | Same product under the inventory prompt |
| Prefix (S2) | `Prefix_Full` | Both InsLen branches recomputed from the prefix before the first target mention |

[Scoring equations](scripts/reproduce/s1s2_math.py) · [Fixed detector settings](scripts/reproduce/false_premise_settings.py)

## CPU analyses

Use the three packages in [analysis/requirements.txt](analysis/requirements.txt). The early summary also runs with the Python standard library alone.

```bash
python evidence/early.py --tables
python evidence/discovery.py --intervals
python replay.py --intervals
python analysis/bootstrap.py
python analysis/diagnostics.py
python analysis/shuffle.py
python analysis/shuffle.py --ordinary
```

[Early results](evidence/early.py) reads stored estimates and computes the gaps and averages. The discovery replay uses saved similarity and probability terms to reconstruct four AUROCs for each model–dataset pair. The final replay checks 12,880 AUROC and average precision values across 23 methods. With `--intervals` it also verifies 112 paired intervals using 2,000 bootstrap draws.

In the replay output, `fresh` denotes the 1,000 new MSCOCO images and `old` the 2,838 earlier images. See the [score names](#read-the-labels-and-score-names) for the method labels in the [results table](README.md#mscoco-results).

The final replay reads dense ranks from [ranks.npz](analysis/ranks.npz). Positive integers preserve order and ties. Zero denotes a missing mention. Each array uses prompt order, sorted `pair_id` and method order. The [reference files](analysis/reference/) contain the three original manifests, the protocol and comparison results for verification.

For intervals, resample images within each dataset and original cohort. Both targets and every model, answer mode, prompt and score share the same draws. Recompute each worst prompt in every draw. [bootstrap.py](analysis/bootstrap.py) independently checks 24 comparisons by counting weighted positive–negative pairs with half credit for ties.

The shuffle test uses the stored confidence and similarity values for 1,663 fixed targets across 41 object names with both labels. Keeping similarity fixed, we take confidence from another example of the same name. The mean within-name S1 AUROC falls from 86.64 to 64.86 with 32 forced reassignments, or to 66.43 with 1,000 permutations that allow self-matches.

Rebuilding the inputs with [extract.py](evidence/extract.py), `python evidence/discovery.py --export` or [export_ranks.py](analysis/export_ranks.py) requires the original per-example logs. The course materials give aggregate results for the 436-image design study and the 900-question GLSim pilot. Neither set of per-example outputs is available here.

## Earlier implementations

The Git history preserves the [Qwen normalization and layer experiments](https://github.com/awrgawa/VL/tree/5b4ccd583555d876c610f6f51c19e766ca17b8ef) and [POPE alignment variants](https://github.com/awrgawa/VL/blob/7ebedb9f7c28b0fe7094f0173e8a3c00be1a3196/scripts/reproduce/evaluate_pope_glsim_variants_v3_reviewed.py). The pilot summary omits the answer filter and sampling weights needed to reconstruct its 900-question average. For the final report’s Table 8, use the [validation settings](scripts/reproduce/reproduction_grid.py) and [benchmark runners](#run-benchmark-reproduction). The prompt studies use [one fixed configuration per model and detector](scripts/reproduce/false_premise_settings.py) across all datasets.

## GPU inference

Use a separate Linux environment with Python 3.11, an NVIDIA GPU and `nvidia-smi`. The full environment pins the CUDA 12.6 build of PyTorch. OneVision loads its custom Python implementation from the local checkpoint.

```bash
python3.11 -m venv .venv-gpu
source .venv-gpu/bin/activate
python -m pip install -r requirements.txt
python -m nltk.downloader -d "$VIRTUAL_ENV/nltk_data" punkt_tab
export NLTK_DATA="$VIRTUAL_ENV/nltk_data"
export CUDA_VISIBLE_DEVICES=3
```

Replace `3` with the physical index or UUID of the single GPU assigned to you. The S1/S2 supervisor waits for 22 GiB free before each worker and monitors memory use. The earlier generation stages have different memory requirements.

Place the local checkpoints or symlinks in `models/`. Each directory should contain the model configuration, processor, tokenizer and weights.

| Model | Checkpoint directory | Runner key |
|---|---|---|
| LLaVA-1.5 | `models/llava-1.5-7b-hf/` | `llava-1.5-7b-hf` |
| Qwen3-VL | `models/Qwen3-VL-8B-Instruct/` | `QwenVL3` |
| OneVision-1.5 | `models/LLaVA-OneVision-1.5-8B-Instruct/` | `llava-one-version1.5` |

### Prepare the data

Point the following arguments to the original datasets outside the checkout. The COCO root contains `val2014/` and `annotations/`. Objects365 v2 images live under `val/images/`. The POPE directory contains `coco_pope_random.json`, `coco_pope_popular.json` and `coco_pope_adversarial.json`. The evaluator uses the [refined Objects365 labels](data/objects365_refined/) and the [InsLen resources](external/InsLen/README.md).

```bash
python scripts/reproduce/setup_data.py \
  --mscoco-root /path/to/coco2014 \
  --objects365-root /path/to/objects365-v2 \
  --pope-root /path/to/pope/coco
```

The three published prompt splits are pinned by SHA-256. The launchers check the images against these files before model loading. Their optional historical samplers need additional pilot records.

### Check inputs without running inference

```bash
for model in llava-1.5-7b-hf QwenVL3 llava-one-version1.5
do
  python scripts/reproduce/reproduce_caption.py --lvlm "$model" --preflight-only
  python scripts/reproduce/reproduce_pope.py --lvlm "$model" --preflight-only
done
python scripts/reproduce/run_false_premise.py --preflight-only
python scripts/reproduce/run_false_premise_scale.py --preflight-only
python scripts/reproduce/run_false_premise_final.py --preflight-only
```

### Run benchmark reproduction

```bash
for model in llava-1.5-7b-hf QwenVL3 llava-one-version1.5
do
  python -u scripts/reproduce/reproduce_caption.py --lvlm "$model"
  python -u scripts/reproduce/reproduce_pope.py --lvlm "$model"
done
```

Each caption dataset has 128 validation and 256 test images. [data/splits](data/splits/) includes the original 768 LLaVA caption token sequences. The other two models generate their captions. POPE uses 96 validation and 280 test images, giving 5,040 test entries per model after restoring category membership. Look in `results/reproduction_9173/` for the caption summaries and POPE metrics.

### Run the prompt studies

```bash
python -u scripts/reproduce/run_false_premise.py
python -u scripts/reproduce/run_false_premise_scale.py
python -u scripts/reproduce/false_premise_fp2_diagnostics.py
python -u scripts/reproduce/run_false_premise_final.py
python -u scripts/reproduce/run_false_premise_followup.py
python -u scripts/reproduce/run_s1s2_wide.py
```

For the final comparison alone, run the last three commands in order. The follow-up writes the timing design used by the final worker. The launchers resume from local checkpoints. To start over, use a fresh checkout. Inspect `results/s1s2_wide_9175/final_report.md` and `final_report.json` for new scores.

The original experiments reused reviewed LLaVA answers on earlier images and generated missing answers with a 96-token cap. A fresh run generates missing responses from scratch. Token sampling, model revisions and the availability of earlier answers can affect the resulting scores. The CPU replay uses the exact original ranks.

### Rebuild the midterm questions

The midterm pipeline used a reviewed bank of attribute and activity questions drafted by Qwen3.5-9B. The following commands rebuild the three sets of question files from the saved bank. They need the prepared images and annotations. Generating a different bank requires a separate vLLM environment and checkpoint.

```bash
python src/modify_dataset.py
mkdir -p data/extension/real_false_premise
cp data/questions/questions.jsonl data/questions/generation_config.json data/extension/real_false_premise/
python src/make_real_false_premise.py --export
python src/modify_dataset.py --find-only-from data/extension/real_false_premise \
  --output-dir data/extension/find_only
```

[evaluate_presence.py](src/evaluate_presence.py) scores the LLaVA answers. [build_visualization.py](src/build_visualization.py) joins the original and corrected runs for [component recovery](src/recover_components.py). The historical [component](src/analyze_components.py) and [instruction](src/analyze_instruction_traces.py) analyses expect the original reviewed response logs and trace selection. Their headline results appear in `python evidence/early.py`.
